"""The lights of the scene, their handles and the data the renderers read (see ``scene.add_light``)."""

import dataclasses
import glob
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.kinematic_solver import SolverLinkGroup, group_links_by_solver
from genesis.engine.state_change import ChangeLog, StateChange, Tracker
from genesis.options.lights import FLOAT32_MAX, DirectionalLight, Kelvin, LightOptions
from genesis.repr_base import RBC
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    assign_indexed_tensor,
    broadcast_tensor,
    sanitize_index_sequence,
    tensor_to_array,
)

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.base_solver import Solver
    from genesis.typing import FArrayType, IndexType


@dataclasses.dataclass
class LightAttachment:
    """Describe the link a light is attached to, and the pose of the light in the frame of the link."""

    link: "gs.indices.Link"
    """The selector of the link among those of the scene."""
    pos: np.ndarray
    """The position in the frame of the link, which a directional light leaves unused."""
    quat: np.ndarray
    """The orientation in the frame of the link (see 'Lights.quat')."""
    links_name: tuple[str, ...] | None = None
    """The names of the links of the entity where 'link' selects by index, None where it selects by name."""

    def resolve(self, scene: "Scene") -> "KinematicLink":
        """Return the link of a scene that this description selects."""
        with gs.indices.scope(scene):
            links = self.link.resolve()
        if len(links) != 1:
            gs.raise_exception(f"Expected one link to attach the light to, but {len(links)} match its selector.")
        # The index may stand for another link once the links of the entity changed
        if self.links_name is not None and tuple(link.name for link in links[0].entity.links) != self.links_name:
            gs.raise_exception("The links of the entity changed, and the light was attached to one of a shared name.")
        return links[0]


@dataclasses.dataclass
class LightDescription:
    """Describe one light as the scene builds: its options and its link."""

    options: LightOptions
    attachment: LightAttachment | None = None
    """The link the light is attached to as the scene builds, None for a light standing in the world."""


class Lights(NamedTuple):
    """The lights of a scene, in every environment, which each renderer converts into what it draws.

    The tensors stay the same objects for the life of the scene, and their values change in place (see 'changelogs').
    They have one row without parallel environments.
    """

    options: tuple[LightOptions, ...]
    """The options of each light, in the order the scene declares them."""
    emission: tuple[float, ...]
    """The intensity of each light as the scene builds, before the dimmer scales it (see 'LightOptions.emission')."""
    color: torch.Tensor
    """The color of each light in each environment, in linear RGB."""
    dimmer: torch.Tensor
    """The factor scaling the intensity of each light in each environment."""
    pos: torch.Tensor
    """The position of each light in each environment, in the frame of the environment, zeros for a directional one."""
    quat: torch.Tensor
    """
    The orientation of each light in each environment, as a quaternion (w, x, y, z) turning the -z axis onto the axis
    of the light, or onto the direction a directional light travels in.
    """
    changelogs: tuple[ChangeLog, ...]
    """
    The changes of the values of each light, all of the category 'StateChange.VISUAL'. A renderer tracks the lights it
    draws, and pulls each tracker after 'Scene.get_lights', which records the motion of the lights attached to a link.
    """
    is_changed: torch.Tensor
    """
    Whether each light differs from the build in each environment, because it was given a value or another link. A reset
    of the environment clears it, unless the light is still on another link. The motion of a link leaves it alone.
    """


class LightArray(BatchedMixin):
    """The lights of a scene, which owns the data the renderers read (see 'Lights').

    The setters, the attachments and the resets write the data at once. A light attached to a link follows it at the
    next read alone (see 'refresh'), so that a step that nothing renders costs nothing.
    """

    def __init__(self, solvers: "Sequence[Solver]", options: "Sequence[LightOptions]") -> None:
        # The first lights are those of the deprecated 'VisOptions.lights'. A file and a rebuild create them again from
        # the options of the scene, which hold no attachment.
        self.n_undescribed = len(options)
        self.lights: list[Light] = []
        for light_options in options:
            self.add(LightDescription(light_options))
        # None until the lights build
        self.data: Lights | None = None
        # The link each light follows once the lights are built, None for a light standing in the world, and the pose of
        # the light in the frame of the link
        self.links: list[KinematicLink | None] = []
        self._offsets_pos: torch.Tensor | None = None
        self._offsets_quat: torch.Tensor | None = None
        # Whether each light has a position, which a directional one lacks
        self._is_positioned: torch.Tensor | None = None
        # The lights changed in some environment since the last reset of the whole scene. A reset skips the others.
        self._lights_written: set[int] = set()
        # The lights attached or detached since the scene was built, which a reset leaves as they are
        self._lights_relinked: set[int] = set()
        # The solvers of the scene, whose links the lights may follow
        self.solvers = solvers
        self._invalidate: Callable[[], None] | None = None
        # None once an attachment changed, until the next refresh
        self._link_groups: list[tuple[SolverLinkGroup, Tracker, tuple[ChangeLog, ...]]] | None = None
        # The data as the scene was built, None until 'record_init'
        self._init_data: Lights | None = None

    def add(self, desc: LightDescription) -> "Light":
        light = Light(self, len(self.lights), desc)
        self.lights.append(light)
        return light

    def build(self, n_envs: int, links: "Sequence[KinematicLink | None]", invalidate: Callable[[], None]) -> None:
        """Allocate the data of the lights, and write their options into it.

        Each light follows its link in 'links', None for a light standing in the world. A change of the lights between
        two steps calls 'invalidate', which makes the renderers draw again.
        """
        super().build(n_envs)
        shape = (self.n_envs_, len(self.lights))
        color, dimmer, pos, quat = (
            torch.zeros((*shape, *value_shape), dtype=gs.tc_float, device=gs.device)
            for value_shape in ((3,), (), (3,), (4,))
        )
        self.data = Lights(
            tuple(light.options for light in self.lights),
            tuple(light.options.emission for light in self.lights),
            color,
            dimmer,
            pos,
            quat,
            tuple(ChangeLog(self.n_envs_) for _ in self.lights),
            torch.zeros(shape, dtype=torch.bool, device=gs.device),
        )
        self.links = list(links)
        self._offsets_pos = torch.zeros((len(self.lights), 3), dtype=gs.tc_float, device=gs.device)
        self._offsets_quat = torch.zeros((len(self.lights), 4), dtype=gs.tc_float, device=gs.device)
        self._is_positioned = torch.tensor(
            [[not isinstance(light.options, DirectionalLight)] for light in self.lights],
            dtype=torch.bool,
            device=gs.device,
        )
        for i, light in enumerate(self.lights):
            options = light.options
            options_pos, options_quat = _get_options_pose(options)
            color[:, i] = torch.tensor(options.rgb, dtype=gs.tc_float, device=gs.device)
            dimmer[:, i] = options.dimmer
            pos[:, i] = torch.as_tensor(options_pos, dtype=gs.tc_float, device=gs.device)
            quat[:, i] = torch.as_tensor(options_quat, dtype=gs.tc_float, device=gs.device)
            attachment = light.desc.attachment
            if attachment is not None:
                self._offsets_pos[i] = torch.as_tensor(attachment.pos, dtype=gs.tc_float, device=gs.device)
                self._offsets_quat[i] = torch.as_tensor(attachment.quat, dtype=gs.tc_float, device=gs.device)
            light._is_built = True
        self._invalidate = invalidate

    def _check_envs_idx(self, envs_idx: "IndexType | None") -> None:
        super()._check_envs_idx(envs_idx)
        # 'sanitize_index' leaves the type and the range of the indices to its caller.
        # A tensor on the GPU stays unchecked, since reading it would synchronize the device.
        if isinstance(envs_idx, (list, tuple, range, np.ndarray)) or (
            isinstance(envs_idx, torch.Tensor) and envs_idx.device.type == "cpu"
        ):
            indices = tensor_to_array(torch.as_tensor(sanitize_index_sequence(envs_idx), device="cpu"))
            if indices.size == 0 or indices.dtype == np.bool_:
                return
            if not np.issubdtype(indices.dtype, np.integer):
                gs.raise_exception(f"Expecting integer indices for 'envs_idx', got {envs_idx}.")
            # Compared as Python integers, since an unsigned type cannot represent the negative bound
            if int(indices.min()) < -self.n_envs or int(indices.max()) >= self.n_envs:
                gs.raise_exception(f"'envs_idx' out of range: {envs_idx} for {self.n_envs} environments.")

    def record_init(self) -> None:
        """Record the values of the lights, which a reset restores from then on."""
        self.refresh()
        self._init_data = self.data._replace(
            color=self.data.color.clone(),
            dimmer=self.data.dimmer.clone(),
            pos=self.data.pos.clone(),
            quat=self.data.quat.clone(),
            is_changed=self.data.is_changed.clone(),
        )

    def set_color(self, color: np.ndarray, light_idx: int, envs_idx: "IndexType | None" = None) -> None:
        self._set_field(color, self.data.color, light_idx, envs_idx)

    def set_dimmer(self, dimmer: np.ndarray, light_idx: int, envs_idx: "IndexType | None" = None) -> None:
        self._set_field(dimmer, self.data.dimmer, light_idx, envs_idx)

    def set_pos(self, pos: np.ndarray, light_idx: int, envs_idx: "IndexType | None" = None) -> None:
        self._set_field(pos, self.data.pos, light_idx, envs_idx)

    def set_quat(self, quat: np.ndarray, light_idx: int, envs_idx: "IndexType | None" = None) -> None:
        self._set_field(quat, self.data.quat, light_idx, envs_idx)

    def _set_field(self, value: np.ndarray, target: torch.Tensor, light_idx: int, envs_idx: "IndexType | None") -> None:
        envs_idx = self.sanitize_envs_idx(envs_idx)
        value = broadcast_tensor(value, gs.tc_float, (len(envs_idx), *target.shape[2:]), ("envs_idx",))
        # An empty selection writes nothing, so it does not mark the light as changed
        if len(envs_idx) == 0:
            return
        assign_indexed_tensor(target, (envs_idx, light_idx), value)
        self.data.is_changed[envs_idx, light_idx] = True
        self._lights_written.add(light_idx)
        self.data.changelogs[light_idx].add(StateChange.VISUAL, envs_idx=envs_idx)
        self._invalidate()

    def set_link(
        self,
        light_idx: int,
        link: "KinematicLink | None",
        pos: np.ndarray | None = None,
        quat: np.ndarray | None = None,
    ) -> None:
        """Make a light follow a link at a pose given in the frame of the link, or stand where it is for None."""
        # A light leaving its link stands where the latest pose of the link places it
        self.refresh()
        self.links[light_idx] = link
        self._link_groups = None
        self._lights_relinked.add(light_idx)
        self.data.is_changed[:, light_idx] = True
        self._lights_written.add(light_idx)
        if link is not None:
            self._offsets_pos[light_idx] = torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device)
            self._offsets_quat[light_idx] = torch.as_tensor(quat, dtype=gs.tc_float, device=gs.device)
            self.refresh()
            self._invalidate()

    def refresh(self) -> None:
        """Move the lights attached to a link to where the latest pose of the link places them.

        The lights following the links of a solver count as changed after every step and every setter placing links,
        whichever links moved. A step leaves out the lights following a fixed link, which it never moves.
        """
        if self._link_groups is None:
            self._link_groups = []
            for is_fixed in (False, True):
                links = [link if link is not None and link.is_fixed == is_fixed else None for link in self.links]
                for group in group_links_by_solver(links):
                    changelogs = tuple(self.data.changelogs[i] for i in tensor_to_array(group.cols))
                    tracker = Tracker(group.solver.changelog, StateChange.GEOMETRY, follow_commits=not is_fixed)
                    self._link_groups.append((group, tracker, changelogs))
        for group, tracker, changelogs in self._link_groups:
            record = tracker.pull()
            if record is None:
                continue
            lights_idx = group.cols
            with torch.no_grad():
                pos, quat = gu.transform_pos_quat_by_trans_quat(
                    self._offsets_pos[lights_idx], self._offsets_quat[lights_idx], *group.get_links_pose()
                )
                self.data.pos[:, lights_idx] = torch.where(self._is_positioned[lights_idx], pos, 0.0)
                self.data.quat[:, lights_idx] = quat
            # A copy, since the record may hold the mask given to a setter, which its caller is free to write afterward
            envs_mask = None if record.envs is None else record.envs.clone()
            for changelog in changelogs:
                changelog.add(StateChange.VISUAL, envs_idx=envs_mask)

    def reset(self, envs_idx: "IndexType | None") -> None:
        """Restore the values some environments had as the scene was built.

        A light attached to a link keeps following it, and a detached one stays detached.
        """
        if self._init_data is None or not self._lights_written:
            return
        is_full = envs_idx is None
        envs_idx = self.sanitize_envs_idx(envs_idx)
        data, init_data = self.data, self._init_data
        written_idx = sorted(self._lights_written)
        detached_idx = [i for i in written_idx if self.links[i] is None]
        # The lights standing on their own as they did at the build, or following the same link ever since
        restored_idx = [
            i
            for i in written_idx
            if i not in self._lights_relinked or (self.links[i] is None and self.lights[i].desc.attachment is None)
        ]
        lights_idx, detached_lights_idx, restored_lights_idx = (
            torch.tensor(idx, dtype=gs.tc_int, device=gs.device) for idx in (written_idx, detached_idx, restored_idx)
        )
        for tensor, init_tensor, idx in (
            (data.color, init_data.color, lights_idx),
            (data.dimmer, init_data.dimmer, lights_idx),
            (data.pos, init_data.pos, detached_lights_idx),
            (data.quat, init_data.quat, detached_lights_idx),
            (data.is_changed, init_data.is_changed, restored_lights_idx),
        ):
            tensor[envs_idx[:, None], idx] = init_tensor[envs_idx[:, None], idx]
        for i in written_idx:
            data.changelogs[i].add(StateChange.VISUAL, envs_idx=envs_idx)
        if is_full:
            self._lights_written.difference_update(restored_idx)
        self._invalidate()


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with a color, a dimmer and a pose per environment.

    Its options give these values as the scene builds, and its setters change them from then on. A reset of the scene
    restores those of the build, except for the pose of a light attached to a link, which keeps following the link. It
    neither attaches nor detaches a light, so a light detached since the build returns to its pose of the build.
    """

    def __init__(self, array: LightArray, idx: int, desc: LightDescription) -> None:
        self._array = array
        self._idx = idx
        # A copy, so that the options may serve another light once edited. Constructing it resolves the edits they went
        # through since their own construction, such as an intensity given without its unit.
        options = type(desc.options)(**dict(desc.options.model_copy(deep=True)))
        _check_radiance(options.emission, np.array(options.dimmer))
        self._desc = LightDescription(options, desc.attachment)

    @property
    def desc(self) -> LightDescription:
        """The description of this light as the scene builds, which 'Scene.export' writes it as."""
        return self._desc

    @property
    def options(self) -> LightOptions:
        """The options the light is declared with, which a built light no longer reads."""
        return self._desc.options

    @property
    def is_attached(self) -> bool:
        """Whether the light follows a link (see ``link.attach_light``)."""
        if self._is_built:
            return self._array.links[self._idx] is not None
        return self._desc.attachment is not None

    # ------------------------------------------------------------------------------------
    # -------------------------------------- setters -------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_color(self, color: "FArrayType | Kelvin", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the color of the light in some environments.

        Parameters
        ----------
        color : array_like, shape (3,) or (len(envs_idx), 3) | Kelvin
            The color in linear RGB, each channel in [0, 1], for all these environments or one per environment.
            Alternatively, one temperature for all of them.
        envs_idx : None | int | array_like, optional
            The environments to set it in, every environment if None. A scene without parallel environments takes None
            alone. Defaults to None.
        """
        color = _sanitize_vectors(color.rgb if isinstance(color, Kelvin) else color, 3, "color")
        if not ((color >= 0.0) & (color <= 1.0)).all():
            gs.raise_exception(f"Each channel of the color of a light must be in [0, 1], got {color.tolist()}.")
        self._array.set_color(color, self._idx, envs_idx)

    @gs.assert_built
    def set_dimmer(self, dimmer: "float | FArrayType", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the dimmer of the light in some environments.

        Parameters
        ----------
        dimmer : float | array_like, shape (len(envs_idx),)
            The factor scaling the intensity of the options, 0 to turn the light off and above 1 to brighten it, for all
            these environments or one per environment.
        envs_idx : None | int | array_like, optional
            The environments to set it in (see 'set_color'). Defaults to None.
        """
        dimmer = tensor_to_array(dimmer, dtype=gs.np_float)
        if not ((dimmer >= 0.0) & (dimmer <= FLOAT32_MAX)).all():
            gs.raise_exception(
                f"The dimmer of a light must be nonnegative and finite in single precision, got {dimmer.tolist()}."
            )
        _check_radiance(self._array.data.emission[self._idx], dimmer)
        self._array.set_dimmer(dimmer, self._idx, envs_idx)

    @gs.assert_built
    def set_pos(self, pos: "FArrayType", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the position of a point, a spot or an area light in some environments.

        A light attached to a link refuses it, since the link drives its pose.

        Parameters
        ----------
        pos : array_like, shape (3,) or (len(envs_idx), 3)
            The position in the frame of the environment, for all these environments or one per environment.
        envs_idx : None | int | array_like, optional
            The environments to set it in (see 'set_color'). Defaults to None.
        """
        if isinstance(self.options, DirectionalLight):
            gs.raise_exception("A directional light has no position. Orient it with 'set_dir'.")
        self._check_detached()
        pos = _sanitize_vectors(pos, 3, "pos")
        self._array.set_pos(pos, self._idx, envs_idx)

    @gs.assert_built
    def set_quat(self, quat: "FArrayType", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the orientation of the light in some environments.

        A light attached to a link refuses it, since the link drives its pose.

        Parameters
        ----------
        quat : array_like, shape (4,) or (len(envs_idx), 4)
            The orientation as a quaternion (w, x, y, z), the light pointing or, for a directional light, travelling
            along the -z axis of its frame, for all these environments or one per environment.
        envs_idx : None | int | array_like, optional
            The environments to set it in (see 'set_color'). Defaults to None.
        """
        self._check_detached()
        quat = _sanitize_vectors(quat, 4, "quat", is_direction=True)
        self._array.set_quat(quat, self._idx, envs_idx)

    @gs.assert_built
    def set_dir(self, dir: "FArrayType", envs_idx: "IndexType | None" = None) -> None:
        """
        Set the direction that a directional light travels in, in some environments.

        A light attached to a link refuses it, since the link drives its direction.

        Parameters
        ----------
        dir : array_like, shape (3,) or (len(envs_idx), 3)
            The direction in the frame of the environment, for all these environments or one per environment.
        envs_idx : None | int | array_like, optional
            The environments to set it in (see 'set_color'). Defaults to None.
        """
        if not isinstance(self.options, DirectionalLight):
            gs.raise_exception("'set_dir' orients a directional light alone. Use 'set_quat'.")
        dir = _sanitize_vectors(dir, 3, "dir", is_direction=True)
        self.set_quat(gu.R_to_quat(gu.z_up_to_R(-dir)), envs_idx)

    def detach(self) -> None:
        """
        Detach the light from its link, in every environment.

        The light keeps the pose it has in each environment. Before the scene builds, it stands where its options place
        it instead. It has no effect on a light attached to no link.
        """
        if not self._is_built:
            self._desc.attachment = None
        elif self.is_attached:
            self._array.set_link(self._idx, None)

    def _attach(self, link: "KinematicLink", pos: "FArrayType | None", quat: "FArrayType | None") -> None:
        """Attach the light to a link (see 'KinematicLink.attach_light')."""
        if link.entity.solver not in self._array.solvers:
            gs.raise_exception("The light and the link belong to different scenes.")
        if self.is_attached:
            gs.raise_exception("Light already attached to a link. Call 'light.detach()' first.")
        if pos is None and quat is None:
            pos, quat = _get_options_pose(self.options)
        elif pos is not None and isinstance(self.options, DirectionalLight):
            gs.raise_exception("A directional light has no position. Attach it with 'quat' alone.")
        pos = gu.zero_pos() if pos is None else _sanitize_vectors(pos, 3, "pos")
        quat = gu.identity_quat() if quat is None else _sanitize_vectors(quat, 4, "quat", is_direction=True)
        if pos.ndim > 1 or quat.ndim > 1:
            gs.raise_exception("A light is attached at the same pose in the frame of the link in every environment.")
        if self._is_built:
            self._array.set_link(self._idx, link, pos, quat)
        else:
            if self._idx < self._array.n_undescribed:
                gs.raise_exception(
                    "A light of 'VisOptions.lights' cannot be attached before the scene builds. Add it with "
                    "'scene.add_light' instead."
                )
            # Select the link by name rather than by index where its entity gives the name to no other link, since the
            # name outlives an edit of the entity that renumbers its links (see 'InteractiveScene.rebuild')
            links_name = tuple(other.name for other in link.entity.links)
            if links_name.count(link.name) == 1:
                selector, links_name = gs.indices.Link.named(glob.escape(link.name)), None
            else:
                selector = gs.indices.Link.at(link.idx_local)
            selector = gs.indices.Entity.named(glob.escape(link.entity.name)).select(selector)
            self._desc.attachment = LightAttachment(selector, pos, quat, links_name)

    def _check_detached(self) -> None:
        if self.is_attached:
            gs.raise_exception("The pose of a light attached to a link follows the link. Call 'light.detach()' first.")

    # ------------------------------------------------------------------------------------
    # -------------------------------------- getters -------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_color(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the color of the light in linear RGB.

        Parameters
        ----------
        envs_idx : None | int | array_like, optional
            The environments to read, every environment if None. Defaults to None.

        Returns
        -------
        color : torch.Tensor, shape (len(envs_idx), 3), or (3,) without parallel environments
        """
        return self._read(self._array.data.color, envs_idx)

    @gs.assert_built
    def get_dimmer(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the factor scaling the intensity of the light.

        Parameters
        ----------
        envs_idx : None | int | array_like, optional
            The environments to read, every environment if None. Defaults to None.

        Returns
        -------
        dimmer : torch.Tensor, shape (len(envs_idx),), or () without parallel environments
        """
        return self._read(self._array.data.dimmer, envs_idx)

    @gs.assert_built
    def get_pos(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the position of a point, a spot or an area light in the frame of each environment.

        Parameters
        ----------
        envs_idx : None | int | array_like, optional
            The environments to read, every environment if None. Defaults to None.

        Returns
        -------
        pos : torch.Tensor, shape (len(envs_idx), 3), or (3,) without parallel environments
        """
        if isinstance(self.options, DirectionalLight):
            gs.raise_exception("A directional light has no position. Read its direction with 'get_dir'.")
        self._array.refresh()
        return self._read(self._array.data.pos, envs_idx)

    @gs.assert_built
    def get_quat(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the orientation of the light in the frame of each environment.

        It is a quaternion (w, x, y, z) turning the -z axis onto the axis of the light, or onto the direction a
        directional light travels in.

        Parameters
        ----------
        envs_idx : None | int | array_like, optional
            The environments to read, every environment if None. Defaults to None.

        Returns
        -------
        quat : torch.Tensor, shape (len(envs_idx), 4), or (4,) without parallel environments
        """
        self._array.refresh()
        return self._read(self._array.data.quat, envs_idx)

    @gs.assert_built
    def get_dir(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the direction a directional light travels in, in the frame of each environment.

        Parameters
        ----------
        envs_idx : None | int | array_like, optional
            The environments to read, every environment if None. Defaults to None.

        Returns
        -------
        dir : torch.Tensor, shape (len(envs_idx), 3), or (3,) without parallel environments
        """
        if not isinstance(self.options, DirectionalLight):
            gs.raise_exception("'get_dir' reads the direction of a directional light alone. Use 'get_quat'.")
        quat = self.get_quat(envs_idx)
        return gu.transform_by_quat(quat.new_tensor((0.0, 0.0, -1.0)).expand((*quat.shape[:-1], 3)), quat)

    def _read(self, array: torch.Tensor, envs_idx: "IndexType | None") -> torch.Tensor:
        values = array[self._array.sanitize_envs_idx(envs_idx), self._idx]
        return values[0] if self._array.n_envs == 0 else values


def _get_options_pose(options: LightOptions) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(options, DirectionalLight):
        return gu.zero_pos(), gu.R_to_quat(gu.z_up_to_R(-np.array(options.dir, dtype=gs.np_float)))
    return np.array(options.pos, dtype=gs.np_float), np.array(options.quat, dtype=gs.np_float)


def _check_radiance(emission: float, dimmer: np.ndarray) -> None:
    # The renderers store the product in single precision, where the intensity alone may overflow.
    # Negated, so that the undefined product of an infinite intensity with a dimmer of 0 raises too.
    if not emission * float(dimmer.max(initial=0.0)) <= FLOAT32_MAX:
        gs.raise_exception(
            "The intensity of a light times its dimmer exceeds the largest value a renderer stores: "
            f"{emission} * {dimmer.max()}."
        )


def _sanitize_vectors(values: "FArrayType", size: int, name: str, *, is_direction: bool = False) -> np.ndarray:
    # A copy, since the pose of an attachment outlives the call
    values = np.array(tensor_to_array(values, dtype=gs.np_float))
    if values.ndim not in (1, 2) or values.shape[-1] != size or not (np.abs(values) <= FLOAT32_MAX).all():
        gs.raise_exception(
            f"'{name}' must have shape ({size},) or (len(envs_idx), {size}). Each number must be finite in single "
            f"precision. Got {values.tolist()}."
        )
    if is_direction:
        values_max = np.abs(values).max(axis=-1, keepdims=True)
        if not (values_max > 0.0).all():
            gs.raise_exception(f"'{name}' must be nonzero, got {values.tolist()}.")
        # Scaled by the largest component first, since the squares of a vector may overflow in single precision
        values = gu.normalize(values / values_max)
    return values
