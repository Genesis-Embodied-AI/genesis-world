"""The lights of the scene, their handles and the data the renderers read (see ``scene.add_light``)."""

import dataclasses
import glob
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.state_change import ChangeLog, StateChange, Tracker
from genesis.options.lights import FLOAT32_MAX, DirectionalLight, Kelvin, LightOptions
from genesis.repr_base import RBC
from genesis.utils.misc import (
    BuildableMixin,
    assign_indexed_tensor,
    broadcast_tensor,
    sanitize_index,
    tensor_to_array,
)

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.base_solver import Solver
    from genesis.engine.solvers.kinematic_solver import KinematicSolver
    from genesis.typing import FArrayType, IndexType


class LightPatch(NamedTuple):
    """The values given to a light in some environments before the scene builds.

    Each value holds for all these environments, or has one row per environment.
    """

    envs_idx: np.ndarray | slice | int | None
    """The index, the indices or the mask of the environments they are set in, None for all of them."""
    color: np.ndarray | None = None
    """The color in linear RGB, None to leave it."""
    dimmer: np.ndarray | None = None
    """The dimmer, None to leave it."""
    pos: np.ndarray | None = None
    """The position in the frame of the environment, None to leave it."""
    quat: np.ndarray | None = None
    """The orientation (see 'Lights.quat'), None to leave it."""


@dataclasses.dataclass
class LightAttachment:
    """Describe the link a light is attached to, and the pose of the light in the frame of the link."""

    link: "gs.indices.Link"
    """The selector of the link among those of the scene."""
    pos: np.ndarray
    """The position in the frame of the link, which a directional light leaves unused."""
    quat: np.ndarray
    """The orientation in the frame of the link (see 'Lights.quat')."""

    def resolve(self, scene: "Scene") -> "KinematicLink":
        """Return the link of a scene that this description selects."""
        with gs.indices.scope(scene):
            links = self.link.resolve()
        if len(links) != 1:
            gs.raise_exception(f"Expected one link to attach the light to, but {len(links)} match its selector.")
        return links[0]


@dataclasses.dataclass
class LightDescription:
    """Describe one light as the scene builds: its options, what its handle set per environment and its link."""

    options: LightOptions
    patches: list[LightPatch] = dataclasses.field(default_factory=list)
    """The values set before the scene builds, in the order they were set."""
    attachment: LightAttachment | None = None
    """The link the light is attached to as the scene builds, None for a light standing in the world."""


class Lights(NamedTuple):
    """The lights of a scene, in every environment, which each renderer converts into what it draws.

    The tensors stay the same objects for the life of the scene, and their values change in place (see 'changelogs').
    They have one row without parallel environments.
    """

    options: tuple[LightOptions, ...]
    """The options of each light, in the order the scene declares them."""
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


class _LinkFrame(NamedTuple):
    """The link that drives the pose of a light, and the pose of the light in its frame."""

    link: "KinematicLink"
    pos: np.ndarray
    quat: np.ndarray


class _Followers(NamedTuple):
    """The lights attached to the links of one solver, whose poses are computed at once."""

    solver: "KinematicSolver"
    tracker: Tracker
    links_idx: torch.Tensor
    lights_idx: torch.Tensor
    changelogs: tuple[ChangeLog, ...]
    pos: torch.Tensor
    """The position of each light in the frame of its link."""
    quat: torch.Tensor
    """The orientation of each light in the frame of its link."""
    is_positioned: torch.Tensor
    """Whether each light has a position, which a directional one lacks."""


class LightArray:
    """The lights of a scene, which owns the data the renderers read (see 'Lights').

    The setters, the attachments and the resets write the data at once. A light attached to a link follows it at the
    next read alone (see 'refresh'), so that a step that nothing renders costs nothing.
    """

    def __init__(self, solvers: "Sequence[Solver]") -> None:
        self.lights: list[Light] = []
        # None until the lights build
        self.data: Lights | None = None
        # The link each light follows once the lights are built, None for a light standing in the world
        self.frames: list[_LinkFrame | None] = []
        # The lights given values or a link since the scene was built, some of which a reset may have restored since, and
        # whether the values of each light differ from those of the build in each environment (see 'get_lights_written')
        self._lights_written: set[int] = set()
        self._envs_is_written: torch.Tensor | None = None
        # The solvers of the scene, whose links the lights may follow
        self.solvers = solvers
        self.n_envs = 0
        self._invalidate: Callable[[], None] | None = None
        # None once an attachment changed, until the next refresh
        self._followers: list[_Followers] | None = None
        # The data and the links as the scene was built, None until 'record_init'
        self._init_data: Lights | None = None
        self._init_frames: tuple[_LinkFrame | None, ...] = ()

    def add(self, desc: LightDescription) -> "Light":
        light = Light(self, len(self.lights), desc)
        self.lights.append(light)
        return light

    def build(self, n_envs: int, links: "Sequence[KinematicLink | None]", invalidate: Callable[[], None]) -> None:
        """Allocate the data of the lights, and write into it what their handles set so far.

        Parameters
        ----------
        n_envs : int
            The number of parallel environments, 0 for a scene without them.
        links : Sequence[KinematicLink | None]
            The link each light is attached to, None for a light standing in the world.
        invalidate : Callable
            The function making the renderers draw again, called after a change between two steps.
        """
        self.n_envs = n_envs
        shape = (max(n_envs, 1), len(self.lights))
        color, dimmer, pos, quat = (
            torch.zeros((*shape, *value_shape), dtype=gs.tc_float, device=gs.device)
            for value_shape in ((3,), (), (3,), (4,))
        )
        self.data = Lights(
            tuple(light.options for light in self.lights),
            color,
            dimmer,
            pos,
            quat,
            tuple(ChangeLog(shape[0]) for _ in self.lights),
        )
        for i, light in enumerate(self.lights):
            options = light.options
            options_pos, options_quat = _get_options_pose(options)
            self.write(i, None, color=np.array(options.rgb), pos=options_pos, quat=options_quat)
            dimmer[:, i] = options.dimmer
            for patch in light.desc.patches:
                self.write(i, *patch)
            # Checked once every patch is written, since a patch may lower a dimmer too large for the light
            _check_radiance(options.emission, tensor_to_array(dimmer[:, i]))
            attachment = light.desc.attachment
            self.frames.append(None if attachment is None else _LinkFrame(links[i], attachment.pos, attachment.quat))
            light._is_built = True
        self._lights_written.clear()
        self._envs_is_written = torch.zeros(shape, dtype=torch.bool, device=gs.device)
        self._invalidate = invalidate

    def record_init(self) -> None:
        """Record the values of the lights, which a reset restores from then on."""
        self.refresh()
        self._init_data = self.data._replace(
            color=self.data.color.clone(),
            dimmer=self.data.dimmer.clone(),
            pos=self.data.pos.clone(),
            quat=self.data.quat.clone(),
        )
        self._init_frames = tuple(self.frames)

    def sanitize_envs_idx(self, envs_idx: "IndexType | None") -> torch.Tensor:
        """Return the indices of some environments, all of them for None, refusing those out of range."""
        if envs_idx is not None and self.n_envs == 0:
            gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
        n_envs_ = max(self.n_envs, 1)
        selected_envs_idx = sanitize_index(envs_idx, -1, n_envs_, 0, "envs_idx")
        if envs_idx is not None:
            # 'Simulator.sanitize_envs_idx' leaves this check out, since reading the indices synchronizes the host.
            # The lights are written rarely next to the steps.
            host_envs_idx = tensor_to_array(selected_envs_idx)
            if ((host_envs_idx < 0) | (host_envs_idx >= n_envs_)).any():
                gs.raise_exception(f"'envs_idx' out of range: {host_envs_idx.tolist()} for {n_envs_} environments.")
        return selected_envs_idx

    def write(
        self,
        light_idx: int,
        envs_idx: "IndexType | None",
        color: np.ndarray | None = None,
        dimmer: np.ndarray | None = None,
        pos: np.ndarray | None = None,
        quat: np.ndarray | None = None,
    ) -> None:
        """Write the values given to a light (see 'LightPatch')."""
        is_selection = envs_idx is not None
        envs_idx = self.sanitize_envs_idx(envs_idx)
        if not len(envs_idx):
            return
        if is_selection and len(torch.unique(envs_idx)) < len(envs_idx):
            gs.raise_exception(f"'envs_idx' must hold distinct indices, got {envs_idx.tolist()}.")
        data = self.data
        for tensor, value in ((data.color, color), (data.dimmer, dimmer), (data.pos, pos), (data.quat, quat)):
            if value is not None:
                rows = broadcast_tensor(value, gs.tc_float, (len(envs_idx), *tensor.shape[2:]), ("envs_idx",))
                assign_indexed_tensor(tensor, (envs_idx, light_idx), rows)
        self._lights_written.add(light_idx)
        data.changelogs[light_idx].add(StateChange.VISUAL, envs_idx=envs_idx)
        # None as the scene builds
        if self._invalidate is not None:
            self._envs_is_written[envs_idx, light_idx] = True
            self._invalidate()

    def set_frame(self, light_idx: int, frame: _LinkFrame | None) -> None:
        """Make a light follow a link, or stand where it is for None."""
        # A light leaving its link stands at the latest pose of the link
        self.refresh()
        self.frames[light_idx] = frame
        self._followers = None
        self._lights_written.add(light_idx)
        # A light that a link moved stands elsewhere than at the build, once detached
        self._envs_is_written[:, light_idx] = True
        if frame is not None:
            self.refresh()
            self._invalidate()

    def refresh(self) -> None:
        """Move the lights attached to a link to their pose in the frame of the link.

        The lights following the links of a solver count as changed after every step and every setter placing links,
        whichever links moved.
        """
        if self._followers is None:
            groups = defaultdict(list)
            for i, frame in enumerate(self.frames):
                if frame is not None:
                    groups[frame.link.entity.solver].append(i)
            self._followers = []
            for solver, lights_idx in groups.items():
                frames = [self.frames[i] for i in lights_idx]
                is_positioned = [[not isinstance(self.lights[i].options, DirectionalLight)] for i in lights_idx]
                self._followers.append(
                    _Followers(
                        solver,
                        solver.changelog.track(StateChange.GEOMETRY),
                        torch.tensor([frame.link.idx for frame in frames], dtype=gs.tc_int, device=gs.device),
                        torch.tensor(lights_idx, dtype=gs.tc_int, device=gs.device),
                        tuple(self.data.changelogs[i] for i in lights_idx),
                        # A file written in double precision holds poses of that precision
                        torch.as_tensor(np.stack([frame.pos for frame in frames]), dtype=gs.tc_float, device=gs.device),
                        torch.as_tensor(
                            np.stack([frame.quat for frame in frames]), dtype=gs.tc_float, device=gs.device
                        ),
                        torch.tensor(is_positioned, dtype=torch.bool, device=gs.device),
                    )
                )
        for followers in self._followers:
            record = followers.tracker.pull()
            if record is None:
                continue
            with torch.no_grad():
                links_pos = followers.solver.get_links_pos(followers.links_idx, relative=False)
                links_quat = followers.solver.get_links_quat(followers.links_idx, relative=False)
                pos, quat = gu.transform_pos_quat_by_trans_quat(followers.pos, followers.quat, links_pos, links_quat)
                self.data.pos[:, followers.lights_idx] = torch.where(followers.is_positioned, pos, 0.0)
                self.data.quat[:, followers.lights_idx] = quat
            # A copy, since the record may hold the mask given to a setter, which its caller is free to write afterward
            envs_mask = None if record.envs is None else record.envs.clone()
            for changelog in followers.changelogs:
                changelog.add(StateChange.VISUAL, envs_idx=envs_mask)

    def get_lights_written(self) -> list[int]:
        """Return the indices of the lights whose values or link differ from those of the build.

        A file leaves these changes out, and 'BatchRenderer' does not draw them. A reset restores the values in the
        environments it covers, and leaves the link as it is.
        """
        if self._lights_written:
            is_written = tensor_to_array(self._envs_is_written).any(axis=0)
            self._lights_written = {
                i for i in self._lights_written if is_written[i] or self.frames[i] is not self._init_frames[i]
            }
        return sorted(self._lights_written)

    def reset(self, envs_idx: "IndexType | None") -> None:
        """Restore the values some environments had as the scene was built.

        A light attached to a link keeps following it.
        """
        if self._init_data is None or not self._lights_written:
            return
        envs_idx = self.sanitize_envs_idx(envs_idx)
        data, init_data = self.data, self._init_data
        written_idx = sorted(self._lights_written)
        detached_idx = [i for i in written_idx if self.frames[i] is None]
        lights_idx, detached_lights_idx = (
            torch.tensor(idx, dtype=gs.tc_int, device=gs.device) for idx in (written_idx, detached_idx)
        )
        for tensor, init_tensor, idx in (
            (data.color, init_data.color, lights_idx),
            (data.dimmer, init_data.dimmer, lights_idx),
            (data.pos, init_data.pos, detached_lights_idx),
            (data.quat, init_data.quat, detached_lights_idx),
        ):
            tensor[envs_idx[:, None], idx] = init_tensor[envs_idx[:, None], idx]
        self._envs_is_written[envs_idx] = False
        for i in written_idx:
            data.changelogs[i].add(StateChange.VISUAL, envs_idx=envs_idx)
        self._invalidate()


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with a color, a dimmer and a pose per environment.

    Its setters run before and after the scene builds. A reset of the scene restores the values that each environment
    had as the scene was built, except for the pose of a light attached to a link, which keeps following the link.
    """

    def __init__(self, array: LightArray, idx: int, desc: LightDescription) -> None:
        self._array = array
        self._idx = idx
        # A copy, so that the options may serve another light once edited. Constructing it resolves the edits they went
        # through since their own construction, such as an intensity given without its unit.
        options = type(desc.options)(**dict(desc.options.model_copy(deep=True)))
        self._desc = LightDescription(options, list(desc.patches), desc.attachment)

    @property
    def desc(self) -> LightDescription:
        """The description of this light as the scene builds, which 'Scene.export' writes it as."""
        return self._desc

    @property
    def options(self) -> LightOptions:
        """The options the light is declared with."""
        return self._desc.options

    @property
    def is_attached(self) -> bool:
        """Whether the light follows a link (see ``link.attach_light``)."""
        if self._is_built:
            return self._array.frames[self._idx] is not None
        return self._desc.attachment is not None

    # ------------------------------------------------------------------------------------
    # -------------------------------------- setters -------------------------------------
    # ------------------------------------------------------------------------------------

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
        color = _sanitize_values(color.rgb if isinstance(color, Kelvin) else color, (3,), "color")
        if not ((color >= 0.0) & (color <= 1.0)).all():
            gs.raise_exception(f"Each channel of the color of a light must be in [0, 1], got {color.tolist()}.")
        self._write(envs_idx, color=color)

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
        dimmer = _sanitize_values(dimmer, (), "dimmer")
        if (dimmer < 0.0).any():
            gs.raise_exception(f"The dimmer of a light must be nonnegative, got {dimmer.tolist()}.")
        # Before the scene builds, a later call may still lower the dimmer, which 'LightArray.build' checks
        if self._is_built:
            _check_radiance(self.options.emission, dimmer)
        self._write(envs_idx, dimmer=dimmer)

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
        self._write_pose(envs_idx, pos=_sanitize_values(pos, (3,), "pos"))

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
        self._write_pose(envs_idx, quat=_sanitize_directions(quat, (4,), "quat"))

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
        dir = _sanitize_directions(dir, (3,), "dir")
        self._write_pose(envs_idx, quat=gu.R_to_quat(gu.z_up_to_R(-dir)))

    def detach(self) -> None:
        """
        Detach the light from its link, in every environment.

        The light keeps the pose it has in each environment. Before the scene builds, it stands where its options and
        its setters place it instead. It has no effect on a light attached to no link.
        """
        if not self._is_built:
            self._desc.attachment = None
        elif self.is_attached:
            self._array.set_frame(self._idx, None)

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
        pos = gu.zero_pos() if pos is None else _sanitize_values(pos, (3,), "pos")
        quat = gu.identity_quat() if quat is None else _sanitize_directions(quat, (4,), "quat")
        if pos.ndim > 1 or quat.ndim > 1:
            gs.raise_exception("A light is attached at the same pose in the frame of the link in every environment.")
        if self._is_built:
            self._array.set_frame(self._idx, _LinkFrame(link, pos, quat))
        else:
            # Select the link by name rather than by index, since the name outlives an edit of the entity that renumbers
            # its links (see 'InteractiveScene.rebuild')
            n_matches = [other.name for other in link.entity.links].count(link.name)
            if n_matches != 1:
                gs.raise_exception(
                    f"Expected one link to attach the light to, but {n_matches} links of entity '{link.entity.name}' "
                    f"are named '{link.name}'. Give the link a name of its own."
                )
            selector = gs.indices.Link.named(glob.escape(link.name))
            selector = gs.indices.Entity.named(glob.escape(link.entity.name)).select(selector)
            self._desc.attachment = LightAttachment(selector, pos, quat)

    def _write(self, envs_idx: "IndexType | None", **values: np.ndarray) -> None:
        if self._is_built:
            self._array.write(self._idx, envs_idx, **values)
            return
        if envs_idx is not None and not isinstance(envs_idx, (slice, int, float)):
            envs_idx = np.array(tensor_to_array(envs_idx))
        self._desc.patches.append(LightPatch(envs_idx, **values))

    def _write_pose(self, envs_idx: "IndexType | None", **values: np.ndarray) -> None:
        if self.is_attached:
            gs.raise_exception("The pose of a light attached to a link follows the link. Call 'light.detach()' first.")
        self._write(envs_idx, **values)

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


def _sanitize_values(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        # A copy, since the values set before the scene builds outlive the call
        values = np.array(tensor_to_array(values, dtype=gs.np_float))
    except (TypeError, ValueError) as e:
        gs.raise_exception_from(f"'{name}' must be an array of numbers, got {values!r}.", e)
    if values.ndim not in (len(shape), len(shape) + 1) or values.shape[values.ndim - len(shape) :] != shape:
        gs.raise_exception(
            f"'{name}' must have shape {shape}, with one more leading dimension for a value per environment where the "
            f"function takes one, got {values.shape}."
        )
    # The renderers store the values in single precision
    if not (np.abs(values) <= FLOAT32_MAX).all():
        gs.raise_exception(f"'{name}' must be finite in single precision, got {values.tolist()}.")
    return values


def _sanitize_directions(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    values = _sanitize_values(values, shape, name)
    # Scaled by its largest component first, since the square of a large one overflows
    values_max = np.abs(values).max(axis=-1, keepdims=True)
    if (values_max <= 0.0).any():
        gs.raise_exception(f"'{name}' must be nonzero, got {values.tolist()}.")
    return gu.normalize(values / values_max)
