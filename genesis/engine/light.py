"""The lights of the scene, their handles and the data the renderers read (see ``scene.add_light``)."""

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Lights, LightsChange
from genesis.engine.sensors.base_sensor import LinkAnchor
from genesis.engine.state_change import StateChange, Tracker
from genesis.options.lights import DirectionalLight, Kelvin, LightOptions
from genesis.repr_base import RBC
from genesis.utils import serialization
from genesis.utils.misc import (
    BuildableMixin,
    assign_indexed_tensor,
    broadcast_tensor,
    sanitize_index,
    tensor_to_array,
)

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.engine.simulator import Simulator
    from genesis.engine.solvers.kinematic_solver import KinematicSolver
    from genesis.typing import FArrayType, IndexType


# The environments that a light was given values in before the scene builds may be a slice (see 'LightWrite')
serialization.register(
    slice,
    export=lambda value, exporting: [value.start, value.stop, value.step],
    load=lambda raw, loading: slice(*raw),
)


class LightWrite(NamedTuple):
    """The values given to a light in some environments before the scene builds.

    Each value holds for all these environments, or has one row per environment.
    """

    envs_idx: np.ndarray | slice | None
    """The indices or the mask of the environments written, None for all of them. Their indices once the scene built."""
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

    anchor: LinkAnchor
    """The link."""
    pos: np.ndarray
    """The position in the frame of the link, which a directional light leaves unused."""
    quat: np.ndarray
    """The orientation in the frame of the link (see 'Lights.quat')."""


@dataclasses.dataclass
class LightDescription:
    """Describe one light as the scene builds: its options, what its handle set per environment and its link."""

    options: LightOptions
    writes: list[LightWrite] = dataclasses.field(default_factory=list)
    """The values set before the scene builds, in the order they were set."""
    attachment: LightAttachment | None = None
    """The link the light is attached to as the scene builds, None for a light standing in the world."""


class _LinkFrame(NamedTuple):
    # The link that drives the pose of a light, and the pose of the light in its frame
    link: "KinematicLink"
    pos: np.ndarray
    quat: np.ndarray


class _Followers(NamedTuple):
    # The lights attached to the links of one solver, whose poses are computed at once
    solver: "KinematicSolver"
    tracker: Tracker
    links_idx: torch.Tensor
    lights_idx: torch.Tensor
    # The pose of each light in the frame of its link
    pos: torch.Tensor
    quat: torch.Tensor
    # The rows of the lights that have a position, which excludes the directional ones
    positioned_rows: torch.Tensor


class LightArray:
    """The lights of a scene, which owns the data the renderers read (see 'Lights').

    The setters, the attachments and the resets write the data at once. A light attached to a link follows it at the
    next read alone (see 'refresh'), so that a step that nothing renders costs nothing.
    """

    def __init__(self, sim: "Simulator | None" = None) -> None:
        self.lights: list[Light] = []
        # None until the lights build
        self.data: Lights | None = None
        # The link each light follows once the lights are built, None for a light standing in the world
        self.frames: list[_LinkFrame | None] = []
        # The functions called back after a change of the data (see 'RenderContext.subscribe_lights')
        self.subscribers: list[Callable[[LightsChange], None]] = []
        # The lights written, attached or detached since the scene was built or last reset as a whole, which a file
        # leaves out
        self.lights_written: set[int] = set()
        # The simulator whose links the lights may follow, compared by identity alone
        self.sim = sim
        self.n_envs = 0
        self._invalidate: Callable[[], None] | None = None
        # None once an attachment changed, until the next refresh
        self._followers: list[_Followers] | None = None
        # The data and the links as the scene was built, None until 'record_init'
        self._init_data: Lights | None = None
        self._init_frames: tuple[_LinkFrame | None, ...] = ()

    def add(self, desc: LightDescription) -> "Light":
        light = Light(desc, self, len(self.lights))
        self.lights.append(light)
        return light

    def build(
        self,
        n_envs: int,
        links: "Sequence[KinematicLink | None] | None" = None,
        invalidate: Callable[[], None] | None = None,
    ) -> None:
        """Allocate the data of the lights, and write into it what their handles set so far.

        Parameters
        ----------
        n_envs : int
            The number of parallel environments, 0 for a scene without them.
        links : Sequence[KinematicLink | None], optional
            The link each light is attached to, None for a light standing in the world. Defaults to None, for no light
            attached.
        invalidate : Callable, optional
            The function making the renderers draw again, called after a change made between two steps. Defaults to
            None.
        """
        self.n_envs = n_envs
        shape = (max(n_envs, 1), len(self.lights))
        color, dimmer, pos, quat = (
            torch.zeros((*shape, *value_shape), dtype=gs.tc_float, device=gs.device)
            for value_shape in ((3,), (), (3,), (4,))
        )
        dimensions = np.zeros((len(self.lights), 3), gs.np_float)
        for i, light in enumerate(self.lights):
            if isinstance(light.options, gs.lights.AreaLight):
                dimensions[i] = light.options.shape.dimensions
        dimensions = torch.as_tensor(dimensions, device=gs.device)
        self.data = Lights(tuple(light.options for light in self.lights), dimensions, color, dimmer, pos, quat)
        for i, light in enumerate(self.lights):
            options = light.options
            options_pos, options_quat = _get_options_pose(options)
            self.write(i, None, np.array(options.rgb), np.array(options.dimmer), options_pos, options_quat)
            writes = light.desc.writes
            for i_w, write in enumerate(writes):
                if write.envs_idx is not None:
                    # A file holds the indices that the selection names
                    envs_idx = self.sanitize_envs_idx(write.envs_idx)
                    writes[i_w] = write._replace(envs_idx=np.array(tensor_to_array(envs_idx)))
                self.write(i, *writes[i_w])
            attachment = light.desc.attachment
            self.frames.append(None if attachment is None else _LinkFrame(links[i], attachment.pos, attachment.quat))
            light._is_built = True
        self.lights_written.clear()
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
        """Return the indices of some environments, all of them for None, refusing duplicates and those out of range."""
        if envs_idx is not None and self.n_envs == 0:
            gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
        n_envs_ = max(self.n_envs, 1)
        envs_idx_ = sanitize_index(envs_idx, -1, n_envs_, 0, "envs_idx")
        if envs_idx is not None:
            # 'sanitize_index' leaves the range to its caller, since reading the indices synchronizes the host. The
            # lights are written rarely next to the steps.
            envs = tensor_to_array(envs_idx_)
            if ((envs < 0) | (envs >= n_envs_)).any():
                gs.raise_exception(f"'envs_idx' out of range: {envs.tolist()} for {n_envs_} environments.")
            if len(np.unique(envs)) < len(envs):
                gs.raise_exception(f"'envs_idx' must hold distinct indices, got {envs.tolist()}.")
        return envs_idx_

    def write(
        self,
        light_idx: int,
        envs_idx: "IndexType | None",
        color: np.ndarray | None = None,
        dimmer: np.ndarray | None = None,
        pos: np.ndarray | None = None,
        quat: np.ndarray | None = None,
    ) -> None:
        """Write the values given to a light (see 'LightWrite') and call back the subscribers."""
        if dimmer is not None:
            # The renderers store the product in single precision
            emission = self.lights[light_idx].options.emission
            if emission * dimmer.max(initial=0.0) > np.finfo(np.float32).max:
                gs.raise_exception(
                    "The intensity of a light times its dimmer exceeds the largest value a renderer stores: "
                    f"{emission} * {dimmer.max()}."
                )
        envs_idx = self.sanitize_envs_idx(envs_idx)
        if not len(envs_idx):
            return
        data = self.data
        for tensor, value in ((data.color, color), (data.dimmer, dimmer), (data.pos, pos), (data.quat, quat)):
            if value is not None:
                rows = broadcast_tensor(value, gs.tc_float, (len(envs_idx), *tensor.shape[2:]), ("envs_idx",))
                assign_indexed_tensor(tensor, (envs_idx, light_idx), rows)
        self.lights_written.add(light_idx)
        self._notify([light_idx], envs_idx)
        if self._invalidate is not None:
            self._invalidate()

    def set_frame(self, light_idx: int, frame: _LinkFrame | None) -> None:
        """Make a light follow a link, or stand where it is for None."""
        # A light leaving its link stands at the latest pose of the link
        self.refresh()
        self.frames[light_idx] = frame
        self._followers = None
        self.lights_written.add(light_idx)
        if frame is not None:
            self.refresh()
            self._invalidate()

    def refresh(self) -> None:
        """Move the lights attached to a link where it stands, and call back the subscribers.

        The lights following a solver count as changed in every environment that a change of the poses of its links
        reached, whichever links moved.
        """
        if self._followers is None:
            solvers = dict.fromkeys(frame.link.entity.solver for frame in self.frames if frame is not None)
            self._followers = []
            for solver in solvers:
                lights_idx = [
                    i for i, frame in enumerate(self.frames) if frame is not None and frame.link.entity.solver is solver
                ]
                frames = [self.frames[i] for i in lights_idx]
                positioned_rows = [
                    row for row, i in enumerate(lights_idx) if not isinstance(self.lights[i].options, DirectionalLight)
                ]
                self._followers.append(
                    _Followers(
                        solver,
                        solver.changelog.track(StateChange.GEOMETRY),
                        torch.tensor([frame.link.idx for frame in frames], dtype=gs.tc_int, device=gs.device),
                        torch.tensor(lights_idx, dtype=gs.tc_int, device=gs.device),
                        torch.as_tensor(np.stack([frame.pos for frame in frames]), device=gs.device),
                        torch.as_tensor(np.stack([frame.quat for frame in frames]), device=gs.device),
                        torch.tensor(positioned_rows, dtype=gs.tc_int, device=gs.device),
                    )
                )
        for followers in self._followers:
            record = followers.tracker.pull()
            if record is None:
                continue
            envs_idx = self.sanitize_envs_idx(None) if record.envs is None else torch.where(record.envs)[0]
            if not len(envs_idx):
                continue
            with torch.no_grad():
                links_pos = followers.solver.get_links_pos(followers.links_idx, relative=False)
                links_quat = followers.solver.get_links_quat(followers.links_idx, relative=False)
                pos, quat = gu.transform_pos_quat_by_trans_quat(followers.pos, followers.quat, links_pos, links_quat)
                self.data.pos[:, followers.lights_idx[followers.positioned_rows]] = pos[
                    ..., followers.positioned_rows, :
                ]
                self.data.quat[:, followers.lights_idx] = quat
            self._notify(followers.lights_idx.tolist(), envs_idx)

    def reset(self, envs_idx: torch.Tensor) -> None:
        """Restore the values some environments had as the scene was built, the links driving the pose as before."""
        if self._init_data is None or not self.lights_written:
            return
        lights_idx = sorted(self.lights_written)
        for i in lights_idx:
            tensors = [(self.data.color, self._init_data.color), (self.data.dimmer, self._init_data.dimmer)]
            if self.frames[i] is None:
                tensors += [(self.data.pos, self._init_data.pos), (self.data.quat, self._init_data.quat)]
            for tensor, init_tensor in tensors:
                tensor[envs_idx, i] = init_tensor[envs_idx, i]
        if len(torch.unique(envs_idx)) == len(self.data.dimmer):
            self.lights_written = {i for i in lights_idx if self.frames[i] is not self._init_frames[i]}
        self._notify(lights_idx, envs_idx)
        self._invalidate()

    def _notify(self, lights_idx: list[int], envs_idx: torch.Tensor) -> None:
        change = LightsChange(torch.tensor(lights_idx, dtype=gs.tc_int, device=gs.device), envs_idx)
        for subscriber in self.subscribers:
            subscriber(change)


class Lights(NamedTuple):
    """The lights of a scene, in every environment, which each renderer converts into what it draws."""

    options: tuple[LightOptions, ...]
    """The options of each light, in the order the scene declares them."""
    color: np.ndarray
    """The color of each light in each environment, in linear RGB."""
    dimmer: np.ndarray
    """The factor scaling the intensity of each light in each environment."""
    pos: np.ndarray
    """The position of each light in each environment, in the frame of the environment, zeros for a directional one."""
    quat: np.ndarray
    """
    The orientation of each light in each environment, as a quaternion (w, x, y, z) turning the -z axis onto the axis
    of the light, or onto the direction a directional light travels in.
    """


class Light(BuildableMixin, RBC):
    """A light of the scene, in every environment, with a color, a dimmer and a pose per environment.

    Its setters run before and after the scene builds. A reset of the scene restores the values that each environment
    had as the scene was built, except for the pose of a light attached to a link, which keeps following the link.
    """

    def __init__(self, desc: LightDescription, array: LightArray, idx: int) -> None:
        self._desc = desc
        self._array = array
        self._idx = idx

    @property
    def desc(self) -> LightDescription:
        """The description this light was created from, which 'Scene.export' writes it as."""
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
            The color in linear RGB, each channel in [0, 1], for all these environments or one per environment, or a
            temperature.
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
        # See 'KinematicLink.attach_light'
        if link.entity.scene.sim is not self._array.sim:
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
            self._desc.attachment = LightAttachment(LinkAnchor(link.entity.name, link.idx_local), pos, quat)

    def _write(self, envs_idx: "IndexType | None", **values: np.ndarray) -> None:
        if self._is_built:
            self._array.write(self._idx, envs_idx, **values)
            return
        if envs_idx is not None and not isinstance(envs_idx, slice):
            envs_idx = np.array(tensor_to_array(envs_idx))
        self._desc.writes.append(LightWrite(envs_idx, **values))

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


def _sanitize_values(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    # A copy, since the values set before the scene builds outlive the call
    values = np.array(tensor_to_array(values, dtype=gs.np_float))
    if values.ndim not in (len(shape), len(shape) + 1) or values.shape[values.ndim - len(shape) :] != shape:
        gs.raise_exception(
            f"'{name}' must have shape {shape}, with one more leading dimension for a value per environment where the "
            f"function takes one, got {values.shape}."
        )
    # The renderers store the values in single precision
    if not (np.abs(values) <= np.finfo(np.float32).max).all():
        gs.raise_exception(f"'{name}' must be finite in single precision, got {values.tolist()}.")
    return values


def _sanitize_directions(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    values = _sanitize_values(values, shape, name)
    # Scaled by its largest component first, since the square of a large one overflows
    values_max = np.abs(values).max(axis=-1, keepdims=True)
    if (values_max < gs.EPS).any():
        gs.raise_exception(f"'{name}' must be nonzero, got {values.tolist()}.")
    return gu.normalize(values / values_max)
