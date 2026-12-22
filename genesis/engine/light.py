"""The lights of the scene, their handles and the data the renderers read (see ``scene.add_light``)."""

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.render_context import Lights, LightsChange
from genesis.engine.state_change import StateChange, Tracker
from genesis.options.lights import DirectionalLight, Kelvin, LightOptions
from genesis.repr_base import RBC
from genesis.utils.misc import BuildableMixin, sanitize_index, tensor_to_array

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_link import KinematicLink
    from genesis.typing import FArrayType, IndexType


class LightWrite(NamedTuple):
    """The values given to a light before the scene builds in some environments, each one for all of them or with one row per environment."""

    envs_idx: tuple[int, ...] | None
    """The environments written, None for all of them."""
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

    entity_name: str
    """The name of the entity of the link."""
    link_idx_local: int
    """The index of the link in its entity."""
    pos: np.ndarray | None
    """The position in the frame of the link, None for a directional light."""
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
    pos: torch.Tensor
    quat: torch.Tensor


class LightArray:
    """The lights of a scene, which owns the data the renderers read (see 'Lights').

    The setters, the attachments and the resets write the data at once. A light attached to a link follows it at the
    next read alone (see 'refresh'), so that a step that nothing renders costs nothing.
    """

    def __init__(self) -> None:
        self.lights: list[Light] = []
        # None until the lights build
        self.data: Lights | None = None
        # The functions called back after a change of the data (see 'RenderContext.subscribe_lights')
        self.subscribers: list[Callable[[LightsChange], None]] = []
        # The lights whose values or link differ from what their description gives, which a file leaves out
        self.lights_written: set[int] = set()
        self._n_envs = 0
        self._invalidate: Callable[[], None] | None = None
        # The data and the links as the scene was built, None until 'record_init'
        self._init_data: Lights | None = None
        self._init_frames: tuple[_LinkFrame | None, ...] = ()

    def add(self, desc: LightDescription) -> "Light":
        light = Light(desc, self, len(self.lights))
        self.lights.append(light)
        return light

    def build(self, n_envs: int, invalidate: Callable[[], None] | None = None) -> None:
        """Allocate the data of the lights, and write into it what their handles set so far.

        Parameters
        ----------
        n_envs : int
            The number of parallel environments, 0 for a scene without them.
        invalidate : Callable, optional
            The function making the renderers draw again, called after a change made between two steps. Defaults to
            None.
        """
        self._n_envs = n_envs
        n_envs_, n_lights = max(n_envs, 1), len(self.lights)
        color = np.empty((n_envs_, n_lights, 3), gs.np_float)
        dimmer = np.empty((n_envs_, n_lights), gs.np_float)
        pos = np.empty((n_envs_, n_lights, 3), gs.np_float)
        quat = np.empty((n_envs_, n_lights, 4), gs.np_float)
        dimensions = np.zeros((n_lights, 3), gs.np_float)
        for i, light in enumerate(self.lights):
            options = light.options
            color[:, i], dimmer[:, i] = options.rgb, options.dimmer
            pos[:, i], quat[:, i] = _get_options_pose(options)
            if isinstance(options, gs.lights.AreaLight):
                dimensions[i] = options.shape.dimensions
        arrays = [torch.as_tensor(array, device=gs.device) for array in (dimensions, color, dimmer, pos, quat)]
        self.data = Lights(tuple(light.options for light in self.lights), *arrays)
        for i, light in enumerate(self.lights):
            for write in light._desc.writes:
                self.write(i, *write)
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
        self._init_frames = tuple(light._frame for light in self.lights)

    def sanitize_envs_idx(self, envs_idx: "IndexType | None") -> np.ndarray:
        """Return the indices of some environments, all of them for None, refusing those the scene lacks."""
        if envs_idx is None:
            return np.arange(max(self._n_envs, 1))
        if self._n_envs == 0:
            gs.raise_exception("A scene without parallel environments takes 'envs_idx=None' alone.")
        if isinstance(envs_idx, slice):
            return np.arange(self._n_envs)[envs_idx]
        envs_idx = np.atleast_1d(tensor_to_array(envs_idx))
        if envs_idx.dtype == np.bool_:
            if envs_idx.shape != (self._n_envs,):
                gs.raise_exception(f"A mask 'envs_idx' must have shape ({self._n_envs},), got {envs_idx.shape}.")
            return np.flatnonzero(envs_idx)
        envs_idx = np.array(_sanitize_indices(envs_idx), dtype=gs.np_int)
        if (envs_idx >= self._n_envs).any():
            gs.raise_exception(f"'envs_idx' out of range: {envs_idx.tolist()} for {self._n_envs} environments.")
        return envs_idx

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
        envs_idx = self.sanitize_envs_idx(envs_idx)
        # The setters run rarely next to the steps, so their values are checked on the host
        data = self.data
        for array, value in ((data.color, color), (data.dimmer, dimmer), (data.pos, pos), (data.quat, quat)):
            if value is None:
                continue
            if value.ndim == array.ndim - 1 and len(value) not in (1, len(envs_idx)):
                gs.raise_exception(f"Expecting one value per environment, got {len(value)} for {len(envs_idx)}.")
            values = np.broadcast_to(value, (len(envs_idx), *array.shape[2:])).copy()
            array[torch.as_tensor(envs_idx, device=gs.device), light_idx] = torch.as_tensor(values, device=gs.device)
        if len(envs_idx):
            self.lights_written.add(light_idx)
            self._notify([light_idx], torch.as_tensor(envs_idx, dtype=gs.tc_int, device=gs.device))
            if self._invalidate is not None:
                self._invalidate()

    def set_frame(self, light_idx: int, frame: _LinkFrame | None) -> None:
        """Make a light follow a link, or stand where it is for None."""
        # A light leaving its link stands at the latest pose of the link
        self.refresh()
        light = self.lights[light_idx]
        light._frame, light._tracker = frame, None
        self.lights_written.add(light_idx)
        if frame is not None:
            self.refresh()
            self._invalidate()

    def refresh(self) -> None:
        """Move the lights attached to a link where the link stands, and call back the subscribers if any moved."""
        lights_idx = []
        for i, light in enumerate(self.lights):
            frame = light._frame
            if frame is None:
                continue
            # The change log of a solver exists once the solver is built, which attaching a light may precede
            if light._tracker is None:
                light._tracker = frame.link.entity.solver.changelog.track(StateChange.GEOMETRY)
            if light._tracker.pull() is None:
                continue
            with torch.no_grad():
                pos, quat = gu.transform_pos_quat_by_trans_quat(
                    frame.pos, frame.quat, frame.link.get_pos(relative=False), frame.link.get_quat(relative=False)
                )
                if not isinstance(light.options, DirectionalLight):
                    self.data.pos[:, i] = pos
                self.data.quat[:, i] = quat
            lights_idx.append(i)
        if lights_idx:
            self._notify(lights_idx, torch.arange(max(self._n_envs, 1), dtype=gs.tc_int, device=gs.device))

    def reset(self, envs_idx: torch.Tensor) -> None:
        """Restore the values some environments had as the scene was built, the links driving the pose as before."""
        if self._init_data is None or not self.lights:
            return
        self.data.color[envs_idx] = self._init_data.color[envs_idx]
        self.data.dimmer[envs_idx] = self._init_data.dimmer[envs_idx]
        for i, light in enumerate(self.lights):
            if light._frame is None:
                self.data.pos[envs_idx, i] = self._init_data.pos[envs_idx, i]
                self.data.quat[envs_idx, i] = self._init_data.quat[envs_idx, i]
        if len(envs_idx) == len(self.data.dimmer):
            self.lights_written = {i for i in self.lights_written if self.lights[i]._frame is not self._init_frames[i]}
        self._notify(list(range(len(self.lights))), envs_idx)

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
    had as the scene was built.
    """

    def __init__(self, desc: LightDescription, array: LightArray, idx: int) -> None:
        self._desc = desc
        self._array = array
        self._idx = idx
        self._frame: _LinkFrame | None = None
        # The changes of the poses of the links of the solver of the link, None until the first read of the pose
        self._tracker: Tracker | None = None

    @property
    def options(self) -> LightOptions:
        """The options the light is declared with."""
        return self._desc.options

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
        Set the orientation of a point, a spot or an area light in some environments.

        A light attached to a link refuses it, since the link drives its pose.

        Parameters
        ----------
        quat : array_like, shape (4,) or (len(envs_idx), 4)
            The orientation as a quaternion (w, x, y, z), the light pointing along the -z axis of its frame, for all
            these environments or one per environment.
        envs_idx : None | int | array_like, optional
            The environments to set it in (see 'set_color'). Defaults to None.
        """
        if isinstance(self.options, DirectionalLight):
            gs.raise_exception("A directional light is oriented by its direction. Use 'set_dir'.")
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
        self._write_pose(envs_idx, quat=_dir_to_quat(_sanitize_directions(dir, (3,), "dir")))

    def detach(self) -> None:
        """
        Detach the light from its link, in every environment.

        The light keeps the pose it has in each environment. Before the scene builds, it stands where its options and
        its setters place it instead. It has no effect on a light attached to no link.
        """
        if self._is_built:
            if self._frame is not None:
                self._array.set_frame(self._idx, None)
        else:
            self._frame = None
            self._desc.attachment = None

    def _attach(self, link: "KinematicLink", pos: "FArrayType | None", quat: "FArrayType | None") -> None:
        # See 'KinematicLink.attach_light'
        if self._frame is not None:
            gs.raise_exception("Light already attached to a link. Call 'light.detach()' first.")
        is_directional = isinstance(self.options, DirectionalLight)
        if pos is None and quat is None:
            pos, quat = _get_options_pose(self.options)
        elif pos is not None and is_directional:
            gs.raise_exception("A directional light has no position. Attach it with 'quat' alone.")
        pos = gu.zero_pos() if pos is None else _sanitize_values(pos, (3,), "pos")
        quat = gu.identity_quat() if quat is None else _sanitize_directions(quat, (4,), "quat")
        if pos.ndim > 1 or quat.ndim > 1:
            gs.raise_exception("A light is attached at the same pose in the frame of the link in every environment.")
        frame = _LinkFrame(
            link,
            torch.as_tensor(pos, dtype=gs.tc_float, device=gs.device),
            torch.as_tensor(quat, dtype=gs.tc_float, device=gs.device),
        )
        if self._is_built:
            self._array.set_frame(self._idx, frame)
        else:
            self._frame = frame
            pos = None if is_directional else pos
            self._desc.attachment = LightAttachment(link.entity.name, link.idx_local, pos, quat)

    def _write(self, envs_idx: "IndexType | None", **values: np.ndarray) -> None:
        if self._is_built:
            self._array.write(self._idx, envs_idx, **values)
            return
        if envs_idx is not None:
            envs_idx = _sanitize_indices(np.atleast_1d(tensor_to_array(envs_idx)))
        self._desc.writes.append(LightWrite(envs_idx, **values))

    def _write_pose(self, envs_idx: "IndexType | None", **values: np.ndarray) -> None:
        if self._frame is not None:
            gs.raise_exception("The pose of a light attached to a link follows the link. Call 'light.detach()' first.")
        self._write(envs_idx, **values)

    # ------------------------------------------------------------------------------------
    # -------------------------------------- getters -------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_color(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the color of the light in linear RGB in some environments, every environment if None.
        """
        return self._read(self._array.data.color, envs_idx)

    @gs.assert_built
    def get_dimmer(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the factor scaling the intensity of the light in some environments, every environment if None.
        """
        return self._read(self._array.data.dimmer, envs_idx)

    @gs.assert_built
    def get_pos(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the position of a point, a spot or an area light in some environments, every environment if None.

        The position is in the frame of the environment, for a light attached to a link too.
        """
        if isinstance(self.options, DirectionalLight):
            gs.raise_exception("A directional light has no position. Read its direction with 'get_dir'.")
        self._array.refresh()
        return self._read(self._array.data.pos, envs_idx)

    @gs.assert_built
    def get_quat(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the orientation of the light in some environments, every environment if None.

        It is a quaternion (w, x, y, z) turning the -z axis onto the axis of the light, or onto the direction a
        directional light travels in.
        """
        self._array.refresh()
        return self._read(self._array.data.quat, envs_idx)

    @gs.assert_built
    def get_dir(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """
        Get the direction a directional light travels in, in some environments, every environment if None.
        """
        if not isinstance(self.options, DirectionalLight):
            gs.raise_exception("'get_dir' reads the direction of a directional light alone. Use 'get_quat'.")
        quat = self.get_quat(envs_idx)
        return gu.transform_by_quat(quat.new_tensor((0.0, 0.0, -1.0)).expand((*quat.shape[:-1], 3)), quat)

    def _read(self, array: torch.Tensor, envs_idx: "IndexType | None") -> torch.Tensor:
        values = array[torch.as_tensor(self._array.sanitize_envs_idx(envs_idx), device=gs.device), self._idx]
        return values[0] if self._array._n_envs == 0 else values


def _get_options_pose(options: LightOptions) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(options, DirectionalLight):
        return gu.zero_pos(), _dir_to_quat(np.array(options.dir))
    return np.array(options.pos, dtype=gs.np_float), np.array(options.quat, dtype=gs.np_float)


def _dir_to_quat(dir: np.ndarray) -> np.ndarray:
    return gu.R_to_quat(gu.z_up_to_R(-dir))


def _sanitize_values(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    values = tensor_to_array(values, dtype=gs.np_float)
    if values.ndim not in (len(shape), len(shape) + 1) or values.shape[values.ndim - len(shape) :] != shape:
        gs.raise_exception(f"'{name}' must have shape {shape} or {('n_envs', *shape)}, got {values.shape}.")
    if not np.isfinite(values).all():
        gs.raise_exception(f"'{name}' must be finite, got {values.tolist()}.")
    return values


def _sanitize_directions(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    values = _sanitize_values(values, shape, name)
    if (np.linalg.norm(values, axis=-1) < gs.EPS).any():
        gs.raise_exception(f"'{name}' must be nonzero, got {values.tolist()}.")
    return gu.normalize(values)


def _sanitize_indices(envs_idx: np.ndarray) -> tuple[int, ...]:
    # An empty list reads as an array of floats
    if envs_idx.ndim != 1 or (envs_idx.size and not np.issubdtype(envs_idx.dtype, np.integer)):
        gs.raise_exception(f"'envs_idx' must be an index or a sequence of indices, got {envs_idx.tolist()}.")
    if (envs_idx < 0).any() or len(np.unique(envs_idx)) < len(envs_idx):
        gs.raise_exception(f"'envs_idx' must hold distinct nonnegative indices, got {envs_idx.tolist()}.")
    return tuple(envs_idx.astype(gs.np_int).tolist())
