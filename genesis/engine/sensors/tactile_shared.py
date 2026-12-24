import dataclasses
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.bvh import BVHPackedTrees, build_packed_bvh
from genesis.engine.render_context import Shape
from genesis.engine.state_change import StateChange
from genesis.options.sensors.options import ProbeSensorOptionsMixin, ProbesWithNormalSensorOptionsMixin, SensorOptions
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ArrayItem, ConfigItem, Data, DataItem, DataKind, field, opt_in
from genesis.utils.misc import assign_indexed_tensor, gaussian_crosstalk_kernel, indices_to_mask
from genesis.utils.sdf import SDFInfo

from .base_sensor import TIMELINE_DEPTH
from .probe import PROBES
from .raycaster import RaycastContext

if TYPE_CHECKING:
    from genesis.utils.raycast_qd import ClosestQuery


_GRID_TOL = 1.0e-5  # Tolerance for grid-regularity / orthogonality / normal-uniformity checks.


# ==================== BVH helpers (shared by point-cloud and triangle-mesh sensors) ====================


def get_geoms_mesh(link, prefer_visual: bool) -> list[tuple[object, np.ndarray, np.ndarray]]:
    """
    Return the mesh of each geom of a link, ``(geom, verts_link, faces)`` in link-local frame.

    ``prefer_visual`` picks vgeoms over geoms when both exist; falls back to the other type when the
    preferred one is absent. Empty meshes are dropped from the list.
    """
    if prefer_visual:
        geoms = list(link.vgeoms) if link.vgeoms else list(link.geoms)
        use_vverts = bool(link.vgeoms)
    else:
        geoms = list(link.geoms) if link.geoms else list(link.vgeoms)
        use_vverts = not bool(link.geoms) and bool(link.vgeoms)

    geoms_mesh: list[tuple[object, np.ndarray, np.ndarray]] = []
    for geom in geoms:
        # init_*verts / init_*faces come from loaded mesh data whose dtype is not under our control, so coerce here.
        if use_vverts:
            verts = np.asarray(geom.init_vverts, dtype=gs.np_float)
            faces = np.asarray(geom.init_vfaces, dtype=gs.np_int)
        else:
            verts = np.asarray(geom.init_verts, dtype=gs.np_float)
            faces = np.asarray(geom.init_faces, dtype=gs.np_int)
        if verts.size == 0 or faces.size == 0:
            continue
        verts_link = gu.transform_by_trans_quat(verts, geom.init_pos, geom.init_quat)
        geoms_mesh.append((geom, verts_link.astype(gs.np_float, copy=False), faces))
    return geoms_mesh


@dataclasses.dataclass(frozen=True)
class SensorTrees:
    """The trees of the sensors of a class, as one traversal-kernel argument (see BVHMetadata)."""

    sensors_tree_start: qd.types.ndarray()
    sensors_n_trees: qd.types.ndarray()
    trees_link_idx: qd.types.ndarray()
    trees: BVHPackedTrees


@dataclasses.dataclass
class BVHMetadata:
    """
    The trees over the static elements of one sensor class, each over the elements of a tracked link in its local frame.

    One tree per (sensor, tracked_link) holds its elements, built once with the trees of every sensor (see
    BVHPackedTrees) and never rebuilt. Subclasses (PointCloudBVH, TriangleMeshBVH) hold the payload tables of their
    elements, whose rows follow the trees in order, so that leaf i_leaf of any tree holds row i_leaf of them.

    Per-sensor slice into the trees: ``trees[sensors_tree_start[s] : sensors_tree_start[s] + sensors_n_trees[s]]``
    """

    _sensors_tree_start_list: list[int] = dataclasses.field(default_factory=list)
    _sensors_n_trees_list: list[int] = dataclasses.field(default_factory=list)
    _trees_link_idx_list: list[int] = dataclasses.field(default_factory=list)
    # The boxes of the elements of every tree in the order of the rows of the payload tables, until the trees are built
    trees_aabb_min: list[np.ndarray] = dataclasses.field(default_factory=list)
    trees_aabb_max: list[np.ndarray] = dataclasses.field(default_factory=list)
    # Materialized tensors and traversal-kernel argument, built once all sensors have been appended
    sensors_tree_start: torch.Tensor | None = None
    sensors_n_trees: torch.Tensor | None = None
    trees_link_idx: torch.Tensor | None = None
    sensor_trees: SensorTrees | None = None

    def append_trees(
        self, links_idx: list[int], trees_aabb_min: list[np.ndarray], trees_aabb_max: list[np.ndarray]
    ) -> None:
        """Append the trees of one sensor, one per tracked link, over the next rows of the payload tables in order.

        The elements of tree i span the boxes [trees_aabb_min[i], trees_aabb_max[i]] in the local frame of the link
        links_idx[i]. A sensor without trees still takes its empty slice.
        """
        self._sensors_tree_start_list.append(len(self._trees_link_idx_list))
        self._sensors_n_trees_list.append(len(links_idx))
        if not links_idx:
            return
        self._trees_link_idx_list.extend(links_idx)
        self.trees_aabb_min.extend(trees_aabb_min)
        self.trees_aabb_max.extend(trees_aabb_max)

    def build(self) -> None:
        """Build the trees of every sensor of the class at once."""
        self.sensors_tree_start = torch.tensor(self._sensors_tree_start_list, dtype=gs.tc_int, device=gs.device)
        self.sensors_n_trees = torch.tensor(self._sensors_n_trees_list, dtype=gs.tc_int, device=gs.device)
        self.trees_link_idx = torch.tensor(self._trees_link_idx_list, dtype=gs.tc_int, device=gs.device)
        self.sensor_trees = SensorTrees(
            sensors_tree_start=self.sensors_tree_start,
            sensors_n_trees=self.sensors_n_trees,
            trees_link_idx=self.trees_link_idx,
            trees=build_packed_bvh(self.trees_aabb_min, self.trees_aabb_max),
        )
        self._sensors_tree_start_list.clear()
        self._sensors_n_trees_list.clear()
        self._trees_link_idx_list.clear()
        self.trees_aabb_min.clear()
        self.trees_aabb_max.clear()


class ProbeGrid(NamedTuple):
    """The mean tangent frame and spacing of a probe grid, in link coordinates."""

    tangent_u: np.ndarray
    tangent_v: np.ndarray
    normal: np.ndarray
    spacing: tuple[float, float]
    is_regular: bool


def get_probe_grid(options: ProbeSensorOptionsMixin) -> ProbeGrid | None:
    """Fit a grid for spatial crosstalk and elastomer dilation. A flat or degenerate layout has no grid."""
    grid = np.array(options.probe_local_pos, dtype=gs.np_float)
    if grid.ndim != 3:
        return None
    ny, nx, _ = grid.shape
    if ny < 2 or nx < 2:
        return None

    # Average all adjacent steps to tolerate local jitter.
    step_u = np.diff(grid, axis=1).mean(axis=(0, 1))
    step_v = np.diff(grid, axis=0).mean(axis=(0, 1))
    spacing_u = float(np.linalg.norm(step_u))
    spacing_v = float(np.linalg.norm(step_v))
    if min(spacing_u, spacing_v) < gs.EPS:
        return None
    tangent_u, tangent_v = step_u / spacing_u, step_v / spacing_v
    if isinstance(options, ProbesWithNormalSensorOptionsMixin):
        # The options accept one normal, a flat list, or the grid shape and validate the count.
        normals = np.array(options.probe_local_normal, dtype=gs.np_float).reshape(-1, 3)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        if np.any(lengths < gs.EPS):
            gs.raise_exception("probe_local_normal entries must be non-zero.")
        normals /= lengths
        normal = normals.mean(axis=0)
        length = np.linalg.norm(normal)
        normal = normal / length if length >= gs.EPS else normals[0]
        uniform = np.all(normals @ normal >= 1.0 - _GRID_TOL)
    else:
        normal = np.cross(tangent_u, tangent_v)
        length = np.linalg.norm(normal)
        if length < gs.EPS:
            return None
        normal /= length
        uniform = True

    expected = grid[0, 0] + np.arange(nx, dtype=gs.np_float)[:, None] * step_u
    expected = expected + np.arange(ny, dtype=gs.np_float)[:, None, None] * step_v
    is_regular = (
        uniform
        and abs(np.dot(tangent_u, tangent_v)) <= _GRID_TOL
        and abs(np.dot(tangent_u, normal)) <= _GRID_TOL
        and abs(np.dot(tangent_v, normal)) <= _GRID_TOL
        and np.linalg.norm(grid - expected, axis=-1).max() <= _GRID_TOL
    )
    return ProbeGrid(tangent_u, tangent_v, normal, (spacing_u, spacing_v), bool(is_regular))


# ============================ Contact depth query mode (SDF vs raycast) ============================


class ContactDepthQueryArrayMixin:
    """
    Array mixin for tactile sensors choosing between the ``"sdf"`` and ``"raycast"`` contact-depth backends.

    Every sensor of the array shares one backend: ``build()`` resolves ``contact_depth_query`` across all sensors,
    raising on conflict, and fetches and activates the shared ``RaycastContext`` in raycast mode.
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        mode: str | None = None
        for sensor in self._sensors:
            req = sensor.options.contact_depth_query
            if req is None:
                continue
            if mode is not None and mode != req:
                gs.raise_exception(
                    f"{type(sensor).__name__} sensors disagree on contact_depth_query ({mode!r} vs {req!r}). All "
                    "sensors of a tactile class share one contact-depth backend; use the same mode for every sensor of "
                    "this class (build separate scenes to compare backends)."
                )
            mode = req
        self.contact_depth_query: str = mode or "sdf"
        self.closest_query: "ClosestQuery | None" = None
        if self.contact_depth_query == "raycast":
            self._raycast_context = self._manager.get_context(RaycastContext)
            self._raycast_context.activate()
        else:
            self._raycast_context = None


class ContactDepthQuerySensorMixin:
    """Handle mixin opting the scene into SDFs when a sensor uses the default SDF contact-depth backend."""

    def __init__(self, options: SensorOptions):
        super().__init__(options)
        # Queried through signed distance fields unless raycast
        if self._options.contact_depth_query != "raycast":
            opt_in(SDFInfo)


# ============================ ViscoelasticHysteresis ============================


class _Hysteresis(NamedTuple):
    """The Maxwell element of one floating-point field and its two previous values."""

    field_idx: int
    strength: torch.Tensor
    alpha: torch.Tensor
    xi: torch.Tensor
    prev_input: torch.Tensor


class ViscoelasticHysteresisArrayMixin:
    """
    Array mixin implementing viscoelastic hysteresis (single Maxwell element, equilibrium gain normalized to 1).

    Per simulation step::
        alpha = exp(-dt / tau)
        xi    <- alpha * xi + (x - x_prev)
        output = x + strength * xi
        x_prev <- x
    """

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self._hysteresis: list[_Hysteresis] = []
        strengths = [sensor.options.hysteresis_strength for sensor in self._sensors]
        if not any(strengths):
            return
        # A nonzero strength requires a positive relaxation time, checked by the sensor options.
        alphas = [
            math.exp(-self._dt / sensor.options.hysteresis_tau) if strength else 0.0
            for sensor, strength in zip(self._sensors, strengths, strict=True)
        ]
        strength_by_sensor = torch.tensor(strengths, dtype=gs.tc_float, device=gs.device)
        alpha_by_sensor = torch.tensor(alphas, dtype=gs.tc_float, device=gs.device)
        for i, layout in enumerate(self._intermediate_layouts):
            if layout.total_count and layout.dtype.is_floating_point:
                shape = (1, layout.total_count, *(1,) * len(layout.elem_shape))
                xi = torch.zeros(
                    (self.n_envs_, layout.total_count, *layout.elem_shape), dtype=layout.dtype, device=gs.device
                )
                self._hysteresis.append(
                    _Hysteresis(
                        field_idx=i,
                        strength=strength_by_sensor[layout.elem_sensor_idx].view(shape),
                        alpha=alpha_by_sensor[layout.elem_sensor_idx].view(shape),
                        xi=xi,
                        prev_input=torch.zeros_like(xi),
                    )
                )

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        for state in self._hysteresis:
            suffix = f".{self._int_data_cls._fields[state.field_idx]}" if self._int_data_cls is not None else ""
            yield ArrayItem(f"viscoelastic_xi{suffix}", DataKind.STATE, state.xi, envs_axis=0)
            yield ArrayItem(f"viscoelastic_prev_input{suffix}", DataKind.STATE, state.prev_input, envs_axis=0)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        if self._hysteresis:
            envs_mask = indices_to_mask(envs_idx)
            for state in self._hysteresis:
                assign_indexed_tensor(state.xi, envs_mask, 0.0)
                assign_indexed_tensor(state.prev_input, envs_mask, 0.0)

    def _apply_transform(self, data, timeline, *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if is_measured and self._hysteresis:
            fields = self._unwrap(data)
            for state in self._hysteresis:
                value = fields[state.field_idx]
                state.xi.mul_(state.alpha).add_(value).sub_(state.prev_input)
                state.prev_input.copy_(value)
                value.addcmul_(state.xi, state.strength)


# ============================ Spatial crosstalk ============================


class _Crosstalk(NamedTuple):
    """One sensor's slice of the shared probe array and its spatial filters."""

    probes: slice
    shape: tuple[int, int]
    normal: torch.Tensor
    kernels: tuple[torch.Tensor, ...]


def _conv_crosstalk(values: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply one depthwise kernel per channel without changing the grid size."""
    padding = (kernel.shape[2] // 2, kernel.shape[3] // 2)
    return F.conv2d(values, kernel, groups=values.shape[1], padding=padding)


def build_crosstalk_kernels(options, grid_spacing: tuple[float, float]) -> tuple[torch.Tensor, ...]:
    """Build the depthwise filters for one sensor.

    One kernel acts on all six channels. Two separate normal force from shear and torque. Three filter
    normal force, shear, and torque independently. An explicit kernel keeps its original gain.
    """
    if options.crosstalk_kernel is not None:
        planes = np.array(options.crosstalk_kernel, dtype=gs.np_float)
        if planes.ndim == 2:
            planes = planes[None]
        sums = planes.sum(axis=(1, 2))
        if np.any(np.abs(sums - 1.0) > 1e-3):
            gs.logger.warning(
                f"crosstalk_kernel group sums {[round(s, 4) for s in sums.tolist()]} are not ~1; total measured force "
                "is not conserved (sum > 1 amplifies, sum < 1 attenuates). Normalize each group to sum 1 unless this "
                "is intentional."
            )
    else:
        spacing_u, spacing_v = grid_spacing
        sigma = options.crosstalk_sigma
        strength = options.crosstalk_strength
        r_u = max(1, math.ceil(3.0 * sigma / spacing_u))
        r_v = max(1, math.ceil(3.0 * sigma / spacing_v))
        gaussian = gaussian_crosstalk_kernel(2 * r_v + 1, 2 * r_u + 1, sigma, spacing=(spacing_v, spacing_u))
        kernel = strength * gaussian
        kernel[r_v, r_u] += 1.0 - strength  # Fold the identity term into the center tap.
        planes = kernel[None]

    # Depthwise conv2d expects weights of shape (channels, 1, height, width).
    channels = {1: (6,), 2: (1, 6), 3: (1, 3, 3)}[len(planes)]
    weights = torch.as_tensor(planes, device=gs.device, dtype=gs.tc_float)
    return tuple(weight.repeat(n, 1, 1, 1) for weight, n in zip(weights, channels, strict=True))


class SpatialCrosstalkArrayMixin:
    """Apply spatial crosstalk to the measured force and torque on each grid."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self._crosstalk: list[_Crosstalk] = []
        for sensor, probes in zip(self._sensors, self._intermediate_layouts[0].sensor_slices, strict=True):
            grid = sensor._probe_grid
            if grid is not None:
                self._crosstalk.append(
                    _Crosstalk(
                        probes=probes,
                        shape=sensor._probe_layout_shape,
                        normal=torch.as_tensor(grid.normal, device=gs.device).view(1, 3, 1, 1),
                        kernels=build_crosstalk_kernels(sensor.options, grid.spacing),
                    )
                )

    def _apply_transform(self, data, timeline, *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if not is_measured:
            return
        for probes, shape, normal, kernels in self._crosstalk:
            # From probe-major (iy * nx + ix) to the channel-first grids expected by conv2d.
            force = data.force[:, probes].unflatten(1, shape).movedim(-1, 1)
            torque = data.torque[:, probes].unflatten(1, shape).movedim(-1, 1)
            if len(kernels) == 1:
                blurred = _conv_crosstalk(torch.cat((force, torque), dim=1), kernels[0])
                force_out, torque_out = blurred.split(3, dim=1)
            else:
                projection = (force * normal).sum(dim=1, keepdim=True)
                shear = force - projection * normal
                normal_out = _conv_crosstalk(projection, kernels[0])
                if len(kernels) == 2:
                    blurred = _conv_crosstalk(torch.cat((shear, torque), dim=1), kernels[1])
                    shear_out, torque_out = blurred.split(3, dim=1)
                else:
                    shear_out = _conv_crosstalk(shear, kernels[1])
                    torque_out = _conv_crosstalk(torque, kernels[2])
                force_out = normal_out * normal + shear_out

            # Filler probes cannot receive their neighbors' blurred signal.
            active = (self.probe_radii[probes] > 0.0).view(1, 1, *shape)
            force.copy_(force_out * active)
            torque.copy_(torque_out * active)


class SpatialCrosstalkSensorMixin:
    """Validate the grid at construction only for sensors that use spatial crosstalk."""

    def __init__(self, options: SensorOptions):
        super().__init__(options)
        self._probe_grid = None
        if options.is_crosstalk_enabled:
            self._probe_grid = get_probe_grid(options)
            if self._probe_grid is None:
                gs.raise_exception(
                    f"{type(self).__name__} crosstalk requires a 2D grid-shaped probe_local_pos (shape (ny, nx, 3) with "
                    f"ny, nx >= 2 and non-degenerate spacing); got shape {tuple(self._probe_layout_shape)}."
                )
            if not self._probe_grid.is_regular:
                gs.logger.warning(
                    f"{type(self).__name__} crosstalk grid is not strictly regular (uniform spacing, uniform normals, "
                    "orthogonal tangents); crosstalk will use averaged spacing and normal as a best-fit approximation."
                )


class TaxelSample(Data):
    """Force and torque 3-vectors of a taxel array."""

    force: qd.Tensor = field((float, 3))
    torque: qd.Tensor = field((float, 3))


class TaxelState(Data, kind=DataKind.STATE):
    """Ground-truth and measured force and torque timelines shared by both taxel models."""

    ground_truth_timeline: TaxelSample = field(shape=(TIMELINE_DEPTH, PROBES, ENVS))
    measured_timeline: TaxelSample = field(shape=(TIMELINE_DEPTH, PROBES, ENVS))


class TaxelSensorArrayMixin(ViscoelasticHysteresisArrayMixin, SpatialCrosstalkArrayMixin):
    """Use the ground-truth force for contact markers, including immediately after a state restore."""

    is_checkpointable: bool = True

    def _build_field_storage(self):
        self.taxel_state = TaxelState(
            sizes={
                "timeline_depth": self._tl_depth,
                "probes": self._intermediate_layouts[0].total_count,
                "envs": self.n_envs_,
            }
        )
        gt = self.taxel_state.ground_truth_timeline
        m = self.taxel_state.measured_timeline
        return (None, None), (gt.force, gt.torque), (m.force, m.torque)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Shape, ...]:
        force = self.read(self._debug_sensors_idx, envs_idx, is_ground_truth=True, copy=None).force
        # The forces follow the contacts and the poses of the configuration, and the relative velocities
        invalidated_by = {
            self.solver: (StateChange.GEOMETRY, StateChange.DYNAMICS),
            self: (StateChange.MODEL,),
        }
        return self._update_probes_markers(
            markers, envs_idx, is_contact=torch.linalg.norm(force, dim=-1) >= gs.EPS, invalidated_by=invalidated_by
        )
