import dataclasses
import math
from collections.abc import Callable, Iterator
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
from genesis.options.sensors.options import ProbesWithNormalSensorOptionsMixin, SensorOptions
from genesis.typing import IndexType
from genesis.utils.data import ENVS, ArrayItem, ConfigItem, Data, DataItem, DataKind, field, opt_in
from genesis.utils.misc import gaussian_crosstalk_kernel, indices_to_mask
from genesis.utils.sdf import SDFInfo

from .base_sensor import TIMELINE_DEPTH
from .probe import PROBES
from .raycaster import RaycastContext

if TYPE_CHECKING:
    from genesis.utils.raycast_qd import CandidateGeoms, ClosestQuery


_GRID_TOL = 1.0e-5  # Tolerance for grid-regularity / orthogonality / normal-uniformity checks.


def next_pow2(n: int) -> int:
    """
    Smallest power of 2 >= ``n`` (1 if ``n == 0``).
    """
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p *= 2
    return p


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


# ============================ FFT helpers ============================


def build_grid_fft_state(
    meta_entries: list[NamedTuple],
    fft_sizes: list[tuple[int, int]],
    conv_kernel_builder: Callable[[NamedTuple, tuple[int, int]], torch.Tensor],
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build stacked complex ``rfft2`` kernels and per-step real buffer for all grid-FFT sensors at once."""
    if not meta_entries:
        return (
            torch.empty((0, 0, 0, 0), dtype=torch.complex64, device=gs.device),
            torch.empty((0, 0, 0, 0), dtype=gs.tc_float, device=gs.device),
        )
    # Use at least 2*n - 1 (rounded up to next power of 2 by caller) so linear convolution has zero circular
    # wraparound even for slow-decaying first-moment kernels.
    max_n = (max(s[0] for s in fft_sizes), max(s[1] for s in fft_sizes))
    kernels_stacked = torch.stack([conv_kernel_builder(m, max_n) for m in meta_entries], dim=0)
    n_grid = len(meta_entries)
    fft_buffer = torch.zeros((batch_size, n_grid, max_n[0], max_n[1]), dtype=gs.tc_float, device=gs.device)
    return kernels_stacked, fft_buffer


def expand_probe_normals(normals: np.ndarray, n_probes: int, probe_shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast ``normals`` to a flat ``(n_probes, 3)`` array.

    Accepts a single shared normal of shape ``(3,)``, a grid-shaped ``(*probe_shape, 3)`` array, or an already-flat
    ``(n_probes, 3)``. Any other shape raises.
    """
    normals = np.asarray(normals, dtype=gs.np_float)
    if normals.ndim == 1:
        return np.broadcast_to(normals, (n_probes, 3)).copy()
    if normals.shape == (*probe_shape, 3):
        return normals.reshape(n_probes, 3).copy()
    if normals.shape == (n_probes, 3):
        return normals.copy()
    gs.raise_exception(
        "probe_local_normal must be one normal or match probe_local_pos shape. "
        f"Got normal shape {normals.shape} for probe shape {probe_shape}."
    )


def normalize_grid_probe_layout(
    probe_pos: np.ndarray, probe_normals: np.ndarray | None, is_grid: bool
) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate a probe layout and extract grid-FFT metadata when the layout qualifies.

    Returns ``(flat_positions, flat_normals, use_grid_fft, is_grid_regular, grid_normal, tangent_u, tangent_v,
    grid_spacing)``.
    """
    probe_shape = probe_pos.shape[:-1]
    flat = probe_pos.reshape(-1, 3)
    derive_normal = probe_normals is None
    if derive_normal:
        normals = np.zeros((flat.shape[0], 3), dtype=gs.np_float)
    else:
        normals = expand_probe_normals(probe_normals, flat.shape[0], probe_shape)
        normal_norms = np.linalg.norm(normals, axis=1)
        if np.any(normal_norms < gs.EPS):
            gs.raise_exception("probe_local_normal entries must be non-zero.")
        normals = normals / normal_norms[:, None]

    use_grid_fft = False
    is_grid_regular = False
    grid_normal = np.zeros(3, dtype=gs.np_float)
    tangent_u = np.zeros(3, dtype=gs.np_float)
    tangent_v = np.zeros(3, dtype=gs.np_float)
    grid_spacing = np.zeros(2, dtype=gs.np_float)

    if is_grid:
        if len(probe_shape) != 2:
            gs.raise_exception("Grid probe_local_pos must have shape (ny, nx, 3).")
        ny, nx = int(probe_shape[0]), int(probe_shape[1])
        if nx >= 2 and ny >= 2:
            grid = probe_pos.reshape(ny, nx, 3)
            # Averaged step vectors across all adjacent pairs along each axis -- robust to local jitter.
            avg_step_u = (grid[:, 1:, :] - grid[:, :-1, :]).reshape(-1, 3).mean(axis=0)
            avg_step_v = (grid[1:, :, :] - grid[:-1, :, :]).reshape(-1, 3).mean(axis=0)
            spacing_u = float(np.linalg.norm(avg_step_u))
            spacing_v = float(np.linalg.norm(avg_step_v))
            if spacing_u >= gs.EPS and spacing_v >= gs.EPS:
                tangent_u_candidate = (avg_step_u / spacing_u).astype(gs.np_float)
                tangent_v_candidate = (avg_step_v / spacing_v).astype(gs.np_float)
                if derive_normal:
                    cross = np.cross(tangent_u_candidate, tangent_v_candidate)
                    cross_norm = float(np.linalg.norm(cross))
                    normal_candidate = (cross / cross_norm).astype(gs.np_float) if cross_norm >= gs.EPS else cross
                    normals[:] = normal_candidate
                    normals_are_uniform = True
                else:
                    avg_normal = normals.mean(axis=0)
                    normal_norm = float(np.linalg.norm(avg_normal))
                    if normal_norm < gs.EPS:
                        normal_candidate = normals[0].astype(gs.np_float, copy=False)
                    else:
                        normal_candidate = (avg_normal / normal_norm).astype(gs.np_float)
                    normals_are_uniform = bool(np.all(normals @ normal_candidate >= 1.0 - _GRID_TOL))
                axes_are_orthogonal = abs(float(tangent_u_candidate @ tangent_v_candidate)) <= _GRID_TOL
                axes_in_plane = (
                    abs(float(tangent_u_candidate @ normal_candidate)) <= _GRID_TOL
                    and abs(float(tangent_v_candidate @ normal_candidate)) <= _GRID_TOL
                )
                expected = (
                    grid[0, 0]
                    + np.arange(nx, dtype=gs.np_float)[None, :, None] * avg_step_u[None, None, :]
                    + np.arange(ny, dtype=gs.np_float)[:, None, None] * avg_step_v[None, None, :]
                )
                is_regular = bool(np.max(np.linalg.norm(grid - expected, axis=-1)) <= _GRID_TOL)

                use_grid_fft = True
                is_grid_regular = normals_are_uniform and axes_are_orthogonal and axes_in_plane and is_regular
                grid_normal = normal_candidate
                tangent_u = tangent_u_candidate
                tangent_v = tangent_v_candidate
                grid_spacing = np.array((spacing_u, spacing_v), dtype=gs.np_float)

    return (
        flat.astype(gs.np_float, copy=False),
        normals.astype(gs.np_float, copy=False),
        use_grid_fft,
        is_grid_regular,
        grid_normal.astype(gs.np_float, copy=False),
        tangent_u.astype(gs.np_float, copy=False),
        tangent_v.astype(gs.np_float, copy=False),
        grid_spacing.astype(gs.np_float, copy=False),
    )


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
        self.candidate_geoms: "CandidateGeoms | None" = None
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
        strengths: list[float] = []
        alphas: list[float] = []
        self.has_any_hysteresis = False
        for sensor in self._sensors:
            strength = float(sensor.options.hysteresis_strength)
            tau = float(sensor.options.hysteresis_tau)
            alpha = math.exp(-self._dt / tau) if tau > 0.0 else 0.0
            strengths.append(strength)
            alphas.append(alpha)
            if strength > 0.0 and tau > 0.0:
                self.has_any_hysteresis = True

        if self.has_any_hysteresis:
            sensors_strength = torch.tensor(strengths, dtype=gs.tc_float, device=gs.device)
            sensors_alpha = torch.tensor(alphas, dtype=gs.tc_float, device=gs.device)
            strength_leaves: list[torch.Tensor | None] = []
            alpha_leaves: list[torch.Tensor | None] = []
            xi_leaves: list[torch.Tensor | None] = []
            prev_leaves: list[torch.Tensor | None] = []
            for lay in self._intermediate_layouts:
                if lay.total_count == 0 or not lay.dtype.is_floating_point:
                    strength_leaves.append(None)
                    alpha_leaves.append(None)
                    xi_leaves.append(None)
                    prev_leaves.append(None)
                    continue
                trailing = (1,) * len(lay.elem_shape)
                strength_leaves.append(
                    sensors_strength[lay.elem_sensor_idx].to(dtype=lay.dtype).reshape(1, lay.total_count, *trailing)
                )
                alpha_leaves.append(
                    sensors_alpha[lay.elem_sensor_idx].to(dtype=lay.dtype).reshape(1, lay.total_count, *trailing)
                )
                xi_leaves.append(
                    torch.zeros((self.n_envs_, lay.total_count, *lay.elem_shape), dtype=lay.dtype, device=gs.device)
                )
                prev_leaves.append(
                    torch.zeros((self.n_envs_, lay.total_count, *lay.elem_shape), dtype=lay.dtype, device=gs.device)
                )
            self.viscoelastic_strength_row: tuple[torch.Tensor | None, ...] = tuple(strength_leaves)
            self.viscoelastic_alpha_row: tuple[torch.Tensor | None, ...] = tuple(alpha_leaves)
            self.viscoelastic_xi: tuple[torch.Tensor | None, ...] = tuple(xi_leaves)
            self.viscoelastic_prev_input: tuple[torch.Tensor | None, ...] = tuple(prev_leaves)
        else:
            self.viscoelastic_strength_row = ()
            self.viscoelastic_alpha_row = ()
            self.viscoelastic_xi = ()
            self.viscoelastic_prev_input = ()

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        yield from super().data
        if self.has_any_hysteresis:
            names = self._int_data_cls._fields if self._int_data_cls is not None else ("",)
            for field_name, xi, prev in zip(names, self.viscoelastic_xi, self.viscoelastic_prev_input):
                if xi is not None:
                    suffix = f".{field_name}" if field_name else ""
                    yield ArrayItem(f"viscoelastic_xi{suffix}", DataKind.STATE, xi, envs_axis=0)
                    yield ArrayItem(f"viscoelastic_prev_input{suffix}", DataKind.STATE, prev, envs_axis=0)

    def reset(self, envs_idx: IndexType | None = None) -> None:
        super().reset(envs_idx)
        if self.has_any_hysteresis:
            envs_mask = indices_to_mask(envs_idx)
            for xi, prev in zip(self.viscoelastic_xi, self.viscoelastic_prev_input):
                if xi is not None:
                    xi[envs_mask] = 0.0
                    prev[envs_mask] = 0.0

    def _apply_transform(self, data, timeline, *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if not is_measured or not self.has_any_hysteresis:
            return
        for leaf, xi, prev, alpha, strength in zip(
            self._unwrap(data),
            self.viscoelastic_xi,
            self.viscoelastic_prev_input,
            self.viscoelastic_alpha_row,
            self.viscoelastic_strength_row,
        ):
            if leaf is None or xi is None:
                continue
            xi.mul_(alpha)
            xi.add_(leaf).sub_(prev)
            prev.copy_(leaf)
            leaf.addcmul_(xi, strength)


# ============================ Spatial crosstalk ============================


class CrosstalkMeta(NamedTuple):
    """
    Per-sensor spatial-crosstalk layout record for one grid-shaped taxel sensor.

    ``g_ny``/``g_nx`` are the grid dims; ``probe_start`` locates the sensor in the shared probe arrays;
    ``n_groups`` selects how the per-group kernels map onto the 6 force/torque channels (see
    ``apply_spatial_crosstalk``).
    """

    g_ny: int
    g_nx: int
    probe_start: int
    n_groups: int


def _depthwise_kernel(kernel_2d: torch.Tensor, n_channels: int) -> torch.Tensor:
    """Shape an ``(kh, kw)`` kernel into the ``(n_channels, 1, kh, kw)`` weight a depthwise ``F.conv2d`` needs."""
    return kernel_2d.view(1, 1, *kernel_2d.shape).repeat(n_channels, 1, 1, 1)


def _conv_crosstalk(field: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Same-size depthwise 2D convolution: ``kernel`` is ``(C, 1, kh, kw)`` matching ``field``'s channel count."""
    n_channels = field.shape[1]
    padding = (kernel.shape[2] // 2, kernel.shape[3] // 2)
    return F.conv2d(field, kernel.to(field.dtype), groups=n_channels, padding=padding)


def build_crosstalk_kernels(
    options, grid_spacing: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> tuple[list[torch.Tensor], int]:
    """
    Build the per-group depthwise crosstalk kernels for one sensor from its options.

    With an explicit ``crosstalk_kernel`` of shape ``(N, M)`` -> 1 group, ``(2, N, M)`` -> 2 groups
    (normal | shear+torque), ``(3, N, M)`` -> 3 groups (normal | shear | torque); the array is used as-is.
    Otherwise the Gaussian path builds a single ``(1 - strength) * delta + strength * gaussian`` kernel sized from
    ``crosstalk_sigma`` and the grid spacing. Per-group channel counts: 1-group -> [6] (raw force+torque),
    2-group -> [1, 6], 3-group -> [1, 3, 3]. Returns ``(kernels, n_groups)``.
    """
    explicit = options.crosstalk_kernel
    if explicit is not None:
        arr = np.asarray(explicit, dtype=gs.np_float)
        planes = [arr] if arr.ndim == 2 else [arr[i] for i in range(arr.shape[0])]
        group_sums = [float(p.sum()) for p in planes]
        if any(abs(s - 1.0) > 1e-3 for s in group_sums):
            gs.logger.warning(
                f"crosstalk_kernel group sums {[round(s, 4) for s in group_sums]} are not ~1; total measured force "
                "is not conserved (sum > 1 amplifies, sum < 1 attenuates). Normalize each group to sum 1 unless this "
                "is intentional."
            )
        base = [torch.as_tensor(p, dtype=dtype, device=device) for p in planes]
        n_groups = len(planes)
    else:
        sigma = float(options.crosstalk_sigma)
        strength = float(options.crosstalk_strength)
        spacing_u = float(grid_spacing[0].item())
        spacing_v = float(grid_spacing[1].item())
        r_v = max(1, int(math.ceil(3.0 * sigma / spacing_v)))
        r_u = max(1, int(math.ceil(3.0 * sigma / spacing_u)))
        gaussian = gaussian_crosstalk_kernel(2 * r_v + 1, 2 * r_u + 1, sigma, spacing=(spacing_v, spacing_u))
        kernel = strength * gaussian
        kernel[r_v, r_u] += 1.0 - strength  # identity blend folded into the center (self) tap
        base = [torch.as_tensor(kernel, dtype=dtype, device=device)]
        n_groups = 1

    channels = {1: [6], 2: [1, 6], 3: [1, 3, 3]}[n_groups]
    return [_depthwise_kernel(k, c) for k, c in zip(base, channels)], n_groups


def apply_spatial_crosstalk(
    crosstalk_meta: list["CrosstalkMeta"],
    crosstalk_kernels: list[list[torch.Tensor]],
    crosstalk_normals: list[torch.Tensor],
    data: NamedTuple,
    probe_radii: torch.Tensor,
) -> None:
    """
    Apply per-sensor grid spatial crosstalk to the structured ``(force, torque)`` fields (measured branch), mutating
    ``data.force`` and ``data.torque`` (each ``(B, total_n_probes, 3)``) in place.
    """
    B = data.force.shape[0]
    for meta, kernels, normal in zip(crosstalk_meta, crosstalk_kernels, crosstalk_normals):
        n_probes = meta.g_ny * meta.g_nx
        p0 = meta.probe_start
        p1 = p0 + n_probes
        # Fields are probe-major (iy * nx + ix) with 3 inner components; reshape to (B, ny, nx, 3) -> (B, 3, ny, nx).
        force = data.force[:, p0:p1].reshape(B, meta.g_ny, meta.g_nx, 3).permute(0, 3, 1, 2)
        torque = data.torque[:, p0:p1].reshape(B, meta.g_ny, meta.g_nx, 3).permute(0, 3, 1, 2)

        if meta.n_groups == 1:
            field_in = torch.cat((force, torque), dim=1).contiguous()  # (B, 6, ny, nx)
            blurred = _conv_crosstalk(field_in, kernels[0])
            force_out, torque_out = blurred[:, 0:3], blurred[:, 3:6]
        else:
            n = normal.view(1, 3, 1, 1)
            f_normal = (force * n).sum(dim=1, keepdim=True)  # (B, 1, ny, nx): scalar normal force
            f_shear = force - f_normal * n  # (B, 3, ny, nx): tangential force
            f_normal_out = _conv_crosstalk(f_normal.contiguous(), kernels[0])
            if meta.n_groups == 2:
                rest = torch.cat((f_shear, torque), dim=1).contiguous()  # (B, 6, ny, nx): shear + torque
                rest_out = _conv_crosstalk(rest, kernels[1])
                f_shear_out, torque_out = rest_out[:, 0:3], rest_out[:, 3:6]
            else:
                f_shear_out = _conv_crosstalk(f_shear.contiguous(), kernels[1])
                torque_out = _conv_crosstalk(torque.contiguous(), kernels[2])
            force_out = f_normal_out * n + f_shear_out

        # Zero inactive filler probes (probe_radius == 0): the blur leaks neighbor signal into their cells.
        active = (probe_radii[p0:p1] > 0.0).to(force_out.dtype)
        active = active.view(1, 1, meta.g_ny, meta.g_nx)
        force_out = force_out * active
        torque_out = torque_out * active

        # Inverse of the build permute: (B, 3, ny, nx) -> (B, ny, nx, 3) -> (B, ny*nx, 3).
        data.force[:, p0:p1] = force_out.permute(0, 2, 3, 1).reshape(B, n_probes, 3)
        data.torque[:, p0:p1] = torque_out.permute(0, 2, 3, 1).reshape(B, n_probes, 3)


class SpatialCrosstalkArrayMixin:
    """Array mixin adding grid spatial crosstalk to a taxel sensor on the measured branch."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self.crosstalk_meta: list[CrosstalkMeta] = []
        self.crosstalk_kernels: list[list[torch.Tensor]] = []
        self.crosstalk_normals: list[torch.Tensor] = []
        self.has_any_crosstalk = False
        for i_s, sensor in enumerate(self._sensors):
            if sensor.options.is_crosstalk_enabled and sensor._use_grid_crosstalk:
                kernels, n_groups = build_crosstalk_kernels(
                    sensor.options, sensor._grid_spacing, gs.device, gs.tc_float
                )
                self.crosstalk_meta.append(
                    CrosstalkMeta(
                        g_ny=int(sensor._probe_layout_shape[0]),
                        g_nx=int(sensor._probe_layout_shape[1]),
                        probe_start=self._sensor_probe_start_list[i_s],
                        n_groups=n_groups,
                    )
                )
                self.crosstalk_kernels.append(kernels)
                self.crosstalk_normals.append(sensor._grid_normal.to(dtype=gs.tc_float))
                self.has_any_crosstalk = True

    def _apply_transform(self, data, timeline, *, is_measured: bool) -> None:
        super()._apply_transform(data, timeline, is_measured=is_measured)
        if not is_measured or not self.has_any_crosstalk:
            return
        apply_spatial_crosstalk(
            self.crosstalk_meta,
            self.crosstalk_kernels,
            self.crosstalk_normals,
            data,
            self.probe_radii,
        )


class SpatialCrosstalkSensorMixin:
    """Handle mixin validating the grid layout for spatial crosstalk at construction."""

    def __init__(self, options: SensorOptions):
        super().__init__(options)
        sensor_name = type(self).__name__
        is_grid = len(self._probe_layout_shape) == 2
        has_normal = isinstance(options, ProbesWithNormalSensorOptionsMixin)
        probe_normals = options.probe_local_normal if has_normal else None
        _, _, use_grid, is_regular, grid_normal, _, _, grid_spacing = normalize_grid_probe_layout(
            np.asarray(options.probe_local_pos, dtype=gs.np_float),
            None if probe_normals is None else np.asarray(probe_normals, dtype=gs.np_float),
            is_grid,
        )
        self._use_grid_crosstalk = use_grid
        self._grid_normal = torch.tensor(grid_normal, dtype=gs.tc_float, device=gs.device)
        self._grid_spacing = torch.tensor(grid_spacing, dtype=gs.tc_float, device=gs.device)
        if options.is_crosstalk_enabled:
            if not use_grid:
                gs.raise_exception(
                    f"{sensor_name} crosstalk requires a 2D grid-shaped probe_local_pos (shape (ny, nx, 3) with "
                    f"ny, nx >= 2 and non-degenerate spacing); got shape {tuple(self._probe_layout_shape)}."
                )
            if not is_regular:
                gs.logger.warning(
                    f"{sensor_name} crosstalk grid is not strictly regular (uniform spacing, uniform normals, "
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
