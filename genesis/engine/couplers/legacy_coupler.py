import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import igl

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.boundaries import func_impose_cube_boundary
from genesis.engine.solvers.base_solver import CheckpointMixin, ErrnoMixin, SimulatorState
from genesis.engine.solvers.fem_solver import SURFACES, VERTICES, FEMInfo, FEMState
from genesis.engine.solvers.mpm_solver import (
    MPMInfo,
    MPMState,
    func_point_vel_after_collision_with_rigid_geom,
    func_point_vel_after_two_way_collision_with_rigid_geom,
    func_quadratic_bspline_stencil,
)
from genesis.engine.solvers.particle_solver import (
    ParticlesInfo,
    ParticlesState,
    func_add_particles_momentum,
    func_get_particles_mean_vel,
)
from genesis.engine.solvers.pbd_solver import PBDInfo, PBDState
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import GeomsInfo, GeomsState, LinksInfo, LinksState, RigidData, RigidInfo
from genesis.engine.solvers.sph_solver import (
    SPHInfo,
    SPHState,
    func_cubic_kernel,
    func_cubic_kernel_derivative,
    func_segment_dist,
    func_segment_volume,
)
from genesis.grad.bridge import reversed_with
from genesis.options.solvers import LegacyCouplerOptions
from genesis.repr_base import RBC
from genesis.utils.data import ENVS, Config, Data, DataItem, DataKind, Size, eoa, field, is_opted_in, iter_data, opt_in
from genesis.utils.geom import (
    PARTICLES,
    SpatialHashGrid,
    func_hash_cell_to_slot,
    func_hash_pos_to_cell,
    func_hash_sort_particles,
    func_hash_wrap_cell,
    hash_grid_sizes,
    qd_inv_transform_by_trans_quat,
    qd_quat_to_R,
    qd_transform_by_quat,
    qd_transform_by_trans_quat,
)
from genesis.utils.misc import (
    BatchedMixin,
    BuildableMixin,
    broadcast_tensor,
    get_gpu_core_count,
    qd_from_torch,
    qd_to_numpy,
    tensor_to_array,
)
from genesis.utils.raycast_qd import triangle_face_normal
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import (
    ExactSums,
    func_exact_sum_add,
    func_exact_sum_take,
    qd_block_max,
    qd_block_min,
    qd_block_scan,
    qd_block_shuffle,
    qd_block_sum,
    qd_segmented_sum,
    qd_slot_neighbors,
    requires_deterministic_accumulation,
)

if TYPE_CHECKING:
    from genesis.engine.entities.rigid_entity.rigid_geom import RigidGeom
    from genesis.engine.simulator import Simulator


MPM_PARTICLES = Size("mpm_particles")
PBD_PARTICLES = Size("pbd_particles")
# The arrays of the coupling of the rigid geoms with the PBD particles, which a scene without it leaves out
RIGID_PBD = "rigid_pbd"
# The springs attaching MPM particles to rigid links, which a scene without both kinds of entity leaves out
RIGID_MPM_ATTACH = "rigid_mpm_attach"


# The segments of the surfaces of the FEM entities and of the rigid geoms, which a scene without their coupling with
# the SPH liquid leaves out
FEM_SPH = "fem_sph"
RIGID_SPH = "rigid_sph"
# The segments of the fixed rigid geoms other than the planes, which a scene without such geoms coupled with the SPH
# liquid leaves out
FIXED_SPH = "fixed_sph"
FEM_SEGMENTS = Size("fem_segments")
RIGID_SEGMENTS = Size("rigid_segments")
FIXED_TRIS = Size("fixed_tris")
FIXED_CELLS_TRIS = Size("fixed_cells_tris")
FIXED_GEOMS = Size("fixed_geoms")
FIXED_CELLS = Size("fixed_cells")
FIXED_SPARSE_CELLS = Size("fixed_sparse_cells")
RIGID_LINKS = Size("rigid_links")
RIGID_GEOMS = Size("rigid_geoms")
# The points of the quadrature of a segment (see func_segment_volume)
QUAD_POINTS = Size("quad_points")


class SPHSegments(Data, kind=DataKind.SCRATCH, shape=(PARTICLES, ENVS)):
    """
    The segments of the moving boundaries of the SPH liquid over the current substep, triangles of the surfaces.

    The segments of the FEM entities come first, then those of the rigid geoms. The hash grid of the segments takes them
    for particles at their `centroid` (see SPHBoundaries).
    """

    # The corners of the segment of each sorted index of the hash grid of the segments, one per row, its unit normal,
    # which points into the liquid, its velocity, its area and the largest distance from its centroid to its corners,
    # the centroid and the activity being those of each segment. The particles read the segments around them in the
    # order of the hash grid, and the components take dimensions of their own, which the segments run along innermost,
    # so that the lanes reading neighbouring segments read neighbouring addresses (see _build_sph_boundaries).
    corners: qd.Tensor = field(float, shape=(PARTICLES, 3, 3, ENVS))
    normal: qd.Tensor = field(float, shape=(PARTICLES, 3, ENVS))
    centroid: qd.Tensor = field((float, 3))
    vel: qd.Tensor = field(float, shape=(PARTICLES, 3, ENVS))
    area: qd.Tensor = field(float)
    is_active: qd.Tensor = field(bool)
    extent: qd.Tensor = field(float)


class SPHBoundaries(Data, kind=DataKind.SCRATCH):
    """The surfaces of the FEM entities and of the rigid geoms as moving boundaries of the SPH liquid."""

    segments: SPHSegments
    # Rebuilt from the segments every substep
    hash_grid: SpatialHashGrid
    # The impulse that the SPH particles give each segment over the substep, which its surface takes
    segments_impulse: qd.Tensor = field((float, 3), shape=(PARTICLES, ENVS))
    # The barycentric coordinates and the weights of the points of the quadrature of a segment, Radon's 7-point rule on
    # the triangle, exact up to degree 5
    quad_points_bary: qd.Tensor = field((float, 3), shape=(QUAD_POINTS,), kind=DataKind.CONSTANT)
    quad_points_weight: qd.Tensor = field(float, shape=(QUAD_POINTS,), kind=DataKind.CONSTANT)
    # The surface triangle of each FEM segment, and the barycentric coordinates of its corners in the triangle
    fem_segments_tri_idx: qd.Tensor = field(int, shape=(FEM_SEGMENTS,), kind=DataKind.CONSTANT, labels=FEM_SPH)
    fem_segments_corners_bary: qd.Tensor = field(
        (float, (3, 3)), shape=(FEM_SEGMENTS,), kind=DataKind.CONSTANT, labels=FEM_SPH
    )
    # The FEM segments of each surface triangle span fem_tris_segment_start[i_f] to fem_tris_segment_start[i_f + 1]
    fem_tris_segment_start: qd.Tensor = field(int, shape=(SURFACES + 1,), kind=DataKind.CONSTANT, labels=FEM_SPH)
    # The geom of each rigid segment, and its corners in the frame of the geom, the fixed geoms aside but the planes
    rigid_segments_geom_idx: qd.Tensor = field(int, shape=(RIGID_SEGMENTS,), kind=DataKind.CONSTANT, labels=RIGID_SPH)
    rigid_segments_corners: qd.Tensor = field(
        (float, (3, 3)), shape=(RIGID_SEGMENTS,), kind=DataKind.CONSTANT, labels=RIGID_SPH
    )
    # Whether each geom takes part in each environment, the variants of a heterogeneous entity being active in some alone
    geoms_is_active: qd.Tensor = field(bool, shape=(RIGID_GEOMS, ENVS), kind=DataKind.CONSTANT)
    # Whether liquid lies around each segment over the substep
    segments_is_wet: qd.Tensor = field(bool, shape=(PARTICLES, ENVS))
    # The rest density of the densest liquid of the scene (see 'links_added_mass')
    rho0: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=RIGID_SPH)
    # The mass of the liquid one particle size thick over the wet segments of each rigid link over the substep. The
    # liquid pushes a link a substep late, which diverges for a link lighter than the liquid it drags, so this mass
    # moves to the inertia side of the link while gravity keeps acting on the true mass, and a link at rest takes the
    # full force of the liquid.
    # FIXME: The added mass also slows down the transients of a light link. Compensating it with the force of the added
    # mass at the previous acceleration of the link, which would restore them, makes the light thin links diverge again.
    links_added_mass: qd.Tensor = field(float, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # The added mass of each link summed over its segments, the same whatever the order of the segments
    links_added_mass_sums: ExactSums = field(labels=RIGID_SPH)
    # The largest extent of the segments of each environment over the substep, which bounds the reach of the particles
    # that look for the segments around them through the hash grid of their centroids
    segments_extent_max: qd.Tensor = field(float, shape=(ENVS,))
    # The boundary each segment belongs to. The geoms of a rigid link move together, so their segments form one
    # boundary: boundary i_l holds the geoms of rigid link i_l, fixed or moving, and each FEM entity forms one boundary
    # after those of the links. The approach velocity of a particle is bounded toward each boundary separately, so two
    # fixed links keep two boundaries.
    segments_boundary_idx: qd.Tensor = field(int, shape=(PARTICLES,), kind=DataKind.CONSTANT)
    # The triangles of the fixed rigid geoms other than the planes, in the frame of their geom, which a particle reaches
    # wherever the geom stands through the grid of the frame of the geom, whatever the environment (see
    # func_boundary_source_cells). Each triangle splits into segments along a grid, 65536 times whether it fans out of
    # its first corner, plus 256 times its number of parts along the grid plus its number of parts across it (see
    # func_boundary_source_segment), which the kernels compute within the reach of each particle alone.
    fixed_tris_corners: qd.Tensor = field(
        (float, (3, 3)), shape=(FIXED_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_tris_split: qd.Tensor = field(int, shape=(FIXED_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The triangles of the fixed geoms registered in every cell of the grid of their geom that their box overlaps,
    # sorted by geom and by cell, each the index of its triangle times 32 plus the offset of the cell from the lowest
    # cell of the box along the axes in base 3 (see func_boundary_source_window)
    fixed_cells_tri_reg: qd.Tensor = field(int, shape=(FIXED_CELLS_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The index of each fixed geom among the rigid geoms, its boundary (see 'segments_boundary_idx'), the lower corner
    # of its grid, the number of cells of the grid along each axis and the largest extent of its segments
    fixed_geoms_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_boundary_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_grid_lower: qd.Tensor = field(
        (float, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_geoms_grid_res: qd.Tensor = field((int, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_extent_max: qd.Tensor = field(float, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The width of the cells of the grids of the fixed geoms
    fixed_cell_size: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The ratio of the Gram determinant of the edges of a fixed triangle to the product of their squared lengths below
    # which the triangle is too thin for the coordinates along its edges to resolve a point
    FIXED_TRI_DET_RTOL: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The cells of the fixed geoms, those of each geom spanning fixed_geoms_cell_start[i_fg] to
    # fixed_geoms_cell_start[i_fg + 1] in ascending order of their index in its grid, every cell of the grid of a dense
    # geom and those holding triangles of the others, whose indices in the grid of their geom are
    # fixed_sparse_cells_grid_idx[i_cell + fixed_geoms_sparse_cell_offset[i_fg]]. The triangles of each cell span
    # fixed_cells_tri_start[i_cell] to fixed_cells_tri_start[i_cell + 1].
    fixed_geoms_cell_start: qd.Tensor = field(int, shape=(FIXED_GEOMS + 1,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_is_dense: qd.Tensor = field(bool, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_sparse_cell_offset: qd.Tensor = field(
        int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_sparse_cells_grid_idx: qd.Tensor = field(
        int, shape=(FIXED_SPARSE_CELLS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_cells_tri_start: qd.Tensor = field(int, shape=(FIXED_CELLS + 1,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The fixed geoms whose box, widened by the support radius, overlaps the domain in each environment over the
    # substep, the first n_near_fixed_geoms[i_b] of them in ascending order (see kernel_select_sph_fixed_geoms)
    near_fixed_geoms_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS, ENVS), labels=FIXED_SPH)
    n_near_fixed_geoms: qd.Tensor = field(int, shape=(ENVS,), labels=FIXED_SPH)


class LegacyCouplerState(Data, kind=DataKind.STATE):
    """
    Runtime state of the legacy coupler.

    The PBD particles animated by a rigid link follow the point `pbd_particles_attach_local_pos` of the link
    `pbd_particles_attach_link_idx`, -1 for none. A critically damped spring of stiffness
    `mpm_particles_attach_stiffness` pulls an MPM particle toward the point `mpm_particles_attach_local_pos` of the link
    `mpm_particles_attach_link_idx`, -1 for none, which takes the reaction of the pull when
    `mpm_particles_is_two_way_attached` holds, and `n_mpm_particles_attached` counts the attached MPM particles of each
    environment. The attachments are state since the coupler has no changelog to record the changes of its info.
    """

    # The error flags of each env, which no kernel of the coupler raises (see 'ErrnoMixin.register_errors')
    errno: qd.Tensor = field(int, shape=(ENVS,))
    pbd_particles_attach_link_idx: qd.Tensor = field(int, shape=(PBD_PARTICLES, ENVS), labels=RIGID_PBD)
    pbd_particles_attach_local_pos: qd.Tensor = field((float, 3), shape=(PBD_PARTICLES, ENVS), labels=RIGID_PBD)
    mpm_particles_attach_link_idx: qd.Tensor = field(int, shape=(MPM_PARTICLES, ENVS), labels=RIGID_MPM_ATTACH)
    mpm_particles_attach_local_pos: qd.Tensor = field((float, 3), shape=(MPM_PARTICLES, ENVS), labels=RIGID_MPM_ATTACH)
    mpm_particles_attach_stiffness: qd.Tensor = field(float, shape=(MPM_PARTICLES, ENVS), labels=RIGID_MPM_ATTACH)
    mpm_particles_is_two_way_attached: qd.Tensor = field(bool, shape=(MPM_PARTICLES, ENVS), labels=RIGID_MPM_ATTACH)
    n_mpm_particles_attached: qd.Tensor = field(int, shape=(ENVS,), labels=RIGID_MPM_ATTACH)


class LegacyCouplerInfo(Data, kind=DataKind.CONSTANT):
    """
    Model parameters of the legacy coupler.

    `INFLUENCE_MIN` is the influence of a rigid geom at a point below which the geom leaves the particle or vertex there
    untouched, and `animate_inv_dt` the inverse time step the particles attached to links are animated with, that of
    the PBD substep clamped to avoid large jerks. The cells of the MPM grid gather the SPH and PBD particles of a cube
    of `mpm_sph_stencil_size` and `mpm_pbd_stencil_size` cells of their hash grid. `SOFTNESS_MIN` bounds away from zero
    the coupling softness of a rigid geom, which its influence divides the distance by.
    """

    INFLUENCE_MIN: qd.Tensor = field(float, shape=())
    # The tolerance relative to the speed of a particle within which it meets a bound of its velocity (see
    # kernel_sph_boundaries_impulse)
    VELOCITY_TOL: qd.Tensor = field(float, shape=())
    # The determinant of the Gram matrix of unit normals below which they count as dependent (see
    # func_project_on_bounds)
    NORMALS_INDEPENDENCE_MIN: qd.Tensor = field(float, shape=())
    animate_inv_dt: qd.Tensor = field(float, shape=())
    SOFTNESS_MIN: qd.Tensor = field(float, shape=())
    mpm_sph_stencil_size: qd.Tensor = field(int, shape=())
    mpm_pbd_stencil_size: qd.Tensor = field(int, shape=())
    EPS: qd.Tensor = field(float, shape=())


class LegacyCouplerConfig(Config):
    """The couplings of the legacy coupler that its kernels compile in, between the solvers each one names."""

    has_rigid_mpm: bool
    has_rigid_sph: bool
    # Whether fixed rigid geoms other than the planes bound the SPH liquid (see 'fixed_tris_corners')
    has_fixed_rigid_sph: bool
    has_rigid_pbd: bool
    has_rigid_fem: bool
    has_mpm_sph: bool
    has_mpm_pbd: bool
    has_fem_mpm: bool
    has_fem_sph: bool
    # Whether the rigid links hold their info per environment (see 'RigidOptions.batch_links_info')
    batch_links_info: bool
    # Whether the SPH liquid sums its forces on the rigid links exactly (see 'cfrc_external_sums' in LinksState)
    is_external_wrench_exact: bool
    # Whether the lanes of a GPU subgroup take a particle of the SPH liquid together, and a segment of its boundaries,
    # one thread taking it alone on CPU and once the particles of every environment outnumber the GPU cores, which one
    # thread each already saturates. The segments stay cooperative until their lanes outnumber the GPU cores 32 times,
    # as only the wet segments carry work.
    enable_cooperative_particles: bool
    enable_cooperative_segments: bool


def split_triangles(tris_verts_pos: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Split triangles by halving the longest edge of their parts until all the edges of the parts fit within a size.

    Return the triangle of each part and the barycentric coordinates of its corners in the triangle, the parts sorted by
    triangle.
    """
    n_tris = len(tris_verts_pos)
    parts_tri_idx, parts_bary = np.arange(n_tris), np.tile(np.eye(3), (n_tris, 1, 1))
    kept_parts = [(parts_tri_idx[:0], parts_bary[:0])]
    while len(parts_tri_idx) > 0:
        parts_verts_pos = parts_bary @ tris_verts_pos[parts_tri_idx]
        parts_edges_len = np.linalg.norm(parts_verts_pos - np.roll(parts_verts_pos, -1, axis=1), axis=-1)
        is_split = parts_edges_len.max(axis=-1) > size
        kept_parts.append((parts_tri_idx[~is_split], parts_bary[~is_split]))
        # The longest edge runs from the corner i_corner1 to the next one, i_corner2, opposite to the corner i_corner3
        i_corner1 = parts_edges_len[is_split].argmax(axis=-1)
        i_corner2, i_corner3 = (i_corner1 + 1) % 3, (i_corner1 + 2) % 3
        bary = parts_bary[is_split]
        idx = np.arange(len(bary))
        mid = 0.5 * (bary[idx, i_corner1] + bary[idx, i_corner2])
        parts_bary = np.concatenate(
            [
                np.stack([bary[idx, i_corner1], mid, bary[idx, i_corner3]], 1),
                np.stack([mid, bary[idx, i_corner2], bary[idx, i_corner3]], 1),
            ]
        )
        parts_tri_idx = np.tile(parts_tri_idx[is_split], 2)
    parts_tri_idx, parts_bary = [np.concatenate(arrays) for arrays in zip(*kept_parts)]
    parts_order = np.argsort(parts_tri_idx, kind="stable")
    return parts_tri_idx[parts_order], parts_bary[parts_order]


def clip_triangles(tris_verts_pos: np.ndarray, tris_verts_dist: np.ndarray) -> np.ndarray:
    """
    Clip triangles to the side of a plane where the signed distance to the plane is nonpositive.

    `tris_verts_dist` is the signed distance of each vertex of the triangles to the plane. Return the vertices of the
    triangles making up the clipped parts, wound as the triangle they come from.
    """
    is_in = tris_verts_dist < 0.0
    n_in = np.count_nonzero(is_in, axis=-1)
    # The vertices turn so that the first one lies alone on its side of the plane
    vert_first = np.where(n_in == 1, is_in.argmax(axis=-1), (~is_in).argmax(axis=-1))
    verts_order = (vert_first[:, None] + np.arange(3)) % 3
    verts_dist = np.take_along_axis(tris_verts_dist, verts_order, axis=-1)
    verts_pos = np.take_along_axis(tris_verts_pos, verts_order[..., None], axis=-2)
    # The points where the edges from the first vertex cross the plane, on the triangles that it cuts
    is_cut = (n_in == 1) | (n_in == 2)
    dists_diff = verts_dist[:, :1] - verts_dist[:, 1:]
    edges_param = np.divide(verts_dist[:, :1], dists_diff, out=np.zeros_like(dists_diff), where=is_cut[:, None])
    cross_pos = verts_pos[:, :1] + edges_param[..., None] * (verts_pos[:, 1:] - verts_pos[:, :1])
    # A triangle with two vertices inside keeps a quad, split in two triangles, the second one being empty when its
    # first vertex lies on the plane
    clipped_parts = (
        (n_in == 3, verts_pos),
        (n_in == 1, np.stack([verts_pos[:, 0], cross_pos[:, 0], cross_pos[:, 1]], axis=1)),
        (n_in == 2, np.stack([cross_pos[:, 0], verts_pos[:, 1], verts_pos[:, 2]], axis=1)),
        ((n_in == 2) & (verts_dist[:, 0] > 0.0), np.stack([cross_pos[:, 0], verts_pos[:, 2], cross_pos[:, 1]], axis=1)),
    )
    return np.concatenate([parts_verts_pos[is_kept] for is_kept, parts_verts_pos in clipped_parts])


class LegacyCoupler(BuildableMixin, BatchedMixin, ErrnoMixin, CheckpointMixin, RBC):
    """
    This class handles all the coupling between different solvers. LegacyCoupler will be deprecated in the future.
    """

    # Its whole state, the error flags and the PBD particles attached to rigid links, lives in the arrays 'data'
    # yields (see 'CheckpointMixin').
    is_checkpointable = True

    # ------------------------------------------------------------------------------------
    # --------------------------------- Initialization -----------------------------------
    # ------------------------------------------------------------------------------------

    def __init__(self, simulator: "Simulator", options: "LegacyCouplerOptions") -> None:
        self.sim = simulator
        self.options = options

        self.rigid_solver = self.sim.rigid_solver
        self.mpm_solver = self.sim.mpm_solver
        self.sph_solver = self.sim.sph_solver
        self.pbd_solver = self.sim.pbd_solver
        self.fem_solver = self.sim.fem_solver

        self.legacy_coupler_state: LegacyCouplerState | None = None
        self.legacy_coupler_info: LegacyCouplerInfo | None = None
        self.legacy_coupler_config: LegacyCouplerConfig | None = None
        self.sph_boundaries: SPHBoundaries | None = None

        # The MPM and PBD particles and the FEM vertices collide with the rigid geoms through their SDF
        opt_in(SDFInfo, cond=lambda: any([self.rigid_couplings[i] for i in (0, 2, 3)]))
        # The surfaces of the FEM entities and of the rigid geoms are moving boundaries of the SPH liquid
        opt_in(SPHState.boundary, cond=lambda: self.has_fem_sph or bool(self.rigid_sph_geoms))
        # The SPH liquid sums its forces on the rigid links exactly when the order of the sums is fixed
        opt_in(
            RigidData.dyn_state.links.cfrc_external_sums,
            cond=lambda: bool(self.rigid_sph_geoms) and requires_deterministic_accumulation(),
        )

    @property
    def data(self) -> Iterator[DataItem]:
        """Yield every array the coupler holds, under the dotted name a checkpoint uses for it (see 'Solver.data')."""
        # A coupler whose build failed holds no array
        if self.legacy_coupler_state is None:
            return
        yield from iter_data(self, "legacy_coupler_state")
        yield from iter_data(self, "sph_boundaries")

    # FIXME: SIM-767 - The springs attaching MPM particles to rigid links stand apart from the rigid-MPM coupling
    # ('has_rigid_mpm'), until a better coupling of the two solvers replaces them.
    @property
    def has_rigid_mpm_attachment(self) -> bool:
        """Whether the scene holds both rigid and MPM entities, so that MPM particles may be attached to rigid links."""
        return self.rigid_solver.is_active and self.mpm_solver.is_active

    @property
    def has_fem_sph(self) -> bool:
        """Whether the surfaces of the FEM entities couple with the SPH liquid."""
        return self.fem_solver.is_active and self.sph_solver.is_active and self.options.fem_sph

    @property
    def rigid_sph_geoms(self) -> list["RigidGeom"]:
        """The rigid geoms that couple with the SPH liquid through their surface."""
        if not self.rigid_couplings[1]:
            return []
        # A plane bounds the liquid where the domain extends beyond it by more than the support radius. Otherwise, the
        # walls of the domain already bound the liquid there.
        domain_corners = np.stack(
            np.meshgrid(*zip(self.sph_solver.boundary_lower, self.sph_solver.boundary_upper), indexing="ij"), axis=-1
        ).reshape(-1, 3)
        rigid_sph_geoms = []
        for entity in self.rigid_solver.entities:
            is_plane_beyond_domain = False
            if isinstance(entity.morph, gs.morphs.Plane):
                # The pose of the plane composes its offset, as the root link of the entity does
                plane_pos, plane_quat = gu.transform_pos_quat_by_trans_quat(
                    np.asarray(entity.morph.offset_pos),
                    np.asarray(entity.morph.offset_quat),
                    np.asarray(entity.morph.pos),
                    np.asarray(entity.morph.quat),
                )
                normal = gu.transform_by_quat(np.asarray(entity.morph.normal), plane_quat)
                corners_dist = (domain_corners - plane_pos) @ normal
                is_plane_beyond_domain = corners_dist.min() > -self.sph_solver.support_radius
            for link in entity.links:
                for geom in link.geoms:
                    if geom.needs_coup and not (geom.type == gs.GEOM_TYPE.PLANE and is_plane_beyond_domain):
                        rigid_sph_geoms.append(geom)
        return rigid_sph_geoms

    @property
    def rigid_couplings(self) -> tuple[bool, bool, bool, bool]:
        """Whether the rigid geoms couple with the MPM, SPH, PBD and FEM solvers, in this order."""
        return tuple(
            [
                self.rigid_solver.is_active and solver.is_active and is_enabled
                for solver, is_enabled in (
                    (self.mpm_solver, self.options.rigid_mpm),
                    (self.sph_solver, self.options.rigid_sph),
                    (self.pbd_solver, self.options.rigid_pbd),
                    (self.fem_solver, self.options.rigid_fem),
                )
            ]
        )

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        has_rigid_mpm, _, has_rigid_pbd, has_rigid_fem = self.rigid_couplings
        has_mpm_sph = self.mpm_solver.is_active and self.sph_solver.is_active and self.options.mpm_sph
        has_mpm_pbd = self.mpm_solver.is_active and self.pbd_solver.is_active and self.options.mpm_pbd
        has_rigid_sph, has_fixed_rigid_sph = self._build_sph_boundaries(self.rigid_sph_geoms)
        n_segments = self.sph_boundaries.segments_impulse.shape[0] if has_rigid_sph or self.has_fem_sph else 0
        self.legacy_coupler_config = LegacyCouplerConfig(
            has_rigid_mpm=has_rigid_mpm,
            has_rigid_sph=has_rigid_sph,
            has_fixed_rigid_sph=has_fixed_rigid_sph,
            has_rigid_pbd=has_rigid_pbd,
            has_rigid_fem=has_rigid_fem,
            has_mpm_sph=has_mpm_sph,
            has_mpm_pbd=has_mpm_pbd,
            has_fem_mpm=self.fem_solver.is_active and self.mpm_solver.is_active and self.options.fem_mpm,
            has_fem_sph=self.has_fem_sph,
            batch_links_info=self.rigid_solver.rigid_config.batch_links_info,
            is_external_wrench_exact=has_rigid_sph and is_opted_in(RigidData.dyn_state.links.cfrc_external_sums),
            enable_cooperative_particles=0 < self.sph_solver.n_particles * self.n_envs_ <= get_gpu_core_count(),
            enable_cooperative_segments=0 < n_segments * self.n_envs_ <= 32 * get_gpu_core_count(),
        )

        self.legacy_coupler_state = LegacyCouplerState(
            sizes=dict(
                pbd_particles=self.pbd_solver.n_particles, mpm_particles=self.mpm_solver.n_particles, envs=self.n_envs_
            ),
            env_first=False,
            unused=dict(rigid_pbd=not has_rigid_pbd, rigid_mpm_attach=not self.has_rigid_mpm_attachment),
        )
        if has_rigid_pbd:
            self.legacy_coupler_state.pbd_particles_attach_link_idx.fill(-1)
            self.legacy_coupler_state.pbd_particles_attach_local_pos.fill(0.0)
        if self.has_rigid_mpm_attachment:
            self.legacy_coupler_state.mpm_particles_attach_link_idx.fill(-1)
        self.register_errors(self.legacy_coupler_state.errno, {})

        # The cells of the MPM grid reach the particles of the hash grid cells they overlap, plus one on each side
        mpm_sph_stencil_size = mpm_pbd_stencil_size = 0
        if has_mpm_sph:
            mpm_sph_stencil_size = int(np.floor(self.mpm_solver.dx / self.sph_solver.hash_grid_cell_size) + 2)
        if has_mpm_pbd:
            mpm_pbd_stencil_size = int(np.floor(self.mpm_solver.dx / self.pbd_solver.hash_grid_cell_size) + 2)
        self.legacy_coupler_info = LegacyCouplerInfo(
            values=dict(
                INFLUENCE_MIN=0.1,
                VELOCITY_TOL=1e-6,
                NORMALS_INDEPENDENCE_MIN=1e-6,
                animate_inv_dt=min(1.0 / self.pbd_solver.substep_dt, 50.0),
                SOFTNESS_MIN=1e-10,
                mpm_sph_stencil_size=mpm_sph_stencil_size,
                mpm_pbd_stencil_size=mpm_pbd_stencil_size,
                EPS=gs.EPS,
            )
        )

        if self.legacy_coupler_config.has_rigid_mpm and self.mpm_solver.enable_CPIC:
            kernel_reset_mpm_rigid_normal(self.sim.sanitize_envs_idx(None), self.mpm_solver.mpm_state)

        # FIXME: SIM-767 - These springs carry over the attachment of the removed hybrid entity.
        # Their reaction on the links is explicit, so a skin much heavier than its links diverges.
        # The particles that the MPM entities attach to rigid links weigh on them, one group per link and stiffness
        rigid_entities = {entity.name: entity for entity in self.rigid_solver.entities}
        for entity in self.mpm_solver.entities:
            desc = entity.desc
            links_name = np.stack((desc.attached_entities_name, desc.attached_links_name), axis=-1)
            links_name_unique, particles_link = np.unique(links_name, axis=0, return_inverse=True)
            links_idx = np.array(
                [rigid_entities[name].get_link(link_name).idx for name, link_name in links_name_unique]
            )
            links_stiffness = np.stack((links_idx[particles_link], desc.attached_stiffness), axis=-1)
            groups, particles_group = np.unique(links_stiffness, axis=0, return_inverse=True)
            for i_g, (link_idx, stiffness) in enumerate(groups):
                particles_mask = np.zeros((self.n_envs_, entity.n_particles), dtype=gs.np_bool)
                particles_mask[:, desc.attached_particles_idx[particles_group == i_g]] = True
                self.attach_mpm_particles_to_link(
                    torch.from_numpy(particles_mask).to(gs.device),
                    int(link_idx),
                    float(stiffness),
                    particles_start=entity.particle_start,
                    is_two_way=True,
                )
        self._is_built = True

    def destroy(self) -> None:
        self._is_built = False

    def _build_sph_boundaries(self, geoms: list["RigidGeom"]) -> tuple[bool, bool]:
        """
        Build the segments of the moving boundaries of the SPH liquid.

        Return whether rigid geoms hold any, the fixed geoms other than the planes aside, and whether these fixed geoms
        hold any.
        """
        has_fem_sph = self.has_fem_sph
        if not (has_fem_sph or geoms):
            self.sph_boundaries = SPHBoundaries(unused=True)
            return False, False

        fem_tris_verts_pos = np.zeros((0, 3, 3), dtype=gs.np_float)
        if has_fem_sph:
            fem_tris_verts_pos = np.concatenate(
                [
                    tensor_to_array(entity.init_positions, dtype=gs.np_float)[entity.surface_triangles]
                    for entity in self.fem_solver.entities
                ]
            )
        fem_segments_tri_idx, fem_segments_corners_bary = split_triangles(
            fem_tris_verts_pos, self.sph_solver.particle_size
        )
        fem_tris_segment_start = np.concatenate(
            [[0], np.cumsum(np.bincount(fem_segments_tri_idx, minlength=len(fem_tris_verts_pos)))]
        )

        rigid_tris_verts_pos = np.zeros((0, 3, 3), dtype=gs.np_float)
        if geoms:
            rigid_tris_verts_pos = np.concatenate([geom.init_verts[geom.init_faces] for geom in geoms])
        rigid_tris_geom_idx = np.repeat(
            np.array([geom.idx for geom in geoms], dtype=gs.np_int), [len(geom.init_faces) for geom in geoms]
        )
        rigid_tris_is_fixed = np.repeat(
            np.array([geom.is_fixed for geom in geoms], dtype=bool), [len(geom.init_faces) for geom in geoms]
        )
        # The geoms of the variants of a heterogeneous entity are only active in some environments
        geoms_is_active = np.ones((self.rigid_solver.n_geoms, self.n_envs_), dtype=bool)
        for geom in geoms:
            if geom.active_envs_mask is not None:
                geoms_is_active[geom.idx] = tensor_to_array(geom.active_envs_mask)
        geoms_pos = qd_to_numpy(self.rigid_solver.dyn_state.geoms.pos, transpose=True)[0]
        geoms_quat = qd_to_numpy(self.rigid_solver.dyn_state.geoms.quat, transpose=True)[0]
        # The fixed geoms other than the planes may stand anywhere in each environment, so their triangles stay in the
        # frame of their geom (see 'fixed_tris_corners'). The planes take their segments apart.
        particle_size = self.sph_solver.particle_size
        rigid_tris_is_plane = np.repeat(
            np.array([geom.type == gs.GEOM_TYPE.PLANE for geom in geoms], dtype=bool),
            [len(geom.init_faces) for geom in geoms],
        )
        (moving_tris_idx,) = np.nonzero(~rigid_tris_is_fixed & ~rigid_tris_is_plane)
        moving_parts_tri_idx, moving_parts_bary = split_triangles(rigid_tris_verts_pos[moving_tris_idx], particle_size)
        segments_tri_idx = moving_tris_idx[moving_parts_tri_idx]
        segments_geom_idx_parts = [rigid_tris_geom_idx[segments_tri_idx]]
        segments_corners_parts = [np.einsum("nci,nij->ncj", moving_parts_bary, rigid_tris_verts_pos[segments_tri_idx])]

        # Each fixed triangle splits into segments along a grid whose edges fit within the particle size, regular or
        # fanning out of the corner opposite its shortest edge, whichever gives fewer segments (see
        # func_boundary_source_segment), the triangles too large for 16 x 16 segments being halved down to it first.
        # Each part of a triangle is registered in every cell of the grid of its geom that its box overlaps, the cells
        # half as wide as the largest part, so that a part spans at most 3 cells along each axis.
        n_split_max = 16
        (tris_idx,) = np.nonzero(rigid_tris_is_fixed & ~rigid_tris_is_plane)
        parts_tri_idx, parts_bary = split_triangles(rigid_tris_verts_pos[tris_idx], n_split_max * particle_size)
        fixed_tris_corners = np.einsum("nci,nij->ncj", parts_bary, rigid_tris_verts_pos[tris_idx[parts_tri_idx]])
        # The corners turn so that the first one faces the shortest edge, the winding kept
        tris_edges_len = np.linalg.norm(fixed_tris_corners - np.roll(fixed_tris_corners, -1, axis=1), axis=-1)
        corners_order = (tris_edges_len.argmin(axis=-1)[:, None] + 2 + np.arange(3)) % 3
        fixed_tris_corners = np.take_along_axis(fixed_tris_corners, corners_order[..., None], axis=1)
        tris_edges_len = np.linalg.norm(fixed_tris_corners - np.roll(fixed_tris_corners, -1, axis=1), axis=-1)
        n_regular = np.clip(np.ceil(tris_edges_len.max(axis=-1) / particle_size), 1, n_split_max).astype(gs.np_int)
        # The longest edge of the parts of each fan: along the rays, across them, and the diagonals of the cells beyond
        # the first row, the longest at the extreme cells
        fan_n_along, fan_n_across = [
            n.reshape(-1)
            for n in np.meshgrid(np.arange(1, n_split_max + 1), np.arange(1, n_split_max + 1), indexing="ij")
        ]
        fixed_tris_split = 256 * n_regular
        # A fan holds at least as many parts across as its opposite edge needs, times twice as many rows as its rays
        # need, so that only the triangles whose regular grid holds more parts look for a fan, the thin ones
        fan_n_parts_min = np.ceil(tris_edges_len[:, 1] / particle_size) * (
            2 * np.ceil(np.maximum(tris_edges_len[:, 0], tris_edges_len[:, 2]) / particle_size) - 1
        )
        (tris_thin_idx,) = np.nonzero(fan_n_parts_min < n_regular**2)
        for chunk in np.array_split(tris_thin_idx, max(1, len(tris_thin_idx) // 16384)):
            corners = fixed_tris_corners[chunk, None]
            ray_0, opposite = corners[..., 1, :] - corners[..., 0, :], corners[..., 2, :] - corners[..., 1, :]
            parts_edge_max = np.maximum(
                np.maximum(tris_edges_len[chunk, None, 0], tris_edges_len[chunk, None, 2]) / fan_n_along,
                tris_edges_len[chunk, None, 1] / fan_n_across,
            )
            for s_end in (2.0 / fan_n_along, np.ones(len(fan_n_along))):
                for t_start in (np.zeros(len(fan_n_across)), 1.0 - 1.0 / fan_n_across):
                    diagonal = (ray_0 + t_start[..., None] * opposite) / fan_n_along[..., None] + (
                        s_end[..., None] / fan_n_across[..., None]
                    ) * opposite
                    is_beyond_first_row = fan_n_along > 1
                    parts_edge_max = np.where(
                        is_beyond_first_row,
                        np.maximum(parts_edge_max, np.linalg.norm(diagonal, axis=-1)),
                        parts_edge_max,
                    )
            fan_n_parts = np.where(
                parts_edge_max <= particle_size * (1.0 + 1e-6),
                fan_n_across * (2 * fan_n_along - 1),
                np.inf,
            )
            i_fan = fan_n_parts.argmin(axis=-1)
            is_fan = fan_n_parts[np.arange(len(chunk)), i_fan] < n_regular[chunk] ** 2
            fixed_tris_split[chunk] = np.where(
                is_fan, 65536 + 256 * fan_n_along[i_fan] + fan_n_across[i_fan], 256 * n_regular[chunk]
            )
        # The regular grid takes its coordinates along the edges from the corner facing the longest edge instead, at
        # the widest angle, whose grid cells are the least skewed, so that the window of the segments within the reach
        # of a particle holds the fewest beyond it (see func_boundary_source_window)
        is_regular = fixed_tris_split < 65536
        fixed_tris_corners[is_regular] = np.take_along_axis(
            fixed_tris_corners[is_regular],
            ((tris_edges_len[is_regular].argmax(axis=-1)[:, None] + 2 + np.arange(3)) % 3)[..., None],
            axis=1,
        )
        fixed_geoms_idx, fixed_tris_fixed_geom_idx = np.unique(
            rigid_tris_geom_idx[tris_idx[parts_tri_idx]], return_inverse=True
        )
        fixed_tris_fixed_geom_idx = fixed_tris_fixed_geom_idx.reshape(-1)
        fixed_cell_size = 0.5 * n_split_max * particle_size
        fixed_geoms_grid_lower = np.full((len(fixed_geoms_idx), 3), np.inf)
        fixed_geoms_grid_upper = np.full((len(fixed_geoms_idx), 3), -np.inf)
        np.minimum.at(fixed_geoms_grid_lower, fixed_tris_fixed_geom_idx, fixed_tris_corners.min(axis=1))
        np.maximum.at(fixed_geoms_grid_upper, fixed_tris_fixed_geom_idx, fixed_tris_corners.max(axis=1))
        fixed_geoms_grid_res = (
            np.floor((fixed_geoms_grid_upper - fixed_geoms_grid_lower) / fixed_cell_size).astype(gs.np_int) + 1
        )
        if max([math.prod(grid_res) for grid_res in fixed_geoms_grid_res.tolist()], default=0) >= 2**31:
            gs.raise_exception(
                "A fixed rigid geom coupled with the SPH liquid spans more cells of its grid than an index holds."
            )
        if len(fixed_tris_corners) >= 2**26:
            gs.raise_exception(
                "The fixed rigid geoms coupled with the SPH liquid hold more triangles than an index holds."
            )
        # The segments lie within two thirds of their longest edge, at most the particle size, from their centroid
        fixed_geoms_extent_max = np.full(len(fixed_geoms_idx), 2.0 / 3.0 * particle_size)
        tris_grid_lower = fixed_geoms_grid_lower[fixed_tris_fixed_geom_idx]
        tris_grid_res = fixed_geoms_grid_res[fixed_tris_fixed_geom_idx]
        tris_cell_lo = np.floor((fixed_tris_corners.min(axis=1) - tris_grid_lower) / fixed_cell_size).astype(gs.np_int)
        tris_cell_hi = np.minimum(
            np.floor((fixed_tris_corners.max(axis=1) - tris_grid_lower) / fixed_cell_size).astype(gs.np_int),
            tris_grid_res - 1,
        )
        regs_geom_idx_parts, regs_grid_idx_parts, regs_tri_reg_parts = [], [], []
        for offset in np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3):
            regs_cell = tris_cell_lo + offset
            (regs_tri_idx,) = np.nonzero((regs_cell <= tris_cell_hi).all(axis=-1))
            regs_cell = regs_cell[regs_tri_idx]
            regs_grid_res = tris_grid_res[regs_tri_idx]
            regs_grid_idx_xy = regs_cell[:, 0] * regs_grid_res[:, 1] + regs_cell[:, 1]
            regs_grid_idx_parts.append(regs_grid_idx_xy * regs_grid_res[:, 2] + regs_cell[:, 2])
            regs_geom_idx_parts.append(fixed_tris_fixed_geom_idx[regs_tri_idx])
            # The offset of the cell from the lowest cell of the box of the triangle goes with the triangle, so that
            # the kernels find the lowest cell without recomputing it
            regs_tri_reg_parts.append((32 * regs_tri_idx + 9 * offset[0] + 3 * offset[1] + offset[2]).astype(gs.np_int))
        regs_geom_idx, regs_grid_idx, regs_tri_reg = [
            np.concatenate([np.zeros(0, dtype=gs.np_int), *parts])
            for parts in (regs_geom_idx_parts, regs_grid_idx_parts, regs_tri_reg_parts)
        ]
        regs_order = np.lexsort((regs_grid_idx, regs_geom_idx))
        regs_geom_idx, regs_grid_idx, fixed_cells_tri_reg = [
            array[regs_order] for array in (regs_geom_idx, regs_grid_idx, regs_tri_reg)
        ]
        cells_reg_start = np.flatnonzero(
            (np.diff(regs_geom_idx, prepend=-1) != 0) | (np.diff(regs_grid_idx, prepend=-1) != 0)
        )
        cells_n_tris = np.diff(cells_reg_start, append=len(regs_order))
        cells_fixed_geom_idx, cells_grid_idx = regs_geom_idx[cells_reg_start], regs_grid_idx[cells_reg_start]
        # A geom whose grid holds at most 8 cells per cell holding parts keeps every cell of its grid, which a particle
        # finds at once, while the others keep the cells holding parts alone, found by bisection
        geoms_n_filled_cells = np.bincount(cells_fixed_geom_idx, minlength=len(fixed_geoms_idx))
        fixed_geoms_is_dense = fixed_geoms_grid_res.prod(axis=-1) <= 8 * geoms_n_filled_cells
        geoms_cells_n_tris, geoms_sparse_cells_grid_idx = [], []
        for i_fg, is_dense in enumerate(fixed_geoms_is_dense):
            is_geom_cell = cells_fixed_geom_idx == i_fg
            if is_dense:
                n_grid_cells = fixed_geoms_grid_res[i_fg].prod()
                geoms_cells_n_tris.append(
                    np.bincount(
                        cells_grid_idx[is_geom_cell], weights=cells_n_tris[is_geom_cell], minlength=n_grid_cells
                    ).astype(gs.np_int)
                )
                geoms_sparse_cells_grid_idx.append(cells_grid_idx[:0])
            else:
                geoms_cells_n_tris.append(cells_n_tris[is_geom_cell])
                geoms_sparse_cells_grid_idx.append(cells_grid_idx[is_geom_cell])
        geoms_n_cells = np.array([len(n_tris) for n_tris in geoms_cells_n_tris])
        fixed_geoms_cell_start = np.concatenate([[0], np.cumsum(geoms_n_cells)])
        geoms_n_sparse_cells = np.array([len(grid_idx) for grid_idx in geoms_sparse_cells_grid_idx])
        fixed_geoms_sparse_cell_offset = (
            np.cumsum(geoms_n_sparse_cells) - geoms_n_sparse_cells - fixed_geoms_cell_start[:-1]
        )
        fixed_sparse_cells_grid_idx = np.concatenate([np.zeros(0, dtype=gs.np_int), *geoms_sparse_cells_grid_idx])
        fixed_cells_tri_start = np.concatenate(
            [[0], np.cumsum(np.concatenate([np.zeros(0, dtype=gs.np_int), *geoms_cells_n_tris]))]
        )

        # A plane bounds the half-space behind it, which the walls of the domain cut, their ghost particles standing for
        # the liquid beyond them (see func_wall_volume). The segments of the plane cover the boundary of the solid behind
        # it within the domain, so that the kernel volume of the walls and that of the plane add up without overlap: the
        # plane within the domain, wound about its normal into the liquid, and the faces of the domain behind the plane,
        # wound about their normal out of the domain. These faces stop at the support radius from the plane, beyond which
        # no particle in front of the plane reaches them.
        boundary_lower, boundary_upper = self.sph_solver.boundary_lower, self.sph_solver.boundary_upper
        domain_corners_pos = np.stack(
            np.meshgrid(*zip(boundary_lower, boundary_upper), indexing="ij"), axis=-1
        ).reshape((-1, 3))
        # The corner 4 * i_x + 2 * i_y + i_z lies at the upper bound along the axes whose index is one. The edges of the
        # domain join the corners that differ along one axis, and its faces are split in two triangles.
        domain_edges = np.array(
            [
                [i_corner, i_corner | axis_bit]
                for axis_bit in (1, 2, 4)
                for i_corner in range(8)
                if not i_corner & axis_bit
            ]
        )
        domain_faces_verts_pos = domain_corners_pos[
            np.array(
                [
                    [0, 1, 3],
                    [0, 3, 2],
                    [4, 6, 7],
                    [4, 7, 5],
                    [0, 4, 5],
                    [0, 5, 1],
                    [2, 3, 7],
                    [2, 7, 6],
                    [0, 2, 6],
                    [0, 6, 4],
                    [1, 5, 7],
                    [1, 7, 3],
                ]
            )
        ]
        for geom in geoms:
            if geom.type == gs.GEOM_TYPE.PLANE:
                geom_pos, geom_quat = geoms_pos[geom.idx], geoms_quat[geom.idx]
                normal = gu.transform_by_quat(geom.data[:3], geom_quat)
                # The plane cuts the domain along the convex polygon through the points where it crosses the edges of
                # the domain, fanned out in triangles from its first vertex by their angle about the normal of the plane
                edges_verts_dist = ((domain_corners_pos - geom_pos) @ normal)[domain_edges]
                edges_verts_pos = domain_corners_pos[domain_edges]
                is_crossed = (edges_verts_dist[:, 0] < 0.0) != (edges_verts_dist[:, 1] < 0.0)
                edges_dist, edges_pos = edges_verts_dist[is_crossed], edges_verts_pos[is_crossed]
                edges_param = edges_dist[:, :1] / (edges_dist[:, :1] - edges_dist[:, 1:])
                polygon_pos = np.unique(edges_pos[:, 0] + edges_param * (edges_pos[:, 1] - edges_pos[:, 0]), axis=0)
                polygon_offsets = polygon_pos - polygon_pos.mean(axis=0)
                tangent = polygon_offsets[0] / np.linalg.norm(polygon_offsets[0])
                polygon_pos = polygon_pos[
                    np.argsort(
                        np.arctan2(polygon_offsets @ np.cross(normal, tangent), polygon_offsets @ tangent),
                        kind="stable",
                    )
                ]
                plane_tris_verts_pos = np.stack(
                    [
                        np.broadcast_to(polygon_pos[0], (len(polygon_pos) - 2, 3)),
                        polygon_pos[1:-1],
                        polygon_pos[2:],
                    ],
                    axis=1,
                )
                faces_tris_verts_pos = clip_triangles(
                    domain_faces_verts_pos, (domain_faces_verts_pos - geom_pos) @ normal
                )
                faces_tris_verts_pos = clip_triangles(
                    faces_tris_verts_pos,
                    -self.sph_solver.support_radius - (faces_tris_verts_pos - geom_pos) @ normal,
                )
                boundary_tris_verts_pos = np.concatenate([plane_tris_verts_pos, faces_tris_verts_pos])
                tri_idx, corners_bary = split_triangles(boundary_tris_verts_pos, self.sph_solver.particle_size)
                segments_corners_parts.append(
                    gu.inv_transform_by_trans_quat(corners_bary @ boundary_tris_verts_pos[tri_idx], geom_pos, geom_quat)
                )
                segments_geom_idx_parts.append(np.full(len(tri_idx), geom.idx, dtype=gs.np_int))
        rigid_segments_geom_idx = np.concatenate(segments_geom_idx_parts)
        rigid_segments_corners = np.concatenate(segments_corners_parts)
        has_rigid_sph, has_fixed_rigid_sph = len(rigid_segments_geom_idx) > 0, len(fixed_geoms_idx) > 0

        # Radon's 7-point rule on the triangle, exact up to degree 5
        sqrt_15 = math.sqrt(15.0)
        a_1, b_1 = (9.0 - 2.0 * sqrt_15) / 21.0, (6.0 + sqrt_15) / 21.0
        a_2, b_2 = (9.0 + 2.0 * sqrt_15) / 21.0, (6.0 - sqrt_15) / 21.0
        quad_points_bary = np.array(
            [
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [a_1, b_1, b_1],
                [b_1, a_1, b_1],
                [b_1, b_1, a_1],
                [a_2, b_2, b_2],
                [b_2, a_2, b_2],
                [b_2, b_2, a_2],
            ],
            dtype=gs.np_float,
        )
        quad_points_weight = np.array(
            [9.0 / 40.0, *[(155.0 + sqrt_15) / 1200.0] * 3, *[(155.0 - sqrt_15) / 1200.0] * 3], dtype=gs.np_float
        )

        self.sph_boundaries = SPHBoundaries(
            sizes=dict(
                particles=len(fem_segments_tri_idx) + len(rigid_segments_geom_idx),
                envs=self.n_envs_,
                quad_points=len(quad_points_weight),
                fem_segments=len(fem_segments_tri_idx),
                surfaces=len(fem_tris_verts_pos),
                rigid_segments=len(rigid_segments_geom_idx),
                fixed_tris=len(fixed_tris_corners),
                fixed_cells_tris=len(fixed_cells_tri_reg),
                fixed_geoms=len(fixed_geoms_idx),
                fixed_cells=len(fixed_cells_tri_start) - 1,
                fixed_sparse_cells=len(fixed_sparse_cells_grid_idx),
                rigid_links=self.rigid_solver.n_links,
                rigid_geoms=self.rigid_solver.n_geoms,
                exact_sum_slots=self.rigid_solver.n_links,
                exact_sum_bins=3,
                **hash_grid_sizes(math.prod(self.sph_solver.hash_grid_res)),
            ),
            values=dict(
                hash_grid=dict(cell_size=self.sph_solver.hash_grid_cell_size, grid_res=self.sph_solver.hash_grid_res),
                fixed_cell_size=fixed_cell_size,
                FIXED_TRI_DET_RTOL=1e-12,
                rho0=max([entity.material.rho for entity in self.sph_solver.entities]),
            ),
            # The lanes of a subgroup read the segments of one environment side by side
            layout={
                SPHBoundaries.segments.corners: (3, 1, 2, 0),
                (SPHBoundaries.segments.normal, SPHBoundaries.segments.vel): (2, 1, 0),
            },
            env_first={
                (
                    SPHBoundaries.segments.centroid,
                    SPHBoundaries.segments.area,
                    SPHBoundaries.segments.is_active,
                    SPHBoundaries.segments.extent,
                ): True,
                (
                    SPHBoundaries.hash_grid,
                    SPHBoundaries.segments_impulse,
                    SPHBoundaries.geoms_is_active,
                    SPHBoundaries.segments_is_wet,
                    SPHBoundaries.links_added_mass,
                    SPHBoundaries.near_fixed_geoms_idx,
                ): False,
            },
            unused={
                FEM_SPH: not has_fem_sph,
                RIGID_SPH: not has_rigid_sph,
                FIXED_SPH: not has_fixed_rigid_sph,
                SPHBoundaries.geoms_is_active: not (has_rigid_sph or has_fixed_rigid_sph),
            },
        )
        self.sph_boundaries.quad_points_bary.from_numpy(quad_points_bary)
        fem_tris_entity_idx = np.repeat(
            np.arange(len(self.fem_solver.entities)),
            [len(entity.surface_triangles) for entity in self.fem_solver.entities],
        )
        geoms_boundary_idx = np.array([geom.link.idx for geom in self.rigid_solver.geoms], dtype=gs.np_int)
        segments_boundary_idx = np.concatenate(
            [
                self.rigid_solver.n_links + fem_tris_entity_idx[fem_segments_tri_idx],
                geoms_boundary_idx[rigid_segments_geom_idx],
            ]
        )
        # The fixed geoms may bound the liquid alone, their segments lying apart (see 'fixed_tris_corners')
        if len(segments_boundary_idx) > 0:
            self.sph_boundaries.segments_boundary_idx.from_numpy(segments_boundary_idx.astype(gs.np_int))
        self.sph_boundaries.quad_points_weight.from_numpy(quad_points_weight)
        if has_fem_sph:
            self.sph_boundaries.fem_segments_tri_idx.from_numpy(fem_segments_tri_idx.astype(gs.np_int))
            self.sph_boundaries.fem_segments_corners_bary.from_numpy(fem_segments_corners_bary.astype(gs.np_float))
            self.sph_boundaries.fem_tris_segment_start.from_numpy(fem_tris_segment_start.astype(gs.np_int))
        if has_rigid_sph:
            self.sph_boundaries.rigid_segments_geom_idx.from_numpy(rigid_segments_geom_idx)
            self.sph_boundaries.rigid_segments_corners.from_numpy(rigid_segments_corners.astype(gs.np_float))
            # Units from 2^-40 kg up to 2^24 kg, 2^32 apart (see ExactSums)
            self.sph_boundaries.links_added_mass_sums.bins_unit.from_numpy(
                2.0 ** np.array([-40.0, -8.0, 24.0], dtype=gs.np_float)
            )
        if has_fixed_rigid_sph:
            # FIXME: quadrants#1100 - from_numpy holds as much memory as it uploads on a unified-memory GPU, so these
            # arrays, scaling with the area of the fixed geoms, go through their zero-copy view.
            for array, values in (
                (self.sph_boundaries.fixed_tris_corners, fixed_tris_corners),
                (self.sph_boundaries.fixed_tris_split, fixed_tris_split),
                (self.sph_boundaries.fixed_cells_tri_reg, fixed_cells_tri_reg),
                (self.sph_boundaries.fixed_geoms_idx, fixed_geoms_idx),
                (self.sph_boundaries.fixed_geoms_boundary_idx, geoms_boundary_idx[fixed_geoms_idx]),
                (self.sph_boundaries.fixed_geoms_grid_lower, fixed_geoms_grid_lower),
                (self.sph_boundaries.fixed_geoms_grid_res, fixed_geoms_grid_res),
                (self.sph_boundaries.fixed_geoms_extent_max, fixed_geoms_extent_max),
                (self.sph_boundaries.fixed_geoms_is_dense, fixed_geoms_is_dense),
                (self.sph_boundaries.fixed_geoms_cell_start, fixed_geoms_cell_start),
                (self.sph_boundaries.fixed_geoms_sparse_cell_offset, fixed_geoms_sparse_cell_offset),
                (self.sph_boundaries.fixed_cells_tri_start, fixed_cells_tri_start),
            ):
                qd_from_torch(array, torch.from_numpy(values))
            if len(fixed_sparse_cells_grid_idx) > 0:
                qd_from_torch(
                    self.sph_boundaries.fixed_sparse_cells_grid_idx, torch.from_numpy(fixed_sparse_cells_grid_idx)
                )
            if gs.use_zerocopy.is_supported and gs.backend == gs.metal:
                torch.mps.synchronize()
        if has_rigid_sph or has_fixed_rigid_sph:
            self.sph_boundaries.geoms_is_active.from_numpy(geoms_is_active)

        # The liquid sampled inside a coupled rigid geom or FEM entity, or closer to its surface than the half particle
        # size at which liquid rests against a wall, would start within its boundary, which pushes it out at once at any
        # speed, so it is removed. Their surfaces at rest form one triangle soup, signed by its winding number.
        # The open surfaces of the terrains and the planes bound no volume of liquid, the samplers placing the liquid
        # that rests on them at the half particle size of the removal. The environments sharing the same active geoms
        # are handled together.
        rigid_tris_is_closed = ~np.isin(
            np.repeat([geom.type for geom in geoms], [len(geom.init_faces) for geom in geoms]),
            (gs.GEOM_TYPE.TERRAIN, gs.GEOM_TYPE.PLANE),
        )
        particles_pos = qd_to_numpy(self.sph_solver.sph_state.particles.pos, transpose=True)[0]
        is_inside = np.zeros((len(particles_pos), self.n_envs_), dtype=bool)
        # The variants of a heterogeneous entity may start at other poses in the environments where they are active, so
        # each group of environments takes the poses of its first one
        geoms_pos_envs = qd_to_numpy(self.rigid_solver.dyn_state.geoms.pos, transpose=True)
        geoms_quat_envs = qd_to_numpy(self.rigid_solver.dyn_state.geoms.quat, transpose=True)
        tris_is_active, envs_tris_group = np.unique(geoms_is_active[rigid_tris_geom_idx].T, axis=0, return_inverse=True)
        for i_group, tris_is_active_group in enumerate(tris_is_active):
            i_env = np.flatnonzero(envs_tris_group.reshape(-1) == i_group)[0]
            group_tris_verts_pos_world = gu.transform_by_trans_quat(
                rigid_tris_verts_pos,
                geoms_pos_envs[i_env, rigid_tris_geom_idx, None],
                geoms_quat_envs[i_env, rigid_tris_geom_idx, None],
            )
            closed_tris_verts_pos = np.concatenate(
                [fem_tris_verts_pos, group_tris_verts_pos_world[tris_is_active_group & rigid_tris_is_closed]]
            )
            if len(closed_tris_verts_pos) == 0:
                continue
            particles_dist, *_ = igl.signed_distance(
                particles_pos.astype(np.float64),
                closed_tris_verts_pos.reshape((-1, 3)).astype(np.float64),
                np.arange(closed_tris_verts_pos.size // 3, dtype=np.int64).reshape((-1, 3)),
                sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
            )
            is_inside[:, envs_tris_group.reshape(-1) == i_group] = (
                particles_dist < 0.5 * self.sph_solver.particle_size
            )[:, None]
        for entity in self.sph_solver.entities:
            n_inside = np.count_nonzero(
                is_inside[entity.particle_start : entity.particle_start + entity.n_particles], axis=0
            ).max()
            if n_inside > 0:
                gs.logger.warning(
                    f"{n_inside} particles of the SPH entity {entity.uid} lie inside rigid geoms or FEM "
                    "entities coupled with the liquid, which displace them: they are removed, a volume of "
                    f"{n_inside * self.sph_solver.particle_volume:.3g} m^3."
                )
        if is_inside.any():
            particles_is_active = tensor_to_array(self.sph_solver.get_particles_active()) & ~is_inside.T
            self.sph_solver.set_particles_active(particles_is_active if self.n_envs > 0 else particles_is_active[0])
        return has_rigid_sph, has_fixed_rigid_sph

    def reset(self, envs_idx=None) -> None:
        # The MPM particles keep the rigid normals they saw in their state, which 'set_state' writes back before the
        # restart, so the restart leaves them as restored.
        pass

    # ------------------------------------------------------------------------------------
    # ------------------------------ PBD particles on links -------------------------------
    # ------------------------------------------------------------------------------------

    def attach_pbd_particles_to_link(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor, link_idx: int) -> None:
        """Animate some PBD particles by a rigid link, keeping their current offset to it."""
        kernel_attach_pbd_to_rigid_link(
            particles_idx,
            envs_idx,
            link_idx,
            self.pbd_solver.pbd_state,
            self.rigid_solver.dyn_state.links,
            self.legacy_coupler_state,
        )

    def detach_pbd_particles(self, particles_idx: torch.Tensor, envs_idx: torch.Tensor) -> None:
        """Detach some PBD particles from the links animating them."""
        kernel_detach_pbd_from_rigid_link(particles_idx, envs_idx, self.legacy_coupler_state)

    # ------------------------------------------------------------------------------------
    # ------------------------------ MPM particles on links -------------------------------
    # ------------------------------------------------------------------------------------

    def attach_mpm_particles_to_link(
        self, particles_mask: torch.Tensor, link_idx: int, stiffness: float, *, particles_start: int, is_two_way: bool
    ) -> None:
        """
        Pull some MPM particles toward where they stand now in the frame of a rigid link, by critically damped springs.

        The mask selects the particles of each environment, the first of its columns being the particle of index
        'particles_start'. The link takes the reaction of the springs when 'is_two_way' holds.
        """
        if not self.has_rigid_mpm_attachment:
            gs.raise_exception("Attaching MPM particles to a rigid link requires a scene holding both kinds of entity.")
        if not 0 <= link_idx < self.rigid_solver.n_links:
            gs.raise_exception(f"Link index {link_idx} is out of range [0, {self.rigid_solver.n_links}).")
        # The attachment is a configuration of the springs, which carries no gradient
        with torch.no_grad():
            link_pos = self.rigid_solver.get_links_pos(links_idx=link_idx)[..., 0, :]
            link_quat = self.rigid_solver.get_links_quat(links_idx=link_idx)[..., 0, :]
        link_pos = broadcast_tensor(link_pos, gs.tc_float, (self.n_envs_, 3)).contiguous()
        link_quat = broadcast_tensor(link_quat, gs.tc_float, (self.n_envs_, 4)).contiguous()
        kernel_attach_mpm_to_rigid_link(
            particles_start,
            link_idx,
            stiffness,
            particles_mask,
            link_pos,
            link_quat,
            self.mpm_solver.mpm_state,
            self.legacy_coupler_state,
            is_two_way,
        )

    def detach_mpm_particles(self, particles_mask: torch.Tensor, *, particles_start: int) -> None:
        """Detach some MPM particles from the rigid links they are attached to (see 'attach_mpm_particles_to_link')."""
        if self.has_rigid_mpm_attachment:
            kernel_detach_mpm_from_rigid_link(particles_start, particles_mask, self.legacy_coupler_state)

    # ------------------------------------------------------------------------------------
    # ------------------------------------ stepping --------------------------------------
    # ------------------------------------------------------------------------------------

    def preprocess(self) -> None:
        if (
            self.legacy_coupler_config.has_fem_sph
            or self.legacy_coupler_config.has_rigid_sph
            or self.legacy_coupler_config.has_fixed_rigid_sph
        ):
            if self.legacy_coupler_config.has_fixed_rigid_sph:
                kernel_select_sph_fixed_geoms(
                    self.rigid_solver.dyn_state.geoms,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.legacy_coupler_info,
                )
            kernel_place_sph_boundary_segments(
                self.fem_solver.fem_state,
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.fem_solver.fem_info,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )

        # preprocess for MPM CPIC
        if self.legacy_coupler_config.has_rigid_mpm and self.mpm_solver.enable_CPIC:
            kernel_mpm_surface_to_particle(
                self.mpm_solver.mpm_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
            )

    def couple(self) -> None:
        # MPM <-> all others
        if self.mpm_solver.is_active:
            kernel_mpm_grid_update(
                self.sim.sim_state,
                self.mpm_solver.mpm_state,
                self.sph_solver.sph_state,
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.mpm_solver.mpm_info,
                self.sph_solver.sph_info,
                self.pbd_solver.pbd_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
                self.legacy_coupler_info,
                self.mpm_solver.mpm_config,
                self.legacy_coupler_config,
                self.mpm_solver.force_fields,
                is_backward=False,
            )

        # SPH <-> FEM and Rigid, ahead of the FEM vertices taking their share
        if (
            self.legacy_coupler_config.has_fem_sph
            or self.legacy_coupler_config.has_rigid_sph
            or self.legacy_coupler_config.has_fixed_rigid_sph
        ):
            kernel_sph_boundaries_impulse(
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.dyn_info.links,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )

        # PBD <-> Rigid
        if self.legacy_coupler_config.has_rigid_pbd:
            kernel_pbd_rigid_collide(
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.pbd_solver.pbd_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
            )

            # 1-way: animate particles by links, over the substep interval and no faster than the clamp allows.
            kernel_pbd_rigid_solve_animate_particles_by_link(
                self.pbd_solver.pbd_state,
                self.rigid_solver.dyn_state.links,
                self.legacy_coupler_state,
                self.legacy_coupler_info,
            )

        if self.fem_solver.is_active:
            kernel_fem_surface_force(
                self.fem_solver.fem_state,
                self.mpm_solver.mpm_state,
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.rigid_solver.dyn_state.links,
                self.sph_boundaries,
                self.fem_solver.fem_info,
                self.mpm_solver.mpm_info,
                self.sph_solver.sph_info,
                self.rigid_solver.dyn_info.geoms,
                self.rigid_solver.rigid_info,
                self.rigid_solver.collider.sdf.sdf_info,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )

    def postprocess(self) -> None:
        # MPM <-> Rigid, through the springs of the particles attached to links, once the solvers stepped
        if self.has_rigid_mpm_attachment:
            kernel_apply_mpm_link_attachment_reactions(
                self.mpm_solver.mpm_state,
                self.rigid_solver.dyn_state.links,
                self.legacy_coupler_state,
                self.mpm_solver.mpm_info,
                self.mpm_solver.mpm_config,
                is_backward=False,
                errno=self.mpm_solver.data_manager.errno,
            )
            kernel_apply_mpm_link_attachments(
                self.mpm_solver.mpm_state,
                self.rigid_solver.dyn_state.links,
                self.legacy_coupler_state,
                self.mpm_solver.mpm_info,
                self.mpm_solver.data_manager.errno,
            )

    @property
    def is_differentiable(self) -> bool:
        """
        Whether the coupler supports a scene with `requires_grad` (see 'Solver.is_differentiable').

        The couplings of the FEM solver with the rigid, MPM and SPH solvers carry no gradient: they overwrite the
        velocity of the surface vertices of the FEM entities in place, which the reverse pass cannot undo.
        """
        return not (
            self.legacy_coupler_config.has_rigid_fem
            or self.legacy_coupler_config.has_fem_mpm
            or self.legacy_coupler_config.has_fem_sph
        )


# ------------------------------------------------------------------------------------
# ------------------------------------- kernels --------------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(fastcache=True)
def kernel_reset_mpm_rigid_normal(envs_idx: qd.types.ndarray(), mpm_state: MPMState):
    for i_p, i_b_ in qd.ndrange(
        mpm_state.particles_cpic.rigid_normal.shape[0],
        envs_idx.shape[0],
        axes=qd.static(eoa(mpm_state.particles_cpic.rigid_normal)),
    ):
        i_b = envs_idx[i_b_]
        for i_g in range(mpm_state.particles_cpic.rigid_normal.shape[1]):
            mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.func
def func_rigid_geom_influence(
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    skip_weak_normal: qd.template(),
):
    """
    Return the signed distance of a point to a rigid geom, the influence of the geom there, and its normal there.

    With `skip_weak_normal`, the normal is left zero where the influence is too weak to matter (see
    'LegacyCouplerInfo'), which spares its evaluation.
    """
    sd = sdf.func_world(i_g, i_b, pos_world, geoms_state, geoms_info, sdf_info)

    # bigger coup_softness implies that the coupling influence extends further away from the object.
    softness = qd.max(legacy_coupler_info.SOFTNESS_MIN[None], geoms_info.coup_softness[i_g])
    influence = qd.min(qd.exp(-sd / softness), 1)

    normal_rigid = qd.Vector.zero(gs.qd_float, 3)
    is_normal_needed = True
    if qd.static(skip_weak_normal):
        is_normal_needed = influence > legacy_coupler_info.INFLUENCE_MIN[None]
    if is_normal_needed:
        normal_rigid = sdf.func_normal_world(i_g, i_b, pos_world, geoms_state, geoms_info, rigid_info, sdf_info)
    return sd, influence, normal_rigid


@qd.func
def func_point_vel_after_collisions_with_rigid_geoms(
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    mpm_state: MPMState,
    geoms_state: GeomsState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
):
    """
    Return the velocity of a cell of the MPM grid of the given mass once it collided with every rigid geom that couples.

    The momentum change of each collision pushes the link of the geom (see func_add_external_wrench), exactly with
    `is_deterministic` (see MPMConfig), except in the variant autodiff reverses (`is_backward`).
    """
    for i_g in range(geoms_info.needs_coup.shape[0]):
        if geoms_info.needs_coup[i_g]:
            _, influence, normal_rigid = func_rigid_geom_influence(
                i_g,
                i_b,
                pos_world,
                geoms_state,
                geoms_info,
                rigid_info,
                sdf_info,
                legacy_coupler_info,
                skip_weak_normal=True,
            )
            if influence > legacy_coupler_info.INFLUENCE_MIN[None]:
                vel, force, is_colliding = func_point_vel_after_two_way_collision_with_rigid_geom(
                    i_g, i_b, pos_world, vel, mass, normal_rigid, influence, links_state, geoms_info, rigid_info
                )
                if is_colliding:
                    func_add_external_wrench(
                        geoms_info.link_idx[i_g],
                        i_b,
                        pos_world,
                        force,
                        torque=qd.Vector.zero(gs.qd_float, 3),
                        links_state=links_state,
                        is_exact=mpm_config.is_deterministic and not is_backward,
                    )
    return vel


@qd.func
def func_mpm_cell_vel_after_exchange_with_particles(
    i_b: int,
    pos: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    particles_is_moved: qd.Tensor,
    particles: ParticlesState,
    hash_grid: SpatialHashGrid,
    particles_info: ParticlesInfo,
    half_size: float,
    n_cells: int,
):
    """
    Return the velocity of a cell of the MPM grid once it exchanged momentum with the particles of a solver it holds.

    The cell takes the mean velocity of the sorted particles within a cube of half side `half_size` around its position
    `pos`, and those that `particles_is_moved` selects take the opposite momentum (see 'func_add_particles_momentum').
    A cell holding no particle keeps its velocity.
    """
    particles_vel_mean, n_particles = func_get_particles_mean_vel(i_b, pos, particles, hash_grid, half_size, n_cells)
    if n_particles > 0:
        dmv = mass * (vel - particles_vel_mean)
        func_add_particles_momentum(
            i_b, pos, dmv, particles_is_moved, particles, hash_grid, particles_info, half_size, n_cells
        )
        vel = particles_vel_mean
    return vel


@reversed_with(is_backward=True)
@qd.kernel
def kernel_mpm_grid_update(
    sim_state: SimulatorState,
    mpm_state: MPMState,
    sph_state: SPHState,
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    mpm_info: MPMInfo,
    sph_info: SPHInfo,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    mpm_config: qd.template(),
    legacy_coupler_config: qd.template(),
    force_fields: qd.template(),
    is_backward: qd.template(),
):
    """
    Update the velocity of the cells of the MPM grid, which the other solvers exchange momentum with.

    The reactions of the rigid geoms add exactly to the coupling forces of their links with `is_deterministic` (see
    MPMConfig), except in the variant autodiff reverses (`is_backward`).
    """
    for i_x, i_y, i_z, i_b in qd.ndrange(*mpm_state.grid.mass.shape):
        mass_cell = mpm_state.grid.mass[i_x, i_y, i_z, i_b]
        if mass_cell > rigid_info.EPS[None]:
            #################### MPM grid update ####################
            # Momentum to velocity, then gravity
            vel_mpm = (1 / mass_cell) * mpm_state.grid.momentum[i_x, i_y, i_z, i_b]
            vel_mpm += mpm_info.substep_dt[None] * mpm_info.gravity[i_b]

            pos = (qd.Vector([i_x, i_y, i_z]) + mpm_info.grid_offset[None]) * mpm_info.dx[None]
            mass_mpm = mass_cell / mpm_info.particle_volume_scale[None]

            # External force fields, each one integrated on its own
            for i_ff in qd.static(range(len(force_fields.fields))):
                acc = force_fields.fields[i_ff].func_get_acc(pos, vel_mpm, sim_state.t[i_b], -1)
                vel_mpm += acc * mpm_info.substep_dt[None]

            #################### MPM <-> Rigid ####################
            if qd.static(legacy_coupler_config.has_rigid_mpm):
                vel_mpm = func_point_vel_after_collisions_with_rigid_geoms(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    mpm_state,
                    geoms_state,
                    links_state,
                    mpm_info,
                    geoms_info,
                    rigid_info,
                    sdf_info,
                    legacy_coupler_info,
                    mpm_config,
                    is_backward,
                )

            #################### MPM <-> SPH, PBD ####################
            # Of the PBD particles, the free ones alone take momentum
            half_size = 0.5 * mpm_info.dx[None]
            if qd.static(legacy_coupler_config.has_mpm_sph):
                vel_mpm = func_mpm_cell_vel_after_exchange_with_particles(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    sph_state.particles_reordered.is_active,
                    sph_state.particles_reordered,
                    sph_state.hash_grid,
                    sph_info.particles,
                    half_size,
                    legacy_coupler_info.mpm_sph_stencil_size[None],
                )
            if qd.static(legacy_coupler_config.has_mpm_pbd):
                vel_mpm = func_mpm_cell_vel_after_exchange_with_particles(
                    i_b,
                    pos,
                    vel_mpm,
                    mass_mpm,
                    pbd_state.particles_reordered.is_free,
                    pbd_state.particles_reordered,
                    pbd_state.hash_grid,
                    pbd_info.particles,
                    half_size,
                    legacy_coupler_info.mpm_pbd_stencil_size[None],
                )

            #################### MPM boundary ####################
            _, vel_mpm = func_impose_cube_boundary(pos, vel_mpm, mpm_info.boundary)
            mpm_state.grid.vel_out[i_x, i_y, i_z, i_b] = vel_mpm


@qd.kernel(fastcache=True)
def kernel_mpm_surface_to_particle(
    mpm_state: MPMState,
    geoms_state: GeomsState,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Update the normal of the rigid geoms each active MPM particle sees, as long as it stays on the same side."""
    for i_p, i_b in qd.ndrange(
        *mpm_state.particles.pos.shape, axes=qd.static(eoa(mpm_state.particles_cpic.rigid_normal))
    ):
        if mpm_state.particles.is_active[i_p, i_b]:
            for i_g in range(mpm_state.particles_cpic.rigid_normal.shape[1]):
                if geoms_info.needs_coup[i_g]:
                    sdf_normal = sdf.func_normal_world(
                        i_g,
                        i_b,
                        mpm_state.particles.pos[i_p, i_b],
                        geoms_state,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                    )
                    # The normal is updated as long as the particle stays on the same side of the geom
                    if sdf_normal.dot(mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b]) >= 0:
                        mpm_state.particles_cpic.rigid_normal[i_p, i_g, i_b] = sdf_normal


@qd.kernel(fastcache=True)
def kernel_fem_surface_force(
    fem_state: FEMState,
    mpm_state: MPMState,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    mpm_info: MPMInfo,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Update the velocity of the surface vertices of the FEM entities by their collisions with the other solvers."""
    # TODO: all collisions are on vertices instead of surface and edge
    # Each surface vertex applies the couplings of its incident triangles in increasing triangle index, which
    # reproduces a serial sweep over the triangles without a write race on the vertices they share.
    for i_v_, i_b in qd.ndrange(
        fem_info.surface_vertices_idx.shape[0],
        fem_state.vertices.pos.shape[1],
        axes=qd.static(eoa(fem_state.vertices.vel)),
    ):
        i_v = fem_info.surface_vertices_idx[i_v_]
        pos = fem_state.vertices.pos[i_v, i_b]
        vel_fem_sv = fem_state.vertices.vel_next[i_v, i_b]
        i_f_start = fem_info.surface_vertices_tris_start[i_v_]
        n_tris = fem_info.surface_vertices_tris_start[i_v_ + 1] - i_f_start

        # FEM <-> Rigid
        # NOTE: collision only on surface vertices
        if qd.static(legacy_coupler_config.has_rigid_fem):
            # The influence, normal and velocity of a rigid geom at the vertex are the same for all its incident
            # triangles, so they are evaluated once, and the momentum the vertex transfers is applied once.
            for i_g in range(geoms_info.needs_coup.shape[0]):
                if geoms_info.needs_coup[i_g]:
                    _, influence, normal_rigid = func_rigid_geom_influence(
                        i_g,
                        i_b,
                        pos,
                        geoms_state,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                        legacy_coupler_info,
                        skip_weak_normal=True,
                    )
                    if influence > legacy_coupler_info.INFLUENCE_MIN[None]:
                        vel_rigid = func_vel_at_point(geoms_info.link_idx[i_g], i_b, pos, links_state)
                        dmv = qd.Vector.zero(gs.qd_float, 3)
                        is_colliding_any = False
                        for i_f_ in range(n_tris):
                            mass = (
                                fem_info.surface_vertices_tris_mass_scaled[i_f_start + i_f_] / fem_info.vol_scale[None]
                            )
                            vel_bounced, is_colliding = func_point_vel_after_collision_with_rigid_geom(
                                i_g, vel_fem_sv, vel_rigid, normal_rigid, influence, geoms_info, rigid_info
                            )
                            if is_colliding:
                                # assume element mass uniformly distributed to vertices
                                dmv = dmv + (mass / 3.0) * (vel_bounced - vel_fem_sv)
                                is_colliding_any = True
                            vel_fem_sv = vel_bounced
                        if is_colliding_any:
                            func_add_external_wrench(
                                geoms_info.link_idx[i_g],
                                i_b,
                                pos,
                                force=-dmv / rigid_info.substep_dt[None],
                                torque=qd.Vector.zero(gs.qd_float, 3),
                                links_state=links_state,
                                is_exact=False,
                            )

        if qd.static(legacy_coupler_config.has_fem_mpm):
            for i_f_ in range(n_tris):
                i_f = fem_info.surface_vertices_tris_idx[i_f_start + i_f_]
                mass = fem_info.surface_vertices_tris_mass_scaled[i_f_start + i_f_] / fem_info.vol_scale[None]

                tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
                surface_normal = triangle_face_normal(
                    fem_state.vertices.pos[tri2v_idx[0], i_b],
                    fem_state.vertices.pos[tri2v_idx[1], i_b],
                    fem_state.vertices.pos[tri2v_idx[2], i_b],
                    rigid_info.EPS[None],
                )

                # FEM <-> MPM (interact with MPM grid instead of particles)
                # NOTE: not doing this in kernel_mpm_grid_update otherwise we need to search for fem surface for each
                #       particles however, this function is called after mpm boundary conditions.
                if qd.static(legacy_coupler_config.has_fem_mpm):
                    mass_fem_sv = mass / 4.0  # assume element mass uniformly distributed

                    # Following the transfer of the MPM particles to the grid
                    vel_mpm = qd.Vector.zero(gs.qd_float, 3)
                    mass_mpm = gs.qd_float(0.0)
                    mpm_base, _, mpm_w = func_quadratic_bspline_stencil(pos, mpm_info)
                    vel_fem_sv_coupled = vel_fem_sv
                    grid_shape = mpm_state.grid.mass.shape
                    grid_res = qd.Vector([grid_shape[0], grid_shape[1], grid_shape[2]])
                    dx = mpm_info.dx[None]
                    for mpm_offset in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                        cell = mpm_base - mpm_info.grid_offset[None] + mpm_offset
                        # A vertex outside the domain of the grid exchanges nothing with the cells the grid lacks
                        is_cell_in_grid = (cell >= 0).all() and (cell < grid_res).all()
                        mpm_grid_mass = gs.qd_float(0.0)
                        if is_cell_in_grid:
                            mpm_grid_mass = (
                                mpm_state.grid.mass[cell[0], cell[1], cell[2], i_b]
                                / mpm_info.particle_volume_scale[None]
                            )

                        mpm_weight = gs.qd_float(1.0)
                        for i in qd.static(range(3)):
                            mpm_weight *= mpm_w[mpm_offset[i], i]

                        # FEM -> MPM, within one cell of the surface
                        mpm_grid_pos = (cell + mpm_info.grid_offset[None]) * dx
                        sd = (mpm_grid_pos - pos).dot(surface_normal)
                        if is_cell_in_grid and sd <= dx:
                            vel_out = mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b]
                            mass_mpm_at_cell = mpm_weight * mpm_grid_mass
                            vel_mpm += mpm_weight * vel_out
                            mass_mpm += mass_mpm_at_cell

                            if mass_mpm_at_cell > rigid_info.EPS[None]:
                                # The full mass of the cell, whereas mass_mpm_at_cell carries the weight of the vertex
                                dvel_mpm_at_cell = (vel_fem_sv * mpm_weight - vel_out) * (mpm_grid_mass / mass_fem_sv)
                                qd.atomic_add(mpm_state.grid.vel_out[cell[0], cell[1], cell[2], i_b], dvel_mpm_at_cell)
                                vel_fem_sv_coupled -= dvel_mpm_at_cell * mass_mpm_at_cell / mass_fem_sv

                    # MPM -> FEM
                    if mass_mpm > rigid_info.EPS[None]:
                        vel_fem_sv = vel_fem_sv_coupled

        # FEM <-> SPH, the vertex taking the impulses of the segments of its triangles by the barycentric weight of their
        # centroids
        if qd.static(legacy_coupler_config.has_fem_sph):
            for i_f_ in range(n_tris):
                i_f = fem_info.surface_vertices_tris_idx[i_f_start + i_f_]
                tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
                for i_corner in qd.static(range(3)):
                    if tri2v_idx[i_corner] == i_v:
                        for i_sg in range(
                            sph_boundaries.fem_tris_segment_start[i_f], sph_boundaries.fem_tris_segment_start[i_f + 1]
                        ):
                            corners_bary = sph_boundaries.fem_segments_corners_bary[i_sg]
                            centroid_bary = (
                                corners_bary[0, i_corner] + corners_bary[1, i_corner] + corners_bary[2, i_corner]
                            ) / 3.0
                            vel_fem_sv = (
                                vel_fem_sv
                                + centroid_bary
                                * sph_boundaries.segments_impulse[i_sg, i_b]
                                * fem_info.vertices.mass_inv[i_v]
                            )

        fem_state.vertices.vel_next[i_v, i_b] = vel_fem_sv


@qd.func
def func_pbd_collide_with_rigid_geom(
    i_p_: int,
    i_g: int,
    i_b: int,
    pos_world: qd.types.vector(3),
    vel: qd.types.vector(3),
    mass: float,
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """
    Push a sorted particle penetrating a rigid geom back to its surface, and apply the reaction to the geom.

    The particle takes the velocity of its displacement over the substep, friction left out.
    """
    sd = sdf.func_world(i_g, i_b, pos_world, geoms_state, geoms_info, sdf_info)
    contact_normal = sdf.func_normal_world(i_g, i_b, pos_world, geoms_state, geoms_info, rigid_info, sdf_info)
    pos_proj = pos_world
    vel_proj = vel
    particle_radius = pbd_info.particle_size[None] / 2
    if sd < particle_radius:
        pos_proj = pos_world + contact_normal * (particle_radius - sd)
        vel_proj = (pos_proj - pbd_state.particles_reordered.pos_prev[i_p_, i_b]) / pbd_info.substep_dt[None]

        dmv = mass * (vel_proj - vel)
        force = -dmv / rigid_info.substep_dt[None]
        func_add_external_wrench(
            geoms_info.link_idx[i_g],
            i_b,
            pos_world,
            force,
            torque=qd.Vector.zero(gs.qd_float, 3),
            links_state=links_state,
            is_exact=False,
        )

    return pos_proj, vel_proj


@qd.kernel(fastcache=True)
def kernel_pbd_rigid_collide(
    pbd_state: PBDState,
    geoms_state: GeomsState,
    links_state: LinksState,
    pbd_info: PBDInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Collide the sorted active PBD particles with the rigid geoms that couple."""
    for i_p_, i_b in qd.ndrange(
        *pbd_state.particles_reordered.pos.shape, axes=qd.static(eoa(pbd_state.particles_reordered.pos))
    ):
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
            # A particle fixed in place or to a link collides as a free one, which is physically implausible
            for i_g in range(geoms_info.needs_coup.shape[0]):
                if geoms_info.needs_coup[i_g]:
                    pos, vel = func_pbd_collide_with_rigid_geom(
                        i_p_,
                        i_g,
                        i_b,
                        pbd_state.particles_reordered.pos[i_p_, i_b],
                        pbd_state.particles_reordered.vel[i_p_, i_b],
                        pbd_info.particles.mass[i_p],
                        pbd_state,
                        geoms_state,
                        links_state,
                        pbd_info,
                        geoms_info,
                        rigid_info,
                        sdf_info,
                    )
                    pbd_state.particles_reordered.pos[i_p_, i_b] = pos
                    pbd_state.particles_reordered.vel[i_p_, i_b] = vel


@qd.kernel(fastcache=True)
def kernel_attach_pbd_to_rigid_link(
    particles_idx: qd.types.ndarray(),
    envs_idx: qd.types.ndarray(),
    i_l: int,
    pbd_state: PBDState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
):
    """Set some particles in some environments to be animated by a link, keeping their current offset to it."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1], envs_idx.shape[0], axes=qd.static(eoa(pbd_state.particles.is_free))
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        local_pos = qd_inv_transform_by_trans_quat(
            pbd_state.particles.pos[i_p, i_b], links_state.pos[i_l, i_b], links_state.quat[i_l, i_b]
        )
        pbd_state.particles.is_free[i_p, i_b] = False
        legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b] = i_l
        legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b] = local_pos


@qd.kernel(fastcache=True)
def kernel_detach_pbd_from_rigid_link(
    particles_idx: qd.types.ndarray(), envs_idx: qd.types.ndarray(), legacy_coupler_state: LegacyCouplerState
):
    """Detach some particles from the links animating them."""
    for i_p_, i_b_ in qd.ndrange(
        particles_idx.shape[1],
        envs_idx.shape[0],
        axes=qd.static(eoa(legacy_coupler_state.pbd_particles_attach_link_idx)),
    ):
        i_p = particles_idx[i_b_, i_p_]
        i_b = envs_idx[i_b_]
        legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b] = -1
        legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.kernel(fastcache=True)
def kernel_attach_mpm_to_rigid_link(
    particles_start: int,
    i_l: int,
    stiffness: float,
    particles_mask: qd.types.ndarray(),
    link_pos: qd.types.ndarray(),
    link_quat: qd.types.ndarray(),
    mpm_state: MPMState,
    legacy_coupler_state: LegacyCouplerState,
    is_two_way: bool,
):
    """Attach the MPM particles a mask selects to a link, pulled toward where they are now, in the frame of the link."""
    for i_p_, i_b in qd.ndrange(
        particles_mask.shape[1],
        particles_mask.shape[0],
        axes=qd.static(eoa(legacy_coupler_state.mpm_particles_attach_link_idx)),
    ):
        if particles_mask[i_b, i_p_]:
            i_p = i_p_ + particles_start
            if legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b] < 0:
                qd.atomic_add(legacy_coupler_state.n_mpm_particles_attached[i_b], 1)
            l_pos = qd.Vector([link_pos[i_b, 0], link_pos[i_b, 1], link_pos[i_b, 2]], dt=gs.qd_float)
            l_quat = qd.Vector(
                [link_quat[i_b, 0], link_quat[i_b, 1], link_quat[i_b, 2], link_quat[i_b, 3]], dt=gs.qd_float
            )
            legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b] = i_l
            legacy_coupler_state.mpm_particles_attach_local_pos[i_p, i_b] = qd_inv_transform_by_trans_quat(
                mpm_state.particles.pos[i_p, i_b], l_pos, l_quat
            )
            legacy_coupler_state.mpm_particles_attach_stiffness[i_p, i_b] = stiffness
            legacy_coupler_state.mpm_particles_is_two_way_attached[i_p, i_b] = is_two_way


@qd.kernel(fastcache=True)
def kernel_detach_mpm_from_rigid_link(
    particles_start: int, particles_mask: qd.types.ndarray(), legacy_coupler_state: LegacyCouplerState
):
    """Detach the MPM particles a mask selects from the links they are attached to."""
    for i_p_, i_b in qd.ndrange(
        particles_mask.shape[1],
        particles_mask.shape[0],
        axes=qd.static(eoa(legacy_coupler_state.mpm_particles_attach_link_idx)),
    ):
        i_p = i_p_ + particles_start
        if particles_mask[i_b, i_p_] and legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b] >= 0:
            legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b] = -1
            qd.atomic_add(legacy_coupler_state.n_mpm_particles_attached[i_b], -1)


@qd.func
def func_mpm_link_attachment_dvel(
    i_p: int,
    i_b: int,
    i_l: int,
    mpm_state: MPMState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
    mpm_info: MPMInfo,
):
    """Return the velocity change an attached MPM particle gets from its spring in a substep, its mass and target."""
    target_pos = qd_transform_by_trans_quat(
        legacy_coupler_state.mpm_particles_attach_local_pos[i_p, i_b],
        links_state.pos[i_l, i_b],
        links_state.quat[i_l, i_b],
    )
    target_vel = links_state.cd_vel[i_l, i_b] + links_state.cd_ang[i_l, i_b].cross(
        target_pos - links_state.root_COM[i_l, i_b]
    )

    # The spring is integrated by backward Euler on the offset to the target, the offset moving with the relative
    # velocity it gives, which keeps it stable whatever its stiffness. The rigid solver has already stepped and the MPM
    # solver has already advected the particle, so both offset and relative velocity are taken at the end of the
    # substep: m (v' - v) = -dt (k (x - x_t + dt (v' - v_t)) + c (v' - v_t)).
    stiffness = legacy_coupler_state.mpm_particles_attach_stiffness[i_p, i_b]
    mass_real = mpm_info.particles.mass[i_p] / mpm_info.particle_volume_scale[None]
    damping = 2.0 * qd.math.sqrt(stiffness * mass_real)
    dt = mpm_info.substep_dt[None]
    dt_damping_stiffness = dt * damping + dt**2 * stiffness
    vel_error = mpm_state.particles.vel[i_p, i_b] - target_vel
    pos_error = mpm_state.particles.pos[i_p, i_b] - target_pos
    dvel = -(dt_damping_stiffness * vel_error + dt * stiffness * pos_error) / (mass_real + dt_damping_stiffness)
    return dvel, mass_real, target_pos


@reversed_with(is_backward=True)
@qd.kernel(fastcache=True)
def kernel_apply_mpm_link_attachment_reactions(
    mpm_state: MPMState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
    mpm_info: MPMInfo,
    mpm_config: qd.template(),
    is_backward: qd.template(),
    errno: qd.Tensor,
):
    """
    Apply to the links the reaction of the springs pulling the MPM particles attached to them, before the springs pull.

    The reaction reads the velocities the springs then change, so it runs as a launch of its own: the backward pass
    reverses a launch at the values it left (see LaunchRecorder), and the moment of the reaction depends on the value of
    the force. A link gets the forces exactly with `is_deterministic` (see func_add_external_wrench), except in the
    variant autodiff reverses (`is_backward`).
    """
    for i_p, i_b in qd.ndrange(
        *mpm_state.particles.pos.shape, axes=qd.static(eoa(legacy_coupler_state.mpm_particles_attach_link_idx))
    ):
        # The threads of an environment holding no attached particle exit on its count, so that a scene attaching none
        # reads no attachment of its particles
        if legacy_coupler_state.n_mpm_particles_attached[i_b] > 0:
            # A particle that its entity holds inactive in the environment weighs on no link, and an environment whose
            # MPM state is flagged stays as it was (see kernel_copy_next_to_state)
            i_l = legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b]
            if (
                i_l >= 0
                and legacy_coupler_state.mpm_particles_is_two_way_attached[i_p, i_b]
                and mpm_state.particles.is_active[i_p, i_b]
                and errno[i_b] == 0
            ):
                dvel, mass_real, target_pos = func_mpm_link_attachment_dvel(
                    i_p, i_b, i_l, mpm_state, links_state, legacy_coupler_state, mpm_info
                )
                # The spring pulls the link at the point the particle is attached to
                func_add_external_wrench(
                    i_l,
                    i_b,
                    target_pos,
                    force=-mass_real * dvel / mpm_info.substep_dt[None],
                    torque=qd.Vector.zero(gs.qd_float, 3),
                    links_state=links_state,
                    is_exact=mpm_config.is_deterministic and not is_backward,
                )


@qd.kernel(fastcache=True)
def kernel_apply_mpm_link_attachments(
    mpm_state: MPMState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
    mpm_info: MPMInfo,
    errno: qd.Tensor,
):
    """Pull the MPM particles attached to links toward their target with a critically damped spring."""
    for i_p, i_b in qd.ndrange(
        *mpm_state.particles.pos.shape, axes=qd.static(eoa(legacy_coupler_state.mpm_particles_attach_link_idx))
    ):
        # See 'kernel_apply_mpm_link_attachment_reactions'
        if legacy_coupler_state.n_mpm_particles_attached[i_b] > 0:
            # A particle that its entity holds inactive in the environment stays as it was, as it does in the MPM solver
            i_l = legacy_coupler_state.mpm_particles_attach_link_idx[i_p, i_b]
            if i_l >= 0 and mpm_state.particles.is_active[i_p, i_b] and errno[i_b] == 0:
                dvel, mass_real, target_pos = func_mpm_link_attachment_dvel(
                    i_p, i_b, i_l, mpm_state, links_state, legacy_coupler_state, mpm_info
                )
                # An accumulation, whose reverse is exact at the velocity it left since the change is linear in it
                qd.atomic_add(mpm_state.particles.vel[i_p, i_b], dvel)


@qd.kernel(fastcache=True)
def kernel_pbd_rigid_solve_animate_particles_by_link(
    pbd_state: PBDState,
    links_state: LinksState,
    legacy_coupler_state: LegacyCouplerState,
    legacy_coupler_info: LegacyCouplerInfo,
):
    """
    Give every particle animated by a link the velocity that brings it to its target on the link.

    The target moves with the link, whose velocity the particle takes, plus the velocity correcting its position over
    the substep, at an inverse time step clamped to avoid large jerks. It runs after both the rigid and the PBD solvers
    updated, so the correction lags one substep behind.
    """
    for i_p_, i_b in qd.ndrange(*pbd_state.particles.pos.shape, axes=qd.static(eoa(pbd_state.particles.pos))):
        i_p = pbd_state.hash_grid.particles_idx[i_p_, i_b]
        i_l = -1
        if pbd_state.particles_reordered.is_active[i_p_, i_b]:
            i_l = legacy_coupler_state.pbd_particles_attach_link_idx[i_p, i_b]
        if i_l >= 0:
            target_world_pos = qd_transform_by_trans_quat(
                legacy_coupler_state.pbd_particles_attach_local_pos[i_p, i_b],
                links_state.pos[i_l, i_b],
                links_state.quat[i_l, i_b],
            )
            link_com_in_world = links_state.root_COM[i_l, i_b] + links_state.inertial_pos[i_l, i_b]
            world_arm = target_world_pos - link_com_in_world
            target_world_vel = links_state.cd_vel[i_l, i_b] + links_state.cd_ang[i_l, i_b].cross(world_arm)

            pos_correction = target_world_pos - pbd_state.particles_reordered.pos[i_p_, i_b]
            corrective_vel = pos_correction * legacy_coupler_info.animate_inv_dt[None]
            pbd_state.particles_reordered.vel[i_p_, i_b] = corrective_vel + target_world_vel


@qd.func
def func_boundary_source_cells(
    i_src: int,
    i_b: int,
    pos: qd.types.vector(3),
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    support_radius: float,
    legacy_coupler_config: qd.template(),
    eps: float,
):
    """
    Return the frame of a source of boundary segments, a point in it, the first cell and number of cells along each
    axis of the source within the reach of the point, the lower corner of the first cell in the frame of the source,
    the size of the cells and the reach beyond which a cell holds no segment within the reach of the point.

    Source 0 is the hash grid of the segments placed in the world frame every substep, and source 1 + k the grid of the
    k-th fixed geom near the domain in the environment in its own frame (see 'fixed_tris_corners' and
    'near_fixed_geoms_idx'), which a point reaches where it lies within the support radius plus the largest extent of
    its segments from the cells of the grid.
    """
    pos_src = pos
    rot = qd.Matrix.identity(gs.qd_float, 3)
    cell_start = qd.Vector.zero(gs.qd_int, 3)
    n_cells = qd.Vector.zero(gs.qd_int, 3)
    cell_origin = qd.Vector.zero(gs.qd_float, 3)
    cell_size = gs.qd_float(0.0)
    reach = gs.qd_float(0.0)
    if i_src == 0:
        # The segments overlapping the support radius of the point have their centroid within it plus their extent
        reach = support_radius + sph_boundaries.segments_extent_max[i_b]
        cell_lo = func_hash_pos_to_cell(pos - reach, sph_boundaries.hash_grid)
        cell_hi = func_hash_pos_to_cell(pos + reach, sph_boundaries.hash_grid) + 1
        cell_start = func_hash_wrap_cell(cell_lo, sph_boundaries.hash_grid)
        n_cells = qd.min(cell_hi - cell_lo, sph_boundaries.hash_grid.grid_res[None])
        cell_size = sph_boundaries.hash_grid.cell_size[None]
        cell_origin = cell_lo * cell_size
        # A grid narrower than the box around the point folds several of its cells onto one, which then stands for all
        # of them and is always visited
        if (cell_hi - cell_lo > n_cells).any():
            reach = qd.math.inf
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
            i_g = sph_boundaries.fixed_geoms_idx[i_fg]
            if sph_boundaries.geoms_is_active[i_g, i_b]:
                geom_quat = geoms_state.quat[i_g, i_b]
                pos_src = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], geom_quat)
                rot = qd_quat_to_R(geom_quat, eps)
                reach = support_radius + sph_boundaries.fixed_geoms_extent_max[i_fg]
                cell_size = sph_boundaries.fixed_cell_size[None]
                grid_lower = sph_boundaries.fixed_geoms_grid_lower[i_fg]
                cell_lo = qd.max(qd.floor((pos_src - reach - grid_lower) / cell_size, gs.qd_int), 0)
                cell_hi = qd.min(
                    qd.floor((pos_src + reach - grid_lower) / cell_size, gs.qd_int) + 1,
                    sph_boundaries.fixed_geoms_grid_res[i_fg],
                )
                cell_start = cell_lo
                n_cells = qd.max(cell_hi - cell_lo, 0)
                cell_origin = grid_lower + cell_lo * cell_size
    return pos_src, rot, cell_start, n_cells, cell_origin, cell_size, reach


@qd.func
def func_boundary_source_cell(
    i_src: int,
    i_b: int,
    cell: qd.types.vector(3, qd.i32),
    sph_boundaries: SPHBoundaries,
    legacy_coupler_config: qd.template(),
):
    """
    Return the first sorted index and the number of the items of a cell of a source of boundary segments.

    The cell of a fixed geom is found at its index in the grid of a dense geom, and by bisection over the indices in
    its grid of the cells holding triangles otherwise. The items of the hash grid of the world frame are segments,
    those of a fixed geom triangles (see func_boundary_source_window).
    """
    i_item_start = 0
    n_items = 0
    if i_src == 0:
        i_slot = func_hash_cell_to_slot(cell, sph_boundaries.hash_grid)
        i_item_start = sph_boundaries.hash_grid.slots_particle_start[i_slot, i_b]
        n_items = sph_boundaries.hash_grid.slots_n_particles[i_slot, i_b]
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
            grid_res = sph_boundaries.fixed_geoms_grid_res[i_fg]
            i_cell_ = (cell[0] * grid_res[1] + cell[1]) * grid_res[2] + cell[2]
            i_cell = sph_boundaries.fixed_geoms_cell_start[i_fg] + i_cell_
            is_found = True
            if not sph_boundaries.fixed_geoms_is_dense[i_fg]:
                i_cell_lo = sph_boundaries.fixed_geoms_cell_start[i_fg]
                i_cell_end = sph_boundaries.fixed_geoms_cell_start[i_fg + 1]
                i_cell_hi = i_cell_end
                sparse_offset = sph_boundaries.fixed_geoms_sparse_cell_offset[i_fg]
                # 31 halvings cover any number of cells an index holds
                for _ in range(31):
                    if i_cell_lo < i_cell_hi:
                        i_cell_mid = (i_cell_lo + i_cell_hi) // 2
                        if sph_boundaries.fixed_sparse_cells_grid_idx[i_cell_mid + sparse_offset] < i_cell_:
                            i_cell_lo = i_cell_mid + 1
                        else:
                            i_cell_hi = i_cell_mid
                i_cell = i_cell_lo
                is_found = False
                if i_cell_lo < i_cell_end:
                    is_found = sph_boundaries.fixed_sparse_cells_grid_idx[i_cell_lo + sparse_offset] == i_cell_
            if is_found:
                i_item_start = sph_boundaries.fixed_cells_tri_start[i_cell]
                n_items = sph_boundaries.fixed_cells_tri_start[i_cell + 1] - i_item_start
    return i_item_start, n_items


@qd.func
def func_boundary_source_window(
    i_src: int,
    i_b: int,
    i_item: int,
    cell: qd.types.vector(3, qd.i32),
    cell_start: qd.types.vector(3, qd.i32),
    pos: qd.types.vector(3),
    window: qd.template(),
    sph_boundaries: SPHBoundaries,
    legacy_coupler_config: qd.template(),
    support_radius: float,
):
    """
    Fill the window of the segments of an item of a source of boundary segments that a point may reach.

    The caller gets the corners of the triangle of the item. An item of the hash grid of the world frame is a single
    segment, a window of one part along and one across. An item of a fixed geom is a triangle registered in every cell
    its box overlaps, which only the lowest of the cells reached by the point among them takes. `window` takes the
    segment or the triangle (`i_item`), the first index and the number of parts of the window along the grid
    (`i_along_lo`, `n_along_window`, zero where the point reaches none), then across it (`i_across_lo`,
    `n_across_window`), the split of its grid (`split`) and its fixed geom (`i_fg`). The split is negated where
    func_boundary_window_across narrows the parts across at each index along, which reads the coordinates of the point
    along the edges from the first corner (`u`, `v`), the Gram entries of the edges (`g_11`, `g_12`, `g_22`) and the
    squared reach (`reach_sq`). The parts of the grid of the triangle in the window are those that the reach of the
    point overlaps.
    """
    tri_corners = qd.Matrix.zero(gs.qd_float, 3, 3)
    if i_src == 0:
        window.n_along_window = 1
        window.i_item = i_item
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
            tri_reg = sph_boundaries.fixed_cells_tri_reg[i_item]
            i_t = tri_reg // 32
            offset_code = tri_reg % 32
            tri_cell_lo = cell - qd.Vector([offset_code // 9, offset_code // 3 % 3, offset_code % 3], dt=qd.i32)
            cell_owner = qd.max(tri_cell_lo, cell_start)
            if (cell_owner == cell).all():
                tri_corners = sph_boundaries.fixed_tris_corners[i_t]
                corner_1 = qd.Vector([tri_corners[0, 0], tri_corners[0, 1], tri_corners[0, 2]])
                corner_2 = qd.Vector([tri_corners[1, 0], tri_corners[1, 1], tri_corners[1, 2]])
                corner_3 = qd.Vector([tri_corners[2, 0], tri_corners[2, 1], tri_corners[2, 2]])
                window.i_item = i_t
                split = sph_boundaries.fixed_tris_split[i_t]
                window.split = split
                window.i_fg = i_fg
                is_fan = split >= 65536
                n_along = split // 256 % 256
                n_across = split % 256
                # The coordinates of the point along the edges from the first corner, and the change of each per unit
                # displacement in the plane of the triangle
                edge_1, edge_2, offset = corner_2 - corner_1, corner_3 - corner_1, pos - corner_1
                g_11, g_12, g_22 = edge_1.dot(edge_1), edge_1.dot(edge_2), edge_2.dot(edge_2)
                # A triangle too thin for its coordinates to resolve the point takes its whole grid
                det = g_11 * g_22 - g_12 * g_12
                is_degenerate = det <= sph_boundaries.FIXED_TRI_DET_RTOL[None] * g_11 * g_22
                det = qd.select(is_degenerate, 1.0, det)
                u = (g_22 * offset.dot(edge_1) - g_12 * offset.dot(edge_2)) / det
                v = (g_11 * offset.dot(edge_2) - g_12 * offset.dot(edge_1)) / det
                reach = support_radius + sph_boundaries.fixed_geoms_extent_max[i_fg]
                du = reach * qd.sqrt(g_22 / det)
                dv = reach * qd.sqrt(g_11 / det)
                ds = reach * qd.sqrt(qd.max(g_11 + g_22 - 2.0 * g_12, 0.0) / det)
                # The grid runs along the first coordinate of the regular grid and the distance along the rays of the
                # fan, and across along the second coordinate of the regular grid, as finely, and every ray of the fan
                coord_along, reach_along = u, du
                if is_fan:
                    coord_along, reach_along = u + v, ds
                i_along_lo = qd.max(qd.floor((coord_along - reach_along) * n_along, qd.i32), 0)
                i_along_hi = qd.min(qd.floor((coord_along + reach_along) * n_along, qd.i32) + 1, n_along)
                i_across_lo = qd.max(qd.floor((v - dv) * n_along, qd.i32), 0)
                i_across_hi = qd.min(qd.floor((v + dv) * n_along, qd.i32) + 1, n_along)
                if is_fan:
                    i_across_lo = 0
                    i_across_hi = n_across
                if is_degenerate:
                    i_along_lo, i_along_hi = 0, n_along
                    i_across_lo, i_across_hi = 0, qd.select(is_fan, n_across, n_along)
                if i_along_lo < i_along_hi and i_across_lo < i_across_hi:
                    window.i_along_lo = i_along_lo
                    window.n_along_window = i_along_hi - i_along_lo
                    window.i_across_lo = i_across_lo
                    window.n_across_window = i_across_hi - i_across_lo
                    # A regular grid narrows the parts across to the reach (see func_boundary_window_across)
                    if not (is_fan or is_degenerate):
                        window.u = u
                        window.v = v
                        window.g_11 = g_11
                        window.g_12 = g_12
                        window.g_22 = g_22
                        window.reach_sq = reach * reach
                        window.split = -split
    return tri_corners


@qd.func
def func_boundary_window_across(i_along: int, window: qd.template()):
    """
    Return the first index and the number of the parts across at an index along of the window of the grid of a
    triangle (see func_boundary_source_window).

    The parts across of a regular grid narrow to those whose cells meet the ellipse of the points of the plane of the
    triangle within the reach of the point, in the coordinates along the edges of the triangle from its first corner,
    and to the triangle. The other windows take every part across at every index along.
    """
    i_across_lo = window.i_across_lo
    n_across_window = window.n_across_window
    if window.split < 0:
        n_along = -window.split // 256 % 256
        u, v, g_11, g_12, g_22, reach_sq = window.u, window.v, window.g_11, window.g_12, window.g_22, window.reach_sq
        det = g_11 * g_22 - g_12 * g_12
        # The offsets of the index along on the first coordinate, within the extent of the ellipse along it
        du_max = qd.sqrt(reach_sq * g_22 / det)
        du_lo = qd.math.clamp(i_along / n_along - u, -du_max, du_max)
        du_hi = qd.math.clamp((i_along + 1) / n_along - u, -du_max, du_max)
        # The ellipse spans the second coordinate between (-g_12 du -+ sqrt(g_22 reach^2 - det du^2)) / g_22 at an
        # offset du along the first, whose extremes over the index lie at its ends or at -+g_12 reach / sqrt(det g_11)
        du_ext = g_12 * qd.sqrt(reach_sq / (det * g_11))
        du_top = qd.math.clamp(-du_ext, du_lo, du_hi)
        du_bottom = qd.math.clamp(du_ext, du_lo, du_hi)
        dv_top = (-g_12 * du_top + qd.sqrt(qd.max(g_22 * reach_sq - det * du_top * du_top, 0.0))) / g_22
        dv_bottom = (-g_12 * du_bottom - qd.sqrt(qd.max(g_22 * reach_sq - det * du_bottom * du_bottom, 0.0))) / g_22
        i_across_lo = qd.max(qd.floor((v + dv_bottom) * n_along, qd.i32), 0)
        i_across_hi = qd.min(qd.floor((v + dv_top) * n_along, qd.i32) + 1, n_along - i_along)
        n_across_window = qd.max(i_across_hi - i_across_lo, 0)
    return i_across_lo, n_across_window


@qd.func
def func_boundary_source_segment(
    i_src: int,
    i_b: int,
    i_along: int,
    i_across: int,
    is_down: bool,
    pos: qd.types.vector(3),
    tri_corners: qd.types.matrix(3, 3),
    window: qd.template(),
    sph_boundaries: SPHBoundaries,
    legacy_coupler_config: qd.template(),
    support_radius: float,
    eps: float,
):
    """
    Return whether a segment of a window may lie within the support radius of a point, with its shape and velocity.

    Its corners, normal, area, extent and velocity are in the frame of its source, followed by its boundary and its
    index among the segments of the world frame, -1 for a segment of a fixed geom. The fixed geoms stand still. The
    regular grid of a triangle splits it into n x n parts along the lines parallel to its edges, two per cell of the
    grid along its second and third corners. The fan splits it along the lines parallel to the edge opposite its first
    corner and the rays from that corner, a single part between two rays next to the corner and two per cell beyond.
    A segment of a fixed geom whose centroid lies beyond the reach of the point, or which falls outside of its triangle,
    is rejected before its shape is computed (see func_boundary_source_window).
    """
    is_near = True
    corners = qd.Matrix.zero(gs.qd_float, 3, 3)
    normal = qd.Vector.zero(gs.qd_float, 3)
    area = gs.qd_float(0.0)
    extent = gs.qd_float(0.0)
    vel = qd.Vector.zero(gs.qd_float, 3)
    i_bd = -1
    i_sg = -1
    if i_src == 0:
        i_sg_ = window.i_item
        # The centroid of the segment lies within its extent from each of its corners, which rejects the segments
        # beyond the reach of the point before the rest of the segment is read
        extent = sph_boundaries.segments.extent[i_sg_, i_b]
        for i in qd.static(range(3)):
            corners[0, i] = sph_boundaries.segments.corners[i_sg_, 0, i, i_b]
        corner_1 = qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
        is_near = (corner_1 - pos).norm() < support_radius + 2.0 * extent
        if is_near:
            for i in qd.static(range(3)):
                for i_corner in qd.static(range(1, 3)):
                    corners[i_corner, i] = sph_boundaries.segments.corners[i_sg_, i_corner, i, i_b]
                normal[i] = sph_boundaries.segments.normal[i_sg_, i, i_b]
                vel[i] = sph_boundaries.segments.vel[i_sg_, i, i_b]
            area = sph_boundaries.segments.area[i_sg_, i_b]
            i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            i_bd = sph_boundaries.segments_boundary_idx[i_sg]
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        if i_src > 0:
            split = qd.abs(window.split)
            n_along = split // 256 % 256
            n_across = split % 256
            corners_grid = qd.Matrix.zero(gs.qd_float, 3, 2)
            if split < 65536:
                # The upward part of the cell (i_along, i_across) of the regular grid, then the downward one
                is_near = i_along + i_across <= n_along - 1 - qd.select(is_down, 1, 0)
                corners_cell = qd.Matrix(
                    [[i_along, i_across], [i_along + 1, i_across], [i_along, i_across + 1]], dt=gs.qd_float
                )
                if is_down:
                    corners_cell = qd.Matrix(
                        [[i_along + 1, i_across], [i_along + 1, i_across + 1], [i_along, i_across + 1]], dt=gs.qd_float
                    )
                corners_grid = corners_cell / n_along
            else:
                # The fan holds a single part between two rays next to its first corner, then two per cell, taken
                # along the rays at s and across them at t
                is_near = i_along > 0 or not is_down
                corners_st = qd.Matrix([[0, 0], [1, i_across], [1, i_across + 1]], dt=gs.qd_float)
                if i_along > 0:
                    corners_st = qd.Matrix(
                        [[i_along, i_across], [i_along + 1, i_across], [i_along + 1, i_across + 1]], dt=gs.qd_float
                    )
                    if is_down:
                        corners_st = qd.Matrix(
                            [[i_along, i_across], [i_along + 1, i_across + 1], [i_along, i_across + 1]], dt=gs.qd_float
                        )
                for i_corner in qd.static(range(3)):
                    s_corner = corners_st[i_corner, 0] / n_along
                    t_corner = corners_st[i_corner, 1] / n_across
                    corners_grid[i_corner, 0] = s_corner * (1.0 - t_corner)
                    corners_grid[i_corner, 1] = s_corner * t_corner
            tri_origin = qd.Vector([tri_corners[0, 0], tri_corners[0, 1], tri_corners[0, 2]])
            tri_edges = qd.Matrix.zero(gs.qd_float, 2, 3)
            for i in qd.static(range(3)):
                tri_edges[0, i] = tri_corners[1, i] - tri_corners[0, i]
                tri_edges[1, i] = tri_corners[2, i] - tri_corners[0, i]
            i_fg = window.i_fg
            i_bd = sph_boundaries.fixed_geoms_boundary_idx[i_fg]
            centroid_grid = qd.Vector(
                [
                    (corners_grid[0, 0] + corners_grid[1, 0] + corners_grid[2, 0]) / 3.0,
                    (corners_grid[0, 1] + corners_grid[1, 1] + corners_grid[2, 1]) / 3.0,
                ]
            )
            centroid = tri_origin + tri_edges.transpose() @ centroid_grid
            if is_near:
                is_near = (centroid - pos).norm() < support_radius + sph_boundaries.fixed_geoms_extent_max[i_fg]
            if is_near:
                corners = corners_grid @ tri_edges
                for i_corner in qd.static(range(3)):
                    for i in qd.static(range(3)):
                        corners[i_corner, i] = corners[i_corner, i] + tri_origin[i]
                corner_1 = qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
                corner_2 = qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
                corner_3 = qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
                area_normal = 0.5 * (corner_2 - corner_1).cross(corner_3 - corner_1)
                area = area_normal.norm()
                normal = area_normal / qd.max(area, eps)
                extent = qd.sqrt(
                    qd.max(
                        (corner_1 - centroid).norm_sqr(),
                        (corner_2 - centroid).norm_sqr(),
                        (corner_3 - centroid).norm_sqr(),
                    )
                )
    return is_near, corners, normal, area, extent, vel, i_bd, i_sg


@qd.kernel(fastcache=True)
def kernel_select_sph_fixed_geoms(
    geoms_state: GeomsState, sph_boundaries: SPHBoundaries, sph_info: SPHInfo, legacy_coupler_info: LegacyCouplerInfo
):
    """
    List the fixed rigid geoms whose box, widened by the support radius and the largest extent of their segments,
    overlaps the domain of the SPH liquid in each environment, in ascending order.

    The box of a geom spans its grid in its own frame, taken to the world frame as the box bounding it.
    """
    n_fixed_geoms, n_envs = sph_boundaries.near_fixed_geoms_idx.shape
    cell_size = sph_boundaries.fixed_cell_size[None]
    lower, upper = sph_info.boundary.lower[None], sph_info.boundary.upper[None]
    for i_b in range(n_envs):
        i_fg_next = 0
        for i_fg in range(n_fixed_geoms):
            i_g = sph_boundaries.fixed_geoms_idx[i_fg]
            if sph_boundaries.geoms_is_active[i_g, i_b]:
                margin = sph_info.support_radius[None] + sph_boundaries.fixed_geoms_extent_max[i_fg]
                half_size = 0.5 * sph_boundaries.fixed_geoms_grid_res[i_fg] * cell_size + margin
                center_local = (
                    sph_boundaries.fixed_geoms_grid_lower[i_fg]
                    + 0.5 * sph_boundaries.fixed_geoms_grid_res[i_fg] * cell_size
                )
                rot = qd_quat_to_R(geoms_state.quat[i_g, i_b], legacy_coupler_info.EPS[None])
                center = rot @ center_local + geoms_state.pos[i_g, i_b]
                half_size_world = qd.abs(rot) @ half_size
                if (center + half_size_world - lower).min() > 0.0 and (upper - center + half_size_world).min() > 0.0:
                    sph_boundaries.near_fixed_geoms_idx[i_fg_next, i_b] = i_fg
                    i_fg_next = i_fg_next + 1
        sph_boundaries.n_near_fixed_geoms[i_b] = i_fg_next


@qd.func
def func_segment_corners(
    i_sg: int,
    i_b: int,
    fem_state: FEMState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_config: qd.template(),
    n_fem_segments: int,
):
    """
    Return the corners of a segment of the moving boundaries of the SPH liquid, one per row, with the velocity of the
    point of its FEM triangle at its centroid, zero for a rigid segment, and whether it takes part in the environment.
    """
    corners = qd.Matrix.zero(gs.qd_float, 3, 3)
    vel = qd.Vector.zero(gs.qd_float, 3)
    is_active = True
    # The single slot of the segments of fixed geoms bounding the liquid alone holds no segment
    if qd.static(not (legacy_coupler_config.has_fem_sph or legacy_coupler_config.has_rigid_sph)):
        is_active = False
    if qd.static(legacy_coupler_config.has_fem_sph):
        if i_sg < n_fem_segments:
            i_f = sph_boundaries.fem_segments_tri_idx[i_sg]
            tri2v_idx = fem_info.surfaces.tri2v_idx[i_f]
            corners_bary = sph_boundaries.fem_segments_corners_bary[i_sg]
            verts_pos = qd.Matrix.zero(gs.qd_float, 3, 3)
            for i_corner in qd.static(range(3)):
                i_v = tri2v_idx[i_corner]
                vert_pos = fem_state.vertices.pos[i_v, i_b]
                for i in qd.static(range(3)):
                    verts_pos[i_corner, i] = vert_pos[i]
                # The segment moves with the point of the triangle at its centroid
                centroid_bary = (
                    corners_bary[0, i_corner] + corners_bary[1, i_corner] + corners_bary[2, i_corner]
                ) / 3.0
                vel = vel + centroid_bary * fem_state.vertices.vel[i_v, i_b]
            corners = corners_bary @ verts_pos
    if qd.static(legacy_coupler_config.has_rigid_sph):
        if i_sg >= n_fem_segments:
            i_sg_ = i_sg - n_fem_segments
            i_g = sph_boundaries.rigid_segments_geom_idx[i_sg_]
            is_active = sph_boundaries.geoms_is_active[i_g, i_b]
            geom_pos, geom_quat = geoms_state.pos[i_g, i_b], geoms_state.quat[i_g, i_b]
            corners_local = sph_boundaries.rigid_segments_corners[i_sg_]
            for i_corner in qd.static(range(3)):
                corner = qd_transform_by_trans_quat(
                    qd.Vector([corners_local[i_corner, 0], corners_local[i_corner, 1], corners_local[i_corner, 2]]),
                    geom_pos,
                    geom_quat,
                )
                for i in qd.static(range(3)):
                    corners[i_corner, i] = corner[i]
    return corners, vel, is_active


@qd.kernel(fastcache=True)
def kernel_place_sph_boundary_segments(
    fem_state: FEMState,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """
    Place the segments of the moving boundaries of the SPH liquid at the start of the substep, and sum up the boundaries
    around every SPH particle.

    The segments are sorted in their hash grid, which every particle reads to sum up the segments around it (see
    SPHBoundaryParticles).
    """
    for i_b in range(sph_boundaries.segments_extent_max.shape[0]):
        sph_boundaries.segments_extent_max[i_b] = 0.0

    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    # The centroid of each segment places it in the hash grid of the segments, which every particle reads. On GPU, the
    # lanes of a subgroup take consecutive segments and take the largest of their extents before a single lane of them
    # updates that of the environment, sparing the atomic operations that every segment would otherwise queue on it.
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments, n_envs = sph_boundaries.segments.centroid.shape
    n_chunks = (n_segments + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
    for i_b, i_chunk_, i_lane in qd.ndrange(n_envs, n_chunks, N_SEGMENT_LANES):
        i_sg = i_chunk_ * N_SEGMENT_LANES + i_lane
        extent = gs.qd_float(0.0)
        if i_sg < n_segments:
            corners, _, is_active = func_segment_corners(
                i_sg, i_b, fem_state, geoms_state, sph_boundaries, fem_info, legacy_coupler_config, n_fem_segments
            )
            centroid = (
                qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
                + qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
                + qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            ) / 3.0
            sph_boundaries.segments.centroid[i_sg, i_b] = centroid
            sph_boundaries.segments.is_active[i_sg, i_b] = is_active
            # The particles around the segment mark it wet as they sum up the boundaries around them, and the wet
            # segments alone take an impulse (see kernel_sph_boundaries_impulse)
            sph_boundaries.segments_is_wet[i_sg, i_b] = False
            sph_boundaries.segments_impulse[i_sg, i_b] = qd.Vector.zero(gs.qd_float, 3)
            # A deformed FEM segment may stretch beyond its extent at rest
            if is_active:
                for i_corner in qd.static(range(3)):
                    corner = qd.Vector([corners[i_corner, 0], corners[i_corner, 1], corners[i_corner, 2]])
                    extent = qd.max(extent, (corner - centroid).norm())
        if qd.static(N_SEGMENT_LANES > 1):
            extent = qd_block_max(extent)
        if i_lane == 0 and extent > 0.0:
            qd.atomic_max(sph_boundaries.segments_extent_max[i_b], extent)

    func_hash_sort_particles(
        sph_boundaries.segments.centroid, sph_boundaries.segments.is_active, sph_boundaries.hash_grid
    )

    # The other arrays of the segments are stored in the order of their hash grid (see SPHSegments)
    for i_sg_, i_b in qd.ndrange(
        *sph_boundaries.segments.area.shape, axes=qd.static(eoa(sph_boundaries.segments.area))
    ):
        if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
            i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            corners, vel, _ = func_segment_corners(
                i_sg, i_b, fem_state, geoms_state, sph_boundaries, fem_info, legacy_coupler_config, n_fem_segments
            )
            corner_1 = qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
            corner_2 = qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
            corner_3 = qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            # The surfaces wind counterclockwise about their outward normal, which points into the liquid
            area_normal = 0.5 * (corner_2 - corner_1).cross(corner_3 - corner_1)
            area = area_normal.norm()
            centroid = (corner_1 + corner_2 + corner_3) / 3.0
            if qd.static(legacy_coupler_config.has_rigid_sph):
                if i_sg >= n_fem_segments:
                    i_g = sph_boundaries.rigid_segments_geom_idx[i_sg - n_fem_segments]
                    i_l = geoms_info.link_idx[i_g]
                    vel = func_vel_at_point(i_l, i_b, centroid, links_state)
            normal = area_normal / qd.max(area, legacy_coupler_info.EPS[None])
            for i in qd.static(range(3)):
                for i_corner in qd.static(range(3)):
                    sph_boundaries.segments.corners[i_sg_, i_corner, i, i_b] = corners[i_corner, i]
                sph_boundaries.segments.normal[i_sg_, i, i_b] = normal[i]
                sph_boundaries.segments.vel[i_sg_, i, i_b] = vel[i]
            sph_boundaries.segments.area[i_sg_, i_b] = area
            sph_boundaries.segments.extent[i_sg_, i_b] = qd.sqrt(
                qd.max(
                    (corner_1 - centroid).norm_sqr(), (corner_2 - centroid).norm_sqr(), (corner_3 - centroid).norm_sqr()
                )
            )

    # The kernel volume of the solids behind the segments around each particle, its gradient and first moment applied to
    # the gravity, the rate at which the moving segments change it, and the boundaries around the particle (see
    # SPHBoundaryParticles). On GPU, the lanes of a subgroup take a particle together, then sum their shares along a
    # fixed tree.
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    n_particles, n_envs = sph_state.particles.pos.shape
    # The environments run fastest, as the arrays keep them innermost
    for i_p, i_b, i_lane in qd.ndrange(n_particles, n_envs, N_PARTICLE_LANES):
        ret = qd.Struct(
            volume=gs.qd_float(0.0),
            volume_grad=qd.Vector.zero(gs.qd_float, 3),
            moment_gravity=qd.Vector.zero(gs.qd_float, 3),
            vel_flux=gs.qd_float(0.0),
            surface_dist=gs.qd_float(1e9),
            # The boundaries of lowest index around the particle among the segments of the lane (see
            # func_boundaries_add)
            boundaries_idx=qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int),
            has_more_boundaries=False,
        )
        if sph_state.particles.is_active[i_p, i_b]:
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles.pos[i_p, i_b],
                ret,
                geoms_state,
                sph_boundaries,
                sph_info,
                legacy_coupler_info,
                legacy_coupler_config,
                func_task_sum_boundaries,
                n_lanes=N_PARTICLE_LANES,
            )
        if qd.static(N_PARTICLE_LANES > 1):
            ret.volume = qd_block_sum(ret.volume)
            ret.vel_flux = qd_block_sum(ret.vel_flux)
            ret.surface_dist = qd_block_min(ret.surface_dist)
            for i in qd.static(range(3)):
                ret.volume_grad[i] = qd_block_sum(ret.volume_grad[i])
                ret.moment_gravity[i] = qd_block_sum(ret.moment_gravity[i])
        boundaries_idx = func_boundaries_merge(ret, n_lanes=N_PARTICLE_LANES)
        # The divergence theorem counts the kernel at the particle itself out of the volume of a solid that encloses it,
        # which turns it negative
        volume, surface_dist = ret.volume, ret.surface_dist
        if volume < -1e-3:
            volume = volume + 1.0
            surface_dist = -surface_dist
        volume = qd.math.clamp(volume, 0.0, 1.0)
        if i_lane == 0:
            sph_state.boundary.volume[i_p, i_b] = volume
            sph_state.boundary.volume_grad[i_p, i_b] = ret.volume_grad
            sph_state.boundary.moment_gravity[i_p, i_b] = ret.moment_gravity
            sph_state.boundary.vel_flux[i_p, i_b] = ret.vel_flux
            sph_state.boundary.surface_dist[i_p, i_b] = surface_dist
            sph_state.boundary.impulse_coef[i_p, i_b] = 0.0
            sph_state.boundary.impulse_gravity_coef[i_p, i_b] = 0.0
            sph_state.boundary.boundaries_idx[i_p, i_b] = boundaries_idx
            sph_state.boundary.boundaries_impulse_coef[i_p, i_b] = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)


@qd.func
def func_boundary_walk(
    i_lane: int,
    i_b: int,
    pos: qd.types.vector(3),
    ret: qd.template(),
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
    func_task: qd.template(),
    n_lanes: qd.template(),
):
    """
    Run a task on every segment of the moving boundaries of the SPH liquid that may lie within the support radius of a
    point.

    The segments come from the hash grid of the segments placed in the world frame, then from the grid of each fixed
    geom near the domain, in the frame of the geom. `func_task` takes the environment, the source of the segment (0 for
    the world frame), the index of the segment in the world frame (-1 for a fixed geom), its boundary, its kernel volume
    around the point, the gradient and the first moment applied to the gravity of the volume in the world frame, the
    velocity of the segment dotted with the gradient, the distance from the point to the segment, `ret` and the
    boundaries, in this order, and accumulates its result in `ret`. With `n_lanes` above one, the lanes of a subgroup
    take the point together, each taking its share of the segments, and their shares of `ret` sum up after.
    """
    support_radius, w_norm = sph_info.support_radius[None], sph_info.w_norm[None]
    EPS = legacy_coupler_info.EPS[None]
    gravity = sph_info.gravity[i_b]
    n_sources = 1
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        n_sources = 1 + sph_boundaries.n_near_fixed_geoms[i_b]
    for i_src in range(n_sources):
        pos_src, rot, cell_start, n_cells, cell_origin, cell_size, reach = func_boundary_source_cells(
            i_src, i_b, pos, geoms_state, sph_boundaries, support_radius, legacy_coupler_config, EPS
        )
        gravity_src = rot.transpose() @ gravity
        # Each lane looks up the items of one cell, as many cells at a time as lanes, and the lanes number the items of
        # these cells as one run with a prefix sum over the subgroup, an item finding its cell by bisection over it, so
        # that the lookups of the cells run in parallel. The lanes stride the segments of the world frame, and the
        # segments of the window of each triangle of a fixed geom, as a triangle holds many. They take the window as a
        # whole, as wide across at every index along, as one index along holds too few segments for them.
        n_cells_yz = n_cells[1] * n_cells[2]
        n_cells_box = n_cells[0] * n_cells_yz
        n_lanes_item = qd.select(i_src == 0, n_lanes, 1)
        n_lanes_part = n_lanes // n_lanes_item
        for i_chunk_ in range((n_cells_box + n_lanes - 1) // n_lanes):
            i_cell_ = i_chunk_ * n_lanes + i_lane
            i_item_start = 0
            n_items = 0
            if i_cell_ < n_cells_box:
                offset = qd.Vector(
                    [i_cell_ // n_cells_yz, i_cell_ // n_cells[2] % n_cells[1], i_cell_ % n_cells[2]], dt=qd.i32
                )
                # The segments of a cell beyond the reach of the point lie beyond it too, so such cells are skipped. A
                # fixed triangle is processed in the one cell that owns it among those its box overlaps (see
                # func_boundary_source_window), which may lie beyond the reach while part of the triangle lies within
                # it, so the cells of the fixed geoms are all kept.
                cell_lower = cell_origin + offset * cell_size
                if i_src > 0 or qd.max(cell_lower - pos_src, pos_src - cell_lower - cell_size, 0.0).norm() < reach:
                    i_item_start, n_items = func_boundary_source_cell(
                        i_src, i_b, cell_start + offset, sph_boundaries, legacy_coupler_config
                    )
            n_items_incl = n_items
            n_items_chunk = n_items
            if qd.static(n_lanes > 1):
                n_items_incl, n_items_chunk = qd_block_scan(n_items)
            for j_chunk_ in range((n_items_chunk + n_lanes_item - 1) // n_lanes_item):
                i_item_ = j_chunk_ * n_lanes_item + qd.select(i_src == 0, i_lane, 0)
                i_item = i_item_start + i_item_
                j_cell_ = i_cell_
                if qd.static(n_lanes > 1):
                    j_lane = 0
                    for i_step in qd.static(range(5)):
                        if qd_block_shuffle(n_items_incl, j_lane + (16 >> i_step) - 1) <= i_item_:
                            j_lane = j_lane + (16 >> i_step)
                    n_items_incl_lane = qd_block_shuffle(n_items_incl, j_lane)
                    n_items_lane = qd_block_shuffle(n_items, j_lane)
                    i_item = qd_block_shuffle(i_item_start, j_lane) + i_item_ - (n_items_incl_lane - n_items_lane)
                    j_cell_ = i_chunk_ * n_lanes + j_lane
                if i_item_ < n_items_chunk:
                    cell = cell_start + qd.Vector(
                        [j_cell_ // n_cells_yz, j_cell_ // n_cells[2] % n_cells[1], j_cell_ % n_cells[2]], dt=qd.i32
                    )
                    window = qd.Struct(
                        i_item=-1,
                        i_along_lo=0,
                        n_along_window=0,
                        i_across_lo=0,
                        n_across_window=1,
                        split=0,
                        i_fg=-1,
                        u=gs.qd_float(0.0),
                        v=gs.qd_float(0.0),
                        g_11=gs.qd_float(0.0),
                        g_12=gs.qd_float(0.0),
                        g_22=gs.qd_float(0.0),
                        reach_sq=gs.qd_float(0.0),
                    )
                    tri_corners = func_boundary_source_window(
                        i_src,
                        i_b,
                        i_item,
                        cell,
                        cell_start,
                        pos_src,
                        window,
                        sph_boundaries,
                        legacy_coupler_config,
                        support_radius,
                    )
                    n_iters_along = window.n_along_window
                    if qd.static(n_lanes > 1):
                        n_iters_along = qd.min(window.n_along_window, 1)
                    for i_along_ in range(n_iters_along):
                        i_along = window.i_along_lo + i_along_
                        i_across_lo, n_across_window = window.i_across_lo, window.n_across_window
                        n_parts = qd.select(i_src == 0, 1, 2 * window.n_along_window * n_across_window)
                        if qd.static(n_lanes == 1):
                            i_across_lo, n_across_window = func_boundary_window_across(i_along, window)
                            n_parts = qd.select(i_src == 0, 1, 2 * n_across_window)
                        for k_chunk_ in range((n_parts + n_lanes_part - 1) // n_lanes_part):
                            i_part = k_chunk_ * n_lanes_part + qd.select(i_src == 0, 0, i_lane)
                            i_along_part, i_across_part = i_along, i_across_lo + i_part // 2
                            if qd.static(n_lanes > 1):
                                i_along_part = i_along + i_part // 2 // n_across_window
                                i_across_part = i_across_lo + i_part // 2 % n_across_window
                            is_down = i_part % 2 == 1
                            is_near, corners, normal, area, extent, vel, i_bd, i_sg = func_boundary_source_segment(
                                i_src,
                                i_b,
                                i_along_part,
                                i_across_part,
                                is_down,
                                pos_src,
                                tri_corners,
                                window,
                                sph_boundaries,
                                legacy_coupler_config,
                                support_radius,
                                EPS,
                            )
                            if is_near and i_part < n_parts:
                                seg_volume, seg_volume_grad, seg_moment_gravity = func_segment_volume(
                                    pos_src,
                                    gravity_src,
                                    corners,
                                    normal,
                                    area,
                                    extent,
                                    sph_boundaries.quad_points_bary,
                                    sph_boundaries.quad_points_weight,
                                    support_radius,
                                    w_norm,
                                )
                                seg_vel_flux = vel.dot(seg_volume_grad)
                                seg_dist = func_segment_dist(pos_src, corners, EPS)
                                seg_volume_grad_world = rot @ seg_volume_grad
                                seg_moment_gravity_world = rot @ seg_moment_gravity
                                func_task(
                                    i_b,
                                    i_src,
                                    i_sg,
                                    i_bd,
                                    seg_volume,
                                    seg_volume_grad_world,
                                    seg_moment_gravity_world,
                                    seg_vel_flux,
                                    seg_dist,
                                    ret,
                                    sph_boundaries,
                                )


@qd.func
def func_task_sum_boundaries(
    i_b: int,
    i_src: int,
    i_sg: int,
    i_bd: int,
    volume: float,
    volume_grad: qd.types.vector(3),
    moment_gravity: qd.types.vector(3),
    vel_flux: float,
    surface_dist: float,
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
):
    ret.volume = ret.volume + volume
    ret.volume_grad = ret.volume_grad + volume_grad
    ret.moment_gravity = ret.moment_gravity + moment_gravity
    ret.vel_flux = ret.vel_flux + vel_flux
    ret.surface_dist = qd.min(ret.surface_dist, surface_dist)
    if volume_grad.norm_sqr() > 0.0:
        func_boundaries_add(i_bd, ret)
        # Only the segments with liquid around them take an impulse (see kernel_sph_boundaries_impulse). Every particle
        # around a segment writes the same flag, whatever their order.
        if i_src == 0:
            sph_boundaries.segments_is_wet[i_sg, i_b] = True


@qd.func
def func_task_sum_each_boundary(
    i_b: int,
    i_src: int,
    i_sg: int,
    i_bd: int,
    volume: float,
    volume_grad: qd.types.vector(3),
    moment_gravity: qd.types.vector(3),
    vel_flux: float,
    surface_dist: float,
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
):
    # The boundaries of the particle are known from the placement of the segments, the last one taking all the others
    # when it is marked -2 (see func_boundaries_merge)
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    if volume_grad.norm_sqr() > 0.0:
        i_bd_ = -1
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if ret.boundaries_idx[j_bd_] == i_bd:
                i_bd_ = j_bd_
        if i_bd_ < 0 and ret.boundaries_idx[N_BOUNDARIES - 1] == -2:
            i_bd_ = N_BOUNDARIES - 1
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if i_bd_ == j_bd_:
                ret.boundaries_volume[j_bd_] = ret.boundaries_volume[j_bd_] + volume
                for i in qd.static(range(3)):
                    ret.boundaries_volume_grad[j_bd_, i] = ret.boundaries_volume_grad[j_bd_, i] + volume_grad[i]
                ret.boundaries_vel_flux[j_bd_] = ret.boundaries_vel_flux[j_bd_] + vel_flux
                ret.boundaries_surface_dist[j_bd_] = qd.min(ret.boundaries_surface_dist[j_bd_], surface_dist)


@qd.func
def func_boundaries_add(i_bd: int, ret: qd.template()):
    """
    Add a boundary to those of lowest index around a particle.

    A boundary met once the slots are full replaces the one of the highest index if its own index is lower, and the
    boundaries left out mark that there are more. The boundaries of lowest index over the segments are then exactly
    those of the slots, whatever the order in which the segments come.
    """
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    is_known = False
    i_bd_free_ = -1
    i_bd_highest_ = 0
    i_bd_highest = ret.boundaries_idx[0]
    for j_bd_ in qd.static(range(N_BOUNDARIES)):
        if ret.boundaries_idx[j_bd_] == i_bd:
            is_known = True
        if ret.boundaries_idx[j_bd_] < 0 and i_bd_free_ < 0:
            i_bd_free_ = j_bd_
        if ret.boundaries_idx[j_bd_] > i_bd_highest:
            i_bd_highest_ = j_bd_
            i_bd_highest = ret.boundaries_idx[j_bd_]
    if not is_known:
        i_bd_ = i_bd_free_
        if i_bd_free_ < 0:
            ret.has_more_boundaries = True
            if i_bd < i_bd_highest:
                i_bd_ = i_bd_highest_
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if i_bd_ == j_bd_:
                ret.boundaries_idx[j_bd_] = i_bd


@qd.func
def func_boundaries_merge(ret: qd.template(), n_lanes: qd.template()):
    """
    Return the boundaries of lowest index around a particle over the lanes taking it, from those of each lane.

    The boundaries come in ascending order, -1 past the last one, the last slot taking all the boundaries from its own
    on, marked -2, when there are more boundaries than slots. Each lane keeps its own boundaries of lowest index (see
    func_boundaries_add), among which lie those of lowest index over all the lanes.
    """
    N_BOUNDARIES = qd.static(ret.boundaries_idx.n)
    boundaries_idx = qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int)
    is_merged = ret.has_more_boundaries
    i_bd_prev = -1
    for i_bd_ in qd.static(range(N_BOUNDARIES + 1)):
        i_bd_next = 2147483647
        for j_bd_ in qd.static(range(N_BOUNDARIES)):
            if ret.boundaries_idx[j_bd_] > i_bd_prev:
                i_bd_next = qd.min(i_bd_next, ret.boundaries_idx[j_bd_])
        if qd.static(n_lanes > 1):
            i_bd_next = qd_block_min(i_bd_next)
        if i_bd_next < 2147483647:
            if qd.static(i_bd_ < N_BOUNDARIES):
                boundaries_idx[i_bd_] = i_bd_next
            else:
                is_merged = True
        i_bd_prev = i_bd_next
    if qd.static(n_lanes > 1):
        is_merged = qd_block_max(qd.select(is_merged, 1, 0)) > 0
    if is_merged:
        boundaries_idx[N_BOUNDARIES - 1] = -2
    return boundaries_idx


@qd.func
def func_project_on_bounds(
    vel_free: qd.types.vector(3),
    normals: qd.types.matrix(4, 3),
    bounds: qd.types.vector(4),
    violation_tol: float,
    legacy_coupler_info: LegacyCouplerInfo,
    n_bounds: int,
):
    """
    Return the velocity nearest to a free velocity that meets at most 4 lower bounds on its components along normals,
    with the indices of the bounds met as equalities and their multipliers.

    Where no velocity meets all the bounds within sqrt(3) times the largest bound in magnitude, the speed that three
    bounds at right angles call for, the bounds are all lowered by the least common slack that lets such a velocity
    meet them. This covers a particle squeezed between two approaching boundaries, whose nearly opposite normals would
    call for a speed growing without limit as they turn opposite, and violates each of the opposing bounds by the same
    amount. By duality, a velocity meeting the bounds is at least as fast as the mean of the bounds over the length of
    the mean of their normals, for any non-negative weights summing to one. The slack is the largest excess of the mean
    of the bounds over the speed limit times that length, at the weights cancelling the normals of each subset best.
    The nearest velocity then meets as equalities the first set of at most 3 bounds whose multipliers are non-negative
    and whose solution meets all the others, the solution of a strictly convex problem being unique.
    """
    speed_max = qd.sqrt(3.0) * qd.abs(bounds).max()
    slack = gs.qd_float(0.0)
    for i_mask in range(16):
        # The subsets of at least 2 of the bounds, as the columns of the normals and a row of ones, unused ones padded
        normals_aug = qd.Matrix.zero(gs.qd_float, 4, 4)
        n_bounds_subset = 0
        for i_bound in qd.static(range(4)):
            if (i_mask >> i_bound) & 1 and i_bound < n_bounds:
                for i in qd.static(range(3)):
                    normals_aug[i, i_bound] = normals[i_bound, i]
                normals_aug[3, i_bound] = 1.0
                n_bounds_subset = n_bounds_subset + 1
        if n_bounds_subset >= 2 and i_mask < (1 << n_bounds):
            gram = normals_aug.transpose() @ normals_aug
            rhs = normals_aug.transpose() @ qd.Vector([0.0, 0.0, 0.0, 1.0], dt=gs.qd_float)
            for i_bound in qd.static(range(4)):
                if not ((i_mask >> i_bound) & 1):
                    gram[i_bound, i_bound] = 1.0
            if gram.determinant() > legacy_coupler_info.NORMALS_INDEPENDENCE_MIN[None]:
                weights_raw = gram.inverse() @ rhs
                weights_sum = weights_raw.sum()
                if weights_raw.min() >= 0.0 and weights_sum > 0.0:
                    weights = weights_raw / weights_sum
                    normals_mean = normals_aug @ weights
                    normals_mean_norm = qd.Vector([normals_mean[0], normals_mean[1], normals_mean[2]]).norm()
                    slack = qd.max(slack, weights.dot(bounds) - speed_max * normals_mean_norm)
    bounds_relaxed = bounds - slack * qd.Vector([1.0, 1.0, 1.0, 1.0], dt=gs.qd_float)

    vel = vel_free
    bounds_idx_best = qd.Vector([-1, -1, -1], dt=gs.qd_int)
    lambdas_best = qd.Vector.zero(gs.qd_float, 3)
    violation_best = gs.qd_float(0.0)
    is_found = False
    # The sets are taken as (i_bound0 <= i_bound1 <= i_bound2) of distinct indices, a repeated index ending the set
    for i_bound0 in range(n_bounds):
        for i_bound1 in range(i_bound0, n_bounds):
            for i_bound2 in range(i_bound1, n_bounds):
                n_bounds_set = 1 + qd.select(i_bound1 > i_bound0, 1, 0) + qd.select(i_bound2 > i_bound1, 1, 0)
                bounds_idx = qd.Vector([i_bound0, i_bound1, i_bound2], dt=gs.qd_int)
                if i_bound2 > i_bound1 and i_bound1 == i_bound0:
                    n_bounds_set = 0
                elif i_bound1 > i_bound0 and i_bound2 == i_bound1:
                    bounds_idx = qd.Vector([i_bound0, i_bound1, -1], dt=gs.qd_int)
                elif n_bounds_set == 1:
                    bounds_idx = qd.Vector([i_bound0, -1, -1], dt=gs.qd_int)
                if n_bounds_set > 0 and (not is_found or violation_best > violation_tol):
                    # The bounds of the set as columns, the unused ones left zero with identity equations
                    normals_set = qd.Matrix.zero(gs.qd_float, 3, 3)
                    bounds_set = qd.Vector.zero(gs.qd_float, 3)
                    for i_bound_ in qd.static(range(3)):
                        if i_bound_ < n_bounds_set:
                            i_bound = bounds_idx[i_bound_]
                            for i in qd.static(range(3)):
                                normals_set[i, i_bound_] = normals[i_bound, i]
                            bounds_set[i_bound_] = bounds_relaxed[i_bound]
                    gram = normals_set.transpose() @ normals_set
                    rhs = bounds_set - normals_set.transpose() @ vel_free
                    for i_bound_ in qd.static(range(3)):
                        if i_bound_ >= n_bounds_set:
                            gram[i_bound_, i_bound_] = 1.0
                            rhs[i_bound_] = 0.0
                    # The normals are unit vectors, so the determinant of their Gram matrix measures their independence
                    if gram.determinant() > legacy_coupler_info.NORMALS_INDEPENDENCE_MIN[None]:
                        lambdas_set = gram.inverse() @ rhs
                        if lambdas_set.min() >= 0.0:
                            vel_set = vel_free + normals_set @ lambdas_set
                            violation = gs.qd_float(0.0)
                            for j_bound in range(n_bounds):
                                normal = qd.Vector([normals[j_bound, 0], normals[j_bound, 1], normals[j_bound, 2]])
                                violation = qd.max(violation, bounds_relaxed[j_bound] - normal.dot(vel_set))
                            if not is_found or violation < violation_best:
                                is_found = True
                                violation_best = violation
                                vel = vel_set
                                bounds_idx_best = bounds_idx
                                lambdas_best = lambdas_set
    return vel, bounds_idx_best, lambdas_best


@qd.kernel(fastcache=True)
def kernel_sph_boundaries_impulse(
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """
    Compute the impulse of the SPH liquid on each segment of the moving boundaries over the substep.

    The impulse is the opposite of the one the segment gives the particles around it, so that the momentum of the
    liquid and of the boundaries is conserved. The links of the rigid geoms take the impulse of their segments as a
    coupling force, the fixed ones aside, while the FEM vertices take theirs in kernel_fem_surface_force.
    """
    support_radius, w_norm = sph_info.support_radius[None], sph_info.w_norm[None]
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]

    # A particle reaching a boundary loses its velocity into the boundary, relative to it, the boundary taking the
    # opposite impulse. The density solve holds the liquid off the boundary only where the particle has enough liquid
    # neighbors, which a particle at the free surface lacks. Each boundary near the particle bounds the velocity along
    # its own volume gradient, and the bounds are met jointly: a particle pressed between two boundaries, as under a
    # link resting on another, meets both, where their summed gradient cancels along the direction between them. A
    # particle inside a boundary is moved out to its surface, since the bound only stops it from moving further in.
    # On GPU, the lanes of a subgroup take a particle together, as they do to place the segments
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    n_particles, n_envs = sph_state.particles_reordered.pos.shape
    # The environments run fastest, as the arrays keep them innermost
    for i_p_, i_b, i_lane in qd.ndrange(n_particles, n_envs, N_PARTICLE_LANES):
        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
        is_bounded = False
        if sph_state.particles_reordered.is_active[i_p_, i_b]:
            grad_norm = sph_state.boundary.volume_grad[i_p, i_b].norm()
            is_bounded = (
                sph_state.boundary.surface_dist[i_p, i_b] < 0.25 * sph_info.particle_size[None] and grad_norm > 0.0
            )
        # The kernel volume, its gradient, the rate the moving segments change it and the signed distance to the surface
        # of each boundary around the particle. A particle around a single boundary takes them from its sums over all
        # the segments around it, the others sum up the segments of each of their boundaries again.
        ret = qd.Struct(
            boundaries_idx=sph_state.boundary.boundaries_idx[i_p, i_b],
            boundaries_volume=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
            boundaries_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
            boundaries_vel_flux=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
            boundaries_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
        )
        if is_bounded and ret.boundaries_idx[1] != -1:
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles_reordered.pos[i_p_, i_b],
                ret,
                geoms_state,
                sph_boundaries,
                sph_info,
                legacy_coupler_info,
                legacy_coupler_config,
                func_task_sum_each_boundary,
                n_lanes=N_PARTICLE_LANES,
            )
        if qd.static(N_PARTICLE_LANES > 1):
            for i_bd_ in qd.static(range(N_BOUNDARIES)):
                ret.boundaries_volume[i_bd_] = qd_block_sum(ret.boundaries_volume[i_bd_])
                ret.boundaries_vel_flux[i_bd_] = qd_block_sum(ret.boundaries_vel_flux[i_bd_])
                ret.boundaries_surface_dist[i_bd_] = qd_block_min(ret.boundaries_surface_dist[i_bd_])
                for i in qd.static(range(3)):
                    ret.boundaries_volume_grad[i_bd_, i] = qd_block_sum(ret.boundaries_volume_grad[i_bd_, i])
        if is_bounded and i_lane == 0:
            pos = sph_state.particles_reordered.pos[i_p_, i_b]
            vel_free = sph_state.particles_reordered.vel[i_p_, i_b]
            if ret.boundaries_idx[1] == -1:
                volume_grad = sph_state.boundary.volume_grad[i_p, i_b]
                for i in qd.static(range(3)):
                    ret.boundaries_volume_grad[0, i] = volume_grad[i]
                ret.boundaries_vel_flux[0] = sph_state.boundary.vel_flux[i_p, i_b]
                ret.boundaries_surface_dist[0] = sph_state.boundary.surface_dist[i_p, i_b]
            else:
                # The divergence theorem counts the kernel at the particle itself out of the volume of a solid that
                # encloses it, which turns it negative
                for i_bd_ in qd.static(range(N_BOUNDARIES)):
                    if ret.boundaries_volume[i_bd_] < -1e-3:
                        ret.boundaries_surface_dist[i_bd_] = -ret.boundaries_surface_dist[i_bd_]
            # The approach velocity of the particle toward each boundary close to it, along the volume gradient of the
            # boundary relative to its segments, is bounded from below by zero
            normals = qd.Matrix.zero(gs.qd_float, 4, 3)
            bounds = qd.Vector.zero(gs.qd_float, 4)
            bounds_bd_idx = qd.Vector([-1, -1, -1, -1], dt=gs.qd_int)
            n_bounds = 0
            pos_shift = qd.Vector.zero(gs.qd_float, 3)
            for i_bd_ in qd.static(range(N_BOUNDARIES)):
                volume_grad = qd.Vector(
                    [
                        ret.boundaries_volume_grad[i_bd_, 0],
                        ret.boundaries_volume_grad[i_bd_, 1],
                        ret.boundaries_volume_grad[i_bd_, 2],
                    ]
                )
                boundary_grad_norm = volume_grad.norm()
                surface_dist = ret.boundaries_surface_dist[i_bd_]
                if (
                    ret.boundaries_idx[i_bd_] != -1
                    and boundary_grad_norm > 0.0
                    and surface_dist < 0.25 * sph_info.particle_size[None]
                ):
                    normal = -volume_grad / boundary_grad_norm
                    for i in qd.static(range(3)):
                        normals[n_bounds, i] = normal[i]
                    bounds[n_bounds] = -ret.boundaries_vel_flux[i_bd_] / boundary_grad_norm
                    bounds_bd_idx[n_bounds] = i_bd_
                    n_bounds = n_bounds + 1
                    if surface_dist < 0.0:
                        pos_shift = pos_shift - surface_dist * normal
            violation_tol = legacy_coupler_info.VELOCITY_TOL[None] * (1.0 + vel_free.norm())
            vel, bounds_idx, lambdas = func_project_on_bounds(
                vel_free, normals, bounds, violation_tol, legacy_coupler_info, n_bounds
            )
            # The multiplier of each bound met as an equality is the velocity the particle takes along its normal
            boundaries_impulse_coef = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)
            for i_bound_ in qd.static(range(3)):
                i_bound = bounds_idx[i_bound_]
                if i_bound >= 0:
                    i_bd_ = bounds_bd_idx[i_bound]
                    volume_grad = qd.Vector(
                        [
                            ret.boundaries_volume_grad[i_bd_, 0],
                            ret.boundaries_volume_grad[i_bd_, 1],
                            ret.boundaries_volume_grad[i_bd_, 2],
                        ]
                    )
                    boundaries_impulse_coef[i_bd_] = (
                        sph_info.particles.mass[i_p] * lambdas[i_bound_] / volume_grad.norm()
                    )
            sph_state.particles_reordered.vel[i_p_, i_b] = vel
            sph_state.particles_reordered.pos[i_p_, i_b] = pos + pos_shift
            sph_state.boundary.boundaries_impulse_coef[i_p, i_b] = boundaries_impulse_coef

    # Each segment takes the opposite of the impulse it gives the particles around it. On GPU, the lanes of a subgroup
    # take a segment together, striding the particles of the cells around it as one run, as a cell holds too few
    # particles for them.
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments, n_envs = sph_boundaries.segments_impulse.shape
    # The segments run fastest, in the order of their hash grid, as their arrays keep them (see SPHSegments)
    for i_b, i_sg_, i_lane in qd.ndrange(n_envs, n_segments, N_SEGMENT_LANES):
        impulse = qd.Vector.zero(gs.qd_float, 3)
        n_particles_wet = 0
        i_sg = -1
        is_wet = False
        if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
            i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            is_wet = sph_boundaries.segments_is_wet[i_sg, i_b]
        # Only the wet segments take an impulse (see func_task_sum_boundaries)
        if is_wet:
            corners = qd.Matrix.zero(gs.qd_float, 3, 3)
            normal = qd.Vector.zero(gs.qd_float, 3)
            for i in qd.static(range(3)):
                for i_corner in qd.static(range(3)):
                    corners[i_corner, i] = sph_boundaries.segments.corners[i_sg_, i_corner, i, i_b]
                normal[i] = sph_boundaries.segments.normal[i_sg_, i, i_b]
            centroid = (
                qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
                + qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
                + qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            ) / 3.0
            area = sph_boundaries.segments.area[i_sg_, i_b]
            gravity = sph_info.gravity[i_b]
            # The particles within the support radius of the segment lie within it plus the extent of the segment from its
            # centroid
            extent = sph_boundaries.segments.extent[i_sg_, i_b]
            i_bd = sph_boundaries.segments_boundary_idx[i_sg]
            reach = support_radius + extent
            cell_lo = func_hash_pos_to_cell(centroid - reach, sph_state.hash_grid)
            cell_hi = func_hash_pos_to_cell(centroid + reach, sph_state.hash_grid) + 1
            cell_start = func_hash_wrap_cell(cell_lo, sph_state.hash_grid)
            n_cells = qd.min(cell_hi - cell_lo, sph_state.hash_grid.grid_res[None])
            n_cells_box = n_cells[0] * n_cells[1] * n_cells[2]
            # Each lane loads the slot of one cell, 32 cells at a time, and the lanes number the particles of these
            # cells as one run with a prefix sum over the subgroup. They take the run in turn, each particle finding its
            # cell by bisection over the prefix sum, so that the lookups of the cells run in parallel.
            for i_chunk_ in range((n_cells_box + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES):
                i_cell_ = i_chunk_ * N_SEGMENT_LANES + i_lane
                j_p_start = 0
                n_particles_cell = 0
                if i_cell_ < n_cells_box:
                    n_cells_yz = n_cells[1] * n_cells[2]
                    offset = qd.Vector(
                        [i_cell_ // n_cells_yz, i_cell_ // n_cells[2] % n_cells[1], i_cell_ % n_cells[2]], dt=gs.qd_int
                    )
                    i_slot = func_hash_cell_to_slot(cell_start + offset, sph_state.hash_grid)
                    j_p_start = sph_state.hash_grid.slots_particle_start[i_slot, i_b]
                    n_particles_cell = sph_state.hash_grid.slots_n_particles[i_slot, i_b]
                n_particles_incl = n_particles_cell
                n_particles_chunk = n_particles_cell
                if qd.static(N_SEGMENT_LANES > 1):
                    n_particles_incl, n_particles_chunk = qd_block_scan(n_particles_cell)
                for j_chunk_ in range((n_particles_chunk + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES):
                    j_p_ = j_chunk_ * N_SEGMENT_LANES + i_lane
                    i_p_ = j_p_start + j_p_
                    if qd.static(N_SEGMENT_LANES > 1):
                        j_lane = 0
                        for i_step in qd.static(range(5)):
                            if qd_block_shuffle(n_particles_incl, j_lane + (16 >> i_step) - 1) <= j_p_:
                                j_lane = j_lane + (16 >> i_step)
                        n_particles_incl_lane = qd_block_shuffle(n_particles_incl, j_lane)
                        n_particles_lane = qd_block_shuffle(n_particles_cell, j_lane)
                        i_p_ = qd_block_shuffle(j_p_start, j_lane) + j_p_ - (n_particles_incl_lane - n_particles_lane)
                    if j_p_ < n_particles_chunk:
                        segment_volume, segment_volume_grad, segment_moment_gravity = func_segment_volume(
                            sph_state.particles_reordered.pos[i_p_, i_b],
                            gravity,
                            corners,
                            normal,
                            area,
                            extent,
                            sph_boundaries.quad_points_bary,
                            sph_boundaries.quad_points_weight,
                            support_radius,
                            w_norm,
                        )
                        if segment_volume_grad.norm_sqr() > 0.0:
                            n_particles_wet = n_particles_wet + 1
                            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                            # The impulse of the bound of the boundary of the segment, or of the merged boundaries
                            boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_b]
                            boundaries_impulse_coef = sph_state.boundary.boundaries_impulse_coef[i_p, i_b]
                            impulse_coef = sph_state.boundary.impulse_coef[i_p, i_b]
                            i_bd_ = qd.select(boundaries_idx[3] == -2, 3, -1)
                            for j_bd_ in qd.static(range(4)):
                                if boundaries_idx[j_bd_] == i_bd:
                                    i_bd_ = j_bd_
                            if i_bd_ >= 0:
                                impulse_coef = impulse_coef + boundaries_impulse_coef[i_bd_]
                            impulse = (
                                impulse
                                + impulse_coef * segment_volume_grad
                                + sph_state.boundary.impulse_gravity_coef[i_p, i_b] * segment_moment_gravity
                            )
        if qd.static(N_SEGMENT_LANES > 1):
            # The lanes sum scalars alone
            n_particles_wet = qd_block_sum(n_particles_wet)
            for i in qd.static(range(3)):
                impulse[i] = qd_block_sum(impulse[i])
        if i_lane == 0 and is_wet:
            sph_boundaries.segments_impulse[i_sg, i_b] = impulse
            sph_boundaries.segments_is_wet[i_sg, i_b] = n_particles_wet > 0

    # The links of the rigid geoms take the impulse of their wet segments, and the mass of the liquid one particle size
    # thick over them as added mass (see 'links_added_mass')
    if qd.static(legacy_coupler_config.has_rigid_sph):
        particle_size = sph_info.particle_size[None]
        # On GPU, the lanes of a subgroup take consecutive segments of the hash grid, which mostly belong to the same
        # link, and sum their shares over each run of lanes of the same link before a single lane of the run adds them
        # to the link, sparing the atomic operations that every segment would otherwise queue on the same link.
        n_chunks = (n_segments + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
        for i_b, i_chunk_, i_lane in qd.ndrange(n_envs, n_chunks, N_SEGMENT_LANES):
            i_sg_ = i_chunk_ * N_SEGMENT_LANES + i_lane
            i_l = -1
            segment_mass = gs.qd_float(0.0)
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                if i_sg >= n_fem_segments and sph_boundaries.segments_is_wet[i_sg, i_b]:
                    i_g = sph_boundaries.rigid_segments_geom_idx[i_sg - n_fem_segments]
                    i_l = geoms_info.link_idx[i_g]
                    segment_mass = sph_boundaries.rho0[None] * sph_boundaries.segments.area[i_sg_, i_b] * particle_size
            is_tail = i_l >= 0
            if qd.static(N_SEGMENT_LANES > 1):
                i_l_prev, i_l_next = qd_slot_neighbors(i_lane, i_l)
                segment_mass, is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, segment_mass)
            if is_tail:
                func_exact_sum_add(i_l, i_b, segment_mass, sph_boundaries.links_added_mass_sums)
        for i_l, i_b in qd.ndrange(
            *sph_boundaries.links_added_mass.shape, axes=qd.static(eoa(sph_boundaries.links_added_mass))
        ):
            sph_boundaries.links_added_mass[i_l, i_b] = func_exact_sum_take(
                i_l, i_b, sph_boundaries.links_added_mass_sums
            )
        for i_b, i_chunk_, i_lane in qd.ndrange(n_envs, n_chunks, N_SEGMENT_LANES):
            i_sg_ = i_chunk_ * N_SEGMENT_LANES + i_lane
            i_l = -1
            force = qd.Vector.zero(gs.qd_float, 3)
            moment = qd.Vector.zero(gs.qd_float, 3)
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                if i_sg >= n_fem_segments and sph_boundaries.segments_is_wet[i_sg, i_b]:
                    i_g = sph_boundaries.rigid_segments_geom_idx[i_sg - n_fem_segments]
                    i_l_segment = geoms_info.link_idx[i_g]
                    I_l = [i_l_segment, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l_segment
                    if not links_info.is_fixed[I_l]:
                        i_l = i_l_segment
                        mass = links_info.inertial_mass[I_l]
                        segment_mass = (
                            sph_boundaries.rho0[None] * sph_boundaries.segments.area[i_sg_, i_b] * particle_size
                        )
                        force = (
                            sph_boundaries.segments_impulse[i_sg, i_b] / sph_info.substep_dt[None]
                            - segment_mass * sph_info.gravity[i_b]
                        ) * (mass / (mass + sph_boundaries.links_added_mass[i_l, i_b]))
                        # The force acts at the centroid of the segment
                        moment = (sph_boundaries.segments.centroid[i_sg, i_b] - links_state.root_COM[i_l, i_b]).cross(
                            force
                        )
            is_tail = i_l >= 0
            if qd.static(N_SEGMENT_LANES > 1):
                i_l_prev, i_l_next = qd_slot_neighbors(i_lane, i_l)
                for i in qd.static(range(3)):
                    force[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, force[i])
                    moment[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, moment[i])
            if is_tail:
                # The moment summed over the segments of the link is a couple about its center of mass
                func_add_external_wrench(
                    i_l,
                    i_b,
                    links_state.root_COM[i_l, i_b],
                    force,
                    moment,
                    links_state,
                    is_exact=legacy_coupler_config.is_external_wrench_exact,
                )
