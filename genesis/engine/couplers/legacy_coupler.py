from collections.abc import Iterator
import math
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
    func_add_particles_velocity,
    func_get_particles_momentum,
)
from genesis.engine.solvers.pbd_solver import PBDInfo, PBDState
from genesis.engine.solvers.rigid.abd.forward_dynamics import func_vel_at_point
from genesis.engine.solvers.rigid.abd.misc import func_add_external_wrench
from genesis.engine.solvers.rigid.data import (
    EntitiesInfo,
    GeomsInfo,
    GeomsState,
    LinksInfo,
    LinksState,
    RigidData,
    RigidInfo,
)
from genesis.engine.solvers.sph_solver import (
    SPHInfo,
    SPHState,
    func_cubic_kernel,
    func_cubic_kernel_derivative,
    func_liquid_thickness,
    func_segment_dist,
    func_segment_volume,
    kernel_copy_from_reordered,
)
from genesis.grad.bridge import reversed_with
from genesis.options.solvers import LegacyCouplerOptions
from genesis.repr_base import RBC
from genesis.utils.data import (
    ENVS,
    WORKERS,
    Config,
    Data,
    DataItem,
    DataKind,
    Size,
    eoa,
    field,
    is_opted_in,
    iter_data,
    opt_in,
)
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
    qd_rotvec_to_R,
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
from genesis.utils.raycast_qd import (
    closest_point_on_triangle,
    ray_aabb_intersection,
    ray_projection,
    ray_triangle_edges,
    triangle_face_normal,
)
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import (
    ExactSums,
    func_exact_sum_add,
    func_exact_sum_take,
    qd_block_any,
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
SPH_PARTICLES = Size("sph_particles")
SWEEP_PARTICLES = Size("sweep_particles")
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
EDGE_NODES = Size("edge_nodes")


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
    # The pressure solve includes recoil of the rigid body under the mass of its wet layer, one spacing thick
    links_wet_mass: qd.Tensor = field(float, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # The mass of the wet layer summed over the liquid samples on each link
    links_wet_mass_sums: ExactSums = field(labels=RIGID_SPH)
    # The largest extent of the segments of each environment over the substep, which bounds the reach of the particles
    # that look for the segments around them through the hash grid of their centroids
    segments_extent_max: qd.Tensor = field(float, shape=(ENVS,))
    # The boundary each segment belongs to. The geoms of a rigid link move together, so their segments form one
    # boundary: boundary i_l holds the geoms of rigid link i_l, fixed or moving, and each FEM entity forms one boundary
    # after those of the links. The approach velocity of a particle is bounded toward each boundary separately, so two
    # fixed links keep two boundaries.
    segments_boundary_idx: qd.Tensor = field(int, shape=(PARTICLES,), kind=DataKind.CONSTANT)
    # Fixed triangles stay in the local frame of the geom. Each integrates over its three edges directly, with the same
    # Gauss nodes and weights for all triangles.
    fixed_tris_corners: qd.Tensor = field(
        (float, (3, 3)), shape=(FIXED_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    edge_nodes: qd.Tensor = field(float, shape=(EDGE_NODES,), kind=DataKind.CONSTANT)
    edge_weights: qd.Tensor = field(float, shape=(EDGE_NODES,), kind=DataKind.CONSTANT)
    # Triangles touching the support ball of any point of a cell, in triangle order
    fixed_cells_tri_reg: qd.Tensor = field(int, shape=(FIXED_CELLS_TRIS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The index of each fixed geom among the rigid geoms, its boundary (see 'segments_boundary_idx'), the lower corner
    # of its grid, the number of cells of the grid along each axis and the largest extent of its segments
    fixed_geoms_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_boundary_idx: qd.Tensor = field(int, shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    fixed_geoms_grid_lower: qd.Tensor = field(
        (float, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH
    )
    fixed_geoms_grid_res: qd.Tensor = field((int, 3), shape=(FIXED_GEOMS,), kind=DataKind.CONSTANT, labels=FIXED_SPH)
    # The width of the cells of the grids of the fixed geoms
    fixed_cell_size: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT, labels=FIXED_SPH)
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
    links_drop_retention: qd.Tensor = field(float, shape=(RIGID_LINKS,), kind=DataKind.CONSTANT)
    # Number of moving panels indexed in their geom frame. The other segments use the world grid
    n_local_segments: qd.Tensor = field(int, shape=(), kind=DataKind.CONSTANT)
    # Fraction of the angular velocity increment used to advance a free rigid body
    angular_response: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    # Number of particles that can exchange a contact impulse with each rigid link this substep
    links_n_contacts: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # Samples in the layer exchanging tangential stress with each link
    links_n_shear: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # A sample shared by several boundaries needs the reaction resolved by segment, one side at a time
    links_need_segment_impulse: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # Only samples between opposing walls take a squeeze impulse
    links_n_film: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # Velocity towards the faces hit along the relative path
    approach_vel: qd.Tensor = field((float, 3), shape=(SWEEP_PARTICLES, WORKERS))
    links_n_impacts: qd.Tensor = field(int, shape=(RIGID_LINKS, ENVS))
    # About the segment centroid when several links share the particle's support
    segments_angular_impulse: qd.Tensor = field((float, 3), shape=(PARTICLES, ENVS), labels=RIGID_SPH)
    # The moving link hit first by a particle, independent of the pressure neighbors at step start
    swept_link_idx: qd.Tensor = field(int, shape=(SWEEP_PARTICLES, WORKERS))
    # Vector from the swept plane to the particle in the initial frame of the link. Include a particle radius in its
    # length to keep the direction defined even at zero clearance.
    swept_normal: qd.Tensor = field((float, 3), shape=(SWEEP_PARTICLES, WORKERS))
    # Acceleration imparted by the gravity of the rigid solver before any pressure response
    links_gravity: qd.Tensor = field((float, 3), shape=(RIGID_LINKS, ENVS), labels=RIGID_SPH)
    # World-space AABB of each near fixed/local-grid geom, widened by its support radius (see
    # kernel_select_sph_fixed_geoms)
    near_fixed_geoms_lower: qd.Tensor = field((float, 3), shape=(FIXED_GEOMS, ENVS), labels=FIXED_SPH)
    near_fixed_geoms_upper: qd.Tensor = field((float, 3), shape=(FIXED_GEOMS, ENVS), labels=FIXED_SPH)
    # Compact list of particles near multiple boundaries and its per-worker count (see kernel_sph_boundary_contacts)
    multi_bd_particles_idx: qd.Tensor = field(int, shape=(SPH_PARTICLES, WORKERS))
    n_multi_bd_particles: qd.Tensor = field(int, shape=(WORKERS,))
    # Non-zero when any environment in the current worker batch has a swept rigid impact
    has_swept_impacts: qd.Tensor = field(int, shape=())
    # Non-zero when any rigid link in the environment needs the segment-level impulse loop
    has_link_needing_segment_impulse: qd.Tensor = field(int, shape=(ENVS,), labels=RIGID_SPH)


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
    # Rigid surfaces with a spatial index in the frame of the geom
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
    # Share particles across GPU lanes together with the SPH solver. Segments stay cooperative up to 32 per core because
    # only wet segments carry work.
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
        self._has_world_grid = False

        # The MPM and PBD particles and the FEM vertices collide with the rigid geoms through their SDF
        opt_in(SDFInfo, cond=lambda: any([self.rigid_couplings[i] for i in (0, 2, 3)]))
        # The surfaces of the FEM entities and of the rigid geoms are moving boundaries of the SPH liquid
        opt_in(SPHState.boundary, cond=lambda: self.has_fem_sph or bool(self.rigid_sph_geoms))

        # A squeeze impulse requires two distinct boundaries and a rigid link that can respond
        def needs_film_history() -> bool:
            geoms = self.rigid_sph_geoms
            return any(not geom.is_fixed for geom in geoms) and (
                self.has_fem_sph or len({geom.link.idx for geom in geoms}) > 1
            )

        opt_in(SPHState.boundary.film, cond=needs_film_history)
        # Four links fit in the contact solve. Only merged boundaries and FEM need segment shares of the contact impulse.
        opt_in(
            SPHState.boundary.boundaries_impulse_coef,
            cond=lambda: self.has_fem_sph or len({geom.link.idx for geom in self.rigid_sph_geoms}) > 4,
        )
        # Make the rigid reaction independent of the order in which wet segments reach the link
        opt_in(
            RigidData.dyn_state.links.cfrc_external_sums,
            cond=lambda: bool(self.rigid_sph_geoms) and is_opted_in(SPHState.envs_solve.sums),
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
        links = self.rigid_solver.links
        for entity in self.rigid_solver.entities:
            for link in entity.links:
                for geom in link.geoms:
                    if not geom.needs_coup:
                        continue
                    if geom.type == gs.GEOM_TYPE.PLANE and link.is_fixed:
                        # This check precedes the rigid build. Compose the plane pose from the link descriptions.
                        variant_links = None
                        if link._variant_geom_ranges is not None:
                            for variant, (start, end) in zip(entity.desc.variants[1:], link._variant_geom_ranges[1:]):
                                if start <= geom.idx < end:
                                    variant_links = variant.links
                                    break
                        pos, quat = geom.init_pos, geom.init_quat
                        link_idx = link.idx
                        while link_idx >= 0:
                            ancestor = links[link_idx]
                            desc = ancestor.desc if variant_links is None else variant_links[ancestor.idx_local]
                            pos, quat = gu.transform_pos_quat_by_trans_quat(pos, quat, desc.pos, desc.quat)
                            link_idx = ancestor.parent_idx
                        normal = gu.transform_by_quat(geom.data[:3], quat)
                        distances = np.dot(domain_corners - pos, normal)
                        if distances.min() > -self.sph_solver.support_radius or distances.max() <= 0.0:
                            continue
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
        geoms = self.rigid_sph_geoms
        is_grid_local = not self.has_fem_sph and not any(geom.type == gs.GEOM_TYPE.PLANE for geom in geoms)
        has_rigid_sph, has_fixed_rigid_sph = self._build_sph_boundaries(geoms, is_grid_local)
        self._has_world_grid = not is_grid_local and (has_rigid_sph or self.has_fem_sph)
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
            enable_cooperative_particles=self.sph_solver.sph_config.log2_n_neighbor_lanes > 0,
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

    def _build_sph_boundaries(
        self,
        geoms: list["RigidGeom"],
        is_grid_local: bool,
    ) -> tuple[bool, bool]:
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
        geoms_pos = qd_to_numpy(self.rigid_solver.dyn_state.geoms.pos, transpose=True)
        geoms_quat = qd_to_numpy(self.rigid_solver.dyn_state.geoms.quat, transpose=True)
        # The fixed geoms other than the planes may stand anywhere in each environment, so their triangles stay in the
        # frame of their geom (see 'fixed_tris_corners'). The planes take their segments apart.
        particle_size = self.sph_solver.particle_size
        rigid_tris_is_plane = np.repeat(
            np.array([geom.type == gs.GEOM_TYPE.PLANE for geom in geoms], dtype=bool),
            [len(geom.init_faces) for geom in geoms],
        )
        # Split long edges to bound the number of grid cells each fixed triangle overlaps and the number of rows and
        # columns each moving triangle needs.
        n_split_max = 16
        (tris_idx,) = np.nonzero(~rigid_tris_is_plane)
        parts_tri_idx, parts_bary = split_triangles(rigid_tris_verts_pos[tris_idx], n_split_max * particle_size)
        parts_idx = tris_idx[parts_tri_idx]
        tris_corners = np.einsum("nci,nij->ncj", parts_bary, rigid_tris_verts_pos[parts_idx])
        # A triangle with two corners at the same position bounds no solid, and the direction of the edge joining them is
        # undefined. It is left out here, at the precision the kernels read it, since the area they compute may round to
        # a positive value. Any other sliver stays, as leaving it out would open a crack between its neighbors.
        tris_corners = tris_corners.astype(gs.np_float)
        has_area = (tris_corners != np.roll(tris_corners, -1, axis=1)).any(axis=-1).all(axis=-1)
        parts_idx, tris_corners = parts_idx[has_area], tris_corners[has_area]
        # The corners turn so that the first one faces the shortest edge, the winding kept
        tris_edges_len = np.linalg.norm(tris_corners - np.roll(tris_corners, -1, axis=1), axis=-1)
        corners_order = (tris_edges_len.argmin(axis=-1)[:, None] + 2 + np.arange(3)) % 3
        tris_corners = np.take_along_axis(tris_corners, corners_order[..., None], axis=1)
        tris_edges_len = np.take_along_axis(tris_edges_len, corners_order, axis=1)
        # On rigid meshes the panel integral resolves the kernel inside the face. The diameter bounds the span of the
        # velocity samples used for the reaction.
        segment_size = 2.0 * self.sph_solver.support_radius if is_grid_local else particle_size
        n_regular = np.clip(np.ceil(tris_edges_len.max(axis=-1) / segment_size), 1, n_split_max).astype(gs.np_int)
        # The longest edge of the parts of each fan: along the rays, across them, and the diagonals of the cells beyond
        # the first row, the longest at the extreme cells
        fan_n_along, fan_n_across = [
            n.reshape(-1)
            for n in np.meshgrid(np.arange(1, n_split_max + 1), np.arange(1, n_split_max + 1), indexing="ij")
        ]
        tris_split = 256 * n_regular
        # A fan holds at least as many parts across as its opposite edge needs, times twice as many rows as its rays
        # need, so that only the triangles whose regular grid holds more parts look for a fan, the thin ones
        fan_n_parts_min = np.ceil(tris_edges_len[:, 1] / segment_size) * (
            2 * np.ceil(np.maximum(tris_edges_len[:, 0], tris_edges_len[:, 2]) / segment_size) - 1
        )
        (tris_thin_idx,) = np.nonzero(fan_n_parts_min < n_regular**2)
        for chunk in np.array_split(tris_thin_idx, max(1, len(tris_thin_idx) // 16384)):
            corners = tris_corners[chunk, None]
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
                parts_edge_max <= segment_size * (1.0 + 1e-6),
                fan_n_across * (2 * fan_n_along - 1),
                np.inf,
            )
            i_fan = fan_n_parts.argmin(axis=-1)
            is_fan = fan_n_parts[np.arange(len(chunk)), i_fan] < n_regular[chunk] ** 2
            tris_split[chunk] = np.where(
                is_fan, 65536 + 256 * fan_n_along[i_fan] + fan_n_across[i_fan], 256 * n_regular[chunk]
            )
        # Orient regular grids from the corner with the widest angle to minimize skew. The same cyclic ordering fixes
        # the order of the edge sums on stationary faces.
        is_regular = tris_split < 65536
        tris_corners[is_regular] = np.take_along_axis(
            tris_corners[is_regular],
            ((tris_edges_len[is_regular].argmax(axis=-1)[:, None] + 2 + np.arange(3)) % 3)[..., None],
            axis=1,
        )
        # Moving segments enter the spatial hash every substep. With local grids, panel integration resolves each face
        # analytically without further subdivision beyond the initial split.
        is_fixed = rigid_tris_is_fixed[parts_idx]
        (moving_idx,) = np.nonzero(~is_fixed)
        if is_grid_local:
            segments_geom_idx_parts = [rigid_tris_geom_idx[parts_idx[moving_idx]]]
            segments_corners_parts = [tris_corners[moving_idx]]
        else:
            moving_split = tris_split[moving_idx]
            n_along, n_across = moving_split // 256 % 256, moving_split % 256
            n_segments = np.where(n_across == 0, n_along**2, (2 * n_along - 1) * n_across)
            segment_tris = np.repeat(moving_idx, n_segments)
            local_idx = np.arange(len(segment_tris)) - np.repeat(np.cumsum(n_segments) - n_segments, n_segments)
            corners_grid = np.empty((len(segment_tris), 3, 2))
            for is_fan_grid in (False, True):
                grid_mask = is_regular[segment_tris] != is_fan_grid
                grid = tris_split[segment_tris[grid_mask]]
                along = (grid // 256 % 256)[:, None]
                part = local_idx[grid_mask]
                if is_fan_grid:
                    # The first row has one segment per column and every later row has two
                    across = grid % 256
                    row, col = np.divmod(part, across)
                    is_down = (row % 2 == 1)[:, None]
                    s_grid = ((row[:, None] + 1) // 2 + np.where(is_down, [0, 1, 0], [0, 1, 1])) / along
                    t_grid = (col[:, None] + np.where(is_down, [0, 1, 1], [0, 0, 1])) / across[:, None]
                    corners_grid[grid_mask, :, 0] = s_grid * (1.0 - t_grid)
                    corners_grid[grid_mask, :, 1] = s_grid * t_grid
                else:
                    # Row r of the regular grid has 2r + 1 segments, starting at index r squared
                    row = np.floor(np.sqrt(part))
                    col = part - row**2
                    is_down = (col % 2 == 1)[:, None]
                    corners_grid[grid_mask, :, 0] = (
                        (row - col // 2)[:, None] + np.where(is_down, [0, 0, -1], [0, 1, 0])
                    ) / along
                    corners_grid[grid_mask, :, 1] = (
                        (col // 2)[:, None] + np.where(is_down, [0, 1, 1], [0, 0, 1])
                    ) / along
            corners_bary = np.concatenate([1.0 - corners_grid.sum(axis=-1, keepdims=True), corners_grid], axis=-1)
            segments_geom_idx_parts = [rigid_tris_geom_idx[parts_idx[segment_tris]]]
            segments_corners_parts = [corners_bary @ tris_corners[segment_tris]]

        # Register each triangle in the cells whose box can lie within the wall kernel radius of it. A query then visits
        # just the cell of the particle, with no duplicate triangles.
        fixed_tris_corners = tris_corners[is_fixed]
        edge_nodes, edge_weights = np.polynomial.legendre.leggauss(8)
        grid_geoms = rigid_tris_geom_idx[parts_idx[is_fixed]]
        panel_radius = float(self.sph_solver.sph_info.wall_radius[None]) * (1.0 + 1e-5)
        lower = fixed_tris_corners.min(axis=1) - panel_radius
        upper = fixed_tris_corners.max(axis=1) + panel_radius
        if is_grid_local:
            # Each mesh keeps its own index. Moving panels precede the fixed faces in the registration, with the same
            # indices as their reaction impulses.
            seg_corners = segments_corners_parts[0]
            grid_geoms = np.concatenate((segments_geom_idx_parts[0], grid_geoms))
            lower = np.concatenate((seg_corners.min(axis=1) - panel_radius, lower))
            upper = np.concatenate((seg_corners.max(axis=1) + panel_radius, upper))
        fixed_geoms_idx, fixed_tris_fixed_geom_idx = np.unique(grid_geoms, return_inverse=True)
        fixed_tris_fixed_geom_idx = fixed_tris_fixed_geom_idx.reshape(-1)
        fixed_cell_size = self.sph_solver.particle_size
        fixed_geoms_grid_lower = np.full((len(fixed_geoms_idx), 3), np.inf)
        fixed_geoms_grid_upper = np.full((len(fixed_geoms_idx), 3), -np.inf)
        np.minimum.at(fixed_geoms_grid_lower, fixed_tris_fixed_geom_idx, lower)
        np.maximum.at(fixed_geoms_grid_upper, fixed_tris_fixed_geom_idx, upper)
        fixed_geoms_grid_res = (
            np.floor((fixed_geoms_grid_upper - fixed_geoms_grid_lower) / fixed_cell_size).astype(gs.np_int) + 1
        )
        if max([math.prod(grid_res) for grid_res in fixed_geoms_grid_res.tolist()], default=0) >= 2**31:
            gs.raise_exception(
                "A fixed rigid geom coupled with the SPH liquid spans more cells of its grid than an index holds."
            )
        tris_grid_lower = fixed_geoms_grid_lower[fixed_tris_fixed_geom_idx]
        tris_grid_res = fixed_geoms_grid_res[fixed_tris_fixed_geom_idx]
        tris_cell_lo = np.floor((lower - tris_grid_lower) / fixed_cell_size).astype(gs.np_int)
        tris_cell_hi = np.floor((upper - tris_grid_lower) / fixed_cell_size).astype(gs.np_int)
        counts = tris_cell_hi - tris_cell_lo + 1
        n_cells = counts.prod(axis=1)
        if n_cells.sum() >= 2**31:
            gs.raise_exception("The fixed SPH boundaries need more triangle references than an index holds.")
        regs_tri_reg = np.repeat(np.arange(len(counts), dtype=gs.np_int), n_cells)
        offset = np.arange(len(regs_tri_reg)) - (n_cells.cumsum() - n_cells)[regs_tri_reg]
        ny, nz = counts[regs_tri_reg, 1], counts[regs_tri_reg, 2]
        regs_cell = tris_cell_lo[regs_tri_reg] + np.column_stack((offset // (ny * nz), offset // nz % ny, offset % nz))
        if len(regs_tri_reg) > 0:
            corners = np.concatenate((seg_corners, fixed_tris_corners)) if is_grid_local else fixed_tris_corners
            half_cell = 0.5 * fixed_cell_size
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            support_plane = panel_radius * lengths + half_cell * np.abs(normals).sum(axis=1)
            # Outward edge-plane normals bound the triangular prism around each face
            edge_out = np.empty((len(corners), 3, 3), dtype=corners.dtype)
            edge_support = np.empty((len(corners), 3), dtype=corners.dtype)
            for k in range(3):
                e = corners[:, (k + 1) % 3] - corners[:, k]
                out_k = np.cross(e, normals)
                out_len = np.linalg.norm(out_k, axis=1)
                edge_out[:, k] = out_k
                edge_support[:, k] = panel_radius * out_len + half_cell * np.abs(out_k).sum(axis=1)
            tri_lo = corners.min(axis=1)
            tri_hi = corners.max(axis=1)
            tri_cent = corners.mean(axis=1)
            tri_ext = np.linalg.norm(corners - tri_cent[:, None, :], axis=-1).max(axis=1)
            cell_diag_r = panel_radius + math.sqrt(3.0) * half_cell
            support_mask = np.empty(len(regs_tri_reg), dtype=bool)
            for start in range(0, len(regs_tri_reg), 65536):
                span = slice(start, start + 65536)
                tri = regs_tri_reg[span]
                clo = tris_grid_lower[tri] + regs_cell[span] * fixed_cell_size
                chi = clo + fixed_cell_size
                p_center = clo + half_cell
                # 1. Exact box-to-plane distance
                mask = np.abs(np.einsum("ni,ni->n", p_center - corners[tri, 0], normals[tri])) <= support_plane[tri]
                # 2. Exact box-to-box Euclidean distance
                gap = np.maximum(0.0, np.maximum(tri_lo[tri] - chi, clo - tri_hi[tri]))
                mask &= (gap * gap).sum(axis=1) <= panel_radius**2
                # 3. Exact box-to-outward-edge half-spaces
                for k in range(3):
                    mask &= np.einsum("ni,ni->n", p_center - corners[tri, k], edge_out[tri, k]) <= edge_support[tri, k]
                # 4. Bounding sphere around triangle centroid vs cell circumsphere
                d_cent = np.linalg.norm(p_center - tri_cent[tri], axis=1)
                mask &= d_cent <= cell_diag_r + tri_ext[tri]
                support_mask[span] = mask
            regs_cell, regs_tri_reg = regs_cell[support_mask], regs_tri_reg[support_mask]
        regs_res = tris_grid_res[regs_tri_reg]
        regs_grid_idx = (regs_cell[:, 0] * regs_res[:, 1] + regs_cell[:, 1]) * regs_res[:, 2] + regs_cell[:, 2]
        regs_geom_idx = fixed_tris_fixed_geom_idx[regs_tri_reg]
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
                # Each plane must be clipped in the frame of an environment where its variant is active.
                if geom.active_envs_idx is not None and not len(geom.active_envs_idx):
                    continue
                i_env = 0 if geom.active_envs_idx is None else geom.active_envs_idx[0]
                geom_pos, geom_quat = geoms_pos[i_env, geom.idx], geoms_quat[i_env, geom.idx]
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

        geoms_boundary_idx = np.array([geom.link.idx for geom in self.rigid_solver.geoms], dtype=gs.np_int)
        fixed_boundary_idx = geoms_boundary_idx[fixed_geoms_idx]
        n_particles = self.sph_solver.n_particles
        n_local_segments = len(rigid_segments_geom_idx) if is_grid_local else 0
        self.sph_boundaries = SPHBoundaries(
            sizes=dict(
                workers=self.sph_solver.sph_state.wall_grad.shape[1],
                sph_particles=n_particles,
                sweep_particles=n_particles if n_local_segments else 0,
                particles=len(fem_segments_tri_idx) + len(rigid_segments_geom_idx),
                envs=self.n_envs_,
                quad_points=len(quad_points_weight),
                edge_nodes=len(edge_nodes),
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
                **hash_grid_sizes(n_slots=1 if is_grid_local else math.prod(self.sph_solver.hash_grid_res)),
            ),
            values=dict(
                hash_grid=dict(cell_size=self.sph_solver.hash_grid_cell_size, grid_res=self.sph_solver.hash_grid_res),
                n_local_segments=n_local_segments,
                angular_response=1.0 if self.rigid_solver.rigid_config.integrator == gs.integrator.Euler else 0.5,
                fixed_cell_size=fixed_cell_size,
            ),
            # The lanes of a subgroup read the segments of one environment side by side
            layout={
                SPHBoundaries.segments.corners: (3, 1, 2, 0),
                (SPHBoundaries.segments.normal, SPHBoundaries.segments.vel): (2, 1, 0),
            },
            env_first={
                (
                    SPHBoundaries.approach_vel,
                    SPHBoundaries.swept_normal,
                    SPHBoundaries.swept_link_idx,
                    SPHBoundaries.multi_bd_particles_idx,
                    SPHBoundaries.segments.centroid,
                    SPHBoundaries.segments.area,
                    SPHBoundaries.segments.is_active,
                    SPHBoundaries.segments.extent,
                ): True,
                (
                    SPHBoundaries.hash_grid,
                    SPHBoundaries.segments_impulse,
                    SPHBoundaries.segments_angular_impulse,
                    SPHBoundaries.geoms_is_active,
                    SPHBoundaries.segments_is_wet,
                    SPHBoundaries.links_wet_mass,
                    SPHBoundaries.near_fixed_geoms_idx,
                    SPHBoundaries.near_fixed_geoms_lower,
                    SPHBoundaries.near_fixed_geoms_upper,
                ): False,
            },
            unused={
                FEM_SPH: not has_fem_sph,
                RIGID_SPH: not has_rigid_sph,
                FIXED_SPH: not has_fixed_rigid_sph,
                (
                    SPHBoundaries.links_n_impacts,
                    SPHBoundaries.approach_vel,
                    SPHBoundaries.swept_link_idx,
                    SPHBoundaries.swept_normal,
                    SPHBoundaries.has_swept_impacts,
                ): not has_rigid_sph,
                (SPHBoundaries.geoms_is_active, SPHBoundaries.links_drop_retention): not (
                    has_rigid_sph or has_fixed_rigid_sph
                ),
            },
        )
        if has_rigid_sph or has_fixed_rigid_sph:
            retention = np.array(
                [link.entity.material.sph_drop_retention for link in self.rigid_solver.links], dtype=gs.np_float
            )
            self.sph_boundaries.links_drop_retention.from_numpy(retention)
        self.sph_boundaries.edge_nodes.from_numpy(edge_nodes.astype(gs.np_float, copy=False))
        self.sph_boundaries.edge_weights.from_numpy(edge_weights.astype(gs.np_float, copy=False))
        self.sph_boundaries.quad_points_bary.from_numpy(quad_points_bary)
        fem_tris_entity_idx = np.repeat(
            np.arange(len(self.fem_solver.entities)),
            [len(entity.surface_triangles) for entity in self.fem_solver.entities],
        )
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
            self.sph_boundaries.links_wet_mass_sums.bins_unit.from_numpy(
                2.0 ** np.array([-40.0, -8.0, 24.0], dtype=gs.np_float)
            )
        if has_fixed_rigid_sph:
            # FIXME: quadrants#1100 - from_numpy holds as much memory as it uploads on a unified-memory GPU, so these
            # arrays, scaling with the area of the fixed geoms, go through their zero-copy view.
            for array, values in (
                (self.sph_boundaries.fixed_tris_corners, fixed_tris_corners),
                (self.sph_boundaries.fixed_cells_tri_reg, fixed_cells_tri_reg),
                (self.sph_boundaries.fixed_geoms_idx, fixed_geoms_idx),
                (self.sph_boundaries.fixed_geoms_boundary_idx, fixed_boundary_idx),
                (self.sph_boundaries.fixed_geoms_grid_lower, fixed_geoms_grid_lower),
                (self.sph_boundaries.fixed_geoms_grid_res, fixed_geoms_grid_res),
                (self.sph_boundaries.fixed_geoms_is_dense, fixed_geoms_is_dense),
                (self.sph_boundaries.fixed_geoms_cell_start, fixed_geoms_cell_start),
                (self.sph_boundaries.fixed_geoms_sparse_cell_offset, fixed_geoms_sparse_cell_offset),
                (self.sph_boundaries.fixed_cells_tri_start, fixed_cells_tri_start),
            ):
                if len(values) > 0:
                    qd_from_torch(array, tensor=torch.from_numpy(values))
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
        offset = 0.5 * self.sph_solver.particle_size
        # A regular sample rests exactly at the offset. Its stored world position and the surface it rests on each round
        # at simulation precision before the distance query in double precision.
        distance_tol = np.finfo(gs.np_float).eps * (np.linalg.norm(particles_pos, axis=1) + offset)
        is_inside = np.zeros((len(particles_pos), self.n_envs_), dtype=bool)
        # The variants of a heterogeneous entity may start at other poses in the environments where they are active, so
        # each group of environments takes the poses of its first one
        tris_is_active, envs_tris_group = np.unique(geoms_is_active[rigid_tris_geom_idx].T, axis=0, return_inverse=True)
        for i_group, tris_is_active_group in enumerate(tris_is_active):
            i_env = np.flatnonzero(envs_tris_group.reshape(-1) == i_group)[0]
            group_tris_verts_pos_world = gu.transform_by_trans_quat(
                rigid_tris_verts_pos,
                geoms_pos[i_env, rigid_tris_geom_idx, None],
                geoms_quat[i_env, rigid_tris_geom_idx, None],
            )
            closed_tris_verts_pos = np.concatenate(
                [fem_tris_verts_pos, group_tris_verts_pos_world[tris_is_active_group & rigid_tris_is_closed]]
            )
            if len(closed_tris_verts_pos) == 0:
                continue
            signed_dist, _, closest, _ = igl.signed_distance(
                particles_pos.astype(np.float64),
                closed_tris_verts_pos.reshape((-1, 3)).astype(np.float64),
                np.arange(closed_tris_verts_pos.size // 3, dtype=np.int64).reshape((-1, 3)),
                sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
            )
            # Fast winding numbers approximate the sign with a continuous value. Its magnitude scales the signed
            # distance, so use the closest point for the distance itself.
            particles_dist = np.linalg.norm(particles_pos - closest, axis=1)
            is_displaced = (signed_dist < 0.0) | (particles_dist + distance_tol < offset)
            is_inside[:, envs_tris_group.reshape(-1) == i_group] = is_displaced[:, None]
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
        if self.sph_solver.sph_config.has_boundary:
            # The substep of the liquid starts here instead of in 'SPHSolver.substep_pre_coupling'
            self.sph_solver.apply_emissions()
            if self.legacy_coupler_config.has_fixed_rigid_sph:
                kernel_select_sph_fixed_geoms(
                    self.rigid_solver.dyn_state.geoms,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.legacy_coupler_info,
                )
            if self._has_world_grid:
                kernel_index_sph_segments(
                    self.fem_solver.fem_state,
                    self.rigid_solver.dyn_state.geoms,
                    self.sph_boundaries,
                    self.fem_solver.fem_info,
                    self.legacy_coupler_config,
                )
            kernel_build_sph_grids(
                self.fem_solver.fem_state,
                self.sph_solver.sph_state,
                self.rigid_solver.dyn_state.geoms,
                self.sph_boundaries,
                self.fem_solver.fem_info,
                self.legacy_coupler_info,
                self.legacy_coupler_config,
            )
            n_workers = self.sph_solver.sph_state.wall_grad.shape[1]
            for i_b_start in range(0, self.n_envs_, n_workers):
                n_envs = min(n_workers, self.n_envs_ - i_b_start)
                kernel_prepare_sph_boundaries(
                    i_b_start,
                    n_envs,
                    self.sph_solver.sph_state,
                    self.rigid_solver.dyn_state.geoms,
                    self.rigid_solver.dyn_state.links,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.rigid_solver.dyn_info.links,
                    self.rigid_solver.dyn_info.entities,
                    self.rigid_solver.rigid_info,
                    self.legacy_coupler_info,
                    self.legacy_coupler_config,
                )

                # The rigid solver consumes external forces in its pre-coupling step. Solve against the current boundary
                # velocities and apply the reaction before the links advance, all in the same substep.
                boundaries_acc = self.sph_boundaries.links_gravity if self.legacy_coupler_config.has_rigid_sph else None
                self.sph_solver.advance_velocity(i_b_start, n_envs, boundaries_acc)
                if self.legacy_coupler_config.has_rigid_sph and self._has_world_grid:
                    kernel_sph_crossings(
                        i_b_start,
                        n_envs,
                        self.sph_solver.sph_state,
                        self.rigid_solver.dyn_state.links,
                        self.sph_boundaries,
                        self.sph_solver.sph_info,
                        self.rigid_solver.dyn_info.links,
                        self.legacy_coupler_config,
                    )
                kernel_sph_boundary_contacts(
                    i_b_start,
                    n_envs,
                    self.sph_solver.sph_state,
                    self.rigid_solver.dyn_state.geoms,
                    self.rigid_solver.dyn_state.links,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.rigid_solver.dyn_info.geoms,
                    self.rigid_solver.dyn_info.links,
                    self.rigid_solver.dyn_info.entities,
                    self.legacy_coupler_info,
                    self.legacy_coupler_config,
                )
                kernel_sph_boundaries_impulse(
                    i_b_start,
                    n_envs,
                    self.sph_solver.sph_state,
                    self.rigid_solver.dyn_state.links,
                    self.sph_boundaries,
                    self.sph_solver.sph_info,
                    self.rigid_solver.dyn_info.links,
                    self.legacy_coupler_config,
                )
                # Flush the exact sums before rigid integration so they act at the same time as forces applied directly
                # to links.
                if self.legacy_coupler_config.is_external_wrench_exact:
                    self.rigid_solver.flush_external_wrenches(i_b_start, n_envs)

                if self.legacy_coupler_config.has_fixed_rigid_sph:
                    kernel_sweep_sph_walls(
                        i_b_start,
                        n_envs,
                        self.sph_solver.sph_state,
                        self.rigid_solver.dyn_state.geoms,
                        self.rigid_solver.dyn_state.links,
                        self.sph_boundaries,
                        self.sph_solver.sph_info,
                        self.rigid_solver.dyn_info.links,
                        self.rigid_solver.dyn_info.entities,
                        self.rigid_solver.rigid_info,
                        self.legacy_coupler_info,
                        self.legacy_coupler_config,
                    )
                    if self.legacy_coupler_config.has_rigid_sph and not self._has_world_grid:
                        for i_iter in range(4):
                            kernel_apply_sph_impacts(
                                i_b_start,
                                n_envs,
                                self.sph_solver.sph_state,
                                self.rigid_solver.dyn_state.links,
                                self.sph_boundaries,
                                self.sph_solver.sph_info,
                                self.rigid_solver.dyn_info.links,
                                self.rigid_solver.dyn_info.entities,
                                self.rigid_solver.rigid_info,
                                self.legacy_coupler_config,
                                first=i_iter == 0,
                            )
                            if self.legacy_coupler_config.is_external_wrench_exact:
                                self.rigid_solver.flush_external_wrenches(i_b_start, n_envs)
                kernel_copy_from_reordered(i_b_start, n_envs, self.sph_solver.sph_state)

        # preprocess for MPM CPIC
        if self.legacy_coupler_config.has_rigid_mpm and self.mpm_solver.enable_CPIC:
            # The side of the rigid surfaces each particle lies on is found before 'MPMSolver.substep_pre_coupling'
            self.mpm_solver.apply_emissions()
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
    is_reordered: qd.template(),
):
    """
    Return the velocity of a cell of the MPM grid once it exchanged momentum with the particles of a solver it holds.

    Exchange enough momentum to bring the cell and the particles to the same center-of-mass velocity.
    Only particles that can receive the impulse contribute to the mass and momentum of the exchange.
    """
    particles_momentum, particles_mass = func_get_particles_momentum(
        i_b, pos, particles_is_moved, particles, hash_grid, particles_info, half_size, n_cells, is_reordered
    )
    if particles_mass > 0.0:
        vel_mean = particles_momentum / particles_mass
        dv = (vel - vel_mean) * (mass / (mass + particles_mass))
        func_add_particles_velocity(
            i_b, pos, dv, particles_is_moved, particles, hash_grid, half_size, n_cells, is_reordered
        )
        vel = vel_mean + dv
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
                    sph_state.particles.is_active,
                    sph_state.particles,
                    sph_state.hash_grid,
                    sph_info.particles,
                    half_size,
                    legacy_coupler_info.mpm_sph_stencil_size[None],
                    is_reordered=False,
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
                    is_reordered=True,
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
    geom_quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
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
            box_lower = sph_boundaries.near_fixed_geoms_lower[i_src - 1, i_b]
            box_upper = sph_boundaries.near_fixed_geoms_upper[i_src - 1, i_b]
            if (pos >= box_lower).all() and (pos <= box_upper).all():
                i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
                i_g = sph_boundaries.fixed_geoms_idx[i_fg]
                if sph_boundaries.geoms_is_active[i_g, i_b]:
                    geom_quat = geoms_state.quat[i_g, i_b]
                    pos_src = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], geom_quat)
                    cell_size = sph_boundaries.fixed_cell_size[None]
                    grid_lower = sph_boundaries.fixed_geoms_grid_lower[i_fg]
                    cell_start = qd.floor((pos_src - grid_lower) / cell_size, gs.qd_int)
                    if (cell_start >= 0).all() and (cell_start < sph_boundaries.fixed_geoms_grid_res[i_fg]).all():
                        n_cells = qd.Vector([1, 1, 1], dt=gs.qd_int)
    return pos_src, geom_quat, cell_start, n_cells, cell_origin, cell_size, reach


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

    The cell of a fixed geom is found at its index in the grid of a dense geom, and by bisection over the indices in its
    grid of the cells holding triangles otherwise. The items of the hash grid of the world frame are segments, those of
    a fixed geom triangles (see func_boundary_walk).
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
def func_panel_primitives(q: float):
    """Return H(1)-H(q) and H(1)-A(q) for H'=qW, F'=q^2W, A=H-F/q in units of support radius."""
    h = gs.qd_float(0.0)
    a = gs.qd_float(0.0)
    if q <= 0.5:
        q_sq = q**2
        h = 0.0875 - q_sq * (0.5 + q_sq * (1.2 * q - 1.5))
        a = 0.0875 - q_sq * (1.0 / 6.0 + q_sq * (0.2 * q - 0.3))
    else:
        u = 1.0 - q
        u_fourth = (u**2) ** 2
        h = u_fourth * (0.5 - 0.4 * u)
        a = (1.0 / 32.0 - u_fourth * u * (0.1 - u / 15.0)) / q
    return h, a


@qd.func
def func_integrate_panel(
    pos: qd.types.vector(3),
    gravity: qd.types.vector(3),
    corners: qd.types.matrix(3, 3),
    sph_boundaries: SPHBoundaries,
    support_radius: float,
    w_norm: float,
):
    """Integrate one triangle by the planar divergence theorem in its current frame.

    Each edge bounds a signed wedge from the point's projection. The radial part integrates analytically. Only the span
    of the edge inside the kernel needs line quadrature.
    """
    volume = gs.qd_float(0.0)
    grad = qd.Vector.zero(gs.qd_float, 3)
    moment = qd.Vector.zero(gs.qd_float, 3)
    dist = gs.qd_float(1e9)
    cross = (corners[1, :] - corners[0, :]).cross(corners[2, :] - corners[0, :])
    # The area scales with length squared. An absolute epsilon here would remove nondegenerate faces when the same
    # geometry is expressed at smaller scales.
    area_twice = cross.norm()
    normal = cross / qd.select(area_twice > 0.0, area_twice, 1.0)
    inv_support_radius = 1.0 / support_radius
    d = (corners[0, :] - pos).dot(normal) * inv_support_radius
    height = qd.abs(d)
    contact_normal = qd.Vector.zero(gs.qd_float, 3)
    if height < 1.0 and area_twice > 0.0:
        offsets = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i in qd.static(range(3)):
            offsets[i, :] = (corners[i, :] - pos) * inv_support_radius
        d_sq = d**2
        radius_sq = 1.0 - d_sq
        nearest_sq = radius_sq
        is_inside = True
        b_vec = qd.Vector.zero(gs.qd_float, 3)
        low_vec = qd.Vector.zero(gs.qd_float, 3)
        high_vec = qd.Vector.zero(gs.qd_float, 3)
        outward_mat = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i in qd.static(range(3)):
            start = offsets[i, :]
            end = offsets[(i + 1) % 3, :]
            # The offsets to the point round the corners of a short edge to the same position
            edge = corners[(i + 1) % 3, :] - corners[i, :]
            tangent = edge / edge.norm()
            outward = tangent.cross(normal)
            b = start.dot(outward)
            low = start.dot(tangent)
            high = end.dot(tangent)
            b_vec[i] = b
            low_vec[i] = low
            high_vec[i] = high
            outward_mat[i, :] = outward
            is_inside = is_inside and b >= 0.0
            nearest_sq = qd.min(nearest_sq, b**2 + qd.max(low, -high, 0.0) ** 2)
        if is_inside:
            nearest_sq = 0.0
            if d <= 0.0:
                contact_normal = normal
        if nearest_sq < radius_sq:
            hd, ad = func_panel_primitives(height)
            area_weight = gs.qd_float(0.0)
            first = gs.qd_float(0.0)
            sign = qd.select(d < 0.0, -1.0, 1.0)
            for i in qd.static(range(3)):
                b = b_vec[i]
                b_sq = b**2
                low = low_vec[i]
                high = high_vec[i]
                outward = outward_mat[i, :]
                limit = qd.sqrt(qd.max(radius_sq - b_sq, 0.0))
                left = qd.math.clamp(low, -limit, limit)
                right = qd.math.clamp(high, -limit, limit)
                # An edge through the projected center spans a wedge of zero area. When the entire edge lies inside
                # the support circle (left == low and right == high), the two boundary-arc atan2 terms cancel identically.
                has_area = qd.abs(b) > 0.0
                angle = gs.qd_float(0.0)
                if has_area and not (right > left and left == low and right == high):
                    angle = qd.atan2(b * (high - low), b_sq + low * high)
                    if right > left:
                        angle = angle - qd.atan2(b * (right - left), b_sq + left * right)
                if right > left:
                    # The solid angle of the part of the wedge inside the support
                    sl = qd.sqrt(d_sq + b_sq + left**2)
                    sr = qd.sqrt(d_sq + b_sq + right**2)
                    solid = gs.qd_float(0.0)
                    if has_area:
                        solid = (
                            2.0
                            * sign
                            * qd.atan2(b * (right - left), (sl + height) * (sr + height) + b_sq + left * right)
                        )
                    vol_sum = gs.qd_float(0.0)
                    grad_sum = gs.qd_float(0.0)
                    moment_sum = gs.qd_float(0.0)
                    half = (right - left) * 0.5
                    mid = (right + left) * 0.5
                    for i_q in range(sph_boundaries.edge_weights.shape[0]):
                        y = mid + half * sph_boundaries.edge_nodes[i_q]
                        w = sph_boundaries.edge_weights[i_q]
                        r_sq = b_sq + y**2
                        h, a = func_panel_primitives(q=qd.sqrt(d_sq + r_sq))
                        if r_sq > 0.0:
                            w_inv_r_sq = w / r_sq
                            vol_sum = vol_sum + (ad - a) * w_inv_r_sq
                            grad_sum = grad_sum + (hd - h) * w_inv_r_sq
                        moment_sum = moment_sum - h * w
                    volume = volume + d * b * half * vol_sum - solid / 32.0
                    area_weight = area_weight + b * half * grad_sum
                    first = first + half * moment_sum * outward.dot(gravity)
                volume = volume + (d * ad - sign / 32.0) * angle
                area_weight = area_weight + hd * angle
            scale = w_norm * support_radius**3
            volume = volume * scale
            grad = -normal * (scale * area_weight * inv_support_radius)
            moment = volume * gravity - scale * normal * (first + d * area_weight * normal.dot(gravity))
            dist = qd.sqrt(nearest_sq + d_sq) * support_radius
    return volume, grad, moment, dist, contact_normal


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
                margin = sph_info.support_radius[None]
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
                    half_grid_world = qd.abs(rot) @ (0.5 * sph_boundaries.fixed_geoms_grid_res[i_fg] * cell_size)
                    sph_boundaries.near_fixed_geoms_lower[i_fg_next, i_b] = center - half_grid_world
                    sph_boundaries.near_fixed_geoms_upper[i_fg_next, i_b] = center + half_grid_world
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
            is_active = qd.cast(sph_boundaries.geoms_is_active[i_g, i_b], qd.u1)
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


@qd.kernel(graph=True, fastcache=True)
def kernel_build_sph_grids(
    fem_state: FEMState,
    sph_state: SPHState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    # The segment and liquid grids have disjoint inputs and scratch. Join them before the boundary walk, which reads the
    # segments and the liquid positions.
    with qd.graph.parallel_context():
        with qd.graph.parallel():
            func_place_sph_boundary_segments(
                fem_state,
                geoms_state,
                sph_boundaries,
                fem_info,
                legacy_coupler_info,
                legacy_coupler_config,
            )
        with qd.graph.parallel():
            func_hash_sort_particles(sph_state.particles.pos, sph_state.particles.is_active, sph_state.hash_grid)


@qd.kernel(fastcache=True)
def kernel_prepare_sph_boundaries(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    rigid_info: RigidInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    # The kernel volume of the solids behind the segments around each particle, its gradient and first moment applied to
    # the gravity, the rate at which the moving segments change it, and the boundaries around the particle (see
    # SPHBoundaryParticles). On GPU, the lanes of a subgroup take a particle together, then sum their shares along a
    # fixed tree.
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_l, i_w in qd.ndrange(sph_boundaries.links_gravity.shape[0], n_envs):
            i_b = i_b_start + i_w
            I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
            i_e = links_info.entity_idx[I_l]
            acceleration = qd.Vector.zero(gs.qd_float, 3)
            if links_info.n_dofs[I_l] == 6 and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1:
                acceleration = rigid_info.gravity[i_b] * (1.0 - entities_info.gravity_compensation[i_e])
            sph_boundaries.links_gravity[i_l, i_b] = acceleration
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles.pos.shape[0], N_PARTICLE_LANES):
        n_particles = sph_state.particles.pos.shape[0]
        i_w, i_p = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        ret = qd.Struct(
            volume=gs.qd_float(0.0),
            volume_grad=qd.Vector.zero(gs.qd_float, 3),
            moment_gravity=qd.Vector.zero(gs.qd_float, 3),
            vel_flux=gs.qd_float(0.0),
            surface_dist=gs.qd_float(1e9),
            contact_dist=gs.qd_float(1e9),
            contact_normal=qd.Vector.zero(gs.qd_float, 3),
            accel_flux=gs.qd_float(0.0),
            # The boundaries of lowest index around the particle among the segments of the lane (see
            # func_boundaries_add)
            boundaries_idx=qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int),
            pair_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
            pair_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
            moving=qd.Vector.zero(gs.qd_int, N_BOUNDARIES),
            has_more_boundaries=False,
        )
        if sph_state.particles.is_active[i_p, i_b]:
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles.pos[i_p, i_b],
                ret,
                geoms_state,
                links_state,
                sph_boundaries,
                sph_info,
                legacy_coupler_info,
                legacy_coupler_config,
                func_task_sum_boundaries,
                n_lanes=N_PARTICLE_LANES,
                is_sum_boundaries=True,
            )
        has_any_hit = ret.surface_dist < 1e8
        if qd.static(N_PARTICLE_LANES > 1):
            has_any_hit = qd_block_any(has_any_hit)
        boundaries_idx = qd.Vector([-1] * N_BOUNDARIES, dt=gs.qd_int)
        is_film = False
        if has_any_hit:
            if qd.static(N_PARTICLE_LANES > 1):
                ret.volume = qd_block_sum(ret.volume)
                ret.vel_flux = qd_block_sum(ret.vel_flux)
                ret.accel_flux = qd_block_sum(ret.accel_flux)
                ret.surface_dist = qd_block_min(ret.surface_dist)
                dist_min = qd_block_min(ret.contact_dist)
                i_candidate = qd.select(ret.contact_dist <= dist_min, i_lane, N_PARTICLE_LANES)
                i_winner = qd_block_min(i_candidate)
                ret.contact_dist = dist_min
                for i in qd.static(range(3)):
                    ret.contact_normal[i] = qd_block_shuffle(ret.contact_normal[i], i_winner)
                for i in qd.static(range(3)):
                    ret.volume_grad[i] = qd_block_sum(ret.volume_grad[i])
                    ret.moment_gravity[i] = qd_block_sum(ret.moment_gravity[i])
            boundaries_idx = func_boundaries_merge(ret, n_lanes=N_PARTICLE_LANES)
            if qd.static(legacy_coupler_config.has_rigid_sph):
                # A backing plate may enter the pressure kernel through the floor of a vessel. Only moving boundaries and
                # fixed walls within the shear layer can take a contact impulse here. Preserve all pressure contributions
                # and any ambiguous contact sets.
                if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
                    if boundaries_idx[2] >= 0 and boundaries_idx[3] != -2 and ret.volume >= -1e-3:
                        pair = qd.Vector([-1, -1], dt=gs.qd_int)
                        n_contacts = 0
                        has_moving_contact = 0
                        for i_bd_ in qd.static(range(N_BOUNDARIES)):
                            dist = gs.qd_float(1e9)
                            moving = 0
                            for i_slot in qd.static(range(N_BOUNDARIES)):
                                if ret.boundaries_idx[i_slot] == boundaries_idx[i_bd_]:
                                    dist = ret.pair_surface_dist[i_slot]
                                    moving = ret.moving[i_slot]
                            if qd.static(N_PARTICLE_LANES > 1):
                                dist = qd_block_min(dist)
                                moving = qd_block_max(moving)
                            if moving != 0 or dist < sph_info.particle_size[None]:
                                pair[0] = pair[1]
                                pair[1] = boundaries_idx[i_bd_]
                                n_contacts = n_contacts + 1
                                has_moving_contact = has_moving_contact | moving
                        if n_contacts == 2 and has_moving_contact != 0:
                            boundaries_idx = qd.Vector([pair[0], pair[1], -1, -1], dt=gs.qd_int)
                if boundaries_idx[1] >= 0 and boundaries_idx[2] == -1:
                    distances = qd.Vector.zero(gs.qd_float, 2)
                    grad_pair = qd.Matrix.zero(gs.qd_float, 2, 3)
                    for i_side in qd.static(range(2)):
                        # Match each lane's local slot to the same contact before the reduction
                        dist = gs.qd_float(1e9)
                        grad = qd.Vector.zero(gs.qd_float, 3)
                        for i_slot in qd.static(range(N_BOUNDARIES)):
                            if ret.boundaries_idx[i_slot] == boundaries_idx[i_side]:
                                dist = ret.pair_surface_dist[i_slot]
                                grad = ret.pair_volume_grad[i_slot, :]
                        if qd.static(N_PARTICLE_LANES > 1):
                            dist = qd_block_min(dist)
                            for i in qd.static(range(3)):
                                grad[i] = qd_block_sum(grad[i])
                        grad_pair[i_side, :] = grad
                        distances[i_side] = dist
                    # Bound normal closure by the relative speed at the sample. The actual normal velocities enter the
                    # impulse after the pressure projection.
                    if i_lane == 0:
                        # A gap narrower than two particle spacings can no longer support two full layers of liquid
                        reach = 2.0 * sph_info.particle_size[None]
                        grad0, grad1 = grad_pair[0, :], grad_pair[1, :]
                        if grad0.dot(grad1) < 0.0 and boundaries_idx[1] < links_state.pos.shape[0]:
                            axis = (grad1.normalized() - grad0.normalized()).normalized()
                            relative_speed = gs.qd_float(0.0)
                            for i_side in range(2):
                                i_l = boundaries_idx[i_side]
                                v = func_vel_at_point(i_l, i_b, sph_state.particles.pos[i_p, i_b], links_state)
                                relative_speed = relative_speed + qd.select(i_side == 0, v, -v).dot(axis)
                            reach = reach + sph_info.substep_dt[None] * qd.max(relative_speed, 0.0)
                        is_film = func_spans_gap(distances, grad_pair, reach)
                    if is_film:
                        for i_side in qd.static(range(2)):
                            i_l = boundaries_idx[i_side]
                            if 0 <= i_l < sph_boundaries.links_n_film.shape[0]:
                                qd.atomic_add(sph_boundaries.links_n_film[i_l, i_b], 1)
        # The divergence theorem counts the kernel at the particle itself out of the volume of a solid that encloses it,
        # which turns it negative
        volume, surface_dist = ret.volume, ret.surface_dist
        if volume < -1e-3:
            volume = volume + 1.0
            surface_dist = -surface_dist
        volume = qd.math.clamp(volume, 0.0, 1.0)
        if i_lane == 0:
            if qd.static(legacy_coupler_config.has_rigid_sph):
                if boundaries_idx[1] >= 0:
                    if boundaries_idx[3] == -2:
                        # The merged slot can include any of the links, which falls back to segment-level impulse
                        qd.atomic_or(sph_boundaries.has_link_needing_segment_impulse[i_b], 1)
                        for i_l in range(sph_boundaries.links_need_segment_impulse.shape[0]):
                            qd.atomic_or(sph_boundaries.links_need_segment_impulse[i_l, i_b], 1)
                elif 0 <= boundaries_idx[0] < links_state.pos.shape[0]:
                    i_l = boundaries_idx[0]
                    I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                    if not links_info.is_fixed[I_l]:
                        # The integral of the solid volume gradient from a plane into the liquid is one half. Double it
                        # to recover the wet area, then include one particle spacing of liquid.
                        mass = sph_info.particles.mass[i_p]
                        wet_mass = 2.0 * sph_info.particle_size[None] * ret.volume_grad.norm() * mass
                        func_exact_sum_add(i_l, i_b, wet_mass, sph_boundaries.links_wet_mass_sums)
                contact_width = (
                    sph_info.drop_diameter[None] if boundaries_idx[1] != -1 else sph_info.particle_size[None]
                )
                has_shear = sph_info.particles.slip_length[i_p] >= 0.0 and sph_info.particles.mu[i_p] > 0.0
                if surface_dist < 0.5 * contact_width or (has_shear and surface_dist < sph_info.particle_size[None]):
                    for i_bd_ in qd.static(range(N_BOUNDARIES)):
                        i_l = boundaries_idx[i_bd_]
                        if 0 <= i_l < sph_boundaries.links_n_contacts.shape[0]:
                            if has_shear:
                                qd.atomic_add(sph_boundaries.links_n_shear[i_l, i_b], 1)
                            if surface_dist < 0.5 * contact_width:
                                qd.atomic_add(sph_boundaries.links_n_contacts[i_l, i_b], 1)
            sph_state.boundary.volume[i_p, i_w] = volume
            sph_state.boundary.volume_grad[i_p, i_w] = ret.volume_grad
            sph_state.boundary.moment_gravity[i_p, i_w] = ret.moment_gravity
            sph_state.boundary.vel_flux[i_p, i_w] = ret.vel_flux
            sph_state.boundary.is_film[i_p, i_w] = is_film
            sph_state.boundary.surface_dist[i_p, i_w] = surface_dist
            sph_state.boundary.accel_flux[i_p, i_w] = ret.accel_flux
            is_in_contact = ret.contact_dist < 0.5 * sph_info.particle_size[None] and not is_film
            sph_state.boundary.contact_normal[i_p, i_w] = qd.select(is_in_contact, ret.contact_normal, 0.0)
            sph_state.boundary.impulse_coef[i_p, i_w] = 0.0
            sph_state.boundary.impulse_gravity_coef[i_p, i_w] = 0.0
            sph_state.boundary.boundaries_idx[i_p, i_w] = boundaries_idx
            if qd.static(sph_state.boundary.boundaries_impulse_coef is not None):
                sph_state.boundary.boundaries_impulse_coef[i_p, i_w] = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)

    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_l, i_w in qd.ndrange(sph_boundaries.links_wet_mass.shape[0], n_envs):
            i_b = i_b_start + i_w
            sph_boundaries.links_wet_mass[i_l, i_b] = func_exact_sum_take(i_l, i_b, sph_boundaries.links_wet_mass_sums)
        # A closing wall and the wet layer of liquid share a normal velocity. Account for the wall's recoil in the
        # prescribed flux so the pressure impulse can be applied in full to both bodies. The film solve handles a sample
        # shared by two walls.
        for i_w, i_p in qd.ndrange(n_envs, sph_state.particles.pos.shape[0]):
            i_b = i_b_start + i_w
            pair = sph_state.boundary.boundaries_idx[i_p, i_w]
            i_l = pair[0]
            I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
            if 0 <= i_l < links_state.pos.shape[0] and pair[1] == -1:
                grad = sph_state.boundary.volume_grad[i_p, i_w]
                flux = sph_state.boundary.vel_flux[i_p, i_w]
                rate = grad.dot(sph_state.particles.vel[i_p, i_b]) - flux
                if not links_info.is_fixed[I_l] and rate > 0.0 and grad.norm_sqr() > 0.0:
                    pos = sph_state.particles.pos[i_p, i_b]
                    normal = grad.normalized()
                    translation, rotation = func_sph_point_response(
                        i_l, i_b, pos, normal, links_state, links_info, entities_info, legacy_coupler_config
                    )
                    ratio = sph_boundaries.links_wet_mass[i_l, i_b] * (translation + rotation)
                    sph_state.boundary.vel_flux[i_p, i_w] = flux + rate * ratio / (1.0 + ratio)


@qd.kernel(fastcache=True)
def kernel_index_sph_segments(
    fem_state: FEMState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_config: qd.template(),
):
    for i_b in range(sph_boundaries.segments_extent_max.shape[0]):
        sph_boundaries.segments_extent_max[i_b] = 0.0
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    # Place each segment by its centroid. Reduce extents within the subgroup so just one lane updates the maximum extent
    # of the environment.
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments, n_envs = sph_boundaries.segments.centroid.shape
    n_chunks = (n_segments + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
    for i_bt, i_lane in qd.ndrange(n_envs * n_chunks, N_SEGMENT_LANES):
        i_b, i_chunk_ = i_bt // n_chunks, i_bt % n_chunks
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


@qd.func
def func_place_sph_boundary_segments(
    fem_state: FEMState,
    geoms_state: GeomsState,
    sph_boundaries: SPHBoundaries,
    fem_info: FEMInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Place the segments of the moving boundaries in their own spatial hash grid."""
    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_b in range(sph_boundaries.has_link_needing_segment_impulse.shape[0]):
            sph_boundaries.has_link_needing_segment_impulse[i_b] = 0
        for i_l, i_b in qd.ndrange(*sph_boundaries.links_n_contacts.shape):
            sph_boundaries.links_n_contacts[i_l, i_b] = 0
            sph_boundaries.links_n_film[i_l, i_b] = 0
            sph_boundaries.links_n_shear[i_l, i_b] = 0
            sph_boundaries.links_need_segment_impulse[i_l, i_b] = 0

    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    for i_b in range(sph_boundaries.hash_grid.n_particles.shape[0]):
        if qd.static(not (legacy_coupler_config.has_fem_sph or legacy_coupler_config.has_rigid_sph)):
            sph_boundaries.hash_grid.n_particles[i_b] = 0
        elif sph_boundaries.n_local_segments[None] > 0:
            sph_boundaries.hash_grid.n_particles[i_b] = sph_boundaries.n_local_segments[None]

    # The other arrays of the segments are stored in the order of their hash grid (see SPHSegments)
    for i_sg_, i_b in qd.ndrange(*sph_boundaries.segments.area.shape, axes=(1, 0)):
        if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
            i_sg = i_sg_
            if sph_boundaries.n_local_segments[None] > 0:
                sph_boundaries.hash_grid.particles_idx[i_sg_, i_b] = i_sg_
                sph_boundaries.segments_is_wet[i_sg, i_b] = False
                sph_boundaries.segments_impulse[i_sg, i_b] = qd.Vector.zero(gs.qd_float, 3)
            else:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
            corners, vel, is_active = func_segment_corners(
                i_sg, i_b, fem_state, geoms_state, sph_boundaries, fem_info, legacy_coupler_config, n_fem_segments
            )
            corner_1 = qd.Vector([corners[0, 0], corners[0, 1], corners[0, 2]])
            corner_2 = qd.Vector([corners[1, 0], corners[1, 1], corners[1, 2]])
            corner_3 = qd.Vector([corners[2, 0], corners[2, 1], corners[2, 2]])
            # The surfaces wind counterclockwise about their outward normal, which points into the liquid
            area_normal = 0.5 * (corner_2 - corner_1).cross(corner_3 - corner_1)
            area = area_normal.norm()
            centroid = (corner_1 + corner_2 + corner_3) / 3.0
            if sph_boundaries.n_local_segments[None] > 0:
                sph_boundaries.segments.centroid[i_sg, i_b] = centroid
                sph_boundaries.segments.is_active[i_sg, i_b] = is_active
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


@qd.func
def func_boundary_walk(
    i_lane: int,
    i_b: int,
    pos: qd.types.vector(3),
    ret: qd.template(),
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
    func_task: qd.template(),
    n_lanes: qd.template(),
    is_sum_boundaries: qd.template() = False,
):
    """
    Visit each boundary segment that can intersect a particle's support.

    Visit the world grid first, then each nearby fixed geometry's local grid. In order, `func_task` receives the
    environment, segment source (0 for the world grid), world segment index (-1 for a fixed geometry), boundary,
    centroid relative to the particle, kernel volume around the point, gradient, first moment applied to gravity in the
    world frame, segment velocity dotted with the gradient, distance to the segment, `ret` and the boundaries. It
    accumulates its result in `ret`. When `n_lanes` exceeds one, the subgroup divides the segments among its lanes and
    sums their contributions to `ret`.
    """
    support_radius, w_norm = sph_info.wall_radius[None], sph_info.wall_w_norm[None]
    EPS = legacy_coupler_info.EPS[None]
    gravity = sph_info.gravity[i_b]
    n_sources = 1
    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
        n_sources = 1 + sph_boundaries.n_near_fixed_geoms[i_b]
    # Source zero is the world grid. Fixed triangles alone have only their own local grids, so the world grid has no
    # cells to look up in that case.
    HAS_WORLD_GRID = qd.static(legacy_coupler_config.has_fem_sph or legacy_coupler_config.has_rigid_sph)
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]
    first_source = 1
    if qd.static(HAS_WORLD_GRID):
        first_source = qd.select(sph_boundaries.n_local_segments[None] > 0, 1, 0)
    for i_src in range(first_source, n_sources):
        pos_src, geom_quat, cell_start, n_cells, cell_origin, cell_size, reach = func_boundary_source_cells(
            i_src, i_b, pos, geoms_state, sph_boundaries, support_radius, legacy_coupler_config, EPS
        )
        n_cells_yz = n_cells[1] * n_cells[2]
        n_cells_box = n_cells[0] * n_cells_yz
        if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
            if i_src > 0 and n_cells_box > 0:
                # A local-grid geom visits one cell, all of its triangles sharing the same rotation, boundary,
                # acceleration and rigid point velocity. Accumulate in local frame and rotate once per geom.
                i_item_start, n_items = func_boundary_source_cell(
                    i_src, i_b, cell_start, sph_boundaries, legacy_coupler_config
                )
                if n_items > 0:
                    rot = qd_quat_to_R(geom_quat, EPS)
                    i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
                    i_bd = sph_boundaries.fixed_geoms_boundary_idx[i_fg]
                    n_panels = sph_boundaries.n_local_segments[None]
                    acceleration = qd.Vector.zero(gs.qd_float, 3)
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        acceleration = sph_boundaries.links_gravity[i_bd, i_b]
                    load_src = rot.transpose() @ (gravity - acceleration)
                    vol_pos = gs.qd_float(0.0)
                    grad_pos = qd.Vector.zero(gs.qd_float, 3)
                    moment_pos = qd.Vector.zero(gs.qd_float, 3)
                    dist_pos = gs.qd_float(1e9)
                    vol_neg = gs.qd_float(0.0)
                    grad_neg = qd.Vector.zero(gs.qd_float, 3)
                    moment_neg = qd.Vector.zero(gs.qd_float, 3)
                    dist_neg = gs.qd_float(1e9)
                    contact_dist = gs.qd_float(1e9)
                    contact_normal = qd.Vector.zero(gs.qd_float, 3)
                    has_pos = False
                    has_neg = False
                    has_moving_pos = False
                    has_moving_neg = False
                    for j_chunk_ in range((n_items + n_lanes - 1) // n_lanes):
                        i_item_ = j_chunk_ * n_lanes + i_lane
                        if i_item_ < n_items:
                            i_t = sph_boundaries.fixed_cells_tri_reg[i_item_start + i_item_]
                            i_sg = -1
                            corners = qd.Matrix.zero(gs.qd_float, 3, 3)
                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                if i_t < n_panels:
                                    i_sg = i_t
                                    corners = sph_boundaries.rigid_segments_corners[i_sg]
                                else:
                                    corners = sph_boundaries.fixed_tris_corners[i_t - n_panels]
                            else:
                                corners = sph_boundaries.fixed_tris_corners[i_t]
                            volume, grad, moment, dist, normal_panel = func_integrate_panel(
                                pos_src, load_src, corners, sph_boundaries, support_radius, w_norm
                            )
                            if dist < 1e8:
                                if qd.static(is_sum_boundaries):
                                    if i_sg >= 0 and grad.norm_sqr() > 0.0:
                                        sph_boundaries.segments_is_wet[i_sg, i_b] = True
                                if i_sg < 0 and dist < contact_dist and normal_panel.norm_sqr() > 0.0:
                                    contact_dist = dist
                                    contact_normal = normal_panel
                                # For a planar panel, grad is parallel to -normal, so (corner_0 - pos_src).dot(grad) has
                                # the same sign as (centroid - pos).dot(grad_world).
                                is_facing = i_sg < n_fem_segments or (corners[0, :] - pos_src).dot(grad) >= 0.0
                                if is_facing:
                                    vol_pos = vol_pos + volume
                                    grad_pos = grad_pos + grad
                                    moment_pos = moment_pos + moment
                                    dist_pos = qd.min(dist_pos, dist)
                                    has_pos = True
                                    if i_sg >= 0:
                                        has_moving_pos = True
                                else:
                                    vol_neg = vol_neg + volume
                                    grad_neg = grad_neg + grad
                                    moment_neg = moment_neg + moment
                                    dist_neg = qd.min(dist_neg, dist)
                                    has_neg = True
                                    if i_sg >= 0:
                                        has_moving_neg = True
                    body_vel = qd.Vector.zero(gs.qd_float, 3)
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        if has_moving_pos or has_moving_neg:
                            body_vel = func_vel_at_point(i_bd, i_b, pos, links_state)
                    if has_pos:
                        grad_world = rot @ grad_pos
                        moment_world = rot @ moment_pos
                        vel_flux = body_vel.dot(grad_world) if has_moving_pos else gs.qd_float(0.0)
                        func_task(
                            i_b,
                            i_src,
                            0 if has_moving_pos else -1,
                            i_bd,
                            vol_pos,
                            grad_world,
                            moment_world,
                            vel_flux,
                            dist_pos,
                            acceleration,
                            qd.Vector.zero(gs.qd_float, 3),
                            ret,
                            sph_boundaries,
                            is_facing=True,
                        )
                    if has_neg:
                        grad_world = rot @ grad_neg
                        moment_world = rot @ moment_neg
                        vel_flux = body_vel.dot(grad_world) if has_moving_neg else gs.qd_float(0.0)
                        func_task(
                            i_b,
                            i_src,
                            0 if has_moving_neg else -1,
                            i_bd,
                            vol_neg,
                            grad_world,
                            moment_world,
                            vel_flux,
                            dist_neg,
                            acceleration,
                            qd.Vector.zero(gs.qd_float, 3),
                            ret,
                            sph_boundaries,
                            is_facing=False,
                        )
                    if qd.static(is_sum_boundaries):
                        if contact_dist < ret.contact_dist and contact_normal.norm_sqr() > 0.0:
                            ret.contact_dist = contact_dist
                            ret.contact_normal = rot @ contact_normal
        if qd.static(HAS_WORLD_GRID):
            if i_src == 0 and n_cells_box > 0:
                # Each lane looks up the items of one cell, as many cells at a time as lanes, and the lanes number the
                # items of these cells as one run with a prefix sum over the subgroup. Each lane screens one world
                # segment.
                for i_chunk_ in range((n_cells_box + n_lanes - 1) // n_lanes):
                    i_cell_ = i_chunk_ * n_lanes + i_lane
                    i_item_start = 0
                    n_items = 0
                    if i_cell_ < n_cells_box:
                        offset = qd.Vector(
                            [i_cell_ // n_cells_yz, i_cell_ // n_cells[2] % n_cells[1], i_cell_ % n_cells[2]], dt=qd.i32
                        )
                        cell_lower = cell_origin + offset * cell_size
                        if qd.max(cell_lower - pos_src, pos_src - cell_lower - cell_size, 0.0).norm() < reach:
                            i_item_start, n_items = func_boundary_source_cell(
                                i_src, i_b, cell_start + offset, sph_boundaries, legacy_coupler_config
                            )
                    n_items_incl = n_items
                    n_items_chunk = n_items
                    if qd.static(n_lanes > 1):
                        n_items_incl, n_items_chunk = qd_block_scan(n_items)
                    for j_chunk_ in range((n_items_chunk + n_lanes - 1) // n_lanes):
                        i_item_ = j_chunk_ * n_lanes + i_lane
                        i_item = i_item_start + i_item_
                        if qd.static(n_lanes > 1):
                            j_lane = 0
                            for i_step in qd.static(range(5)):
                                if qd_block_shuffle(n_items_incl, j_lane + (16 >> i_step) - 1) <= i_item_:
                                    j_lane = j_lane + (16 >> i_step)
                            n_items_incl_lane = qd_block_shuffle(n_items_incl, j_lane)
                            n_items_lane = qd_block_shuffle(n_items, j_lane)
                            i_item = (
                                qd_block_shuffle(i_item_start, j_lane) + i_item_ - (n_items_incl_lane - n_items_lane)
                            )
                        if i_item_ < n_items_chunk:
                            extent = sph_boundaries.segments.extent[i_item, i_b]
                            i_sg = sph_boundaries.hash_grid.particles_idx[i_item, i_b]
                            centroid = sph_boundaries.segments.centroid[i_sg, i_b]
                            if (centroid - pos).norm() < support_radius + extent:
                                corners = qd.Matrix.zero(gs.qd_float, 3, 3)
                                normal = qd.Vector.zero(gs.qd_float, 3)
                                vel = qd.Vector.zero(gs.qd_float, 3)
                                for i in qd.static(range(3)):
                                    for j in qd.static(range(3)):
                                        corners[j, i] = sph_boundaries.segments.corners[i_item, j, i, i_b]
                                    normal[i] = sph_boundaries.segments.normal[i_item, i, i_b]
                                    if qd.static(legacy_coupler_config.has_fem_sph):
                                        vel[i] = sph_boundaries.segments.vel[i_item, i, i_b]
                                area = sph_boundaries.segments.area[i_item, i_b]
                                i_bd = sph_boundaries.segments_boundary_idx[i_sg]
                                acceleration = qd.Vector.zero(gs.qd_float, 3)
                                if qd.static(legacy_coupler_config.has_rigid_sph):
                                    if i_sg >= n_fem_segments:
                                        acceleration = sph_boundaries.links_gravity[i_bd, i_b]
                                load = gravity - acceleration
                                volume, grad, moment = func_segment_volume(
                                    pos,
                                    load,
                                    corners,
                                    normal,
                                    area,
                                    extent,
                                    sph_boundaries.quad_points_bary,
                                    sph_boundaries.quad_points_weight,
                                    support_radius,
                                    w_norm,
                                )
                                dist = func_segment_dist(pos, corners, EPS)
                                vel_flux = vel.dot(grad)
                                if qd.static(legacy_coupler_config.has_rigid_sph):
                                    if i_sg >= n_fem_segments:
                                        vel_flux = func_vel_at_point(i_bd, i_b, pos, links_state).dot(grad)
                                arm = centroid - pos
                                func_task(
                                    i_b,
                                    i_src,
                                    i_sg,
                                    i_bd,
                                    volume,
                                    grad,
                                    moment,
                                    vel_flux,
                                    dist,
                                    acceleration,
                                    qd.Vector.zero(gs.qd_float, 3),
                                    ret,
                                    sph_boundaries,
                                    is_facing=i_sg < n_fem_segments or arm.dot(grad) >= 0.0,
                                )


@qd.func
def func_spans_gap(distances: qd.types.vector(2), grad_pair: qd.types.matrix(2, 3), reach: float):
    """Can liquid span the gap along both wall normals through this particle?"""
    # For normals with alignment a = -n0.dot(n1) > 0, the longer path has length d_near + d_far / a. Between parallel
    # planes this reduces to their separation anywhere in the gap. Adding the distances alone would squeeze liquid in
    # open corners. Cross-multiply to handle grazing faces.
    grad0, grad1 = grad_pair[0, :], grad_pair[1, :]
    projection = -grad0.dot(grad1)
    scale = qd.sqrt(grad0.norm_sqr() * grad1.norm_sqr())
    return projection > 0.0 and distances.max() * scale < projection * (reach - distances.min())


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
    acceleration: qd.types.vector(3),
    contact_normal: qd.types.vector(3),
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
    is_facing: bool,
):
    ret.volume = ret.volume + volume
    ret.volume_grad = ret.volume_grad + volume_grad
    ret.moment_gravity = ret.moment_gravity + moment_gravity
    ret.vel_flux = ret.vel_flux + vel_flux
    ret.accel_flux = ret.accel_flux + acceleration.dot(volume_grad)
    ret.surface_dist = qd.min(ret.surface_dist, surface_dist)
    if surface_dist < ret.contact_dist and contact_normal.norm_sqr() > 0.0:
        ret.contact_dist = surface_dist
        ret.contact_normal = contact_normal
    if volume_grad.norm_sqr() > 0.0:
        func_boundaries_add(i_bd, ret)
        # Only the segments with liquid around them take an impulse (see kernel_sph_boundaries_impulse). Every particle
        # around a segment writes the same flag, whatever their order.
        if i_src == 0 and i_sg >= 0:
            sph_boundaries.segments_is_wet[i_sg, i_b] = True
        # These slots remain stable unless a boundary overflows the array. Only unmerged pairs use the sums
        for i_side in qd.static(range(ret.boundaries_idx.n)):
            if ret.boundaries_idx[i_side] == i_bd:
                if is_facing:
                    ret.pair_volume_grad[i_side, :] = ret.pair_volume_grad[i_side, :] + volume_grad
                    ret.pair_surface_dist[i_side] = qd.min(ret.pair_surface_dist[i_side], surface_dist)
                if i_sg >= 0:
                    ret.moving[i_side] = 1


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
    acceleration: qd.types.vector(3),
    contact_normal: qd.types.vector(3),
    ret: qd.template(),
    sph_boundaries: SPHBoundaries,
    is_facing: bool,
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
                if not ret.is_confined or is_facing:
                    ret.boundaries_volume[j_bd_] = ret.boundaries_volume[j_bd_] + volume
                    for i in qd.static(range(3)):
                        ret.boundaries_volume_grad[j_bd_, i] = ret.boundaries_volume_grad[j_bd_, i] + volume_grad[i]
                    ret.boundaries_vel_flux[j_bd_] = ret.boundaries_vel_flux[j_bd_] + vel_flux
                    ret.boundaries_surface_dist[j_bd_] = qd.min(ret.boundaries_surface_dist[j_bd_], surface_dist)
                for i in qd.static(range(3)):
                    ret.pressure_volume_grad[j_bd_, i] = ret.pressure_volume_grad[j_bd_, i] + volume_grad[i]
                    ret.pressure_moment_gravity[j_bd_, i] = ret.pressure_moment_gravity[j_bd_, i] + moment_gravity[i]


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
    mass_ratios: qd.types.vector(4),
    violation_tol: float,
    legacy_coupler_info: LegacyCouplerInfo,
    n_bounds: int,
):
    """
    Project the free velocity onto the relative normal velocity bounds and return the velocity and multipliers.

    Each link shares its effective mass equally among its candidate contacts. A unit change in the particle velocity
    along a normal changes that link's velocity by the corresponding mass ratio in the opposite direction. Including
    this response in the relative velocity keeps the opposing impulses finite when a moving link squeezes liquid against
    a wall.

    Where the prescribed boundaries would require a speed above sqrt(3) times their largest speed, the speed that three
    bounds at right angles call for, relax them by a shared slack. Two nearly opposite normals of approaching prescribed
    boundaries would otherwise require a speed growing without limit. By duality, a velocity meeting the bounds is at
    least as fast as the mean of the bounds over the length of the mean of their normals, for any non-negative weights
    summing to one. The slack is the largest excess of the mean of the bounds over the speed limit times that length, at
    the weights cancelling the normals of each subset best. The nearest velocity then meets as equalities the first set
    of bounds whose multipliers are non-negative and whose solution meets all the others, the solution of a strictly
    convex problem being unique.
    """
    is_prescribed = mass_ratios <= 0.0
    speed_max = qd.sqrt(3.0) * qd.select(is_prescribed, qd.abs(bounds), 0.0).max()
    slack = gs.qd_float(0.0)
    for i_mask in range(3, 1 << n_bounds):
        # The subsets of at least 2 of the bounds, as the columns of the normals and a row of ones, unused ones padded
        normals_aug = qd.Matrix.zero(gs.qd_float, 4, 4)
        n_bounds_subset = 0
        for i_bound in qd.static(range(4)):
            if (i_mask >> i_bound) & 1 and is_prescribed[i_bound]:
                for i in qd.static(range(3)):
                    normals_aug[i, i_bound] = normals[i_bound, i]
                normals_aug[3, i_bound] = 1.0
                n_bounds_subset = n_bounds_subset + 1
        if n_bounds_subset >= 2:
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
                    normals_mean_norm = normals_mean[:3].norm()
                    slack = qd.max(slack, weights.dot(bounds) - speed_max * normals_mean_norm)
    bounds_relaxed = qd.select(is_prescribed, bounds - slack, bounds)
    vel = vel_free
    lambdas = qd.Vector.zero(gs.qd_float, 4)
    violation_best = (bounds_relaxed - normals @ vel_free).max()
    # Enumerate active sets. Inactive rows are identity equations with zero right-hand side
    for i_mask in range(1, 1 << n_bounds):
        if violation_best > violation_tol:
            normals_set = qd.Matrix.zero(gs.qd_float, 4, 3)
            diag = qd.Vector([1.0, 1.0, 1.0, 1.0], dt=gs.qd_float)
            rhs = qd.Vector.zero(gs.qd_float, 4)
            for i_bound in qd.static(range(4)):
                if (i_mask >> i_bound) & 1:
                    normals_set[i_bound, :] = normals[i_bound, :]
                    diag[i_bound] = mass_ratios[i_bound]
                    rhs[i_bound] = bounds_relaxed[i_bound] - normals[i_bound, :].dot(vel_free)
            gram = normals_set @ normals_set.transpose()
            for i_bound in qd.static(range(4)):
                gram[i_bound, i_bound] = gram[i_bound, i_bound] + diag[i_bound]
            if gram.determinant() > legacy_coupler_info.NORMALS_INDEPENDENCE_MIN[None]:
                lambdas_set = gram.inverse() @ rhs
                if lambdas_set.min() >= 0.0:
                    vel_set = vel_free + normals.transpose() @ lambdas_set
                    violation = (bounds_relaxed - normals @ vel_set - mass_ratios * lambdas_set).max()
                    if violation < violation_best:
                        violation_best = violation
                        vel = vel_set
                        lambdas = lambdas_set
    return vel, lambdas


@qd.func
def func_sph_crossing_speed(
    i_p_: int,
    i_p: int,
    i_b: int,
    i_w: int,
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    legacy_coupler_config: qd.template(),
):
    pair = sph_state.boundary.boundaries_idx[i_p, i_w]
    i_l = pair[0]
    dist = sph_state.boundary.surface_dist[i_p, i_w]
    speed = gs.qd_float(0.0)
    if (
        sph_boundaries.n_local_segments[None] == 0
        and 0 <= i_l < links_state.pos.shape[0]
        and pair[1] == -1
        and dist >= 0.5 * sph_info.particle_size[None]
    ):
        # A pressure flux integrates velocities at different points. Its gradient can cancel even on a rotating wall
        # with nonzero flux. A point contact uses the velocity at the particle instead.
        pos = sph_state.particles_reordered.pos[i_p_, i_w]
        vel = sph_state.particles_reordered.vel[i_p_, i_w]
        relative = vel - func_vel_at_point(i_l, i_b, pos, links_state)
        grad = sph_state.boundary.volume_grad[i_p, i_w]
        I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
        magnitude = grad.norm()
        rate = grad.dot(relative)
        if not links_info.is_fixed[I_l] and magnitude > 0.0 and rate * sph_info.substep_dt[None] >= dist * magnitude:
            speed = rate / magnitude
    return speed


@qd.kernel(fastcache=True)
def kernel_sph_crossings(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    legacy_coupler_config: qd.template(),
):
    # A sample outside the contact layer can still cross a wall in this step. Count these contacts after pressure,
    # before sharing the inertia of the link.
    n_particles = sph_state.particles_reordered.pos.shape[0]
    for i_w, i_p_ in qd.ndrange(n_envs, n_particles):
        i_b = i_b_start + i_w
        if sph_state.particles_reordered.is_active[i_p_, i_w]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            speed = func_sph_crossing_speed(
                i_p_,
                i_p,
                i_b,
                i_w,
                sph_state,
                links_state,
                sph_boundaries,
                sph_info,
                links_info,
                legacy_coupler_config,
            )
            if speed > 0.0:
                i_l = sph_state.boundary.boundaries_idx[i_p, i_w][0]
                qd.atomic_add(sph_boundaries.links_n_contacts[i_l, i_b], 1)


@qd.func
def func_sph_point_response(
    i_l: int,
    i_b: int,
    pos: qd.types.vector(3),
    normal: qd.types.vector(3),
    links_state: LinksState,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_config: qd.template(),
):
    # A thin body can roll easily but resist tipping. Project its inverse inertia on the actual moment arm, both for a
    # sweep and at contact.
    I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
    i_e = links_info.entity_idx[I_l]
    arm = pos - links_state.root_COM[i_l, i_b]
    translation = gs.qd_float(0.0)
    rotation = gs.qd_float(0.0)
    if links_info.n_dofs[I_l] == 6 and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1:
        lever = arm.cross(normal)
        translation = 1.0 / links_state.cinr_mass[i_l, i_b]
        rotation = lever.dot(links_state.cinr_inertial[i_l, i_b].inverse() @ lever)
    else:
        invweight = links_info.invweight[I_l]
        offset = arm - links_state.inertial_pos[i_l, i_b]
        translation = invweight[0]
        rotation = invweight[1] * offset.cross(normal).norm_sqr()
    return translation, rotation


@qd.func
def func_sph_boundary_contact_classify(
    i_p_: int,
    i_p: int,
    i_b: int,
    i_w: int,
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    legacy_coupler_config: qd.template(),
):
    boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_w]
    contact_width = sph_info.drop_diameter[None] if boundaries_idx[1] != -1 else sph_info.particle_size[None]
    dist = sph_state.boundary.surface_dist[i_p, i_w]
    own = sph_info.particle_volume[None] * sph_info.w_norm[None]
    volume = sph_info.particle_volume[None] / sph_state.inv_weight[i_p_, i_w]
    fraction = qd.math.clamp((volume - own) / (sph_info.sheet_volume[None] - own), 0.0, 1.0)
    covered = fraction**2 * (3.0 - 2.0 * fraction)
    is_bounded = dist < 0.5 * contact_width
    crossing_speed = gs.qd_float(0.0)
    has_shear = False
    is_confined = False
    if qd.static(legacy_coupler_config.has_rigid_sph):
        is_bounded = is_bounded or sph_state.boundary.is_film[i_p, i_w] != 0
        is_confined = (
            sph_state.boundary.is_film[i_p, i_w] != 0
            and dist > 0.0
            and sph_state.particles_reordered.dfsph_factor[i_p_, i_w] < 0.0
        )
    if qd.static(legacy_coupler_config.has_rigid_sph or legacy_coupler_config.has_fixed_rigid_sph):
        if qd.static(legacy_coupler_config.has_rigid_sph):
            crossing_speed = func_sph_crossing_speed(
                i_p_,
                i_p,
                i_b,
                i_w,
                sph_state,
                links_state,
                sph_boundaries,
                sph_info,
                links_info,
                legacy_coupler_config,
            )
        is_bounded = is_bounded or crossing_speed > 0.0
        has_shear = (
            sph_info.particles.slip_length[i_p] >= 0.0
            and sph_info.particles.mu[i_p] > 0.0
            and sph_state.particles_reordered.dfsph_factor[i_p_, i_w] < 0.0
        )
        if has_shear:
            is_bounded = is_bounded or dist < sph_info.particle_size[None]
        is_bounded = is_bounded or (
            dist < sph_info.wall_radius[None] and covered > 0.0 and sph_info.particles.surface_tension[i_p] > 0.0
        )
    return is_bounded, crossing_speed, has_shear, covered, is_confined


@qd.func
def func_sph_boundary_contact_solve(
    i_p_: int,
    i_p: int,
    i_b: int,
    i_w: int,
    crossing_speed: float,
    covered: float,
    ret: qd.template(),
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
    has_shear: bool,
    is_confined: bool,
):
    N_BOUNDARIES = qd.static(4)
    film_width = gs.qd_float(0.0)
    drop_compression_speed = gs.qd_float(0.0)
    film_boundaries_idx = qd.Vector([-1, -1], dt=gs.qd_int)
    pos = sph_state.particles_reordered.pos[i_p_, i_w]
    vel_free = sph_state.particles_reordered.vel[i_p_, i_w]
    if ret.boundaries_idx[1] == -1:
        volume_grad = sph_state.boundary.volume_grad[i_p, i_w]
        ret.boundaries_volume_grad[0, :] = volume_grad
        ret.boundaries_vel_flux[0] = sph_state.boundary.vel_flux[i_p, i_w]
        ret.boundaries_surface_dist[0] = sph_state.boundary.surface_dist[i_p, i_w]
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
    mass_ratios = qd.Vector.zero(gs.qd_float, 4)
    bounds_bd_idx = qd.Vector([-1, -1, -1, -1], dt=gs.qd_int)
    n_bounds = 0
    # A drop can bridge two nearby faces even after the surrounding sheet drains
    limit = sph_info.drop_diameter[None]
    is_film = is_confined
    if is_confined:
        # Infer the available thickness from liquid neighbors alone. A solid cannot fill a dry gap
        limit = func_liquid_thickness(sph_state.inv_weight[i_p_, i_w], sph_info)
    elif ret.boundaries_idx[1] >= 0 and ret.boundaries_idx[2] == -1:
        is_film = func_spans_gap(ret.boundaries_surface_dist[:2], ret.boundaries_volume_grad[:2, :], limit)
    pos_shift = qd.Vector.zero(gs.qd_float, 3)
    n_links = 0
    if qd.static(legacy_coupler_config.has_rigid_sph or legacy_coupler_config.has_fixed_rigid_sph):
        n_links = links_state.pos.shape[0]
    contact_dv = qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3)
    contact_couple = qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3)
    n_boundaries = 1 if ret.boundaries_idx[1] == -1 else N_BOUNDARIES
    for i_bd_ in range(n_boundaries):
        volume_grad = ret.boundaries_volume_grad[i_bd_, :]
        boundary_grad_norm = volume_grad.norm()
        surface_dist = ret.boundaries_surface_dist[i_bd_]
        i_bd = ret.boundaries_idx[i_bd_]
        if i_bd != -1 and boundary_grad_norm > 0.0:
            normal = -volume_grad / boundary_grad_norm
            bound = gs.qd_float(0.0)
            is_rigid = False
            has_face_bounds = False
            mass_ratio = gs.qd_float(0.0)
            if qd.static(legacy_coupler_config.has_rigid_sph or legacy_coupler_config.has_fixed_rigid_sph):
                # The sides closing a plane against the domain contribute to its kernel volume but are not
                # contact surfaces. Use the actual plane even at a domain corner.
                if 0 <= i_bd < n_links:
                    I_l = [i_bd, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_bd
                    i_g = links_info.geom_start[I_l]
                    shear_ratio = gs.qd_float(0.0)
                    drop_ratio = gs.qd_float(0.0)
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        if not links_info.is_fixed[I_l]:
                            mass = sph_info.particles.mass[i_p]
                            offset = pos - links_state.root_COM[i_bd, i_b] - links_state.inertial_pos[i_bd, i_b]
                            invweight = links_info.invweight[I_l]
                            translation, rotation = func_sph_point_response(
                                i_bd,
                                i_b,
                                pos,
                                normal,
                                links_state,
                                links_info,
                                entities_info,
                                legacy_coupler_config,
                            )
                            inv_mass = translation + rotation
                            n_contacts = sph_boundaries.links_n_contacts[i_bd, i_b]
                            if is_film and is_confined:
                                n_contacts = sph_boundaries.links_n_film[i_bd, i_b]
                            # By Cauchy-Schwarz, the energy of the combined impulses is bounded by the sum of
                            # their individual energies times the count. Torques add at an edge too.
                            mass_ratio = n_contacts * mass * inv_mass
                            # Upper bound on inverse mass along any tangent
                            inv_mass_max = invweight[0] + invweight[1] * offset.norm_sqr()
                            shear_ratio = sph_boundaries.links_n_shear[i_bd, i_b] * mass * inv_mass_max
                            drop_ratio = sph_boundaries.links_n_contacts[i_bd, i_b] * mass * inv_mass_max
                        elif links_info.geom_end[I_l] == i_g + 1:
                            if geoms_info.type[i_g] == gs.GEOM_TYPE.PLANE:
                                normal = qd_transform_by_quat(geoms_info.data[i_g][:3], geoms_state.quat[i_g, i_b])
                                surface_dist = (pos - geoms_state.pos[i_g, i_b]).dot(normal)
                    # A pressure gradient averages all faces in the support ball. At an inside edge that average
                    # tilts a point impulse towards the other face. The sweep instead projects each face in
                    # contact. Opposing walls enclosing a film need a joint solve.
                    if qd.static(legacy_coupler_config.has_fixed_rigid_sph):
                        is_indexed = links_info.is_fixed[I_l] != 0 or sph_boundaries.n_local_segments[None] > 0
                        has_face_bounds = is_indexed and geoms_info.type[i_g] != gs.GEOM_TYPE.PLANE and not is_film
                    # The integral of the wall gradient magnitude over a flat half-space is one half. Spread the
                    # Navier shear stress over the first liquid layer.
                    spacing = sph_info.particle_size[None]
                    dv = qd.Vector.zero(gs.qd_float, 3)
                    dt = sph_info.substep_dt[None]
                    is_rigid = True
                    wall_vel = func_vel_at_point(i_bd, i_b, pos, links_state)
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        wall_vel = wall_vel + dt * sph_boundaries.links_gravity[i_bd, i_b]
                    bound = normal.dot(wall_vel)
                    relative = wall_vel - vel_free
                    normal_speed = relative.dot(normal)
                    slip = relative - normal * normal_speed
                    has_shear_impulse = has_shear and surface_dist < spacing
                    if has_shear_impulse:
                        # The particle velocity represents a layer one spacing thick. Use the center of the
                        # liquid side of that layer to estimate shear, even when the sample touches the wall.
                        wall_dist = qd.max(0.0, surface_dist)
                        centroid = 0.5 * (wall_dist + qd.max(wall_dist, 0.5 * spacing))
                        distance = sph_info.particles.slip_length[i_p] + centroid
                        shear = 2.0 * sph_info.particles.mu[i_p] * dt * boundary_grad_norm * sph_info.shear_scale[None]
                        # Integrate the relative velocity implicitly, sharing the response of the link among its
                        # wet samples. Pure rigid rotation has zero relative velocity.
                        dv = (shear / (distance + shear * (1.0 + shear_ratio))) * slip
                    if (
                        ret.boundaries_idx[1] == -1
                        and surface_dist < 0.5 * spacing
                        and sph_state.particles_reordered.dfsph_factor[i_p_, i_w] >= 0.0
                    ):
                        # Furmidge force, with the unknown footprint included in the measured retention
                        # coefficient. Bound the impulse by the relative speed and recoil.
                        width = sph_info.drop_diameter[None]
                        tension = sph_info.particles.surface_tension[i_p]
                        force_limit = sph_boundaries.links_drop_retention[i_bd] * tension * width
                        speed = slip.norm()
                        # A tangent slide can project slightly outward after rounding the wall normal
                        is_separating = normal_speed < -legacy_coupler_info.VELOCITY_TOL[None] * speed
                        if force_limit > 0.0 and speed > 0.0 and not is_separating:
                            dv_limit = dt * force_limit / sph_info.particles.mass[i_p]
                            dv = qd.min(1.0 / (1.0 + drop_ratio), dv_limit / speed) * slip
                            has_shear_impulse = True
                    couple = qd.Vector.zero(gs.qd_float, 3)
                    radius = sph_info.wall_radius[None]
                    is_wet = surface_dist < radius and covered > 0.0 and sph_info.particles.surface_tension[i_p] > 0.0
                    if is_wet:
                        # Differential of the solid volume gradient at the tangent plane
                        q = qd.abs(surface_dist) / radius
                        curvature = 32.0 * q * (1.0 - q) ** 3
                        if q < 0.5:
                            curvature = q * (16.0 - 96.0 * q**2 * (1.0 - q))
                        curvature = qd.select(surface_dist < 0.0, -curvature, curvature) / radius**2
                        stress = sph_state.capillary_stress[i_p_, i_w]
                        # Rotating the solid rotates its part of the color gradient. The resulting couple
                        # balances the torque of the liquid's tangential capillary stress.
                        couple = -covered * sph_info.particle_volume[None] * volume_grad.cross(stress)
                        potential = sph_state.cohesion[i_p_, i_w] * sph_info.wall_cohesion_weight[None]
                        pressure = potential * boundary_grad_norm / (16.0 * qd.math.pi)
                        strength = pressure + curvature * stress.dot(normal)
                        dv = dv - (dt * covered * strength / sph_info.particles.rho0[i_p]) * normal
                    if crossing_speed > 0.0:
                        # The only active normal is orthogonal to the shear impulse. Its reaction acts at the
                        # same point as the approach velocity.
                        dv = dv + (crossing_speed / (1.0 + mass_ratio)) * normal
                        if surface_dist >= 0.5 * spacing:
                            clearance = surface_dist - 0.5 * spacing
                            pos_shift = pos_shift - clearance * normal
                    if crossing_speed > 0.0 or has_shear_impulse or is_wet:
                        contact_dv[i_bd_, :] = dv
                        contact_couple[i_bd_, :] = couple
                        vel_free = vel_free + dv
            if not has_face_bounds and (is_film or surface_dist < 0.5 * sph_info.particle_size[None]):
                for i in qd.static(range(3)):
                    normals[n_bounds, i] = normal[i]
                if not is_rigid:
                    bound = -ret.boundaries_vel_flux[i_bd_] / boundary_grad_norm
                bounds[n_bounds] = bound
                mass_ratios[n_bounds] = mass_ratio
                bounds_bd_idx[n_bounds] = i_bd_
                n_bounds = n_bounds + 1
                if surface_dist < 0.0:
                    pos_shift = pos_shift - surface_dist * normal
    # The compressed layer follows the linear equation of state of the bulk. Its elastic energy per mass is half
    # the squared sound speed times the squared strain. Integrate with the effective masses of both faces.
    squeeze = qd.Vector.zero(gs.qd_float, 4)
    if qd.static(sph_state.boundary.film.width is not None):
        alignment = -normals[0, :].dot(normals[1, :])
        if is_film and n_bounds == 2 and alignment > 0.0 and mass_ratios.max() > 0.0:
            i_first = bounds_bd_idx[0]
            i_second = bounds_bd_idx[1]
            h = ret.boundaries_surface_dist[i_first] + ret.boundaries_surface_dist[i_second]
            grad = normals[0, :] + normals[1, :]
            closing = bounds[0] + bounds[1] - grad.dot(vel_free)
            film_boundaries_idx = qd.Vector([ret.boundaries_idx[i_first], ret.boundaries_idx[i_second]])
            is_same_pair = (sph_state.boundary.film.boundaries_idx[i_p, i_b] == film_boundaries_idx).all()
            response = grad.norm_sqr() + mass_ratios[0] + mass_ratios[1]
            # Once the sheet breaks up, its drops drain around the edge. The pressure mode and its
            # facing-surface quadrature require the same support. A matching pair of links alone cannot sustain
            # a film.
            if is_confined:
                if is_same_pair:
                    film_width = sph_state.boundary.film.width[i_p, i_b]
                # Contact starts unloaded. The first closing displacement belongs to this step
                film_width = qd.max(film_width, qd.min(h, limit))
            impulse = gs.qd_float(0.0)
            if film_width > 0.0:
                # Where liquid neighbors support a second layer, the estimated rest thickness exceeds one drop
                # diameter. Pressure then acts over the column cross section as soon as compression begins.
                if qd.min(h, film_width) > sph_info.drop_diameter[None]:
                    # Closing between opposite faces cancels from the sample's normal velocity. Project this
                    # part of the divergence with the compliance of the wall flux. Compression that persists
                    # after drainage is in the measured density.
                    dt = sph_info.substep_dt[None]
                    advance = qd.max(0.0, dt * closing - qd.max(0.0, h - film_width))
                    if advance > 0.0:
                        travel = advance / closing
                        compliance = sph_info.impulse_compliance[None] * film_width**2 / alignment
                        impulse = advance * travel / (compliance + response * travel**2)
                else:
                    # The last layer survives a two-layer film draining. Its unloaded thickness cannot include
                    # the part of the column already squeezed out.
                    film_width = qd.min(film_width, sph_info.drop_diameter[None])
                    dt = sph_info.substep_dt[None]
                    # Bulk projection covers motion outside the unloaded film. Integrate squeeze only while the
                    # free trajectory compresses the film, including late contact or early release.
                    depth = film_width - h
                    if depth < 0.0:
                        if closing > 0.0:
                            dt = dt + depth / closing
                            h = film_width
                            depth = 0.0
                    elif closing < 0.0:
                        dt = qd.min(dt, -depth / closing)
                    if dt > 0.0 and (depth > 0.0 or closing > 0.0):
                        # Integrate the pressure over the wetted part of the wall at the midpoint. h_mid = h -
                        # dt/2 * (closing - response * impulse/2) impulse = dt * covered * c^2 * alignment *
                        # (1/h_mid - 1/film_width)
                        compression_rate = (2.0 * depth / dt + closing) * covered
                        u = 2.0 * h / dt - closing
                        scale = film_width * sph_info.impulse_compliance[None] / (dt * alignment)
                        a = 0.5 * scale * response
                        b = scale * u + 0.5 * covered * response
                        root = qd.sqrt(b**2 + 4.0 * a * compression_rate)
                        # Evaluate the positive root without subtractive cancellation
                        if b >= 0.0:
                            impulse = 2.0 * compression_rate / (root + b)
                        else:
                            impulse = (root - b) / (2.0 * a)
            else:
                # An isolated drop drains sideways at an edge even while the geometric gap closes. Integrate its
                # compression with the same normals and effective masses as its reaction.
                if is_same_pair and sph_state.boundary.film.width[i_p, i_b] <= 0.0:
                    drop_compression_speed = sph_state.boundary.film.drop_compression_speed[i_p, i_b]
                weight = qd.sqrt(alignment)
                drop_compression_speed = qd.max(0.0, drop_compression_speed + weight * closing) / (
                    1.0 + alignment * response
                )
                impulse = weight * drop_compression_speed
            squeeze[0] = impulse
            squeeze[1] = impulse
            vel_free = vel_free + impulse * grad
            bounds = bounds - mass_ratios * squeeze
            for i_bound in qd.static(range(2)):
                i_bd_ = bounds_bd_idx[i_bound]
                clearance = ret.boundaries_surface_dist[i_bd_] - 0.5 * sph_info.particle_size[None]
                bounds[i_bound] = bounds[i_bound] - qd.max(clearance, 0.0) / sph_info.substep_dt[None]
    vel = vel_free
    lambdas = qd.Vector.zero(gs.qd_float, 4)
    if n_bounds > 0:
        violation_tol = legacy_coupler_info.VELOCITY_TOL[None] * (1.0 + vel_free.norm())
        vel, lambdas = func_project_on_bounds(
            vel_free, normals, bounds, mass_ratios, violation_tol, legacy_coupler_info, n_bounds
        )
    lambdas = lambdas + squeeze
    # Give a rigid link the opposite impulse at the particle. Dividing by a vanishing volume gradient at
    # the edge of support would amplify roundoff when the segments integrate that gradient again.
    boundaries_impulse_coef = qd.Vector.zero(gs.qd_float, N_BOUNDARIES)
    for i_bound in qd.static(range(N_BOUNDARIES)):
        if i_bound < n_bounds:
            i_bd_ = bounds_bd_idx[i_bound]
            i_bd = ret.boundaries_idx[i_bd_]
            if 0 <= i_bd < n_links:
                contact_dv[i_bd_, :] = contact_dv[i_bd_, :] + lambdas[i_bound] * normals[i_bound, :]
            elif qd.static(sph_state.boundary.boundaries_impulse_coef is not None):
                volume_grad = ret.boundaries_volume_grad[i_bd_, :]
                boundaries_impulse_coef[i_bd_] = sph_info.particles.mass[i_p] * lambdas[i_bound] / volume_grad.norm()
    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_bd_ in range(n_boundaries):
            i_l = ret.boundaries_idx[i_bd_]
            if 0 <= i_l < n_links:
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                if not links_info.is_fixed[I_l]:
                    dv = contact_dv[i_bd_, :]
                    couple = contact_couple[i_bd_, :]
                    if (dv != 0.0).any() or (couple != 0.0).any():
                        force = -(sph_info.particles.mass[i_p] / sph_info.substep_dt[None]) * dv
                        func_add_external_wrench(
                            i_l,
                            i_b,
                            pos,
                            force,
                            couple,
                            links_state,
                            is_exact=legacy_coupler_config.is_external_wrench_exact,
                        )
    sph_state.particles_reordered.vel[i_p_, i_w] = vel
    sph_state.particles_reordered.pos[i_p_, i_w] = pos + pos_shift
    if qd.static(sph_state.boundary.boundaries_impulse_coef is not None):
        sph_state.boundary.boundaries_impulse_coef[i_p, i_w] = boundaries_impulse_coef
    return film_width, drop_compression_speed, film_boundaries_idx


@qd.kernel(fastcache=True)
def kernel_sph_boundary_contacts(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    geoms_info: GeomsInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Exchange normal contact impulses and viscous shear between the liquid and its boundaries."""
    # Single-boundary particles (the vast majority) take their sums directly with one thread per particle, while
    # multi-boundary particles are compacted and resolved cooperatively with a subgroup per particle.
    N_PARTICLE_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    N_BOUNDARIES = qd.static(4)
    for i_w in range(n_envs):
        sph_boundaries.n_multi_bd_particles[i_w] = 0

    for i_w, i_p_ in qd.ndrange(n_envs, sph_state.particles_reordered.pos.shape[0]):
        i_b = i_b_start + i_w
        if sph_state.particles_reordered.is_active[i_p_, i_w]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_w]
            if boundaries_idx[1] == -1:
                if boundaries_idx[0] != -1:
                    is_bounded, crossing_speed, has_shear, covered, is_confined = func_sph_boundary_contact_classify(
                        i_p_,
                        i_p,
                        i_b,
                        i_w,
                        sph_state,
                        links_state,
                        sph_boundaries,
                        sph_info,
                        links_info,
                        legacy_coupler_config,
                    )
                    if is_bounded:
                        ret = qd.Struct(
                            is_confined=is_confined,
                            boundaries_idx=boundaries_idx,
                            boundaries_volume=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
                            boundaries_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
                            boundaries_vel_flux=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
                            boundaries_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
                        )
                        func_sph_boundary_contact_solve(
                            i_p_,
                            i_p,
                            i_b,
                            i_w,
                            crossing_speed,
                            covered,
                            ret,
                            sph_state,
                            geoms_state,
                            links_state,
                            sph_boundaries,
                            sph_info,
                            geoms_info,
                            links_info,
                            entities_info,
                            legacy_coupler_info,
                            legacy_coupler_config,
                            has_shear=has_shear,
                            is_confined=is_confined,
                        )
                if qd.static(sph_state.boundary.film.width is not None):
                    sph_state.boundary.film.width[i_p, i_b] = 0.0
                    sph_state.boundary.film.drop_compression_speed[i_p, i_b] = 0.0
                    sph_state.boundary.film.boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)
            else:
                is_bounded, _, _, _, _ = func_sph_boundary_contact_classify(
                    i_p_,
                    i_p,
                    i_b,
                    i_w,
                    sph_state,
                    links_state,
                    sph_boundaries,
                    sph_info,
                    links_info,
                    legacy_coupler_config,
                )
                needs_pressure = False
                if qd.static(legacy_coupler_config.has_rigid_sph):
                    needs_pressure = boundaries_idx[3] != -2 and (
                        sph_state.boundary.impulse_coef[i_p, i_w] != 0.0
                        or sph_state.boundary.impulse_gravity_coef[i_p, i_w] != 0.0
                    )
                if is_bounded or needs_pressure:
                    i_mp_ = qd.atomic_add(sph_boundaries.n_multi_bd_particles[i_w], 1)
                    sph_boundaries.multi_bd_particles_idx[i_mp_, i_w] = i_p_
                elif qd.static(sph_state.boundary.film.width is not None):
                    sph_state.boundary.film.width[i_p, i_b] = 0.0
                    sph_state.boundary.film.drop_compression_speed[i_p, i_b] = 0.0
                    sph_state.boundary.film.boundaries_idx[i_p, i_b] = qd.Vector([-1, -1], dt=gs.qd_int)

    for i_wmp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_PARTICLE_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_mp_ = i_wmp // n_particles, i_wmp % n_particles
        if i_mp_ < sph_boundaries.n_multi_bd_particles[i_w]:
            i_b = i_b_start + i_w
            i_p_ = sph_boundaries.multi_bd_particles_idx[i_mp_, i_w]
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            is_bounded, crossing_speed, has_shear, covered, is_confined = func_sph_boundary_contact_classify(
                i_p_,
                i_p,
                i_b,
                i_w,
                sph_state,
                links_state,
                sph_boundaries,
                sph_info,
                links_info,
                legacy_coupler_config,
            )
            ret = qd.Struct(
                is_confined=is_confined,
                boundaries_idx=sph_state.boundary.boundaries_idx[i_p, i_w],
                boundaries_volume=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
                boundaries_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
                boundaries_vel_flux=qd.Vector.zero(gs.qd_float, N_BOUNDARIES),
                boundaries_surface_dist=qd.Vector([1e9] * N_BOUNDARIES, dt=gs.qd_float),
                pressure_volume_grad=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
                pressure_moment_gravity=qd.Matrix.zero(gs.qd_float, N_BOUNDARIES, 3),
            )
            func_boundary_walk(
                i_lane,
                i_b,
                sph_state.particles_reordered.pos[i_p_, i_w],
                ret,
                geoms_state,
                links_state,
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
                        if qd.static(legacy_coupler_config.has_rigid_sph):
                            ret.pressure_volume_grad[i_bd_, i] = qd_block_sum(ret.pressure_volume_grad[i_bd_, i])
                            ret.pressure_moment_gravity[i_bd_, i] = qd_block_sum(ret.pressure_moment_gravity[i_bd_, i])
            if i_lane == 0:
                # Apply the per-link pressure reaction of this multi-boundary particle before any contact shift
                if qd.static(legacy_coupler_config.has_rigid_sph):
                    if ret.boundaries_idx[3] != -2:
                        coef = sph_state.boundary.impulse_coef[i_p, i_w]
                        gravity_coef = sph_state.boundary.impulse_gravity_coef[i_p, i_w]
                        if coef != 0.0 or gravity_coef != 0.0:
                            pos_init = sph_state.particles.pos[i_p, i_b]
                            dt = sph_info.substep_dt[None]
                            n_links = links_state.pos.shape[0]
                            for i_bd_ in qd.static(range(N_BOUNDARIES)):
                                i_l = ret.boundaries_idx[i_bd_]
                                if 0 <= i_l < n_links:
                                    I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                                    if (
                                        not links_info.is_fixed[I_l]
                                        and sph_boundaries.links_need_segment_impulse[i_l, i_b] == 0
                                    ):
                                        force = (
                                            coef * ret.pressure_volume_grad[i_bd_, :]
                                            + gravity_coef * ret.pressure_moment_gravity[i_bd_, :]
                                        ) / dt
                                        if (force != 0.0).any():
                                            func_add_external_wrench(
                                                i_l,
                                                i_b,
                                                pos_init,
                                                force,
                                                torque=qd.Vector.zero(gs.qd_float, 3),
                                                links_state=links_state,
                                                is_exact=legacy_coupler_config.is_external_wrench_exact,
                                            )
                film_width = gs.qd_float(0.0)
                drop_compression_speed = gs.qd_float(0.0)
                film_boundaries_idx = qd.Vector([-1, -1], dt=gs.qd_int)
                if is_bounded:
                    film_width, drop_compression_speed, film_boundaries_idx = func_sph_boundary_contact_solve(
                        i_p_,
                        i_p,
                        i_b,
                        i_w,
                        crossing_speed,
                        covered,
                        ret,
                        sph_state,
                        geoms_state,
                        links_state,
                        sph_boundaries,
                        sph_info,
                        geoms_info,
                        links_info,
                        entities_info,
                        legacy_coupler_info,
                        legacy_coupler_config,
                        has_shear=has_shear,
                        is_confined=is_confined,
                    )
                if qd.static(sph_state.boundary.film.width is not None):
                    sph_state.boundary.film.width[i_p, i_b] = film_width
                    sph_state.boundary.film.drop_compression_speed[i_p, i_b] = drop_compression_speed
                    sph_state.boundary.film.boundaries_idx[i_p, i_b] = film_boundaries_idx


@qd.func
def func_sph_body_motion(
    i_l: int,
    i_b: int,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    links_info: LinksInfo,
    rigid_info: RigidInfo,
    legacy_coupler_config: qd.template(),
):
    # The liquid velocity includes gravity. A freely falling wall shares that acceleration, even without any applied
    # force. Include the pressure and contact impulses already on the body.
    dt = rigid_info.substep_dt[None]
    gravity = sph_boundaries.links_gravity[i_l, i_b]
    accel = gravity - links_state.cfrc_external_vel[i_l, i_b] / links_state.cinr_mass[i_l, i_b]
    # Free joints with an offset mass center advance both position and orientation at the midpoint. With a centered
    # mass, only orientation uses the midpoint.
    I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
    response = sph_boundaries.angular_response[None]
    rate = qd.select(links_info.inertial_pos[I_l].norm_sqr() > 0.0, response, 1.0)
    com_vel = links_state.cd_vel[i_l, i_b] + dt * rate * accel
    omega = links_state.cd_ang[i_l, i_b]
    inertia = links_state.cinr_inertial[i_l, i_b]
    torque = -links_state.cfrc_external_ang[i_l, i_b]
    ang = omega + dt * response * (inertia.inverse() @ (torque - omega.cross(inertia @ omega)))
    return com_vel, ang


@qd.kernel(fastcache=True)
def kernel_sweep_sph_walls(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    geoms_state: GeomsState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    rigid_info: RigidInfo,
    legacy_coupler_info: LegacyCouplerInfo,
    legacy_coupler_config: qd.template(),
):
    """Resolve a swept particle against individual faces where the pressure normal averages a corner."""
    if qd.static(legacy_coupler_config.has_rigid_sph):
        for i_l, i_w in qd.ndrange(sph_boundaries.links_n_impacts.shape[0], n_envs):
            if i_l == 0 and i_w == 0:
                sph_boundaries.has_swept_impacts[None] = 0
            i_b = i_b_start + i_w
            sph_boundaries.links_n_impacts[i_l, i_b] = 0

    # Give a particle a subgroup so even a long list of triangles at a mesh seam can be tested concurrently. All lanes
    # follow the same projected path.
    N_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    for i_wp, i_lane in qd.ndrange(n_envs * sph_state.particles_reordered.pos.shape[0], N_LANES):
        n_particles = sph_state.particles_reordered.pos.shape[0]
        i_w, i_p_ = i_wp // n_particles, i_wp % n_particles
        i_b = i_b_start + i_w
        swept_link = -1
        approach_vel = qd.Vector.zero(gs.qd_float, 3)
        swept_shift = qd.Vector.zero(gs.qd_float, 3)
        swept_fraction = gs.qd_float(2.0)
        swept_normal = qd.Vector.zero(gs.qd_float, 3)
        if sph_state.particles_reordered.is_active[i_p_, i_w]:
            i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
            vel = sph_state.particles_reordered.vel[i_p_, i_w]
            dt = sph_info.substep_dt[None]
            pos = sph_state.particles.pos[i_p, i_b]
            shift = sph_state.particles_reordered.pos[i_p_, i_w] - pos
            # Include the displacement from a moving surface in the path tested
            reach = qd.min(sph_state.boundary.surface_dist[i_p, i_w], sph_info.wall_radius[None])
            for i_src in range(1, 1 + sph_boundaries.n_near_fixed_geoms[i_b]):
                i_fg = sph_boundaries.near_fixed_geoms_idx[i_src - 1, i_b]
                i_l = sph_boundaries.fixed_geoms_boundary_idx[i_fg]
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                i_g = sph_boundaries.fixed_geoms_idx[i_fg]
                is_fixed = links_info.is_fixed[I_l]
                has_contact = (
                    reach < 0.5 * sph_info.particle_size[None]
                    and (sph_state.boundary.boundaries_idx[i_p, i_w] == i_l).any()
                )
                rotation = qd.Matrix.identity(gs.qd_float, 3)
                relative = vel
                if qd.static(legacy_coupler_config.has_rigid_sph):
                    if not is_fixed:
                        # Carry the material point initially at the particle to the end of the step. The difference to
                        # the particle endpoint belongs in the *final* frame of the face.
                        arm = pos - links_state.root_COM[i_l, i_b]
                        ang = links_state.cd_ang[i_l, i_b]
                        translation = links_state.cd_vel[i_l, i_b]
                        i_e = links_info.entity_idx[I_l]
                        if (
                            links_info.n_dofs[I_l] == 6
                            and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1
                        ):
                            translation, ang = func_sph_body_motion(
                                i_l, i_b, links_state, sph_boundaries, links_info, rigid_info, legacy_coupler_config
                            )
                        rotation = qd_rotvec_to_R(rotvec=dt * ang)
                        rotated = rotation @ arm
                        relative = vel - translation + (arm - rotated) / dt
                step_world = shift + dt * relative
                pos_lo = qd.min(pos, pos + step_world)
                pos_hi = qd.max(pos, pos + step_world)
                box_lower = sph_boundaries.near_fixed_geoms_lower[i_src - 1, i_b]
                box_upper = sph_boundaries.near_fixed_geoms_upper[i_src - 1, i_b]
                if (
                    (has_contact or reach < step_world.norm())
                    and (pos_hi >= box_lower).all()
                    and (pos_lo <= box_upper).all()
                ):
                    quat = geoms_state.quat[i_g, i_b]
                    local = qd_inv_transform_by_trans_quat(pos, geoms_state.pos[i_g, i_b], quat)
                    rot_start = qd_quat_to_R(quat, legacy_coupler_info.EPS[None])
                    rot = rot_start
                    if qd.static(legacy_coupler_config.has_rigid_sph):
                        if not is_fixed:
                            rot = rotation @ rot_start
                    local_vel = rot.transpose() @ relative
                    step = rot.transpose() @ step_world
                    ds = qd.Vector.zero(gs.qd_float, 3)
                    dv = qd.Vector.zero(gs.qd_float, 3)
                    # Project the earliest crossing first. Sliding along its face can expose a second face in a
                    # corner, independent of triangle order.
                    last_normal = qd.Vector.zero(gs.qd_float, 3)
                    hit = gs.qd_float(2.0)
                    is_crossing = True
                    for i_axis in range(3):
                        if is_crossing:
                            radius_particle = 0.5 * sph_info.particle_size[None]
                            first = gs.qd_float(2.0)
                            normal = qd.Vector.zero(gs.qd_float, 3)
                            # Each face is registered out to one wall kernel radius. A short path needs only its
                            # starting cell. Space the queries of a longer path by at most that radius and bound their
                            # number by the size of the mesh grid.
                            lower = sph_boundaries.fixed_geoms_grid_lower[i_fg]
                            res = sph_boundaries.fixed_geoms_grid_res[i_fg]
                            cell_size = sph_boundaries.fixed_cell_size[None]
                            length = step.norm()
                            radius = sph_info.wall_radius[None]
                            start_fraction = gs.qd_float(0.0)
                            stride = gs.qd_float(0.0)
                            n_probes = 1
                            if length >= radius:
                                extent = cell_size * res
                                direction = step / length
                                entry = ray_aabb_intersection(
                                    local,
                                    direction,
                                    lower,
                                    aabb_max=lower + extent,
                                    eps=legacy_coupler_info.EPS[None],
                                )
                                n_probes = 0
                                if 0.0 <= entry < length:
                                    span = qd.min(length - entry, extent.norm())
                                    n_probes = qd.ceil(span / radius, gs.qd_int)
                                    start_fraction = entry / length
                                    stride = span / (length * n_probes)
                            # A ray is needed only for a crossing from beyond the rounding tolerance. Relative motion
                            # can be tiny after projecting onto a face. Its one-norm orders the inward components
                            # without squaring them away to zero.
                            eps = legacy_coupler_info.EPS[None]
                            step_norm_1 = qd.abs(step).sum()
                            axes, shear, valid = ray_projection(step, eps=eps)
                            for i_probe in range(n_probes):
                                fraction = start_fraction + (i_probe + 0.5) * stride
                                probe = local + fraction * step
                                cell = qd.floor((probe - lower) / cell_size, gs.qd_int)
                                if (cell >= 0).all() and (cell < res).all():
                                    start, count = func_boundary_source_cell(
                                        i_src, i_b, cell, sph_boundaries, legacy_coupler_config
                                    )
                                    i_first = count
                                    for i_chunk_ in range((count + N_LANES - 1) // N_LANES):
                                        i_t_ = i_chunk_ * N_LANES + i_lane
                                        if i_t_ < count:
                                            i_t = sph_boundaries.fixed_cells_tri_reg[start + i_t_]
                                            tri = qd.Matrix.zero(gs.qd_float, 3, 3)
                                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                                n_panels = sph_boundaries.n_local_segments[None]
                                                if i_t < n_panels:
                                                    tri = sph_boundaries.rigid_segments_corners[i_t]
                                                else:
                                                    tri = sph_boundaries.fixed_tris_corners[i_t - n_panels]
                                            else:
                                                tri = sph_boundaries.fixed_tris_corners[i_t]
                                            a, b, c = tri[0, :], tri[1, :], tri[2, :]
                                            cross = (b - a).cross(c - a)
                                            if cross.norm_sqr() > 0.0:
                                                face_normal = cross.normalized()
                                                d = face_normal.dot(local - a)
                                                advance = -step.dot(face_normal)
                                                # Order crossings by time. On faces already in contact that the center
                                                # does not cross, remove the largest inward motion first.
                                                candidate = gs.qd_float(2.0)
                                                is_inside = False
                                                if valid and eps < d < advance:
                                                    is_inside, _, _ = ray_triangle_edges(
                                                        axes, local, shear, a, b, c, eps
                                                    )
                                                    candidate = d / advance
                                                if not is_inside and has_contact and d < radius_particle:
                                                    # At an edge a zero-time crossing belongs to the face onto which the
                                                    # particle is moving. Its starting projection can lie on the
                                                    # adjacent triangle.
                                                    is_recovery = i_axis == 0 and reach <= eps and d < -eps
                                                    is_on_face = False
                                                    area_twice = cross.norm()
                                                    area_bound = 2.0 * eps * area_twice
                                                    for i_end in qd.static(range(2)):
                                                        p_face = local
                                                        if i_end == 1 and not is_recovery:
                                                            p_face = local + step
                                                        s = (p_face - a).cross(face_normal)
                                                        u = s.dot(b - a)
                                                        v = -s.dot(c - a)
                                                        is_on_face = is_on_face or (
                                                            u >= -area_bound
                                                            and v >= -area_bound
                                                            and u + v <= area_twice + area_bound
                                                        )
                                                    if is_recovery:
                                                        # A point inside the solid can be closest to an edge. On the
                                                        # face use its exact normal even at a sub-ulp distance.
                                                        depth = -d
                                                        if not is_on_face:
                                                            exit_path = (
                                                                closest_point_on_triangle(local, a, b, c) - local
                                                            )
                                                            depth = exit_path.norm()
                                                            if depth > eps:
                                                                face_normal = exit_path / depth
                                                        if depth <= qd.abs(reach) + eps:
                                                            is_inside = True
                                                            candidate = -1.0 + depth / sph_info.wall_radius[None]
                                                    elif (
                                                        is_on_face and -eps <= d and advance > 0.0 and step_norm_1 > 0.0
                                                    ):
                                                        is_inside = True
                                                        candidate = 2.0 - advance / step_norm_1
                                                if is_inside and candidate < first:
                                                    i_first = i_t_
                                                    first = candidate
                                                    normal = face_normal
                                    if qd.static(N_LANES > 1):
                                        # Equal fractions on a shared edge take the first triangle in registration
                                        # order, including across chunks. An earlier probe wins a tie because each lane
                                        # improves on its result strictly.
                                        earliest = qd_block_min(first)
                                        i_candidate = qd.select(first <= earliest, i_first, count)
                                        i_winner = qd_block_min(i_candidate)
                                        first = earliest
                                        if i_winner < count:
                                            i_src_lane = i_winner % N_LANES
                                            for i in qd.static(range(3)):
                                                normal[i] = qd_block_shuffle(normal[i], i_src_lane)
                            is_crossing = first < 2.0
                            if is_crossing:
                                advance = -step.dot(normal)
                                if i_axis == 0:
                                    hit = first
                                # A crossing misses the contact layer in the discrete solve. Stop at its entrance, or at
                                # the starting gap when the sample was already in contact.
                                travel = gs.qd_float(0.0)
                                if first < 0.0:
                                    travel = -(1.0 + first) * sph_info.wall_radius[None]
                                    # Resume the remaining sweep at the exit, with the tangential displacement
                                    local = local - travel * normal
                                    ds = ds - travel * normal
                                    advance = qd.max(advance, 0.0)
                                    travel = 0.0
                                elif first < 1.0:
                                    travel = qd.max(first * advance - radius_particle, 0.0)
                                correction = (advance - travel) * normal
                                step = step + correction
                                # Only the incoming normal speed is lost on impact. Keep the normal travel before impact
                                # and the full tangent.
                                impulse = qd.max(0.0, -(local_vel + dv).dot(normal)) * normal
                                if impulse.norm_sqr() > 0.0:
                                    last_normal = normal
                                dv = dv + impulse
                                ds = ds + correction - dt * impulse
                    if is_fixed:
                        vel = vel + rot @ dv
                        shift = shift + rot @ ds
                    elif hit < swept_fraction:
                        swept_fraction = hit
                        swept_link = i_l
                        approach_vel = rot @ dv
                        swept_shift = rot @ ds
                        # A slide can cross several faces. The outgoing velocity is tangent to the last one. The sum of
                        # their impulses generally points in a different direction.
                        swept_normal = rot_start @ last_normal
            if i_lane == 0:
                sph_state.particles_reordered.pos[i_p_, i_w] = pos + shift + swept_shift
                sph_state.particles_reordered.vel[i_p_, i_w] = vel
        if qd.static(legacy_coupler_config.has_rigid_sph):
            if i_lane == 0 and sph_boundaries.n_local_segments[None] > 0:
                sph_boundaries.approach_vel[i_p_, i_w] = approach_vel
                if approach_vel.norm_sqr() > 0.0:
                    sph_boundaries.swept_normal[i_p_, i_w] = swept_normal
                    sph_boundaries.swept_link_idx[i_p_, i_w] = swept_link
                    qd.atomic_add(sph_boundaries.links_n_impacts[swept_link, i_b], 1)
                    sph_boundaries.has_swept_impacts[None] = 1


@qd.kernel(fastcache=True)
def kernel_apply_sph_impacts(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    entities_info: EntitiesInfo,
    rigid_info: RigidInfo,
    legacy_coupler_config: qd.template(),
    first: bool,
):
    """Resolve impacts found by the face sweep with equal and opposite impulses on the rigid link."""
    # The first update shares the link inertia between all hits. Simultaneous hits can have cancelling torques or
    # forces, in which case that estimate leaves a residual approach. Read the resulting rigid velocity at each hit
    # before any thread updates the wrench for the next iteration.
    N_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_particles else 1)
    for i_w, i_p_ in qd.ndrange(n_envs, sph_boundaries.approach_vel.shape[0]):
        if not first and sph_boundaries.has_swept_impacts[None] != 0:
            approach = sph_boundaries.approach_vel[i_p_, i_w]
            correction = qd.Vector.zero(gs.qd_float, 3)
            if approach.norm_sqr() > 0.0:
                i_b = i_b_start + i_w
                i_l = sph_boundaries.swept_link_idx[i_p_, i_w]
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                i_e = links_info.entity_idx[I_l]
                if links_info.n_dofs[I_l] == 6 and entities_info.link_end[i_e] == entities_info.link_start[i_e] + 1:
                    i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                    pos = sph_state.particles.pos[i_p, i_b]
                    arm = pos - links_state.root_COM[i_l, i_b]
                    dt = sph_info.substep_dt[None]
                    com_vel, ang = func_sph_body_motion(
                        i_l,
                        i_b,
                        links_state,
                        sph_boundaries,
                        links_info,
                        rigid_info,
                        legacy_coupler_config,
                    )
                    normal = sph_boundaries.swept_normal[i_p_, i_w]
                    normal_next = qd_rotvec_to_R(rotvec=dt * ang) @ normal
                    vel = sph_state.particles_reordered.vel[i_p_, i_w]
                    speed = (normal - normal_next).dot(arm) / dt + normal_next.dot(com_vel - vel)
                    gap = qd.min(sph_state.boundary.surface_dist[i_p, i_w], 0.5 * sph_info.particle_size[None])
                    if speed > 0.0 and speed * dt > gap:
                        correction = speed * normal_next
            sph_boundaries.approach_vel[i_p_, i_w] = correction

    for i_wc, i_lane in qd.ndrange(n_envs * ((sph_boundaries.approach_vel.shape[0] + N_LANES - 1) // N_LANES), N_LANES):
        if sph_boundaries.has_swept_impacts[None] != 0:
            n_particles = sph_boundaries.approach_vel.shape[0]
            n_chunks = (n_particles + N_LANES - 1) // N_LANES
            i_w, i_chunk_ = i_wc // n_chunks, i_wc % n_chunks
            i_p_ = i_chunk_ * N_LANES + i_lane
            i_b = i_b_start + i_w
            i_l = -1
            force = qd.Vector.zero(gs.qd_float, 3)
            moment = qd.Vector.zero(gs.qd_float, 3)
            if i_p_ < n_particles:
                approach = sph_boundaries.approach_vel[i_p_, i_w]
                if approach.norm_sqr() > 0.0:
                    i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                    i_l = sph_boundaries.swept_link_idx[i_p_, i_w]
                    pos = sph_state.particles.pos[i_p, i_b]
                    normal = approach.normalized()
                    translation, rotation = func_sph_point_response(
                        i_l, i_b, pos, normal, links_state, links_info, entities_info, legacy_coupler_config
                    )
                    mass = sph_info.particles.mass[i_p]
                    # The impact cancels relative velocity. Further iterations act only when the rigid reaction
                    # would still carry the face through the particle in this substep.
                    inv_mass = translation + rotation
                    if not first:
                        I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                        scale = sph_boundaries.angular_response[None]
                        if links_info.inertial_pos[I_l].norm_sqr() > 0.0:
                            translation = scale * translation
                        inv_mass = translation + scale * rotation
                    response = 1.0 + sph_boundaries.links_n_impacts[i_l, i_b] * mass * inv_mass
                    dv = approach / response
                    sph_state.particles_reordered.vel[i_p_, i_w] = sph_state.particles_reordered.vel[i_p_, i_w] + dv
                    force = -(mass / sph_info.substep_dt[None]) * dv
                    moment = (pos - links_state.root_COM[i_l, i_b]).cross(force)
            is_tail = i_l >= 0
            if qd.static(N_LANES > 1):
                i_l_prev, i_l_next = qd_slot_neighbors(i_lane, i_l)
                for i in qd.static(range(3)):
                    force[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, force[i])
                    moment[i], is_tail = qd_segmented_sum(i_lane, i_l, i_l_prev, i_l_next, moment[i])
            if is_tail:
                func_add_external_wrench(
                    i_l,
                    i_b,
                    links_state.root_COM[i_l, i_b],
                    force,
                    moment,
                    links_state,
                    is_exact=legacy_coupler_config.is_external_wrench_exact,
                )


@qd.kernel(fastcache=True)
def kernel_sph_boundaries_impulse(
    i_b_start: int,
    n_envs: int,
    sph_state: SPHState,
    links_state: LinksState,
    sph_boundaries: SPHBoundaries,
    sph_info: SPHInfo,
    links_info: LinksInfo,
    legacy_coupler_config: qd.template(),
):
    """
    Transfer the liquid impulse to its moving boundaries over the substep.

    Each segment receives the opposite of the pressure impulse it gives the surrounding particles to conserve momentum.
    When all the particles near a link see just that boundary, sum the reaction per particle using the volume gradient
    and gravity moment from the pressure solve. Otherwise each segment recovers its own share. The added mass still
    acts at each wet segment. The finite element solver needs the segment impulses for its vertices.

    Individual rigid links already received their contact impulses in kernel_sph_boundary_contacts.
    """
    support_radius, w_norm = sph_info.wall_radius[None], sph_info.wall_w_norm[None]
    n_fem_segments = 0
    if qd.static(legacy_coupler_config.has_fem_sph):
        n_fem_segments = sph_boundaries.fem_segments_tri_idx.shape[0]

    N_BOUNDARIES = qd.static(4)
    # Each segment takes the opposite of the impulse it gives the particles around it. On GPU, the lanes of a subgroup
    # take a segment together, striding the particles of the cells around it as one run, as a cell holds too few
    # particles for them.
    N_SEGMENT_LANES = qd.static(32 if legacy_coupler_config.enable_cooperative_segments else 1)
    n_segments = sph_boundaries.segments_impulse.shape[0]
    # The segments run fastest, in the order of their hash grid, as their arrays keep them (see SPHSegments)
    for i_ws, i_lane in qd.ndrange(n_envs * n_segments, N_SEGMENT_LANES):
        i_w, i_sg_ = i_ws // n_segments, i_ws % n_segments
        i_b = i_b_start + i_w
        angular_impulse = qd.Vector.zero(gs.qd_float, 3)
        impulse = qd.Vector.zero(gs.qd_float, 3)
        n_particles_wet = 0
        i_sg = -1
        is_wet = False
        is_impulse_needed = False
        if qd.static(legacy_coupler_config.has_fem_sph):
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                is_wet = qd.cast(sph_boundaries.segments_is_wet[i_sg, i_b], qd.u1)
                is_impulse_needed = is_wet
        if qd.static(legacy_coupler_config.has_rigid_sph):
            if sph_boundaries.has_link_needing_segment_impulse[i_b] != 0:
                if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                    i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                    is_wet = qd.cast(sph_boundaries.segments_is_wet[i_sg, i_b], qd.u1)
                    if is_wet and i_sg >= n_fem_segments:
                        i_l = sph_boundaries.segments_boundary_idx[i_sg]
                        is_impulse_needed = sph_boundaries.links_need_segment_impulse[i_l, i_b] != 0
            elif qd.static(legacy_coupler_config.has_fem_sph):
                if is_wet and i_sg >= n_fem_segments:
                    is_impulse_needed = False
        if is_impulse_needed:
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
            if qd.static(legacy_coupler_config.has_rigid_sph):
                if i_sg >= n_fem_segments:
                    gravity = gravity - sph_boundaries.links_gravity[i_bd, i_b]
            tri_lo = qd.min(corners[0, :], qd.min(corners[1, :], corners[2, :])) - support_radius
            tri_hi = qd.max(corners[0, :], qd.max(corners[1, :], corners[2, :])) + support_radius
            cell_lo = func_hash_pos_to_cell(tri_lo, sph_state.hash_grid)
            cell_hi = func_hash_pos_to_cell(tri_hi, sph_state.hash_grid) + 1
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
                        # The pressure and contact impulses both use the geometry before penetration recovery. Only the
                        # sorted positions have been projected onto the boundaries above.
                        i_p = sph_state.hash_grid.particles_idx[i_p_, i_b]
                        segment_volume_grad = qd.Vector.zero(gs.qd_float, 3)
                        segment_moment_gravity = qd.Vector.zero(gs.qd_float, 3)
                        if sph_boundaries.n_local_segments[None] > 0:
                            segment_volume, segment_volume_grad, segment_moment_gravity, dist, _ = func_integrate_panel(
                                sph_state.particles.pos[i_p, i_b],
                                gravity,
                                corners,
                                sph_boundaries,
                                support_radius,
                                w_norm,
                            )
                        else:
                            segment_volume, segment_volume_grad, segment_moment_gravity = func_segment_volume(
                                sph_state.particles.pos[i_p, i_b],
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
                            impulse_coef = sph_state.boundary.impulse_coef[i_p, i_w]
                            if qd.static(sph_state.boundary.boundaries_impulse_coef is not None):
                                # A FEM surface or a merged boundary shares its contact impulse among its segments.
                                boundaries_idx = sph_state.boundary.boundaries_idx[i_p, i_w]
                                i_bd_ = qd.select(boundaries_idx[N_BOUNDARIES - 1] == -2, N_BOUNDARIES - 1, -1)
                                for j_bd_ in qd.static(range(N_BOUNDARIES)):
                                    if boundaries_idx[j_bd_] == i_bd:
                                        i_bd_ = j_bd_
                                if i_bd_ >= 0:
                                    coefs = sph_state.boundary.boundaries_impulse_coef[i_p, i_w]
                                    impulse_coef = impulse_coef + coefs[i_bd_]
                            contribution = (
                                impulse_coef * segment_volume_grad
                                + sph_state.boundary.impulse_gravity_coef[i_p, i_w] * segment_moment_gravity
                            )
                            impulse = impulse + contribution
                            if qd.static(legacy_coupler_config.has_rigid_sph):
                                # A pressure pair must transfer angular momentum about the same point on both bodies,
                                # even when summed by segment.
                                offset = sph_state.particles.pos[i_p, i_b] - centroid
                                angular_impulse = angular_impulse + offset.cross(contribution)
        if qd.static(N_SEGMENT_LANES > 1):
            # The lanes sum scalars alone
            n_particles_wet = qd_block_sum(n_particles_wet)
            for i in qd.static(range(3)):
                impulse[i] = qd_block_sum(impulse[i])
                if qd.static(legacy_coupler_config.has_rigid_sph):
                    angular_impulse[i] = qd_block_sum(angular_impulse[i])
        if i_lane == 0 and is_wet:
            sph_boundaries.segments_impulse[i_sg, i_b] = impulse
            if qd.static(legacy_coupler_config.has_rigid_sph):
                sph_boundaries.segments_angular_impulse[i_sg, i_b] = angular_impulse
            if is_impulse_needed:
                sph_boundaries.segments_is_wet[i_sg, i_b] = n_particles_wet > 0

    # The links of the rigid geoms take the net impulse of their wet segments
    if qd.static(legacy_coupler_config.has_rigid_sph):
        n_particles = sph_state.particles.pos.shape[0]
        n_chunks = (n_segments + n_particles + N_SEGMENT_LANES - 1) // N_SEGMENT_LANES
        for i_chunk_b, i_lane in qd.ndrange(n_envs * n_chunks, N_SEGMENT_LANES):
            i_w, i_chunk_ = i_chunk_b // n_chunks, i_chunk_b % n_chunks
            i_b = i_b_start + i_w
            i_sg_ = i_chunk_ * N_SEGMENT_LANES + i_lane
            i_l = -1
            force = qd.Vector.zero(gs.qd_float, 3)
            moment = qd.Vector.zero(gs.qd_float, 3)
            pos = qd.Vector.zero(gs.qd_float, 3)
            if i_sg_ < sph_boundaries.hash_grid.n_particles[i_b]:
                if sph_boundaries.has_link_needing_segment_impulse[i_b] != 0:
                    i_sg = sph_boundaries.hash_grid.particles_idx[i_sg_, i_b]
                    if i_sg >= n_fem_segments and sph_boundaries.segments_is_wet[i_sg, i_b]:
                        i_l = sph_boundaries.segments_boundary_idx[i_sg]
                        force = sph_boundaries.segments_impulse[i_sg, i_b]
                        moment = sph_boundaries.segments_angular_impulse[i_sg, i_b]
                        pos = sph_boundaries.segments.centroid[i_sg, i_b]
            elif n_segments <= i_sg_ < n_segments + n_particles:
                i_p = i_sg_ - n_segments
                pair = sph_state.boundary.boundaries_idx[i_p, i_w]
                i_link = pair[0]
                if pair[1] == -1 and 0 <= i_link < sph_boundaries.links_need_segment_impulse.shape[0]:
                    if sph_boundaries.links_need_segment_impulse[i_link, i_b] == 0:
                        i_l = i_link
                        pos = sph_state.particles.pos[i_p, i_b]
                        coef = sph_state.boundary.impulse_coef[i_p, i_w]
                        gravity_coef = sph_state.boundary.impulse_gravity_coef[i_p, i_w]
                        force = (
                            coef * sph_state.boundary.volume_grad[i_p, i_w]
                            + gravity_coef * sph_state.boundary.moment_gravity[i_p, i_w]
                        )
            if i_l >= 0:
                I_l = [i_l, i_b] if qd.static(legacy_coupler_config.batch_links_info) else i_l
                if links_info.is_fixed[I_l]:
                    i_l = -1
                    force = qd.Vector.zero(gs.qd_float, 3)
                    moment = qd.Vector.zero(gs.qd_float, 3)
                else:
                    force = force / sph_info.substep_dt[None]
                    moment = moment / sph_info.substep_dt[None]
                    moment = moment + (pos - links_state.root_COM[i_l, i_b]).cross(force)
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
