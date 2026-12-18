"""Finite element method (FEM) node system owning the shell node degrees of freedom (DOFs) of the native IPC coupler."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.numerics.newton import NEWTON_ERROR_CODE, DofSegmentConfig, NewtonEnvsState, NewtonStages
from genesis.engine.numerics.bcoo import func_write_triplet
from genesis.engine.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3
from genesis.engine.solvers.fem_solver import FEM_ERROR_CODE, FEMSolver, FEMState, func_constraint_target
from genesis.engine.solvers.rigid.data import LinksState
from genesis.options.solvers import NativeIPCCouplerOptions
from genesis.utils.data import ENVS, Config, ConfigItem, Data, DataItem, DataKind, HandlerGroup, Size, field, iter_data
from genesis.utils.misc import qd_isfinite

from .contact_system import (
    BlockRouteConfig,
    ContactBlocks,
    ContactInfo,
    ContactState,
    ContactSystem,
    GradientRouteConfig,
    SurfacePrimitives,
    func_read_block,
    surface_area_weights,
)

FEM_NODES = Size("fem_nodes")

# Internal hard-constraint pull ratio and pin tolerance fraction
VERTEX_CONSTRAINT_STRENGTH_RATIO = 1e4
VERTEX_CONSTRAINT_FIX_TOL = 0.2


class FEMShell(NamedTuple):
    """Rest geometry and resolved material parameters of one FEM shell entity."""

    pos: np.ndarray
    tris: np.ndarray
    v_start: int
    thickness: float
    rho: float
    E: float
    shear_modulus: float
    bending: str
    bending_E: float
    strain_limit_multiplier: float
    contact_thickness: float
    contact_resistance: float
    friction_mu: float


class FEMShellRest(NamedTuple):
    """Host-built shell rest arrays of the FEM nodes and of the elements of every FEM energy term."""

    triangles_verts_idx: np.ndarray
    triangles_rest_inv: np.ndarray
    triangles_volume: np.ndarray
    triangles_stretch_stiffness: np.ndarray
    triangles_shear_stiffness: np.ndarray
    triangles_strain_limit_multiplier: np.ndarray
    quadratic_hinges_verts_idx: np.ndarray
    quadratic_hinges_bending_form: np.ndarray
    quadratic_hinges_stiffness: np.ndarray
    dihedral_hinges_verts_idx: np.ndarray
    dihedral_hinges_rest_angle: np.ndarray
    dihedral_hinges_weight: np.ndarray
    dihedral_hinges_stiffness: np.ndarray
    vertices_mass: np.ndarray


def build_fem_shell_rest(shells: list[FEMShell]) -> FEMShellRest:
    """Compute shell triangle rest inverses, lumped node masses, and bending hinges of the FEM shells."""
    shells_rest = []
    for shell in shells:
        pos = shell.pos
        tris = shell.tris
        n_tris = len(tris)
        edge_a, edge_b = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
        normals = np.cross(edge_a, edge_b)
        areas = 0.5 * np.linalg.norm(normals, axis=-1)
        if not (areas > 0.0).all():
            gs.raise_exception("The triangles of a cloth must have a positive area. Check the input mesh.")
        unit_normals = normals / (2.0 * areas[:, None])
        rotations = gu.z_to_R(unit_normals).swapaxes(-1, -2)
        rotations[unit_normals[:, 2] + 1.0 < 1e-12] = np.diag([-1.0, -1.0, 1.0])
        rest_edges = np.stack((rotations @ edge_a[..., None], rotations @ edge_b[..., None]), axis=-1)[:, :2, 0]
        thickness = shell.thickness
        vertices_mass = np.zeros(len(pos), dtype=gs.np_float)
        np.add.at(vertices_mass, tris, (2.0 * thickness * shell.rho / 3.0 * areas)[:, None])

        corners = tris[:, ((0, 1, 2), (1, 2, 0), (2, 0, 1))].reshape((-1, 3))
        edges = np.sort(corners[:, :2], axis=-1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        _, edges_start, edges_count = np.unique(edges[order], axis=0, return_index=True, return_counts=True)
        first, second = order[edges_start[edges_count == 2]], order[edges_start[edges_count == 2] + 1]
        edge0, edge1, wing0, wing1 = edges[first, 0], edges[first, 1], corners[first, 2], corners[second, 2]

        rigidity = shell.bending_E * (2.0 * thickness) ** 3 / 12.0
        is_bending = shell.bending_E > 0.0
        x_i, x_j, x_k, x_l = pos[edge0], pos[edge1], pos[wing0], pos[wing1]
        cotangents = []
        for u, v in (
            (x_j - x_i, x_k - x_i),
            (x_j - x_i, x_l - x_i),
            (x_i - x_j, x_k - x_j),
            (x_i - x_j, x_l - x_j),
        ):
            cross_norm = np.linalg.norm(np.cross(u, v), axis=-1)
            cotangents.append(np.where(cross_norm > 1e-30, (u * v).sum(axis=-1) / np.maximum(cross_norm, 1e-30), 0.0))
        c01, c02, c03, c04 = cotangents
        K0 = np.stack((c03 + c04, c01 + c02, -c01 - c03, -c02 - c04), axis=-1)
        area_sum_q = 0.5 * (
            np.linalg.norm(np.cross(x_j - x_i, x_k - x_i), axis=-1)
            + np.linalg.norm(np.cross(x_j - x_i, x_l - x_i), axis=-1)
        )
        bending_form = np.where(
            (area_sum_q > 1e-30)[:, None, None],
            K0[:, :, None] * K0[:, None, :] / np.maximum(area_sum_q, 1e-30)[:, None, None],
            0.0,
        )
        is_quadratic = (shell.bending == "quadratic" and is_bending) & bending_form.any(axis=(-1, -2))

        normal0, normal1 = np.cross(x_i - x_k, x_j - x_k), np.cross(x_j - x_l, x_i - x_l)
        edge = x_j - x_i
        area_sum_d = 0.5 * (np.linalg.norm(normal0, axis=-1) + np.linalg.norm(normal1, axis=-1))
        weight = np.where(area_sum_d > 1e-30, (edge * edge).sum(axis=-1) / np.maximum(area_sum_d, 1e-30), 0.0)
        rest_angle = np.arctan2(
            (np.cross(normal0, normal1) * edge).sum(axis=-1) / np.linalg.norm(edge, axis=-1),
            (normal0 * normal1).sum(axis=-1),
        )
        is_dihedral = (shell.bending == "hinge" and is_bending) & (weight > 0.0)

        shells_rest.append(
            FEMShellRest(
                triangles_verts_idx=tris + shell.v_start,
                triangles_rest_inv=np.linalg.inv(rest_edges),
                triangles_volume=2.0 * areas * thickness,
                triangles_stretch_stiffness=np.full(n_tris, shell.E / 2.0, dtype=gs.np_float),
                triangles_shear_stiffness=np.full(n_tris, shell.shear_modulus / 2.0, dtype=gs.np_float),
                triangles_strain_limit_multiplier=np.full(n_tris, shell.strain_limit_multiplier, dtype=gs.np_float),
                quadratic_hinges_verts_idx=np.stack((edge0, edge1, wing0, wing1), axis=-1)[is_quadratic]
                + shell.v_start,
                quadratic_hinges_bending_form=bending_form[is_quadratic],
                quadratic_hinges_stiffness=np.full(int(is_quadratic.sum()), rigidity, dtype=gs.np_float),
                dihedral_hinges_verts_idx=np.stack((wing0, edge0, edge1, wing1), axis=-1)[is_dihedral] + shell.v_start,
                dihedral_hinges_rest_angle=rest_angle[is_dihedral],
                dihedral_hinges_weight=weight[is_dihedral],
                dihedral_hinges_stiffness=np.full(int(is_dihedral.sum()), 0.5 * rigidity, dtype=gs.np_float),
                vertices_mass=vertices_mass,
            )
        )
    return FEMShellRest(*[np.concatenate(arrays) for arrays in zip(*shells_rest)])


def build_fem_contact_surface(shells: list[FEMShell], options: NativeIPCCouplerOptions) -> SurfacePrimitives:
    """Build the contact surface primitives of the FEM shells, one contact body per shell."""
    d_hat = options.d_hat
    shells_primitives = []
    for i_body, shell in enumerate(shells):
        n_vertices = len(shell.pos)
        areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
            shell.pos, shell.tris
        )
        tag = 0 if options.enable_self_collision else (2 + i_body)
        shells_primitives.append(
            SurfacePrimitives(
                vertices_thickness=np.full(n_vertices, shell.contact_thickness, dtype=gs.np_float),
                vertices_d_hat=np.full(n_vertices, d_hat, dtype=gs.np_float),
                vertices_area_weight=vertices_area_weight,
                vertices_resistance=np.full(n_vertices, shell.contact_resistance, dtype=gs.np_float),
                vertices_friction_mu=np.full(n_vertices, shell.friction_mu, dtype=gs.np_float),
                vertices_body_idx=np.full(n_vertices, i_body, dtype=gs.np_int),
                vertices_tag=np.full(n_vertices, tag, dtype=gs.np_int),
                edges_verts_idx=edges_verts_idx + shell.v_start,
                edges_area_weight=edges_area_weight,
                edges_rest_length_sq=edges_rest_length_sq,
                triangles_verts_idx=shell.tris + shell.v_start,
                triangles_area_weight=areas,
            )
        )
    return SurfacePrimitives(*[np.concatenate(arrays) for arrays in zip(*shells_primitives)])


class FEMNodesConfig(Config):
    """Compile-time flags of the FEM node contact publishing."""

    has_moving_rigid_vertices: bool


class FEMNodesInfo(Data, kind=DataKind.CONSTANT):
    """Lumped node masses and scalar constants of the FEM nodes."""

    mass: qd.Tensor = field(float, shape=(FEM_NODES,))
    substep_dt: qd.Tensor = field(float, shape=())
    constraint_strength_ratio: qd.Tensor = field(float, shape=())
    constraint_pin_dist: qd.Tensor = field(float, shape=())


class FEMNodesState(Data, kind=DataKind.SCRATCH, shape=(FEM_NODES, ENVS)):
    """Per-environment FEM node prediction, vertex-constraint snapshot, and line-search scratch."""

    pos_tilde: qd.Tensor = field((float, 3))
    is_fixed: qd.Tensor = field(bool)
    pos_start: qd.Tensor = field((float, 3))
    displacement: qd.Tensor = field((float, 3))
    is_kinematic: qd.Tensor = field(bool)
    target_pos: qd.Tensor = field((float, 3))
    constraint_mass: qd.Tensor = field(float)


@qd.func
def _func_fem_publish_vertex(
    i_v: int,
    i_b: int,
    fem_state: FEMState,
    nodes_state: FEMNodesState,
    contact_state: ContactState,
    has_moving_rigid: qd.template(),
):
    """Publish one FEM node position into the contact surface."""
    x = fem_state.vertices.pos[i_v, i_b]
    contact_state.vertices.pos[i_v, i_b] = x
    contact_state.vertices.pos_lagged[i_v, i_b] = x
    contact_state.vertices.displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
    contact_state.vertices.is_fixed[i_v, i_b] = nodes_state.is_fixed[i_v, i_b]
    if qd.static(has_moving_rigid):
        contact_state.vertices.pivot[i_v, i_b] = x
        contact_state.vertices.pivot_displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        contact_state.vertices.rotation[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.data_oriented
class FEMGradientRoute:
    """Route adding the contact gradient of every FEM contact vertex to the rows of its node."""

    TRIPLETS_PER_VERTEX = 0

    def __init__(self, route_config: GradientRouteConfig) -> None:
        self.route_config = route_config

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        vertex_start: int,
        vertex_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_v_, i_b in qd.ndrange(vertex_end - vertex_start, contact_state.vertices.pos.shape[1]):
            i_v = vertex_start + i_v_
            if not contact_state.vertices.is_fixed[i_v, i_b]:
                i_dof = contact_state.vertices.dof_idx[i_v, i_b]
                func_add_vec3(newton_rows.gradient, i_dof, contact_state.vertices.gradient[i_v, i_b])


@qd.data_oriented
class FEMBlockRoute:
    """Route writing every contact Hessian block between two FEM contact vertices on the rows of their nodes."""

    TRIPLETS_PER_BLOCK = 1

    def __init__(self, route_config: BlockRouteConfig) -> None:
        self.route_config = route_config

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        entry_start: int,
        entry_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_blocks: ContactBlocks,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_entry in range(entry_start, entry_end):
            i_b, i_v, j_v, block = func_read_block(i_entry, contact_blocks, contact_state)
            if contact_state.vertices.is_fixed[i_v, i_b] or contact_state.vertices.is_fixed[j_v, i_b]:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_dof = contact_state.vertices.dof_idx[i_v, i_b]
            j_dof = contact_state.vertices.dof_idx[j_v, i_b]
            i_t = triplet_start + i_entry - entry_start
            func_write_triplet(i_t, i_dof, j_dof, block, newton_rows.matrix, is_symmetric=True)


@qd.data_oriented
class FEMSystem:
    """DOF owner of the FEM nodes (3 DOFs per node and environment) solved in the unified Newton loop."""

    def __init__(
        self,
        n_envs: int,
        substep_dt: float,
        fem_solver: FEMSolver,
        nodes_mass: np.ndarray,
        links_state: LinksState,
        contact_state: ContactState,
        has_moving_rigid_vertices: bool,
        options: NativeIPCCouplerOptions,
    ) -> None:
        self._fem_state = fem_solver.fem_state
        self._fem_gravity = fem_solver.fem_info.gravity
        self._vertex_constraints = fem_solver.vertex_constraints
        self._links_state = links_state
        self._contact_state = contact_state
        self._fem_errno = fem_solver._errno
        self.segment_config: DofSegmentConfig | None = None
        self.partition_idx = -1

        self.nodes_config = FEMNodesConfig(has_moving_rigid_vertices=has_moving_rigid_vertices)
        self.nodes_info = FEMNodesInfo(
            sizes={FEM_NODES: fem_solver.n_vertices},
            values={
                "substep_dt": substep_dt,
                "constraint_strength_ratio": VERTEX_CONSTRAINT_STRENGTH_RATIO,
                "constraint_pin_dist": VERTEX_CONSTRAINT_FIX_TOL * options.velocity_tol * substep_dt,
            },
        )
        self.nodes_state = FEMNodesState(sizes={FEM_NODES: fem_solver.n_vertices, ENVS: n_envs})
        self.nodes_info.mass.from_numpy(nodes_mass.astype(gs.np_float, copy=False))

    def build(
        self,
        stages: NewtonStages,
        *,
        predict_handlers: HandlerGroup,
        kinematic_map_handlers: HandlerGroup,
        contact_system: ContactSystem,
    ) -> None:
        """Register node prediction, contact surface publishing, DOFs, and contact routes into the coupler stages."""
        predict_handlers.add(self)
        kinematic_map_handlers.add(self)
        self.segment_config = DofSegmentConfig(segment_idx=stages.dofs.add(self))
        n_vertices = self._fem_state.vertices.pos.shape[0]
        self.partition_idx = contact_system.add_vertex_partition(n_vertices, is_screw_path=False)
        contact_system.add_gradient_route(FEMGradientRoute(GradientRouteConfig(partition_idx=self.partition_idx)))
        block_route_config = BlockRouteConfig(partition_a_idx=self.partition_idx, partition_b_idx=self.partition_idx)
        contact_system.add_block_route(FEMBlockRoute(block_route_config))

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the FEM system (freed by Simulator.destroy)."""
        yield from iter_data(self, "nodes_info")
        yield from iter_data(self, "nodes_state")

    # ---------------------- Coupler stage handlers (@qd.func) ----------------------------

    @qd.func(requires_top_level=True)
    def func_predict(self):
        """Predict free node positions and snapshot vertex constraints for the substep."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            dt = self.nodes_info.substep_dt[None]
            pos = self._fem_state.vertices.pos[i_v, i_b]
            self.nodes_state.pos_tilde[i_v, i_b] = (
                pos + dt * self._fem_state.vertices.vel[i_v, i_b] + dt * dt * self._fem_gravity[i_b]
            )
            is_kinematic = False
            is_fixed = False
            target_pos = pos
            constraint_mass = gs.qd_float(0.0)
            i_con = -1
            if self._vertex_constraints.n_constraints[i_b] > 0:
                i_con = self._vertex_constraints.vertices_constraint_idx[i_v, i_b]
            if i_con >= 0:
                target_pos = func_constraint_target(i_con, i_b, self._links_state, self._vertex_constraints)
                if self._vertex_constraints.is_soft_constraint[i_con, i_b]:
                    constraint_mass = dt * dt * self._vertex_constraints.stiffness[i_con, i_b]
                else:
                    is_kinematic = True
                    constraint_mass = self.nodes_info.constraint_strength_ratio[None] * self.nodes_info.mass[i_v]
                    pin_dist = self.nodes_info.constraint_pin_dist[None]
                    is_fixed = (pos - target_pos).norm_sqr() < pin_dist * pin_dist
            self.nodes_state.is_kinematic[i_v, i_b] = is_kinematic
            self.nodes_state.is_fixed[i_v, i_b] = is_fixed
            self.nodes_state.target_pos[i_v, i_b] = target_pos
            self.nodes_state.constraint_mass[i_v, i_b] = constraint_mass
            self._fem_state.vertices.pos_next[i_v, i_b] = pos

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self):
        """Publish current node positions to `contact_state.vertices`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            _func_fem_publish_vertex(
                i_v,
                i_b,
                self._fem_state,
                self.nodes_state,
                self._contact_state,
                self.nodes_config.has_moving_rigid_vertices,
            )

    @qd.func(requires_top_level=True)
    def func_reset_and_forward_vertices(self, envs_mask: qd.Tensor):
        """Publish current node positions after an external geometry write or reset."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                _func_fem_publish_vertex(
                    i_v,
                    i_b,
                    self._fem_state,
                    self.nodes_state,
                    self._contact_state,
                    self.nodes_config.has_moving_rigid_vertices,
                )

    # ---------------------- Newton DOF system protocol (@qd.func) ------------------------

    @qd.func
    def func_count_rows(self) -> int:
        """Return the number of scalar DOFs owned by the FEM segment."""
        return 3 * self._fem_state.vertices.pos.shape[1] * self._fem_state.vertices.pos.shape[0]

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState):
        """Publish start-of-solve node positions into the contact surface."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            x = self._fem_state.vertices.pos_next[i_v, i_b]
            self._contact_state.vertices.pos[i_v, i_b] = x
            self._contact_state.vertices.pos_lagged[i_v, i_b] = self._fem_state.vertices.pos[i_v, i_b]
            self._contact_state.vertices.is_fixed[i_v, i_b] = self.nodes_state.is_fixed[i_v, i_b]
            if qd.static(self.nodes_config.has_moving_rigid_vertices):
                self._contact_state.vertices.pivot[i_v, i_b] = x
                self._contact_state.vertices.pivot_displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
                self._contact_state.vertices.rotation[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Record node Newton directions from `newton_rows.solution` and update `max_displacement`."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            if envs.is_active[i_b]:
                dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
                displacement = qd.Vector.zero(gs.qd_float, 3)
                if not self.nodes_state.is_fixed[i_v, i_b]:
                    i_dof = dof_start + 3 * (i_b * n_vertices + i_v)
                    displacement = -func_read_vec3(newton_rows.solution, i_dof)
                x = self._fem_state.vertices.pos_next[i_v, i_b]
                self.nodes_state.pos_start[i_v, i_b] = x
                self.nodes_state.displacement[i_v, i_b] = displacement
                self._contact_state.vertices.displacement[i_v, i_b] = displacement
                if qd.static(self.nodes_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot_displacement[i_v, i_b] = displacement
                qd.atomic_max(envs.max_displacement[i_b], qd.max(qd.abs(displacement).max(), 0.0))

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor):
        """Scale node Newton directions and contact sweeps by per-env `scale`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                displacement = scale[i_b] * self.nodes_state.displacement[i_v, i_b]
                self.nodes_state.displacement[i_v, i_b] = displacement
                self._contact_state.vertices.displacement[i_v, i_b] = displacement
                if qd.static(self.nodes_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot_displacement[i_v, i_b] = displacement

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor):
        """Advance node trial positions by `alpha[i_b]` along the Newton direction."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                x = self.nodes_state.pos_start[i_v, i_b] + alpha[i_b] * self.nodes_state.displacement[i_v, i_b]
                self._fem_state.vertices.pos_next[i_v, i_b] = x
                self._contact_state.vertices.pos[i_v, i_b] = x
                if qd.static(self.nodes_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot[i_v, i_b] = x

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        """Write end-of-solve node velocities to `fem_state.vertices.vel_next`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            dt = self.nodes_info.substep_dt[None]
            pos = self._fem_state.vertices.pos[i_v, i_b]
            if errno[i_b] != 0:
                self._fem_state.vertices.pos_next[i_v, i_b] = pos
                self._fem_state.vertices.vel_next[i_v, i_b] = self._fem_state.vertices.vel[i_v, i_b]
            else:
                pos_next = self._fem_state.vertices.pos_next[i_v, i_b]
                self._fem_state.vertices.vel_next[i_v, i_b] = (pos_next - pos) / dt
                if not qd_isfinite(pos_next):
                    qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
                    qd.atomic_or(self._fem_errno[i_b], int(FEM_ERROR_CODE.INVALID_VERTEX_NAN))
