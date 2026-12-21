"""Cloth degree-of-freedom (DOF) system for the native Incremental Potential Contact (IPC) coupler."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.materials.FEM.cloth import (
    Cloth,
    func_baraff_witkin_energy,
    func_baraff_witkin_gradient_hessian,
    func_dihedral_angle,
    func_dihedral_bending_energy,
    func_dihedral_bending_gradient_hessian,
    func_quadratic_bending_energy,
    func_quadratic_bending_gradient_hessian,
    func_triangle_deformation_gradient,
    func_triangle_gradient_hessian,
)
from genesis.engine.numerics.bcoo import func_add_by_key, func_write_triplet
from genesis.engine.numerics.newton import NEWTON_ERROR_CODE, NewtonEnvsState, NewtonStages
from genesis.engine.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3, func_write_vec3
from genesis.engine.solvers.fem_solver import (
    FEM_ERROR_CODE,
    FEMSolver,
    FEMState,
    FEMVertexConstraints,
    func_constraint_target,
)
from genesis.engine.solvers.rigid.data import LinksState
from genesis.options.solvers import NativeIPCCouplerOptions
from genesis.utils.data import (
    ENVS,
    Config,
    ConfigItem,
    Data,
    DataItem,
    DataKind,
    HandlerGroup,
    Size,
    field,
    iter_data,
)
from genesis.utils.misc import qd_isfinite, tensor_to_array

from .contact_system import ContactState, SurfacePrimitives, surface_area_weights

CLOTH_VERTICES = Size("cloth_vertices")
CLOTH_TRIANGLES = Size("cloth_triangles")
QUADRATIC_HINGES = Size("quadratic_hinges")
DIHEDRAL_HINGES = Size("dihedral_hinges")

QUADRATIC_BENDING = "quadratic_bending"
DIHEDRAL_BENDING = "dihedral_bending"

# Internal hard-constraint pull ratio and pin tolerance fraction
VERTEX_CONSTRAINT_STRENGTH_RATIO = 1e4
VERTEX_CONSTRAINT_FIX_TOL = 0.2


class ClothConfig(Config):
    """Compile-time flags for cloth bending models and rigid contact surface layout."""

    has_quadratic_bending: bool
    has_dihedral_bending: bool
    has_moving_rigid_vertices: bool


class ClothTrianglesInfo(Data, kind=DataKind.CONSTANT, shape=(CLOTH_TRIANGLES,)):
    """Rest geometry and membrane material parameters of cloth triangles."""

    verts_idx: qd.Tensor = field((int, 3))
    rest_inv: qd.Tensor = field((float, (2, 2)))
    volume: qd.Tensor = field(float)
    stretch_stiffness: qd.Tensor = field(float)
    shear_stiffness: qd.Tensor = field(float)
    strain_limit_multiplier: qd.Tensor = field(float)


class ClothQuadraticHingesInfo(Data, kind=DataKind.CONSTANT, shape=(QUADRATIC_HINGES,)):
    """Interior hinges for quadratic bending, vertices ordered `(edge0, edge1, wing0, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    bending_form: qd.Tensor = field((float, (4, 4)))
    stiffness: qd.Tensor = field(float)


class ClothDihedralHingesInfo(Data, kind=DataKind.CONSTANT, shape=(DIHEDRAL_HINGES,)):
    """Interior hinges for dihedral bending, vertices ordered `(wing0, edge0, edge1, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    rest_angle: qd.Tensor = field(float)
    weight: qd.Tensor = field(float)
    stiffness: qd.Tensor = field(float)


class ClothInfo(Data, kind=DataKind.CONSTANT):
    """Shared cloth topology, rest shapes, vertex masses, and scalar solver constants."""

    vertices_mass: qd.Tensor = field(float, shape=(CLOTH_VERTICES,))
    triangles: ClothTrianglesInfo
    quadratic_hinges: ClothQuadraticHingesInfo = field(labels=QUADRATIC_BENDING)
    dihedral_hinges: ClothDihedralHingesInfo = field(labels=DIHEDRAL_BENDING)
    substep_dt: qd.Tensor = field(float, shape=())
    constraint_strength_ratio: qd.Tensor = field(float, shape=())
    constraint_pin_dist: qd.Tensor = field(float, shape=())


class ClothState(Data, kind=DataKind.SCRATCH, shape=(CLOTH_VERTICES, ENVS)):
    """Per-environment cloth prediction, constraint targets, and line-search scratch."""

    pos_tilde: qd.Tensor = field((float, 3))
    is_fixed: qd.Tensor = field(bool)
    pos_start: qd.Tensor = field((float, 3))
    displacement: qd.Tensor = field((float, 3))
    is_kinematic: qd.Tensor = field(bool)
    target_pos: qd.Tensor = field((float, 3))
    constraint_mass: qd.Tensor = field(float)


class ClothRest(NamedTuple):
    """Host-built cloth rest arrays ready to upload into `ClothInfo`."""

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


def build_cloth_rest(fem_solver: FEMSolver) -> ClothRest:
    """Compute cloth triangle rest inverses, lumped masses, and bending hinges from `fem_solver.entities`."""
    entities_rest = []
    for entity in fem_solver.entities:
        material = entity.material
        assert isinstance(material, Cloth)
        pos = tensor_to_array(entity.init_positions, dtype=gs.np_float)
        tris = entity.elems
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
        thickness = material.thickness
        shear_modulus = material.E / 2.0 if material.shear_modulus is None else material.shear_modulus
        vertices_mass = np.zeros(entity.n_vertices, dtype=gs.np_float)
        np.add.at(vertices_mass, tris, (2.0 * thickness * material.rho / 3.0 * areas)[:, None])

        corners = tris[:, ((0, 1, 2), (1, 2, 0), (2, 0, 1))].reshape((-1, 3))
        edges = np.sort(corners[:, :2], axis=-1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        _, edges_start, edges_count = np.unique(edges[order], axis=0, return_index=True, return_counts=True)
        first, second = order[edges_start[edges_count == 2]], order[edges_start[edges_count == 2] + 1]
        edge0, edge1, wing0, wing1 = edges[first, 0], edges[first, 1], corners[first, 2], corners[second, 2]

        bending_E = material.E if material.bending_E is None else material.bending_E
        rigidity = bending_E * (2.0 * thickness) ** 3 / 12.0
        is_bending = bending_E > 0.0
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
        is_quadratic = (material.bending == "quadratic" and is_bending) & bending_form.any(axis=(-1, -2))

        normal0, normal1 = np.cross(x_i - x_k, x_j - x_k), np.cross(x_j - x_l, x_i - x_l)
        edge = x_j - x_i
        area_sum_d = 0.5 * (np.linalg.norm(normal0, axis=-1) + np.linalg.norm(normal1, axis=-1))
        weight = np.where(area_sum_d > 1e-30, (edge * edge).sum(axis=-1) / np.maximum(area_sum_d, 1e-30), 0.0)
        rest_angle = np.arctan2(
            (np.cross(normal0, normal1) * edge).sum(axis=-1) / np.linalg.norm(edge, axis=-1),
            (normal0 * normal1).sum(axis=-1),
        )
        is_dihedral = (material.bending == "hinge" and is_bending) & (weight > 0.0)

        entities_rest.append(
            ClothRest(
                triangles_verts_idx=tris + entity.v_start,
                triangles_rest_inv=np.linalg.inv(rest_edges),
                triangles_volume=2.0 * areas * thickness,
                triangles_stretch_stiffness=np.full(n_tris, material.E / 2.0, dtype=gs.np_float),
                triangles_shear_stiffness=np.full(n_tris, shear_modulus / 2.0, dtype=gs.np_float),
                triangles_strain_limit_multiplier=np.full(n_tris, material.strain_limit_multiplier, dtype=gs.np_float),
                quadratic_hinges_verts_idx=np.stack((edge0, edge1, wing0, wing1), axis=-1)[is_quadratic]
                + entity.v_start,
                quadratic_hinges_bending_form=bending_form[is_quadratic],
                quadratic_hinges_stiffness=np.full(int(is_quadratic.sum()), rigidity, dtype=gs.np_float),
                dihedral_hinges_verts_idx=np.stack((wing0, edge0, edge1, wing1), axis=-1)[is_dihedral] + entity.v_start,
                dihedral_hinges_rest_angle=rest_angle[is_dihedral],
                dihedral_hinges_weight=weight[is_dihedral],
                dihedral_hinges_stiffness=np.full(int(is_dihedral.sum()), 0.5 * rigidity, dtype=gs.np_float),
                vertices_mass=vertices_mass,
            )
        )
    return ClothRest(*[np.concatenate(arrays) for arrays in zip(*entities_rest)])


def build_cloth_contact_surface(fem_solver: FEMSolver, options: NativeIPCCouplerOptions) -> SurfacePrimitives:
    """Build contact surface primitives for all cloth entities in `fem_solver`."""
    d_hat = options.d_hat
    entities_primitives = []
    for i_body, entity in enumerate(fem_solver.entities):
        material = entity.material
        assert isinstance(material, Cloth)
        pos = tensor_to_array(entity.init_positions, dtype=gs.np_float)
        areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
            pos, entity.elems
        )
        thickness = material.thickness if material.contact_thickness is None else material.contact_thickness
        if material.contact_resistance is not None:
            resistance = material.contact_resistance
        elif options.kappa is not None:
            resistance = options.kappa
        else:
            resistance = max(1e4, material.E)
        tag = 0 if options.enable_self_collision else (2 + i_body)
        entities_primitives.append(
            SurfacePrimitives(
                vertices_thickness=np.full(entity.n_vertices, thickness, dtype=gs.np_float),
                vertices_d_hat=np.full(entity.n_vertices, d_hat, dtype=gs.np_float),
                vertices_area_weight=vertices_area_weight,
                vertices_resistance=np.full(entity.n_vertices, resistance, dtype=gs.np_float),
                vertices_friction_mu=np.full(entity.n_vertices, material.friction_mu, dtype=gs.np_float),
                vertices_body_idx=np.full(entity.n_vertices, i_body, dtype=gs.np_int),
                vertices_tag=np.full(entity.n_vertices, tag, dtype=gs.np_int),
                vertices_is_rigid=np.zeros(entity.n_vertices, dtype=bool),
                edges_verts_idx=edges_verts_idx + entity.v_start,
                edges_area_weight=edges_area_weight,
                edges_rest_length_sq=edges_rest_length_sq,
                triangles_verts_idx=entity.elems + entity.v_start,
                triangles_area_weight=areas,
            )
        )
    return SurfacePrimitives(*[np.concatenate(arrays) for arrays in zip(*entities_primitives)])


@qd.func
def func_add_cloth_stencil_terms(
    i_b: int,
    triplet_start: int,
    dof_start: int,
    verts_idx,
    gradient,
    hessian,
    newton_rows: NewtonRowsState,
    cloth_state: ClothState,
):
    """Scatter gradient and upper-triangular 3x3 Hessian blocks of a cloth triangle or hinge."""
    n_vertices = cloth_state.is_fixed.shape[0]
    n_stencil = qd.static(verts_idx.n)
    is_fixed = qd.Vector.zero(gs.qd_int, n_stencil)
    dofs = qd.Vector.zero(gs.qd_int, n_stencil)
    for k in qd.static(range(n_stencil)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(cloth_state.is_fixed[i_v, i_b])
        dofs[k] = dof_start + 3 * (i_b * n_vertices + i_v)
    for k in qd.static(range(n_stencil)):
        if is_fixed[k] == 0:
            i_dof = dofs[k]
            func_add_vec3(newton_rows.gradient, i_dof, gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(n_stencil)):
        for j in qd.static(range(i, n_stencil)):
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            if is_fixed[i] != 0 or is_fixed[j] != 0:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(triplet_start + i_pair, dofs[i], dofs[j], block, newton_rows.matrix, is_symmetric=True)
            i_pair += 1


@qd.func(requires_top_level=True)
def _func_assemble_inertia(
    dof_start: int,
    triplet_start: int,
    newton_rows: NewtonRowsState,
    fem_state: FEMState,
    cloth_state: ClothState,
    contact_state: ContactState,
    cloth_info: ClothInfo,
):
    """Pin converged kinematic vertices, publish cloth DOF indices, and assemble inertia/constraint diagonals."""
    n_vertices = fem_state.vertices.pos.shape[0]
    n_envs = fem_state.vertices.pos.shape[1]
    for i_v, i_b in qd.ndrange(n_vertices, n_envs):
        pin_dist = cloth_info.constraint_pin_dist[None]
        if cloth_state.is_kinematic[i_v, i_b] and not cloth_state.is_fixed[i_v, i_b]:
            pos_error = fem_state.vertices.pos_next[i_v, i_b] - cloth_state.target_pos[i_v, i_b]
            if pos_error.norm_sqr() < pin_dist * pin_dist:
                cloth_state.is_fixed[i_v, i_b] = True
                contact_state.vertices.is_fixed[i_v, i_b] = True
        i_dof = dof_start + 3 * (i_b * n_vertices + i_v)
        contact_state.vertices.dof_idx[i_v, i_b] = i_dof
        gradient = qd.Vector.zero(gs.qd_float, 3)
        hessian = qd.Matrix.identity(gs.qd_float, 3)
        if not cloth_state.is_fixed[i_v, i_b]:
            mass = cloth_info.vertices_mass[i_v]
            if cloth_state.is_kinematic[i_v, i_b]:
                mass = gs.qd_float(0.0)
            constraint_mass = cloth_state.constraint_mass[i_v, i_b]
            x = fem_state.vertices.pos_next[i_v, i_b]
            gradient = mass * (x - cloth_state.pos_tilde[i_v, i_b]) + constraint_mass * (
                x - cloth_state.target_pos[i_v, i_b]
            )
            hessian = (mass + constraint_mass) * qd.Matrix.identity(gs.qd_float, 3)
        for k in qd.static(range(3)):
            newton_rows.dofs_env_idx[i_dof + k] = i_b
        func_write_vec3(newton_rows.gradient, i_dof, gradient)
        func_write_triplet(
            triplet_start + i_b * n_vertices + i_v, i_dof, i_dof, hessian, newton_rows.matrix, is_symmetric=True
        )


@qd.func(requires_top_level=True)
def _func_assemble_membrane(
    row_start: int,
    triplet_start: int,
    newton_rows: NewtonRowsState,
    fem_state: FEMState,
    cloth_state: ClothState,
    cloth_info: ClothInfo,
):
    """Assemble Baraff-Witkin membrane stretch and shear gradients and PSD Hessians."""
    TRIANGLE_PAIRS = qd.static(6)
    n_triangles = cloth_info.triangles.verts_idx.shape[0]
    n_envs = fem_state.vertices.pos.shape[1]
    for i_t, i_b in qd.ndrange(n_triangles, n_envs):
        dt = cloth_info.substep_dt[None]
        verts_idx = cloth_info.triangles.verts_idx[i_t]
        i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
        rest_inv = cloth_info.triangles.rest_inv[i_t]
        F = func_triangle_deformation_gradient(
            fem_state.vertices.pos_next[i_v1, i_b],
            fem_state.vertices.pos_next[i_v2, i_b],
            fem_state.vertices.pos_next[i_v3, i_b],
            rest_inv,
        )
        gradient_F, hessian_F = func_baraff_witkin_gradient_hessian(
            F,
            cloth_info.triangles.stretch_stiffness[i_t],
            cloth_info.triangles.shear_stiffness[i_t],
            cloth_info.triangles.strain_limit_multiplier[i_t],
        )
        gradient, hessian = func_triangle_gradient_hessian(rest_inv, gradient_F, hessian_F)
        scale = dt * dt * cloth_info.triangles.volume[i_t]
        func_add_cloth_stencil_terms(
            i_b,
            triplet_start + TRIANGLE_PAIRS * (i_b * n_triangles + i_t),
            row_start,
            verts_idx,
            scale * gradient,
            scale * hessian,
            newton_rows,
            cloth_state,
        )


@qd.func(requires_top_level=True)
def _func_assemble_bending(
    row_start: int,
    triplet_start: int,
    newton_rows: NewtonRowsState,
    fem_state: FEMState,
    cloth_state: ClothState,
    cloth_info: ClothInfo,
    cloth_config: qd.template(),
):
    """Assemble quadratic and dihedral hinge bending gradients and PSD Hessians."""
    HINGE_PAIRS = qd.static(10)
    n_envs = fem_state.vertices.pos.shape[1]
    hinges_start = triplet_start
    if qd.static(cloth_config.has_quadratic_bending):
        n_hinges = cloth_info.quadratic_hinges.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            dt = cloth_info.substep_dt[None]
            verts_idx = cloth_info.quadratic_hinges.verts_idx[i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                i_v = verts_idx[k]
                positions[k, :] = fem_state.vertices.pos_next[i_v, i_b]
            gradient, hessian = func_quadratic_bending_gradient_hessian(
                positions,
                cloth_info.quadratic_hinges.bending_form[i_h],
                cloth_info.quadratic_hinges.stiffness[i_h],
            )
            func_add_cloth_stencil_terms(
                i_b,
                hinges_start + HINGE_PAIRS * (i_b * n_hinges + i_h),
                row_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                cloth_state,
            )
        hinges_start = hinges_start + HINGE_PAIRS * n_envs * n_hinges

    if qd.static(cloth_config.has_dihedral_bending):
        n_hinges = cloth_info.dihedral_hinges.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            dt = cloth_info.substep_dt[None]
            verts_idx = cloth_info.dihedral_hinges.verts_idx[i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                i_v = verts_idx[k]
                positions[k, :] = fem_state.vertices.pos_next[i_v, i_b]
            gradient, hessian = func_dihedral_bending_gradient_hessian(
                positions,
                cloth_info.dihedral_hinges.rest_angle[i_h],
                cloth_info.dihedral_hinges.weight[i_h],
                cloth_info.dihedral_hinges.stiffness[i_h],
            )
            func_add_cloth_stencil_terms(
                i_b,
                hinges_start + HINGE_PAIRS * (i_b * n_hinges + i_h),
                row_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                cloth_state,
            )


@qd.func(requires_top_level=True)
def _func_energy_inertia(
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    fem_state: FEMState,
    cloth_state: ClothState,
    cloth_info: ClothInfo,
):
    """Accumulate per-environment cloth inertia and vertex-constraint energies."""
    BLOCK_DIM = qd.static(256)
    n_vertices = fem_state.vertices.pos.shape[0]
    n_envs = fem_state.vertices.pos.shape[1]
    n_total = n_envs * n_vertices
    qd.loop_config(block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_th = i_blk * BLOCK_DIM + tid
        i_b_key = gs.qd_int(-1)
        energy = gs.qd_float(0.0)
        if i_th < n_total:
            i_b = i_th // n_vertices
            i_v = i_th % n_vertices
            if envs_mask[i_b] and not cloth_state.is_fixed[i_v, i_b]:
                i_b_key = i_b
                mass = cloth_info.vertices_mass[i_v]
                if cloth_state.is_kinematic[i_v, i_b]:
                    mass = gs.qd_float(0.0)
                x = fem_state.vertices.pos_next[i_v, i_b]
                energy = 0.5 * mass * (x - cloth_state.pos_tilde[i_v, i_b]).norm_sqr() + 0.5 * (
                    cloth_state.constraint_mass[i_v, i_b] * (x - cloth_state.target_pos[i_v, i_b]).norm_sqr()
                )
        func_add_by_key(i_b_key, energy, energies)


@qd.func(requires_top_level=True)
def _func_energy_membrane(
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    fem_state: FEMState,
    cloth_info: ClothInfo,
):
    """Accumulate per-environment Baraff-Witkin membrane energies."""
    BLOCK_DIM = qd.static(256)
    n_triangles = cloth_info.triangles.verts_idx.shape[0]
    n_envs = fem_state.vertices.pos.shape[1]
    n_total = n_envs * n_triangles
    qd.loop_config(block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_th = i_blk * BLOCK_DIM + tid
        i_b_key = gs.qd_int(-1)
        energy = gs.qd_float(0.0)
        if i_th < n_total:
            i_b = i_th // n_triangles
            i_t = i_th % n_triangles
            if envs_mask[i_b]:
                dt = cloth_info.substep_dt[None]
                i_b_key = i_b
                verts_idx = cloth_info.triangles.verts_idx[i_t]
                i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
                F = func_triangle_deformation_gradient(
                    fem_state.vertices.pos_next[i_v1, i_b],
                    fem_state.vertices.pos_next[i_v2, i_b],
                    fem_state.vertices.pos_next[i_v3, i_b],
                    cloth_info.triangles.rest_inv[i_t],
                )
                energy = (dt * dt * cloth_info.triangles.volume[i_t]) * func_baraff_witkin_energy(
                    F,
                    cloth_info.triangles.stretch_stiffness[i_t],
                    cloth_info.triangles.shear_stiffness[i_t],
                    cloth_info.triangles.strain_limit_multiplier[i_t],
                )
        func_add_by_key(i_b_key, energy, energies)


@qd.func(requires_top_level=True)
def _func_energy_bending(
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    fem_state: FEMState,
    cloth_info: ClothInfo,
    cloth_config: qd.template(),
):
    """Accumulate per-environment quadratic and dihedral hinge bending energies."""
    BLOCK_DIM = qd.static(256)
    n_envs = fem_state.vertices.pos.shape[1]
    if qd.static(cloth_config.has_quadratic_bending):
        n_hinges = cloth_info.quadratic_hinges.verts_idx.shape[0]
        n_total_q = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total_q + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total_q:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if envs_mask[i_b]:
                    dt = cloth_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = cloth_info.quadratic_hinges.verts_idx[i_h]
                    positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                    for k in qd.static(range(4)):
                        i_v = verts_idx[k]
                        positions[k, :] = fem_state.vertices.pos_next[i_v, i_b]
                    energy = (dt * dt) * func_quadratic_bending_energy(
                        positions,
                        cloth_info.quadratic_hinges.bending_form[i_h],
                        cloth_info.quadratic_hinges.stiffness[i_h],
                    )
            func_add_by_key(i_b_key, energy, energies)

    if qd.static(cloth_config.has_dihedral_bending):
        n_hinges = cloth_info.dihedral_hinges.verts_idx.shape[0]
        n_total_d = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total_d + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total_d:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if envs_mask[i_b]:
                    dt = cloth_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = cloth_info.dihedral_hinges.verts_idx[i_h]
                    i_v1, i_v2, i_v3, i_v4 = verts_idx[0], verts_idx[1], verts_idx[2], verts_idx[3]
                    angle = func_dihedral_angle(
                        fem_state.vertices.pos_next[i_v1, i_b],
                        fem_state.vertices.pos_next[i_v2, i_b],
                        fem_state.vertices.pos_next[i_v3, i_b],
                        fem_state.vertices.pos_next[i_v4, i_b],
                    )
                    energy = (dt * dt) * func_dihedral_bending_energy(
                        angle,
                        cloth_info.dihedral_hinges.rest_angle[i_h],
                        cloth_info.dihedral_hinges.weight[i_h],
                        cloth_info.dihedral_hinges.stiffness[i_h],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.func(requires_top_level=True)
def _func_cloth_predict(
    gravity: qd.Tensor,
    fem_state: FEMState,
    links_state: LinksState,
    cloth_state: ClothState,
    vertex_constraints: FEMVertexConstraints,
    cloth_info: ClothInfo,
):
    """Predict free cloth positions and snapshot vertex constraints for the substep."""
    for i_v, i_b in qd.ndrange(*fem_state.vertices.pos.shape):
        dt = cloth_info.substep_dt[None]
        pos = fem_state.vertices.pos[i_v, i_b]
        cloth_state.pos_tilde[i_v, i_b] = pos + dt * fem_state.vertices.vel[i_v, i_b] + dt * dt * gravity[i_b]
        is_kinematic = False
        is_fixed = False
        target_pos = pos
        constraint_mass = gs.qd_float(0.0)
        i_con = -1
        if vertex_constraints.n_constraints[i_b] > 0:
            i_con = vertex_constraints.vertices_constraint_idx[i_v, i_b]
        if i_con >= 0:
            target_pos = func_constraint_target(i_con, i_b, links_state, vertex_constraints)
            if vertex_constraints.is_soft_constraint[i_con, i_b]:
                constraint_mass = dt * dt * vertex_constraints.stiffness[i_con, i_b]
            else:
                is_kinematic = True
                constraint_mass = cloth_info.constraint_strength_ratio[None] * cloth_info.vertices_mass[i_v]
                pin_dist = cloth_info.constraint_pin_dist[None]
                is_fixed = (pos - target_pos).norm_sqr() < pin_dist * pin_dist
        cloth_state.is_kinematic[i_v, i_b] = is_kinematic
        cloth_state.is_fixed[i_v, i_b] = is_fixed
        cloth_state.target_pos[i_v, i_b] = target_pos
        cloth_state.constraint_mass[i_v, i_b] = constraint_mass
        fem_state.vertices.pos_next[i_v, i_b] = pos


@qd.func
def _func_cloth_publish_vertex(
    i_v: int,
    i_b: int,
    fem_state: FEMState,
    cloth_state: ClothState,
    contact_state: ContactState,
    has_moving_rigid: qd.template(),
):
    """Publish one cloth vertex position into the contact surface."""
    x = fem_state.vertices.pos[i_v, i_b]
    contact_state.vertices.pos[i_v, i_b] = x
    contact_state.vertices.pos_lagged[i_v, i_b] = x
    contact_state.vertices.displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
    contact_state.vertices.is_fixed[i_v, i_b] = cloth_state.is_fixed[i_v, i_b]
    if qd.static(has_moving_rigid):
        contact_state.vertices.pivot[i_v, i_b] = x
        contact_state.vertices.pivot_displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
        contact_state.vertices.rotation[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)


@qd.func(requires_top_level=True)
def _func_cloth_forward_vertices(
    fem_state: FEMState,
    cloth_state: ClothState,
    contact_state: ContactState,
    has_moving_rigid: qd.template(),
):
    """Publish current cloth vertex positions into the contact surface."""
    for i_v, i_b in qd.ndrange(*fem_state.vertices.pos.shape):
        _func_cloth_publish_vertex(i_v, i_b, fem_state, cloth_state, contact_state, has_moving_rigid)


@qd.data_oriented
class ClothSystem:
    """Polymorphic DOF system for FEM.Cloth entities solved in the unified Newton loop."""

    def __init__(
        self,
        n_envs: int,
        substep_dt: float,
        fem_solver: FEMSolver,
        links_state: LinksState,
        contact_state: ContactState,
        has_moving_rigid_vertices: bool,
        options: NativeIPCCouplerOptions,
    ) -> None:
        self._fem_solver = fem_solver
        self._fem_state = fem_solver.fem_state
        self._fem_gravity = fem_solver.fem_info.gravity
        self._vertex_constraints = fem_solver.vertex_constraints
        self._links_state = links_state
        self._contact_state = contact_state
        self._fem_errno = fem_solver._errno
        self._segment_idx = -1

        rest = build_cloth_rest(fem_solver)
        has_quadratic = len(rest.quadratic_hinges_verts_idx) > 0
        has_dihedral = len(rest.dihedral_hinges_verts_idx) > 0
        self.cloth_config = ClothConfig(
            has_quadratic_bending=has_quadratic,
            has_dihedral_bending=has_dihedral,
            has_moving_rigid_vertices=has_moving_rigid_vertices,
        )
        self.cloth_info = ClothInfo(
            sizes={
                CLOTH_VERTICES: fem_solver.n_vertices,
                CLOTH_TRIANGLES: len(rest.triangles_verts_idx),
                QUADRATIC_HINGES: len(rest.quadratic_hinges_verts_idx),
                DIHEDRAL_HINGES: len(rest.dihedral_hinges_verts_idx),
            },
            values={
                "substep_dt": substep_dt,
                "constraint_strength_ratio": VERTEX_CONSTRAINT_STRENGTH_RATIO,
                "constraint_pin_dist": VERTEX_CONSTRAINT_FIX_TOL * options.velocity_tol * substep_dt,
            },
            unused={
                QUADRATIC_BENDING: not has_quadratic,
                DIHEDRAL_BENDING: not has_dihedral,
            },
        )
        self.cloth_state = ClothState(sizes={CLOTH_VERTICES: fem_solver.n_vertices, ENVS: n_envs})

        uploads = [
            (self.cloth_info.vertices_mass, rest.vertices_mass),
            (self.cloth_info.triangles.verts_idx, rest.triangles_verts_idx),
            (self.cloth_info.triangles.rest_inv, rest.triangles_rest_inv),
            (self.cloth_info.triangles.volume, rest.triangles_volume),
            (self.cloth_info.triangles.stretch_stiffness, rest.triangles_stretch_stiffness),
            (self.cloth_info.triangles.shear_stiffness, rest.triangles_shear_stiffness),
            (self.cloth_info.triangles.strain_limit_multiplier, rest.triangles_strain_limit_multiplier),
        ]
        if has_quadratic:
            uploads += [
                (self.cloth_info.quadratic_hinges.verts_idx, rest.quadratic_hinges_verts_idx),
                (self.cloth_info.quadratic_hinges.bending_form, rest.quadratic_hinges_bending_form),
                (self.cloth_info.quadratic_hinges.stiffness, rest.quadratic_hinges_stiffness),
            ]
        if has_dihedral:
            uploads += [
                (self.cloth_info.dihedral_hinges.verts_idx, rest.dihedral_hinges_verts_idx),
                (self.cloth_info.dihedral_hinges.rest_angle, rest.dihedral_hinges_rest_angle),
                (self.cloth_info.dihedral_hinges.weight, rest.dihedral_hinges_weight),
                (self.cloth_info.dihedral_hinges.stiffness, rest.dihedral_hinges_stiffness),
            ]
        for array, values in uploads:
            if len(values) > 0:
                array.from_numpy(values.astype(gs.np_float if array.dtype == gs.qd_float else gs.np_int, copy=False))

    def build(
        self,
        stages: NewtonStages,
        *,
        predict_handlers: HandlerGroup,
        kinematic_map_handlers: HandlerGroup,
    ) -> None:
        """Register cloth prediction, surface sync, rows, assembly, and energy into coupler and Newton stages."""
        predict_handlers.add(self)
        kinematic_map_handlers.add(self)
        self._segment_idx = stages.dofs.add(self)
        stages.assembles.add(self)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the cloth system (freed by Simulator.destroy)."""
        yield from iter_data(self, "cloth_info")
        yield from iter_data(self, "cloth_state")

    # ---------------------- Coupler stage handlers (@qd.func) ----------------------------

    @qd.func(requires_top_level=True)
    def func_predict(self):
        """Run free prediction and snapshot vertex constraints for the substep."""
        _func_cloth_predict(
            self._fem_gravity,
            self._fem_state,
            self._links_state,
            self.cloth_state,
            self._vertex_constraints,
            self.cloth_info,
        )

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self):
        """Publish current cloth vertex positions to `contact_state.vertices`."""
        _func_cloth_forward_vertices(
            self._fem_state,
            self.cloth_state,
            self._contact_state,
            self.cloth_config.has_moving_rigid_vertices,
        )

    @qd.func(requires_top_level=True)
    def func_reset_and_forward_vertices(self, envs_mask: qd.Tensor):
        """Publish current cloth vertex positions after an external geometry write or reset."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                _func_cloth_publish_vertex(
                    i_v,
                    i_b,
                    self._fem_state,
                    self.cloth_state,
                    self._contact_state,
                    self.cloth_config.has_moving_rigid_vertices,
                )

    # ---------------------- Newton DOF system protocol (@qd.func) ------------------------

    @qd.func
    def func_count_rows(self) -> int:
        """Return the number of scalar DOFs owned by the cloth segment."""
        return 3 * self._fem_state.vertices.pos.shape[1] * self._fem_state.vertices.pos.shape[0]

    @qd.func
    def func_count_triplets(self) -> int:
        """Return the number of 3x3 Hessian triplets emitted by cloth inertia, membrane, and bending."""
        TRIANGLE_PAIRS = qd.static(6)
        HINGE_PAIRS = qd.static(10)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_triplets = n_envs * n_vertices + TRIANGLE_PAIRS * n_envs * self.cloth_info.triangles.verts_idx.shape[0]
        if qd.static(self.cloth_config.has_quadratic_bending):
            n_triplets = n_triplets + HINGE_PAIRS * n_envs * self.cloth_info.quadratic_hinges.verts_idx.shape[0]
        if qd.static(self.cloth_config.has_dihedral_bending):
            n_triplets = n_triplets + HINGE_PAIRS * n_envs * self.cloth_info.dihedral_hinges.verts_idx.shape[0]
        return n_triplets

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState):
        """Publish start-of-solve cloth positions into the contact surface."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            x = self._fem_state.vertices.pos_next[i_v, i_b]
            self._contact_state.vertices.pos[i_v, i_b] = x
            self._contact_state.vertices.pos_lagged[i_v, i_b] = self._fem_state.vertices.pos[i_v, i_b]
            self._contact_state.vertices.is_fixed[i_v, i_b] = self.cloth_state.is_fixed[i_v, i_b]
            if qd.static(self.cloth_config.has_moving_rigid_vertices):
                self._contact_state.vertices.pivot[i_v, i_b] = x
                self._contact_state.vertices.pivot_displacement[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)
                self._contact_state.vertices.rotation[i_v, i_b] = qd.Vector.zero(gs.qd_float, 3)

    @qd.func(requires_top_level=True)
    def func_assemble(self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Assemble cloth inertia, constraint pull, membrane, and bending gradients and PSD Hessians."""
        TRIANGLE_PAIRS = qd.static(6)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_triangles = self.cloth_info.triangles.verts_idx.shape[0]
        row_start = newton_rows.segments_start[qd.static(self._segment_idx)]
        _func_assemble_inertia(
            row_start,
            triplet_start,
            newton_rows,
            self._fem_state,
            self.cloth_state,
            self._contact_state,
            self.cloth_info,
        )
        triangles_start = triplet_start + n_envs * n_vertices
        _func_assemble_membrane(
            row_start,
            triangles_start,
            newton_rows,
            self._fem_state,
            self.cloth_state,
            self.cloth_info,
        )
        hinges_start = triangles_start + TRIANGLE_PAIRS * n_envs * n_triangles
        _func_assemble_bending(
            row_start,
            hinges_start,
            newton_rows,
            self._fem_state,
            self.cloth_state,
            self.cloth_info,
            self.cloth_config,
        )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment cloth inertia, membrane, and bending energies into `energies`."""
        _func_energy_inertia(energies, envs_mask, self._fem_state, self.cloth_state, self.cloth_info)
        _func_energy_membrane(energies, envs_mask, self._fem_state, self.cloth_info)
        _func_energy_bending(energies, envs_mask, self._fem_state, self.cloth_info, self.cloth_config)

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState):
        """Record cloth Newton directions from `newton_rows.solution` and update `max_displacement`."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            if envs.is_active[i_b]:
                dof_start = newton_rows.segments_start[qd.static(self._segment_idx)]
                displacement = qd.Vector.zero(gs.qd_float, 3)
                if not self.cloth_state.is_fixed[i_v, i_b]:
                    i_dof = dof_start + 3 * (i_b * n_vertices + i_v)
                    displacement = -func_read_vec3(newton_rows.solution, i_dof)
                x = self._fem_state.vertices.pos_next[i_v, i_b]
                self.cloth_state.pos_start[i_v, i_b] = x
                self.cloth_state.displacement[i_v, i_b] = displacement
                self._contact_state.vertices.displacement[i_v, i_b] = displacement
                if qd.static(self.cloth_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot_displacement[i_v, i_b] = displacement
                qd.atomic_max(envs.max_displacement[i_b], qd.max(qd.abs(displacement).max(), 0.0))

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor):
        """Scale cloth Newton direction and contact sweep by per-env `scale`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                displacement = scale[i_b] * self.cloth_state.displacement[i_v, i_b]
                self.cloth_state.displacement[i_v, i_b] = displacement
                self._contact_state.vertices.displacement[i_v, i_b] = displacement
                if qd.static(self.cloth_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot_displacement[i_v, i_b] = displacement

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor):
        """Advance cloth trial positions by `alpha[i_b]` along the Newton direction."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if envs_mask[i_b]:
                x = self.cloth_state.pos_start[i_v, i_b] + alpha[i_b] * self.cloth_state.displacement[i_v, i_b]
                self._fem_state.vertices.pos_next[i_v, i_b] = x
                self._contact_state.vertices.pos[i_v, i_b] = x
                if qd.static(self.cloth_config.has_moving_rigid_vertices):
                    self._contact_state.vertices.pivot[i_v, i_b] = x

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor):
        """Write cloth end-of-solve velocities to `fem_state.vertices.vel_next`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            dt = self.cloth_info.substep_dt[None]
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
