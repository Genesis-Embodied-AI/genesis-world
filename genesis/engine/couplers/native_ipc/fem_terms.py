"""Energy terms of the finite element method (FEM) shell nodes: inertia, membrane, and bending."""

from collections.abc import Iterator

import numpy as np

import quadrants as qd

import genesis as gs
from genesis.engine.materials.FEM.cloth import (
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
from genesis.engine.numerics.bcoo import func_add_by_key
from genesis.engine.numerics.newton import DofSegmentConfig, NewtonEnvsState, NewtonStages
from genesis.engine.numerics.newton_rows import (
    NewtonRowsState,
    NewtonStaticBin,
    func_add_vec3,
    func_write_static_block,
    func_write_vec3,
)
from genesis.engine.solvers.fem_solver import FEMState
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from genesis.utils.misc import qd_to_numpy

from .contact_system import ContactState
from .fem_system import FEMNodesInfo, FEMNodesState, FEMShellRest

MEMBRANE_TRIANGLES = Size("membrane_triangles")
QUADRATIC_HINGES = Size("quadratic_hinges")
DIHEDRAL_HINGES = Size("dihedral_hinges")


class MembraneTrianglesInfo(Data, kind=DataKind.CONSTANT, shape=(MEMBRANE_TRIANGLES,)):
    """Rest geometry and membrane material parameters of shell triangles."""

    verts_idx: qd.Tensor = field((int, 3))
    rest_inv: qd.Tensor = field((float, (2, 2)))
    volume: qd.Tensor = field(float)
    stretch_stiffness: qd.Tensor = field(float)
    shear_stiffness: qd.Tensor = field(float)
    strain_limit_multiplier: qd.Tensor = field(float)


class QuadraticHingesInfo(Data, kind=DataKind.CONSTANT, shape=(QUADRATIC_HINGES,)):
    """Interior hinges for quadratic bending, vertices ordered `(edge0, edge1, wing0, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    bending_form: qd.Tensor = field((float, (4, 4)))
    stiffness: qd.Tensor = field(float)


class DihedralHingesInfo(Data, kind=DataKind.CONSTANT, shape=(DIHEDRAL_HINGES,)):
    """Interior hinges for dihedral bending, vertices ordered `(wing0, edge0, edge1, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    rest_angle: qd.Tensor = field(float)
    weight: qd.Tensor = field(float)
    stiffness: qd.Tensor = field(float)


def _upload(uploads) -> None:
    for array, values in uploads:
        array.from_numpy(values.astype(gs.np_float if array.dtype == gs.qd_float else gs.np_int, copy=False))


def _stencil_static_blocks(verts_idx: np.ndarray) -> np.ndarray:
    """Return the node pairs of the upper-triangular blocks of every stencil, stencil by stencil, in writing order."""
    n_stencil = verts_idx.shape[-1]
    i, j = np.triu_indices(n_stencil)
    return np.stack((verts_idx[:, i], verts_idx[:, j]), axis=-1).reshape((-1, 2))


@qd.func
def func_add_fem_stencil_terms(
    i_b: int,
    position_start: int,
    dof_start: int,
    verts_idx,
    gradient,
    hessian,
    newton_rows: NewtonRowsState,
    static_bin: NewtonStaticBin,
    nodes_state: FEMNodesState,
):
    """Add the gradient and write the upper-triangular 3x3 Hessian blocks of a shell triangle or hinge."""
    n_vertices = nodes_state.is_fixed.shape[0]
    n_stencil = qd.static(verts_idx.n)
    is_fixed = qd.Vector.zero(gs.qd_int, n_stencil)
    dofs = qd.Vector.zero(gs.qd_int, n_stencil)
    for k in qd.static(range(n_stencil)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(nodes_state.is_fixed[i_v, i_b])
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
            i_v = verts_idx[i]
            j_v = verts_idx[j]
            func_write_static_block(position_start + i_pair, i_b, i_v, j_v, block, static_bin)
            i_pair += 1


@qd.data_oriented
class FEMInertia:
    """Inertia and vertex-constraint pull of the FEM nodes.

    Writes the FEM rows first in every assembly (their environment index and their gradient), so it is registered
    before every other term of these rows.
    """

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
        contact_state: ContactState,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self._contact_state = contact_state

    def build(self, stages: NewtonStages) -> None:
        """Register the inertia assembly and energy into the Newton stages."""
        stages.assembles.add(self)
        stages.energies.add(self)

    def static_blocks(self) -> tuple[int, np.ndarray]:
        """Return the DOF segment index and the node pairs of the diagonal blocks of the inertia, one per node."""
        nodes_idx = np.arange(self._fem_state.vertices.pos.shape[0])
        return self._segment_config.segment_idx, np.stack((nodes_idx, nodes_idx), axis=-1)

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the inertia diagonal per environment."""
        return self._fem_state.vertices.pos.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self, position_start: int, newton_rows: NewtonRowsState, static_bin: NewtonStaticBin, envs: NewtonEnvsState
    ):
        """Pin converged kinematic nodes, publish their DOF indices, and assemble inertia/constraint diagonals."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            pin_dist = self._nodes_info.constraint_pin_dist[None]
            if self._nodes_state.is_kinematic[i_v, i_b] and not self._nodes_state.is_fixed[i_v, i_b]:
                pos_error = self._fem_state.vertices.pos_next[i_v, i_b] - self._nodes_state.target_pos[i_v, i_b]
                if pos_error.norm_sqr() < pin_dist * pin_dist:
                    self._nodes_state.is_fixed[i_v, i_b] = True
                    self._contact_state.vertices.is_fixed[i_v, i_b] = True
            i_dof = dof_start + 3 * (i_b * n_vertices + i_v)
            self._contact_state.vertices.dof_idx[i_v, i_b] = i_dof
            gradient = qd.Vector.zero(gs.qd_float, 3)
            hessian = qd.Matrix.identity(gs.qd_float, 3)
            if not self._nodes_state.is_fixed[i_v, i_b]:
                mass = self._nodes_info.mass[i_v]
                if self._nodes_state.is_kinematic[i_v, i_b]:
                    mass = gs.qd_float(0.0)
                constraint_mass = self._nodes_state.constraint_mass[i_v, i_b]
                x = self._fem_state.vertices.pos_next[i_v, i_b]
                gradient = mass * (x - self._nodes_state.pos_tilde[i_v, i_b]) + constraint_mass * (
                    x - self._nodes_state.target_pos[i_v, i_b]
                )
                hessian = (mass + constraint_mass) * qd.Matrix.identity(gs.qd_float, 3)
            for k in qd.static(range(3)):
                newton_rows.dofs_env_idx[i_dof + k] = i_b
            func_write_vec3(newton_rows.gradient, i_dof, gradient)
            func_write_static_block(position_start + i_v, i_b, i_v, i_v, hessian, static_bin)

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment inertia and vertex-constraint energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_total = n_envs * n_vertices
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_vertices
                i_v = i_th % n_vertices
                if envs_mask[i_b] and not self._nodes_state.is_fixed[i_v, i_b]:
                    i_b_key = i_b
                    mass = self._nodes_info.mass[i_v]
                    if self._nodes_state.is_kinematic[i_v, i_b]:
                        mass = gs.qd_float(0.0)
                    x = self._fem_state.vertices.pos_next[i_v, i_b]
                    energy = 0.5 * mass * (x - self._nodes_state.pos_tilde[i_v, i_b]).norm_sqr() + 0.5 * (
                        self._nodes_state.constraint_mass[i_v, i_b]
                        * (x - self._nodes_state.target_pos[i_v, i_b]).norm_sqr()
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class BaraffWitkinMembrane:
    """Baraff-Witkin stretch and shear energy of the shell triangles."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.triangles_info = MembraneTrianglesInfo(sizes={MEMBRANE_TRIANGLES: len(rest.triangles_verts_idx)})
        _upload(
            [
                (self.triangles_info.verts_idx, rest.triangles_verts_idx),
                (self.triangles_info.rest_inv, rest.triangles_rest_inv),
                (self.triangles_info.volume, rest.triangles_volume),
                (self.triangles_info.stretch_stiffness, rest.triangles_stretch_stiffness),
                (self.triangles_info.shear_stiffness, rest.triangles_shear_stiffness),
                (self.triangles_info.strain_limit_multiplier, rest.triangles_strain_limit_multiplier),
            ]
        )

    def build(self, stages: NewtonStages) -> None:
        """Register the membrane assembly and energy into the Newton stages."""
        stages.assembles.add(self)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "triangles_info")

    def static_blocks(self) -> tuple[int, np.ndarray]:
        """Return the DOF segment index and the node pairs of the blocks of the triangles, 6 per triangle."""
        return self._segment_config.segment_idx, _stencil_static_blocks(qd_to_numpy(self.triangles_info.verts_idx))

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the membrane triangles per environment (6 per triangle)."""
        TRIANGLE_PAIRS = qd.static(6)
        return TRIANGLE_PAIRS * self.triangles_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self, position_start: int, newton_rows: NewtonRowsState, static_bin: NewtonStaticBin, envs: NewtonEnvsState
    ):
        """Assemble Baraff-Witkin membrane stretch and shear gradients and PSD Hessians."""
        TRIANGLE_PAIRS = qd.static(6)
        n_triangles = self.triangles_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_t, i_b in qd.ndrange(n_triangles, n_envs):
            dt = self._nodes_info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            verts_idx = self.triangles_info.verts_idx[i_t]
            i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
            rest_inv = self.triangles_info.rest_inv[i_t]
            F = func_triangle_deformation_gradient(
                self._fem_state.vertices.pos_next[i_v1, i_b],
                self._fem_state.vertices.pos_next[i_v2, i_b],
                self._fem_state.vertices.pos_next[i_v3, i_b],
                rest_inv,
            )
            gradient_F, hessian_F = func_baraff_witkin_gradient_hessian(
                F,
                self.triangles_info.stretch_stiffness[i_t],
                self.triangles_info.shear_stiffness[i_t],
                self.triangles_info.strain_limit_multiplier[i_t],
            )
            gradient, hessian = func_triangle_gradient_hessian(rest_inv, gradient_F, hessian_F)
            scale = dt * dt * self.triangles_info.volume[i_t]
            func_add_fem_stencil_terms(
                i_b,
                position_start + TRIANGLE_PAIRS * i_t,
                dof_start,
                verts_idx,
                scale * gradient,
                scale * hessian,
                newton_rows,
                static_bin,
                self._nodes_state,
            )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment Baraff-Witkin membrane energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_triangles = self.triangles_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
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
                    dt = self._nodes_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = self.triangles_info.verts_idx[i_t]
                    i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
                    F = func_triangle_deformation_gradient(
                        self._fem_state.vertices.pos_next[i_v1, i_b],
                        self._fem_state.vertices.pos_next[i_v2, i_b],
                        self._fem_state.vertices.pos_next[i_v3, i_b],
                        self.triangles_info.rest_inv[i_t],
                    )
                    energy = (dt * dt * self.triangles_info.volume[i_t]) * func_baraff_witkin_energy(
                        F,
                        self.triangles_info.stretch_stiffness[i_t],
                        self.triangles_info.shear_stiffness[i_t],
                        self.triangles_info.strain_limit_multiplier[i_t],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class QuadraticBending:
    """Quadratic (isometric) bending energy of the interior shell hinges."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.hinges_info = QuadraticHingesInfo(sizes={QUADRATIC_HINGES: len(rest.quadratic_hinges_verts_idx)})
        _upload(
            [
                (self.hinges_info.verts_idx, rest.quadratic_hinges_verts_idx),
                (self.hinges_info.bending_form, rest.quadratic_hinges_bending_form),
                (self.hinges_info.stiffness, rest.quadratic_hinges_stiffness),
            ]
        )

    def build(self, stages: NewtonStages) -> None:
        """Register the quadratic bending assembly and energy into the Newton stages."""
        stages.assembles.add(self)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "hinges_info")

    def static_blocks(self) -> tuple[int, np.ndarray]:
        """Return the DOF segment index and the node pairs of the blocks of the hinges, 10 per hinge."""
        return self._segment_config.segment_idx, _stencil_static_blocks(qd_to_numpy(self.hinges_info.verts_idx))

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the hinges per environment (10 per hinge)."""
        HINGE_PAIRS = qd.static(10)
        return HINGE_PAIRS * self.hinges_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self, position_start: int, newton_rows: NewtonRowsState, static_bin: NewtonStaticBin, envs: NewtonEnvsState
    ):
        """Assemble quadratic hinge bending gradients and PSD Hessians."""
        HINGE_PAIRS = qd.static(10)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            dt = self._nodes_info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            verts_idx = self.hinges_info.verts_idx[i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                i_v = verts_idx[k]
                positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
            gradient, hessian = func_quadratic_bending_gradient_hessian(
                positions, self.hinges_info.bending_form[i_h], self.hinges_info.stiffness[i_h]
            )
            func_add_fem_stencil_terms(
                i_b,
                position_start + HINGE_PAIRS * i_h,
                dof_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                static_bin,
                self._nodes_state,
            )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment quadratic hinge bending energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        n_total = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if envs_mask[i_b]:
                    dt = self._nodes_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = self.hinges_info.verts_idx[i_h]
                    positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                    for k in qd.static(range(4)):
                        i_v = verts_idx[k]
                        positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
                    energy = (dt * dt) * func_quadratic_bending_energy(
                        positions, self.hinges_info.bending_form[i_h], self.hinges_info.stiffness[i_h]
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class DihedralBending:
    """Dihedral angle bending energy of the interior shell hinges."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.hinges_info = DihedralHingesInfo(sizes={DIHEDRAL_HINGES: len(rest.dihedral_hinges_verts_idx)})
        _upload(
            [
                (self.hinges_info.verts_idx, rest.dihedral_hinges_verts_idx),
                (self.hinges_info.rest_angle, rest.dihedral_hinges_rest_angle),
                (self.hinges_info.weight, rest.dihedral_hinges_weight),
                (self.hinges_info.stiffness, rest.dihedral_hinges_stiffness),
            ]
        )

    def build(self, stages: NewtonStages) -> None:
        """Register the dihedral bending assembly and energy into the Newton stages."""
        stages.assembles.add(self)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "hinges_info")

    def static_blocks(self) -> tuple[int, np.ndarray]:
        """Return the DOF segment index and the node pairs of the blocks of the hinges, 10 per hinge."""
        return self._segment_config.segment_idx, _stencil_static_blocks(qd_to_numpy(self.hinges_info.verts_idx))

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the hinges per environment (10 per hinge)."""
        HINGE_PAIRS = qd.static(10)
        return HINGE_PAIRS * self.hinges_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self, position_start: int, newton_rows: NewtonRowsState, static_bin: NewtonStaticBin, envs: NewtonEnvsState
    ):
        """Assemble dihedral hinge bending gradients and PSD Hessians."""
        HINGE_PAIRS = qd.static(10)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            dt = self._nodes_info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            verts_idx = self.hinges_info.verts_idx[i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                i_v = verts_idx[k]
                positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
            gradient, hessian = func_dihedral_bending_gradient_hessian(
                positions,
                self.hinges_info.rest_angle[i_h],
                self.hinges_info.weight[i_h],
                self.hinges_info.stiffness[i_h],
            )
            func_add_fem_stencil_terms(
                i_b,
                position_start + HINGE_PAIRS * i_h,
                dof_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                static_bin,
                self._nodes_state,
            )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor):
        """Accumulate per-environment dihedral hinge bending energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        n_total = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if envs_mask[i_b]:
                    dt = self._nodes_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = self.hinges_info.verts_idx[i_h]
                    i_v1, i_v2, i_v3, i_v4 = verts_idx[0], verts_idx[1], verts_idx[2], verts_idx[3]
                    angle = func_dihedral_angle(
                        self._fem_state.vertices.pos_next[i_v1, i_b],
                        self._fem_state.vertices.pos_next[i_v2, i_b],
                        self._fem_state.vertices.pos_next[i_v3, i_b],
                        self._fem_state.vertices.pos_next[i_v4, i_b],
                    )
                    energy = (dt * dt) * func_dihedral_bending_energy(
                        angle,
                        self.hinges_info.rest_angle[i_h],
                        self.hinges_info.weight[i_h],
                        self.hinges_info.stiffness[i_h],
                    )
            func_add_by_key(i_b_key, energy, energies)
