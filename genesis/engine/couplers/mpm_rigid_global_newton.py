"""Coupling of the implicit material point method (MPM) solver with the rigid solver in the global Newton solve.

The contact of a particle acts on its displacement relative to the point of the link it touches. Its gradient and
Hessian in that displacement are staged at the slot of the particle (see MPMRigidContacts), from which the MPM solver
and the rigid solver assemble their own blocks, the cross-coupling going through the products of the preconditioned
conjugate gradient (PCG).
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
from genesis.engine.solvers.mpm_implicit import (
    MPMImplicitInfo,
    MPMImplicitState,
    MPMSparseGridState,
    NewtonRowsState,
    func_block_of_key,
    func_gather_stencil,
    func_local_cell,
    func_node_neighbor_cell,
    func_node_offset,
    func_particle_displacement,
    func_pyramid_rows,
    func_pyramid_terms,
    func_q1_node_weight,
    func_q1_stencil,
    func_sorted_particle,
    func_stencil_slots,
)
from genesis.engine.solvers.mpm_solver import MPMInfo, MPMState
from genesis.engine.solvers.rigid.abd.forward_dynamics import (
    func_fold_links_spatial_stiffness_per_root,
    func_spatial_twist_at_point,
    func_vel_at_point,
)
from genesis.engine.solvers.rigid.constraint.solver import func_mark_link_constrained, func_pyramid_diag_coef
from genesis.engine.solvers.rigid.data import DynInfo, DynState, GeomsInfo, GeomsState, LinksInfo, LinksState, RigidInfo
from genesis.utils.sdf import SDFInfo
from genesis.utils.simt import ExactSums, func_exact_sum_add, func_exact_sum_take

from .rigid_global_newton import NewtonRigidDofs, NewtonRigidLinks, func_link_spatial_disp

# Exact-sum slots per rigid link: 6 spatial wrench components + 21 upper-triangle entries of the 6 x 6 spatial stiffness
LINK_SUM_STRIDE = 27


@qd.func
def _func_sym6_tri_idx(i: qd.template(), j: qd.template()):
    return 6 + i * 6 - (i * (i - 1)) // 2 + (j - i)


@qd.func
def _func_link_wrench_add(
    i_l: int,
    i_b: int,
    force: qd.types.vector(3),
    torque: qd.types.vector(3),
    link_sums: ExactSums,
):
    STRIDE = qd.static(27)
    i_base = STRIDE * i_l
    for k in qd.static(range(3)):
        func_exact_sum_add(i_base + k, i_b, force[k], link_sums)
        func_exact_sum_add(i_base + 3 + k, i_b, torque[k], link_sums)


@qd.func
def _func_link_wrench_take(i_l: int, i_b: int, rigid_links: NewtonRigidLinks):
    STRIDE = qd.static(27)
    i_base = STRIDE * i_l
    force_vel = qd.Vector.zero(gs.qd_float, 3)
    force_ang = qd.Vector.zero(gs.qd_float, 3)
    for k in qd.static(range(3)):
        force_vel[k] = func_exact_sum_take(i_base + k, i_b, rigid_links.link_sums)
        force_ang[k] = func_exact_sum_take(i_base + 3 + k, i_b, rigid_links.link_sums)
    rigid_links.force_vel[i_l, i_b] = force_vel
    rigid_links.force_ang[i_l, i_b] = force_ang


@qd.func
def func_contact_arm(
    i_p_: int,
    i_g: int,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    dyn_state: DynState,
    dyn_info: DynInfo,
):
    """Return the link index, environment index and arm from root center of mass for a sorted particle contact."""
    n_particles = mpm_state.particles.pos.shape[0]
    i_p, i_b, _ = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
    i_l = dyn_info.geoms.link_idx[i_g]
    return i_l, i_b, mpm_state.particles.pos[i_p, i_b] - dyn_state.links.root_COM[i_l, i_b]


@qd.func
def func_contact_energy_from_disp(
    i_p_: int,
    i_b: int,
    x_p: qd.types.vector(3),
    disp: qd.types.vector(3),
    implicit_state: MPMImplicitState,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    dyn_info: DynInfo,
    has_rigid_dofs: qd.template(),
):
    """Return the rigid contact energy of a sorted particle given its interpolated displacement."""
    energy = gs.qd_float(0.0)
    i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
    if i_g >= 0:
        disp_partner = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(has_rigid_dofs):
            i_l = dyn_info.geoms.link_idx[i_g]
            disp_partner = func_spatial_twist_at_point(
                i_l, i_b, x_p, rigid_links.motion_vel, rigid_links.motion_ang, dyn_state.links
            )
        u_rel = disp - disp_partner
        energy, _grad, _hess = func_pyramid_terms(
            implicit_state.rigid_contacts.normal[i_p_],
            implicit_state.rigid_contacts.friction[i_p_],
            implicit_state.rigid_contacts.stiffness[i_p_],
            implicit_state.rigid_contacts.target[i_p_],
            u_rel,
            compute_derivatives=False,
        )
    return energy


@qd.func(requires_top_level=True)
def func_mark_constrained_links(
    mpm_state: MPMState, implicit_state: MPMImplicitState, dyn_state: DynState, dyn_info: DynInfo
):
    """Mark every movable rigid link holding a predicted particle contact as constrained over the substep."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_c_ in range(implicit_state.rigid_contacts.n_movable_active[None]):
        i_p_ = implicit_state.rigid_contacts.movable_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_b = implicit_state.sorted_particles.particles_idx[i_p_] // n_particles
        i_l = dyn_info.geoms.link_idx[i_g]
        func_mark_link_constrained(i_l, i_b, dyn_state.links)


@qd.func(requires_top_level=True)
def func_assemble_mpm_rigid_coupling(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    rigid_dofs: NewtonRigidDofs,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    mpm_info: MPMInfo,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    has_rigid_dofs: qd.template(),
):
    """Stage the contact gradient and Hessian of every active particle-rigid contact at the current Newton iterate."""
    if qd.static(has_rigid_dofs):
        func_link_spatial_disp(rigid_dofs.x, rigid_links, dyn_state.dofs, dyn_info.links, rigid_info, rigid_config)
    for i_c_ in range(implicit_state.rigid_contacts.n_active[None]):
        i_p_ = implicit_state.rigid_contacts.active_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_b, x_p, disp = func_particle_displacement(i_p_, mpm_state, implicit_state, sparse_grid, mpm_info)
        disp_partner = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(has_rigid_dofs):
            i_l = dyn_info.geoms.link_idx[i_g]
            disp_partner = func_spatial_twist_at_point(
                i_l, i_b, x_p, rigid_links.motion_vel, rigid_links.motion_ang, dyn_state.links
            )
        u_rel = disp - disp_partner
        _energy, gradient, hessian = func_pyramid_terms(
            implicit_state.rigid_contacts.normal[i_p_],
            implicit_state.rigid_contacts.friction[i_p_],
            implicit_state.rigid_contacts.stiffness[i_p_],
            implicit_state.rigid_contacts.target[i_p_],
            u_rel,
            compute_derivatives=True,
        )
        implicit_state.rigid_contacts.gradient[i_p_] = gradient
        implicit_state.rigid_contacts.hessian[i_p_] = hessian


@qd.func(requires_top_level=True)
def func_add_contact_link_terms(
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Accumulate spatial forces and pre-folded 6 x 6 subtree spatial stiffnesses of particle contacts per link."""
    STRIDE = qd.static(27)
    for i_c_ in range(implicit_state.rigid_contacts.n_movable_active[None]):
        i_p_ = implicit_state.rigid_contacts.movable_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_l, i_b, r = func_contact_arm(i_p_, i_g, mpm_state, implicit_state, dyn_state, dyn_info)
        force = -implicit_state.rigid_contacts.gradient[i_p_]
        torque = r.cross(force)
        stiffness_link = gu.qd_spatial_point_stiffness(implicit_state.rigid_contacts.hessian[i_p_], r)
        _func_link_wrench_add(i_l, i_b, force, torque, rigid_links.link_sums)
        i_base = STRIDE * i_l
        for i in qd.static(range(6)):
            for j in qd.static(range(i, 6)):
                func_exact_sum_add(i_base + _func_sym6_tri_idx(i, j), i_b, stiffness_link[i, j], rigid_links.link_sums)
    for i_l, i_b in qd.ndrange(rigid_links.stiffness.shape[0], rigid_links.stiffness.shape[1]):
        _func_link_wrench_take(i_l, i_b, rigid_links)
        i_base = STRIDE * i_l
        stiffness = qd.Matrix.zero(gs.qd_float, 6, 6)
        for i in qd.static(range(6)):
            for j in qd.static(range(i, 6)):
                val = func_exact_sum_take(i_base + _func_sym6_tri_idx(i, j), i_b, rigid_links.link_sums)
                stiffness[i, j] = val
                stiffness[j, i] = val
        rigid_links.stiffness[i_l, i_b] = stiffness
    for i_r, i_b in qd.ndrange(rigid_info.roots_link_idx.shape[0], rigid_links.stiffness.shape[1]):
        func_fold_links_spatial_stiffness_per_root(
            i_r, i_b, rigid_links.stiffness, dyn_info.links, rigid_info, rigid_config
        )


@qd.func
def _func_contact_matvec_gather_node(
    i_blk: int,
    i_local_node: int,
    envs_mask: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    mpm_info: MPMInfo,
    dyn_info: DynInfo,
):
    """Gather deterministic particle-rigid contact Ap contributions onto one sparse grid node."""
    i_n = i_blk * 64 + i_local_node
    i_b = newton_rows.rows_env_idx[i_n]
    if envs_mask[i_b] and sparse_grid.nodes_is_fixed[i_n] == 0:
        n_particles = mpm_state.particles.pos.shape[0]
        inv_dx = mpm_info.inv_dx[None]
        _i_b, block = func_block_of_key(sparse_grid.blocks_key[i_blk])
        local_node = func_local_cell(i_local_node)
        node = block * 4 + local_node
        ap_delta = qd.Vector.zero(gs.qd_float, 3)
        for i_corner in qd.static(range(8)):
            i_cell, i_pblk = func_node_neighbor_cell(i_blk, local_node, i_corner, sparse_grid)
            if i_cell >= 0 and sparse_grid.particle_blocks_has_movable_contact[i_pblk] != 0:
                corner = func_node_offset(i_corner)
                cell = node - corner
                i_p_start = implicit_state.sorted_particles.cells_start[i_cell]
                i_p_end = implicit_state.sorted_particles.cells_start[i_cell + 1]
                for i_p_ in range(i_p_start, i_p_end):
                    i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
                    if i_g >= 0 and not dyn_info.geoms.is_fixed[i_g]:
                        i_p = implicit_state.sorted_particles.particles_idx[i_p_] - i_b * n_particles
                        fx = mpm_state.particles.pos[i_p, i_b] * inv_dx - cell.cast(gs.qd_float)
                        w, _grad_w = func_q1_node_weight(corner, fx, inv_dx)
                        ap_delta = ap_delta - w * implicit_state.rigid_contacts.product_partner[i_p_]
        newton_rows.Ap[i_n] = newton_rows.Ap[i_n] + ap_delta


@qd.func(requires_top_level=True)
def func_contact_matvec(
    envs_mask: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    rigid_links: NewtonRigidLinks,
    exact_sums: ExactSums,
    dyn_state: DynState,
    mpm_info: MPMInfo,
    dyn_info: DynInfo,
    newton_config: qd.template(),
):
    """Add particle-rigid contact coupling products into Ap and p . Ap for preconditioned conjugate gradient (PCG)."""
    n_particles = mpm_state.particles.pos.shape[0]
    for i_c_ in range(implicit_state.rigid_contacts.n_movable_active[None]):
        inv_dx = mpm_info.inv_dx[None]
        i_p_ = implicit_state.rigid_contacts.movable_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        if envs_mask[i_b]:
            x_p = mpm_state.particles.pos[i_p, i_b]
            fx = x_p * inv_dx - cell.cast(gs.qd_float)
            w, _ = func_q1_stencil(fx, inv_dx)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            p_particle = qd.Vector.zero(gs.qd_float, 3)
            for i_n_ in qd.static(range(8)):
                i_n = slots[i_n_]
                if sparse_grid.nodes_is_fixed[i_n] == 0:
                    p_particle = p_particle + w[i_n_] * newton_rows.p[i_n]
            i_l = dyn_info.geoms.link_idx[i_g]
            r = x_p - dyn_state.links.root_COM[i_l, i_b]
            p_partner = func_spatial_twist_at_point(
                i_l, i_b, x_p, rigid_links.motion_vel, rigid_links.motion_ang, dyn_state.links
            )
            hessian = implicit_state.rigid_contacts.hessian[i_p_]
            product_partner = hessian @ p_partner
            force = product_partner - hessian @ p_particle
            torque = r.cross(force)
            implicit_state.rigid_contacts.product_partner[i_p_] = product_partner
            func_exact_sum_add(i_c_ & 31, i_b, -p_particle.dot(product_partner), exact_sums)
            _func_link_wrench_add(i_l, i_b, force, torque, rigid_links.link_sums)
    for i_l, i_b in qd.ndrange(rigid_links.force_vel.shape[0], rigid_links.force_vel.shape[1]):
        if envs_mask[i_b]:
            _func_link_wrench_take(i_l, i_b, rigid_links)
    if qd.static(newton_config.backend == gs.cpu):
        for i_n in range(sparse_grid.n_blocks[None] * 64):
            _func_contact_matvec_gather_node(
                i_n // 64,
                i_n % 64,
                envs_mask,
                mpm_state,
                implicit_state,
                sparse_grid,
                newton_rows,
                mpm_info,
                dyn_info,
            )
    else:
        qd.loop_config(name="mpm_contact_matvec_gather", block_dim=64)
        for i_blk, tid in qd.ndrange(sparse_grid.n_blocks[None], 64):
            _func_contact_matvec_gather_node(
                i_blk, tid, envs_mask, mpm_state, implicit_state, sparse_grid, newton_rows, mpm_info, dyn_info
            )


@qd.kernel
def kernel_mpm_rigid_contact_residual(
    adjoint_loss: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    rigid_links: NewtonRigidLinks,
    links_state: LinksState,
    geoms_state: GeomsState,
    mpm_info: MPMInfo,
    implicit_info: MPMImplicitInfo,
    links_info: LinksInfo,
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    newton_config: qd.template(),
):
    """Evaluate `-lambda . grad E_rigid_contact` so Quadrants autodiff reverses particle-rigid contacts."""
    for i_c_ in range(implicit_state.rigid_contacts.active_slots_idx.shape[0]):
        if i_c_ < implicit_state.rigid_contacts.n_active[None]:
            n_particles = mpm_state.particles.pos.shape[0]
            inv_dx = mpm_info.inv_dx[None]
            dt = mpm_info.substep_dt[None]
            eps = mpm_info.EPS[None]
            i_p_ = implicit_state.rigid_contacts.active_slots_idx[i_c_]
            i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
            i_l = geoms_info.link_idx[i_g]
            i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
            x_p = mpm_state.particles.pos[i_p, i_b]
            v_p = mpm_state.particles.vel[i_p, i_b]
            fx = x_p * inv_dx - cell.cast(gs.qd_float)
            w, _ = func_q1_stencil(fx, inv_dx)
            slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
            u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
            lam_nodes = func_gather_stencil(slots, newton_rows.solution)
            disp = u_nodes.transpose() @ w
            lam_p = lam_nodes.transpose() @ w

            gap = sdf.func_world(i_g, i_b, x_p, geoms_state, geoms_info, sdf_info) - geoms_info.coup_softness[i_g]
            normal = sdf.func_normal_world(i_g, i_b, x_p, geoms_state, geoms_info, rigid_info, sdf_info)
            vel_geom = func_vel_at_point(i_l, i_b, x_p, links_state)
            vel_rel = v_p - vel_geom
            I_l = [i_l, i_b] if qd.static(newton_config.batch_links_info) else i_l
            friction = implicit_state.rigid_contacts.friction[i_p_]
            R = implicit_state.sorted_particles.polar_R[i_p_]
            n_rest = R.transpose() @ normal
            invweight_p = n_rest.dot(implicit_info.contact_invweight[i_p] @ n_rest)
            invweight_total = invweight_p + links_info.invweight[I_l][0]
            diag_coef = func_pyramid_diag_coef(invweight_total, friction, rigid_info.impratio[None])
            sol_params_row = geoms_info.sol_params[i_g]
            sol_params_row[0] = qd.max(sol_params_row[0], 2.0 * dt)
            stiffness, target = func_pyramid_rows(
                normal, friction, diag_coef, sol_params_row, gap, vel_rel, vel_geom, dt, eps
            )
            disp_partner = qd.Vector.zero(gs.qd_float, 3)
            lam_partner = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(newton_config.has_rigid_dofs):
                disp_partner = func_spatial_twist_at_point(
                    i_l, i_b, x_p, rigid_links.motion_vel, rigid_links.motion_ang, links_state
                )
                lam_partner = func_spatial_twist_at_point(
                    i_l, i_b, x_p, rigid_links.lam_vel, rigid_links.lam_ang, links_state
                )
            u_rel = disp - disp_partner
            lam_rel = lam_p - lam_partner
            _energy_c, grad_contact, _hess_c = func_pyramid_terms(
                normal, friction, stiffness, target, u_rel, compute_derivatives=True
            )
            qd.atomic_add(adjoint_loss[i_b], -lam_rel.dot(grad_contact))
