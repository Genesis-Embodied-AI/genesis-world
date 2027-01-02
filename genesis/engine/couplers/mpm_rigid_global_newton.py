"""Coupling of the implicit material point method (MPM) solver with the rigid solver in the global Newton solve.

The contact of a particle acts on its displacement relative to the point of the link it touches. Its gradient and
Hessian in that displacement are staged at the slot of the particle (see MPMRigidContacts), from which the MPM solver
and the rigid solver assemble their own blocks, the cross-coupling going through the products of the preconditioned
conjugate gradient (PCG).
"""

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.mpm_implicit import (
    MPMImplicitState,
    MPMSparseGridState,
    NewtonRowsState,
    func_gather_stencil,
    func_pyramid_energy,
    func_pyramid_terms,
    func_q1_stencil,
    func_sorted_particle,
    func_stencil_slots,
)
from genesis.engine.solvers.mpm_solver import MPMInfo, MPMState
from genesis.engine.solvers.rigid.data import DynInfo, DynState

from .rigid_global_newton import (
    NewtonRigidDofs,
    NewtonRigidLinks,
    func_link_spatial_disp,
    func_point_stiffness,
)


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
            r = x_p - dyn_state.links.root_COM[i_l, i_b]
            disp_partner = rigid_links.motion_vel[i_l, i_b] + rigid_links.motion_ang[i_l, i_b].cross(r)
        u_rel = disp - disp_partner
        energy = func_pyramid_energy(
            implicit_state.rigid_contacts.normal[i_p_],
            implicit_state.rigid_contacts.friction[i_p_],
            implicit_state.rigid_contacts.stiffness[i_p_],
            implicit_state.rigid_contacts.target[i_p_],
            u_rel,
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
        dyn_state.links.is_constrained[i_l, i_b] = True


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
    rigid_config: qd.template(),
    has_rigid_dofs: qd.template(),
):
    """Stage the contact gradient and Hessian of every active particle-rigid contact at the current Newton iterate."""
    n_particles = mpm_state.particles.pos.shape[0]
    if qd.static(has_rigid_dofs):
        func_link_spatial_disp(rigid_dofs.x, rigid_links, dyn_state.dofs, dyn_info.links, rigid_config)
    for i_c_ in range(implicit_state.rigid_contacts.n_active[None]):
        inv_dx = mpm_info.inv_dx[None]
        i_p_ = implicit_state.rigid_contacts.active_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_p, i_b, cell = func_sorted_particle(i_p_, implicit_state.sorted_particles, n_particles)
        x_p = mpm_state.particles.pos[i_p, i_b]
        fx = x_p * inv_dx - cell.cast(gs.qd_float)
        w, _ = func_q1_stencil(fx, inv_dx)
        slots = func_stencil_slots(i_p_, cell, implicit_state.sorted_particles, sparse_grid)
        u_nodes = func_gather_stencil(slots, sparse_grid.nodes_u)
        disp = u_nodes.transpose() @ w
        disp_partner = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(has_rigid_dofs):
            i_l = dyn_info.geoms.link_idx[i_g]
            r = x_p - dyn_state.links.root_COM[i_l, i_b]
            disp_partner = rigid_links.motion_vel[i_l, i_b] + rigid_links.motion_ang[i_l, i_b].cross(r)
        u_rel = disp - disp_partner
        _energy, gradient, hessian = func_pyramid_terms(
            implicit_state.rigid_contacts.normal[i_p_],
            implicit_state.rigid_contacts.friction[i_p_],
            implicit_state.rigid_contacts.stiffness[i_p_],
            implicit_state.rigid_contacts.target[i_p_],
            u_rel,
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
):
    """Accumulate spatial forces and 6 x 6 spatial stiffnesses of staged particle contacts onto each rigid link."""
    for i_l, i_b in qd.ndrange(rigid_links.stiffness.shape[0], rigid_links.stiffness.shape[1]):
        rigid_links.force_vel[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        rigid_links.force_ang[i_l, i_b] = qd.Vector.zero(gs.qd_float, 3)
        rigid_links.stiffness[i_l, i_b] = qd.Matrix.zero(gs.qd_float, 6, 6)
    for i_c_ in range(implicit_state.rigid_contacts.n_movable_active[None]):
        i_p_ = implicit_state.rigid_contacts.movable_slots_idx[i_c_]
        i_g = implicit_state.rigid_contacts.geom_idx[i_p_]
        i_l, i_b, r = func_contact_arm(i_p_, i_g, mpm_state, implicit_state, dyn_state, dyn_info)
        force = -implicit_state.rigid_contacts.gradient[i_p_]
        qd.atomic_add(rigid_links.force_vel[i_l, i_b], force)
        qd.atomic_add(rigid_links.force_ang[i_l, i_b], r.cross(force))
        stiffness_link = func_point_stiffness(implicit_state.rigid_contacts.hessian[i_p_], r)
        qd.atomic_add(rigid_links.stiffness[i_l, i_b], stiffness_link)


@qd.func(requires_top_level=True)
def func_contact_matvec(
    envs_mask: qd.Tensor,
    p_dot_ap: qd.Tensor,
    mpm_state: MPMState,
    implicit_state: MPMImplicitState,
    sparse_grid: MPMSparseGridState,
    newton_rows: NewtonRowsState,
    rigid_links: NewtonRigidLinks,
    dyn_state: DynState,
    mpm_info: MPMInfo,
    dyn_info: DynInfo,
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
            weights = qd.Vector.zero(gs.qd_float, 8)
            p_particle = qd.Vector.zero(gs.qd_float, 3)
            for i_n_ in qd.static(range(8)):
                i_n = slots[i_n_]
                weight = w[i_n_] * gs.qd_float(sparse_grid.nodes_is_fixed[i_n] == 0)
                weights[i_n_] = weight
                p_particle += weight * newton_rows.p[i_n]
            i_l = dyn_info.geoms.link_idx[i_g]
            r = x_p - dyn_state.links.root_COM[i_l, i_b]
            p_partner = rigid_links.motion_vel[i_l, i_b] + rigid_links.motion_ang[i_l, i_b].cross(r)
            hessian = implicit_state.rigid_contacts.hessian[i_p_]
            product_partner = hessian @ p_partner
            for i_n_ in qd.static(range(8)):
                if weights[i_n_] > 0.0:
                    i_n = slots[i_n_]
                    qd.atomic_add(newton_rows.Ap[i_n], -weights[i_n_] * product_partner)
            qd.atomic_add(p_dot_ap[i_b], -p_particle.dot(product_partner))
            force = product_partner - hessian @ p_particle
            qd.atomic_add(rigid_links.force_vel[i_l, i_b], force)
            qd.atomic_add(rigid_links.force_ang[i_l, i_b], r.cross(force))
