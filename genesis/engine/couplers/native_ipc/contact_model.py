"""Primary contact model of the native IPC coupler: log-barrier and lagged friction of contact stencils."""

import quadrants as qd

import genesis as gs
from genesis.engine.ipc.barrier import (
    func_barrier,
    func_barrier_gradient_hessian,
    func_mollified_barrier,
    func_mollified_barrier_gradient_hessian,
    func_point_halfplane_barrier_gradient_hessian,
)
from genesis.engine.ipc.friction import (
    func_edge_edge_friction_frame,
    func_friction_energy,
    func_friction_gradient_hessian,
    func_point_edge_friction_frame,
    func_point_halfplane_friction_frame,
    func_point_point_friction_frame,
    func_point_triangle_friction_frame,
)

from .contact_system import (
    ContactInfo,
    ContactState,
    func_flagged_distance_sq,
    func_kappa_scale,
    func_pair_parameters,
    func_stencil_positions,
)


@qd.func
def func_pair_barrier(
    x: qd.types.matrix(4, 3),
    mollifier_threshold: float,
    d_hat: float,
    thickness: float,
    kappa: float,
    contact_info: ContactInfo,
    is_edge_edge: bool,
    is_assembly: qd.template(),
):
    """Compute the barrier energy (and gradient/PSD Hessian when `is_assembly`) of a PT or EE stencil."""
    flag, distance_sq, distance_sq_gradient = func_flagged_distance_sq(x, contact_info, is_edge_edge)
    is_active = distance_sq > thickness * thickness and distance_sq < (d_hat + thickness) * (d_hat + thickness)
    energy = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    gap = gs.qd_float(0.0)
    if is_active:
        is_mollified = False
        cross_norm_sq = gs.qd_float(0.0)
        if is_edge_edge:
            cross_norm_sq = (x[1, :] - x[0, :]).cross(x[3, :] - x[2, :]).norm_sqr()
            is_mollified = cross_norm_sq < mollifier_threshold
        if is_mollified:
            energy = func_mollified_barrier(distance_sq, cross_norm_sq, mollifier_threshold, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_mollified_barrier_gradient_hessian(
                    flag,
                    x[0, :],
                    x[1, :],
                    x[2, :],
                    x[3, :],
                    distance_sq,
                    distance_sq_gradient,
                    mollifier_threshold,
                    d_hat,
                    thickness,
                    kappa,
                    contact_info.projection_rank_tolerance[None],
                    contact_info.projection_eigen_tolerance[None],
                    contact_info.projection_max_sweeps[None],
                )
        else:
            energy, _, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
            if qd.static(is_assembly):
                gradient, hessian = func_barrier_gradient_hessian(
                    distance_sq, distance_sq_gradient, d_hat, thickness, kappa, contact_info.hessian_clamp_ratio[None]
                )
        gap = (qd.sqrt(distance_sq) - thickness) / d_hat
    return flag, is_active, gap, energy, gradient, hessian


@qd.func
def func_flagged_friction_frame(flag: int, x_lagged: qd.types.matrix(4, 3), is_edge_edge: bool):
    """Compute the tangent basis and 4 vertex weights of a lagged friction stencil."""
    x1, x2, x3, x4 = x_lagged[0, :], x_lagged[1, :], x_lagged[2, :], x_lagged[3, :]
    n_active = qd.math.popcnt(flag)
    basis = qd.Matrix.zero(gs.qd_float, 3, 2)
    weights = qd.Vector.zero(gs.qd_float, 4)
    if n_active == 4:
        if is_edge_edge:
            basis, weights = func_edge_edge_friction_frame(x1, x2, x3, x4)
        else:
            basis, weights = func_point_triangle_friction_frame(x1, x2, x3, x4)
    else:
        i_v_point, i_v_lo, i_v_hi = 0, 1, 1
        if is_edge_edge:
            i_va = 0 if flag & 0x1 else 1
            i_vb = 2 if flag & 0x4 else 3
            is_point_on_a = (flag & 0x3) != 0x3
            i_v_point = i_va if is_point_on_a else i_vb
            i_v_lo = 2 if is_point_on_a else 0
            i_v_hi = i_v_lo + 1
            if n_active == 2:
                i_v_point = i_va
                i_v_lo = i_vb
        else:
            i_v_lo = 1 if flag & 0x2 else (2 if flag & 0x4 else 3)
            i_v_hi = 3 if flag & 0x8 else (2 if flag & 0x4 else 1)
        point = qd.select(i_v_point == 0, x1, qd.select(i_v_point == 1, x2, qd.select(i_v_point == 2, x3, x4)))
        v_lo = qd.select(i_v_lo == 0, x1, qd.select(i_v_lo == 1, x2, qd.select(i_v_lo == 2, x3, x4)))
        v_hi = qd.select(i_v_hi == 0, x1, qd.select(i_v_hi == 1, x2, qd.select(i_v_hi == 2, x3, x4)))
        if n_active == 3:
            basis_pe, weights_pe = func_point_edge_friction_frame(point, v_lo, v_hi)
            basis = basis_pe
            for k in qd.static(range(4)):
                weights[k] = qd.select(
                    k == i_v_point,
                    weights_pe[0],
                    qd.select(k == i_v_lo, weights_pe[1], qd.select(k == i_v_hi, weights_pe[2], 0.0)),
                )
        else:
            basis_pp, weights_pp = func_point_point_friction_frame(point, v_lo)
            basis = basis_pp
            for k in qd.static(range(4)):
                weights[k] = qd.select(k == i_v_point, weights_pp[0], qd.select(k == i_v_lo, weights_pp[1], 0.0))
    return basis, weights


@qd.data_oriented
class IPCContactModel:
    """Log-barrier and lagged friction of point-triangle (PT), edge-edge (EE), and point-halfplane contact stencils."""

    @qd.func
    def func_pair_terms(
        self,
        i_b: int,
        i_a_prim: int,
        i_b_prim: int,
        flag_lagged: int,
        normal_force: float,
        contact_state: ContactState,
        contact_info: ContactInfo,
        is_assembly: qd.template(),
        is_edge_edge: bool,
        is_friction: bool,
    ):
        """Compute barrier or friction energy, gradient, and PSD Hessian of a single PT or EE pair."""
        verts_idx, d_hat, thickness, area_weight, resistance, friction_mu = func_pair_parameters(
            i_a_prim, i_b_prim, contact_info, is_edge_edge
        )
        kappa_scale = func_kappa_scale(i_b, verts_idx, contact_state)
        x = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos)
        flag, is_active, gap = gs.qd_int(0), False, gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 12)
        hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
        if is_friction:
            x_lagged = func_stencil_positions(i_b, verts_idx, contact_state.vertices.pos_lagged)
            basis, weights = func_flagged_friction_frame(flag_lagged, x_lagged, is_edge_edge)
            eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
            force = kappa_scale * normal_force
            energy = func_friction_energy(basis, weights, x - x_lagged, force, friction_mu, eps_vh)
            if qd.static(is_assembly):
                gradient, hessian = func_friction_gradient_hessian(
                    basis, weights, x - x_lagged, force, friction_mu, eps_vh
                )
        else:
            mollifier_threshold = gs.qd_float(0.0)
            if is_edge_edge:
                mollifier_threshold = (
                    contact_info.mollifier_ratio[None]
                    * contact_info.edges.rest_length_sq[i_a_prim]
                    * contact_info.edges.rest_length_sq[i_b_prim]
                )
            flag, is_active, gap, energy, gradient, hessian = func_pair_barrier(
                x,
                mollifier_threshold,
                d_hat,
                thickness,
                resistance * kappa_scale,
                contact_info,
                is_edge_edge,
                is_assembly,
            )
        dt = contact_info.substep_dt[None]
        scale = dt * dt * area_weight
        return verts_idx, flag, is_active, gap, scale * energy, scale * gradient, scale * hessian

    @qd.func
    def func_halfplanes_terms(
        self,
        i_v: int,
        i_b: int,
        contact_state: ContactState,
        contact_info: ContactInfo,
        is_assembly: qd.template(),
    ):
        """Compute barrier and friction terms of a vertex against all fixed scene halfplanes."""
        x = contact_state.vertices.pos[i_v, i_b]
        x_lagged = contact_state.vertices.pos_lagged[i_v, i_b]
        thickness = contact_info.vertices.thickness[i_v]
        d_hat = contact_info.vertices.d_hat[i_v]
        kappa_scale = contact_state.vertices_kappa.scale[i_v, i_b]
        i_e_v = contact_info.vertices.element_idx[i_v]
        eps_vh = contact_info.friction_eps_v[None] * contact_info.substep_dt[None]
        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 3)
        hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_h in range(contact_state.halfplanes.pos.shape[0]):
            i_e_h = contact_info.halfplanes_element_idx[i_h]
            kappa = kappa_scale * contact_info.element_pairs.resistance[i_e_v, i_e_h]
            friction_mu = contact_info.element_pairs.friction_mu[i_e_v, i_e_h]
            normal = contact_state.halfplanes.normal[i_h, i_b]
            distance = normal.dot(x - contact_state.halfplanes.pos[i_h, i_b])
            if distance > thickness and distance < thickness + d_hat:
                barrier, _, _ = func_barrier(distance * distance, d_hat, thickness, kappa)
                energy = energy + barrier
                if qd.static(is_assembly):
                    gradient_pair, hessian_pair = func_point_halfplane_barrier_gradient_hessian(
                        distance, normal, d_hat, thickness, kappa
                    )
                    gradient = gradient + gradient_pair
                    hessian = hessian + hessian_pair
                    gap = (distance - thickness) / d_hat
                    qd.atomic_min(contact_state.vertices_kappa.frame_min_gap[i_v, i_b], gap)
                    qd.atomic_min(contact_state.vertices_kappa.iter_min_gap[i_v, i_b], gap)
            friction_force = contact_state.halfplanes.friction_force[i_v, i_h, i_b]
            if friction_force > 0.0:
                basis, weights = func_point_halfplane_friction_frame(normal)
                displacements = qd.Matrix.rows([x - x_lagged])
                force = kappa_scale * friction_force
                energy = energy + func_friction_energy(basis, weights, displacements, force, friction_mu, eps_vh)
                if qd.static(is_assembly):
                    gradient_pair, hessian_pair = func_friction_gradient_hessian(
                        basis, weights, displacements, force, friction_mu, eps_vh
                    )
                    gradient = gradient + gradient_pair
                    hessian = hessian + hessian_pair
        dt = contact_info.substep_dt[None]
        scale = dt * dt * contact_info.vertices.area_weight[i_v] * d_hat
        return scale * energy, scale * gradient, scale * hessian
