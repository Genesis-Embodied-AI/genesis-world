"""Consistent Incremental Potential Contact (IPC) barrier on squared distances, offset by a contact thickness.

The barrier of a pair at squared distance D is b(r) = kappa (r - 1)^2 ln(r)^2 where
r = (D - xi^2) / (d_hat^2 + 2 d_hat xi), xi is the contact thickness, and d_hat is the activation distance beyond it.
It is active on the band xi^2 < D < (d_hat + xi)^2, where 0 < r < 1, and vanishes with its first derivative at the
outer bound. The gradient and the Hessian with respect to the stencil vertices come from the squared distance D and its
derivatives, the Hessian being projected onto the positive semi-definite cone.
"""

import quadrants as qd

import genesis.utils.geom as gu

from .distance import func_edge_edge_cross_norm_sq, func_edge_edge_flagged_distance_sq_hessian


@qd.func
def func_barrier(distance_sq: float, d_hat: float, thickness: float, kappa: float):
    """Compute the barrier and its first and second derivatives with respect to the squared distance.

    The squared distance must lie strictly inside the active band (see the module docstring). Returns the energy, the
    first derivative and the second derivative.
    """
    d_tilde = distance_sq - thickness * thickness
    d_hat_tilde_sq = d_hat * d_hat + 2.0 * d_hat * thickness
    ratio = d_tilde / d_hat_tilde_sq
    log_ratio = qd.log(ratio)
    ratio_minus_one = ratio - 1.0
    log_term = log_ratio + (ratio - 1.0) / ratio
    energy = kappa * ratio_minus_one * ratio_minus_one * log_ratio * log_ratio
    d_energy = 2.0 * kappa * (ratio - 1.0) * log_ratio * log_term / d_hat_tilde_sq
    d2_energy = (2.0 * kappa * (log_term * log_term + (ratio * ratio - 1.0) * log_ratio / (ratio * ratio))) / (
        d_hat_tilde_sq * d_hat_tilde_sq
    )
    return energy, d_energy, d2_energy


@qd.func
def func_barrier_normal_force(distance_sq: float, d_hat: float, thickness: float, kappa: float) -> float:
    """Compute the normal force of a barrier, the opposite of its derivative with respect to the unsquared distance.

    It is positive inside the active band, and scales the friction of the pair.
    """
    _, d_energy, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
    return -d_energy * 2.0 * qd.sqrt(distance_sq)


@qd.func
def func_edge_edge_mollifier_threshold(
    ea1_rest: qd.types.vector(3),
    ea2_rest: qd.types.vector(3),
    eb1_rest: qd.types.vector(3),
    eb2_rest: qd.types.vector(3),
    mollifier_ratio: float,
) -> float:
    """Compute the squared cross norm below which two edges are mollified, from their rest positions.

    It is 'mollifier_ratio' times the product of the squared rest lengths of the two edges. Below it, the edge-edge
    barrier is multiplied by a mollifier that ramps it down to zero as the edges become parallel, where the distance
    between their lines and the classification of their closest features are ill-conditioned.
    """
    return mollifier_ratio * (ea1_rest - ea2_rest).norm_sqr() * (eb1_rest - eb2_rest).norm_sqr()


@qd.func
def func_mollified_barrier(
    distance_sq: float, cross_norm_sq: float, mollifier_threshold: float, d_hat: float, thickness: float, kappa: float
) -> float:
    """Compute the barrier of an edge-edge pair multiplied by its mollifier.

    The mollifier is m(c) = 2 c / e - (c / e)^2 of the squared cross norm c of the edges (see
    func_edge_edge_cross_norm_sq) and of the mollifier threshold e (see func_edge_edge_mollifier_threshold), which ramps
    from 0 for parallel edges to 1 at the threshold with a zero slope there.
    """
    energy, _, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
    mollifier = -(cross_norm_sq * cross_norm_sq) / (mollifier_threshold * mollifier_threshold) + (
        2.0 * cross_norm_sq / mollifier_threshold
    )
    return mollifier * energy


@qd.func
def func_barrier_gradient_hessian(
    distance_sq: float,
    distance_sq_gradient,
    d_hat: float,
    thickness: float,
    kappa: float,
    hessian_clamp_ratio: float,
):
    """Compute the gradient and the positive semi-definite Hessian of the barrier with respect to the stencil vertices.

    'distance_sq_gradient' is the gradient of the squared distance over the stencil, of any size. The gradient is the
    first derivative of the barrier times the gradient of the squared distance. The Hessian is the rank-one outer
    product of the gradient of the squared distance, scaled by the curvature of the barrier along the unsquared
    distance, frozen at its value for the ratio 'hessian_clamp_ratio' below it. Returns the gradient vector and the
    Hessian matrix.
    """
    d_tilde = distance_sq - thickness * thickness
    d_hat_tilde_sq = d_hat * d_hat + 2.0 * d_hat * thickness
    ratio = d_tilde / d_hat_tilde_sq
    _, d_energy, _ = func_barrier(distance_sq, d_hat, thickness, kappa)
    clamped_ratio = qd.select(d_tilde < hessian_clamp_ratio * d_hat_tilde_sq, hessian_clamp_ratio, ratio)
    log_ratio = qd.log(clamped_ratio)
    log_term = log_ratio + (clamped_ratio - 1.0) / clamped_ratio
    eigenvalue = (
        8.0
        * kappa
        * (
            clamped_ratio * log_term * log_term
            + (clamped_ratio * clamped_ratio - 1.0) * log_ratio / clamped_ratio
            + (clamped_ratio - 1.0) * log_ratio * log_term * 0.5
        )
    )
    gradient = d_energy * distance_sq_gradient
    hessian = (eigenvalue / (4.0 * d_tilde * d_hat_tilde_sq)) * distance_sq_gradient.outer_product(distance_sq_gradient)
    return gradient, hessian


@qd.func
def func_mollified_barrier_gradient_hessian(
    flag: int,
    ea1: qd.types.vector(3),
    ea2: qd.types.vector(3),
    eb1: qd.types.vector(3),
    eb2: qd.types.vector(3),
    distance_sq: float,
    distance_sq_gradient: qd.types.vector(12),
    mollifier_threshold: float,
    d_hat: float,
    thickness: float,
    kappa: float,
    rank_tolerance: float,
    eigen_tolerance: float,
    max_sweeps: int,
):
    """Compute the gradient and the positive semi-definite Hessian of the mollified edge-edge barrier m(c) b(D).

    The barrier is the one of func_mollified_barrier. 'flag' is the distance flag of the edges (see
    func_edge_edge_distance_flag), 'distance_sq' and 'distance_sq_gradient' the squared distance of their closest
    features and its gradient over (ea1, ea2, eb1, eb2). Both derivatives keep every term of the product rule,
        G = b grad m + m b' grad D,
        H = b Hess m + b' (grad m grad D^T + grad D grad m^T) + m (b'' grad D grad D^T + b' Hess D),
    because toward parallel edges the curvature is dominated by b m' Hess c, the resistance of the barrier to the
    relative rotation of the edges. The Hessian is projected onto the positive semi-definite cone (see qd_project_psd,
    which takes 'rank_tolerance', 'eigen_tolerance' and 'max_sweeps'). Returns the gradient vector and the symmetric
    Hessian matrix.
    """
    # The Hessian is invariant to translating the four vertices together, so its rank is at most 9, and the product rule
    # fills it: a budget of 9 keeps every Hessian on the reduced path of the projection
    PROJECTION_MAX_RANK = qd.static(9)
    cross_norm_sq, cross_norm_sq_gradient, cross_norm_sq_hessian = func_edge_edge_cross_norm_sq(ea1, ea2, eb1, eb2)
    distance_sq_hessian = func_edge_edge_flagged_distance_sq_hessian(flag, ea1, ea2, eb1, eb2)
    energy, d_energy, d2_energy = func_barrier(distance_sq, d_hat, thickness, kappa)

    inverse_threshold = 1.0 / mollifier_threshold
    mollifier = -(cross_norm_sq * cross_norm_sq) * inverse_threshold * inverse_threshold + (
        2.0 * cross_norm_sq * inverse_threshold
    )
    d_mollifier = -2.0 * cross_norm_sq * inverse_threshold * inverse_threshold + 2.0 * inverse_threshold
    d2_mollifier = -2.0 * inverse_threshold * inverse_threshold
    mollifier_gradient = d_mollifier * cross_norm_sq_gradient
    mollifier_hessian = (
        d2_mollifier * cross_norm_sq_gradient.outer_product(cross_norm_sq_gradient)
        + d_mollifier * cross_norm_sq_hessian
    )

    gradient = energy * mollifier_gradient + (mollifier * d_energy) * distance_sq_gradient
    coupling = mollifier_gradient.outer_product(distance_sq_gradient)
    hessian = (
        energy * mollifier_hessian
        + d_energy * (coupling + coupling.transpose())
        + mollifier
        * (d2_energy * distance_sq_gradient.outer_product(distance_sq_gradient) + d_energy * distance_sq_hessian)
    )
    hessian = gu.qd_project_psd(hessian, PROJECTION_MAX_RANK, rank_tolerance, eigen_tolerance, max_sweeps)
    return gradient, hessian


@qd.func
def func_point_halfplane_barrier_gradient_hessian(
    distance: float, normal: qd.types.vector(3), d_hat: float, thickness: float, kappa: float
):
    """Compute the gradient and the positive semi-definite Hessian of the barrier of a point against a half-plane.

    'distance' is the signed distance normal . (x - plane_point) of the point to the plane, and 'normal' the unit normal
    of the half-plane. The Hessian is the exact one along the normal, its coefficient being clamped at zero. Returns the
    gradient vector and the Hessian matrix of the barrier with respect to the point.
    """
    distance_sq = distance * distance
    _, d_energy, d2_energy = func_barrier(distance_sq, d_hat, thickness, kappa)
    coefficient = qd.max(4.0 * distance_sq * d2_energy + 2.0 * d_energy, 0.0)
    return (d_energy * 2.0 * distance) * normal, coefficient * normal.outer_product(normal)
