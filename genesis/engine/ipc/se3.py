"""Pose constraint between a rigid contact proxy and the link it stands for, with its maps on SE(3).

A proxy is a massless copy of the pose of a link, the only pose the contact sees. Its pose (t_p, R_p) equals the pose
(t*, R*) of the link at convergence, through the constraint c = (t_p - t*, Log(R_p R*^T)), translation and rotation kept
apart. The increment of the proxy is its world-frame left twist (dt, dw), the rotation turning as Exp(dw) R_p. With
phi = Log(R_p R*^T), the linearized constraint is dc = A dg - B dq, A = diag(I, Jl(phi)^-1) and B the link Jacobian
whose rotation rows carry Jr(phi)^-1. The proxy then moves by S B dq + d_p, the tangent map S = A^-1 B (B with the link
Jacobian taken out) carrying the twist of the link to that of the proxy, and the particular step d_p = -A^-1 c removing
the constraint to first order. The normal map N = A^-1 lifts a slack of the constraint to a twist of the proxy, so that
C N = I.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu


@qd.func
def func_so3_left_jacobian(phi: qd.types.vector(3)):
    """Compute the left Jacobian Jl(phi) = I + (1 - cos t) / t^2 [phi] + (t - sin t) / t^3 [phi]^2 of SO(3), t = |phi|.

    Uses the half-angle sinc identities from ``gu.qd_half_angle_terms`` for machine precision across [0, pi] without
    small-angle cancellation or division by zero.
    """
    cos_half, sinc_half, sinc_half_deriv = gu.qd_half_angle_terms(phi.norm_sqr())
    hat = gu.qd_vec_to_skew(phi)
    a = 2.0 * sinc_half * sinc_half
    b = 2.0 * cos_half * sinc_half_deriv + sinc_half * sinc_half
    return qd.Matrix.identity(gs.qd_float, 3) + a * hat + b * (hat @ hat)


@qd.func
def func_so3_left_jacobian_inverse(phi: qd.types.vector(3)):
    """Compute the inverse Jl(phi)^-1 = I - [phi] / 2 + (1 - (t / 2) cot(t / 2)) / t^2 [phi]^2 of the left Jacobian of
    SO(3), t = |phi|.

    Uses the half-angle sinc identities from ``gu.qd_half_angle_terms`` for machine precision across [0, pi] without
    small-angle cancellation. The right Jacobian is Jr(phi) = Jl(-phi).
    """
    _, sinc_half, sinc_half_deriv = gu.qd_half_angle_terms(phi.norm_sqr())
    hat = gu.qd_vec_to_skew(phi)
    a = -sinc_half_deriv / sinc_half
    return qd.Matrix.identity(gs.qd_float, 3) - 0.5 * hat + a * (hat @ hat)


@qd.func
def func_proxy_constraint(
    proxy_pos: qd.types.vector(3),
    proxy_quat: qd.types.vector(4),
    link_pos: qd.types.vector(3),
    link_quat: qd.types.vector(4),
):
    """Compute the constraint c = (t_p - t*, Log(R_p R*^T)) between a proxy and its link, translation first, with
    rotation angle at most pi."""
    constraint = qd.Vector.zero(gs.qd_float, 6)
    constraint[0:3] = proxy_pos - link_pos
    constraint[3:6] = gu.qd_quat_to_rotvec(gu.qd_quat_mul(proxy_quat, gu.qd_inv_quat(link_quat)))
    return constraint


@qd.func
def func_proxy_maps(constraint: qd.types.vector(6)):
    """Compute the maps of the pose constraint of a proxy, the translation blocks of the tangent map S and of the normal
    map N being the identity.

    Returns the rotation block Jl(phi) Jr(phi)^-1 of the tangent map, the rotation block Jl(phi) of the normal map, and
    the particular step d_p = (-c_t, -Jl(phi) c_w).
    """
    phi = constraint[3:6]
    left_jacobian = func_so3_left_jacobian(phi)
    tangent_rotation = left_jacobian @ func_so3_left_jacobian_inverse(-phi)
    particular = qd.Vector.zero(gs.qd_float, 6)
    particular[0:3] = -constraint[0:3]
    particular[3:6] = -(left_jacobian @ phi)
    return tangent_rotation, left_jacobian, particular


@qd.func
def func_fk_defect_prefix_cap(h0: float, h_slack: float, curvature: float, limit: float) -> float:
    """Compute the largest step in [0, 1] along which a proxy's surface mismatch with its link stays within `limit`.

    The mismatch along step alpha is bounded by h0 + (h_slack - h0) alpha + curvature alpha^2 / 2, where h0 is the
    starting mismatch and h_slack is the constraint slack (zero outside restoration). The positive root avoids
    cancellation for either sign of h_slack - h0.
    """
    delta = qd.max(0.0, limit - h0)
    b = h_slack - h0
    root = gs.qd_float(1.0)
    if curvature <= 0.0:
        if b > 0.0:
            root = delta / b
    else:
        sqrt_discriminant = qd.sqrt(qd.max(0.0, 2.0 * curvature * delta + b * b))
        if b >= 0.0:
            denominator = sqrt_discriminant + b
            if denominator > 0.0:
                root = 2.0 * delta / denominator
            else:
                root = 0.0
        else:
            root = (sqrt_discriminant - b) / curvature
    return qd.min(1.0, qd.max(root, 0.0))
