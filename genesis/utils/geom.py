import math
from typing import Literal, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

import numba as nb

import quadrants as qd

import genesis as gs
from genesis.typing import Vec3FType
from genesis.utils.cache import register_cache_clear
from genesis.utils.data import ENVS, Data, DataKind, Size, field


# The particles of the particle solvers, which every per-particle array spans
PARTICLES = Size("particles")
# The slots of a spatial hash grid (see SpatialHashGrid)
HASH_SLOTS = Size("hash_slots")
# The spans of consecutive slots, and the groups of consecutive spans, over which the slot starts of a spatial hash
# grid are summed in parallel
HASH_SPANS = Size("hash_spans")
HASH_GROUPS = Size("hash_groups")

# ------------------------------------------------------------------------------------
# ------------------------------------- Quadrants ----------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def qd_compare_sign(a, b):
    """
    Return 1 when both values are positive, -1 when both are negative, and 0 otherwise.
    """
    ret = 0
    if a > 0 and b > 0:
        ret = 1
    elif a < 0 and b < 0:
        ret = -1
    return ret


@qd.func
def qd_is_equal_vec(a, b, eps: float):
    """
    Return whether every component of two vectors agrees within the tolerance eps.
    """
    return (qd.abs(a - b) < eps).all()


@qd.func
def qd_i_cross_vec(vec):
    return qd.Vector([0.0, -vec[2], vec[1]], dt=gs.qd_float)


@qd.func
def qd_j_cross_vec(vec):
    return qd.Vector([vec[2], 0.0, -vec[0]], dt=gs.qd_float)


@qd.func
def qd_k_cross_vec(vec):
    return qd.Vector([-vec[1], vec[0], 0.0], dt=gs.qd_float)


@qd.func
def qd_vec_to_skew(vec):
    """Return the skew-symmetric matrix of a 3D vector, whose product with another vector is their cross product."""
    return qd.Matrix(
        [
            [0.0, -vec[2], vec[1]],
            [vec[2], 0.0, -vec[0]],
            [-vec[1], vec[0], 0.0],
        ],
        dt=gs.qd_float,
    )


@qd.func
def qd_append_rows_to_triangular(tri, rows):
    """Update an upper triangular factor R with nonnegative diagonal to factor R^T R + rows^T rows.

    Column i already vanishes below the diagonal of R. A Householder reflection of its diagonal entry and the appended
    column zeros the latter. Flip the resulting row of R to keep a positive pivot. A zero column requires no reflection.
    """
    DIM = qd.static(tri.n)
    result, rest = tri, rows
    for i in qd.static(range(DIM)):
        a = result[i, i]
        column = rest[:, i]
        norm = qd.sqrt(a**2 + column.norm_sqr())
        if not norm <= 0.0:
            result[i, i] = norm
            for j in qd.static(range(i + 1, DIM)):
                entry = result[i, j]
                top = (a * entry + column.dot(rest[:, j])) / norm
                rest[:, j] = rest[:, j] - column * ((top + entry) / (norm + a))
                result[i, j] = top
    return result


@qd.func
def qd_transform_by_quat_fast(v, quat):
    """
    Rotate a vector by a quaternion that is already normalized.

    Prefer this over the general form whenever the quaternion is known to be a unit one, for exactness rather than for
    speed: the general form divides by the squared norm, which is a no-op for a unit quaternion in exact arithmetic
    yet leaves a component that should be untouched a few units in the last place off, by an amount that depends on
    the rotation. A body resting flat on a plane then reports a height that varies with its orientation about the
    plane's normal, and the sign of that variation decides whether it is in contact at all. The two cross products
    here contribute exactly zero to a component the rotation preserves, so it comes back bit for bit.

    Assumptions:
    - quat must be normalized
    """
    q_w, q_x, q_y, q_z = quat
    u = qd.Vector([q_x, q_y, q_z])
    t = 2.0 * u.cross(v)
    return v + q_w * t + u.cross(t)


@qd.func
def qd_transform_by_trans_quat_fast(pos, trans, quat):
    """
    Place a point by a translation and a quaternion that is already normalized. See qd_transform_by_quat_fast.
    """
    return qd_transform_by_quat_fast(pos, quat) + trans


@qd.func
def qd_xyz_to_quat(xyz):
    """
    Convert intrinsic x-y-z Euler angles to quaternion.
    """
    ai, aj, ak = 0.5 * xyz[2], -0.5 * xyz[1], 0.5 * xyz[0]
    si, sj, sk = qd.sin(ai), qd.sin(aj), qd.sin(ak)
    ci, cj, ck = qd.cos(ai), qd.cos(aj), qd.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    quat = qd.Vector(
        [
            +cj * cc + sj * ss,
            +cj * cs - sj * sc,
            -cj * ss - sj * cc,
            +cj * sc - sj * cs,
        ],
        dt=gs.qd_float,
    )
    return quat


@qd.func
def qd_svd(A: qd.types.matrix(3, 3)):
    """Decompose a 3x3 matrix into U S V^T to the rounding of the simulation precision.

    U and V are proper rotations and S is diagonal, its last entry negative where the determinant of the matrix is, as
    for 'qd.svd'.
    """
    U, S, V = qd.svd(A)
    # FIXME: quadrants#1065 - 'qd.svd' stops at an error near 2e-10 in double precision, which three sweeps of two-sided
    # Jacobi rotations over the nearly diagonal U^T A V bring down to the rounding, nearly repeated singular values
    # included, for nine 2x2 decompositions.
    if qd.static(qd.lang.impl.get_runtime().default_fp == qd.f64):
        B = U.transpose() @ A @ V
        for _ in qd.static(range(3)):
            for p, q in qd.static(((0, 1), (0, 2), (1, 2))):
                # The block of rows and columns p and q is R(phi) diag(s_p, s_q) R(theta) in closed form, R(.) being the
                # planar rotation by an angle and s_p, s_q signed
                e = 0.5 * (B[p, p] + B[q, q])
                f = 0.5 * (B[p, p] - B[q, q])
                g = 0.5 * (B[q, p] + B[p, q])
                h = 0.5 * (B[q, p] - B[p, q])
                angle_f = qd.atan2(g, f)
                angle_e = qd.atan2(h, e)
                phi = 0.5 * (angle_e + angle_f)
                theta = 0.5 * (angle_e - angle_f)
                L = qd.Matrix.identity(gs.qd_float, 3)
                L[p, p], L[p, q], L[q, p], L[q, q] = qd.cos(phi), -qd.sin(phi), qd.sin(phi), qd.cos(phi)
                R = qd.Matrix.identity(gs.qd_float, 3)
                R[p, p], R[p, q], R[q, p], R[q, q] = qd.cos(theta), qd.sin(theta), -qd.sin(theta), qd.cos(theta)
                B = L.transpose() @ B @ R
                U = U @ L
                V = V @ R
        S = qd.Matrix([[B[0, 0], 0.0, 0.0], [0.0, B[1, 1], 0.0], [0.0, 0.0, B[2, 2]]], dt=gs.qd_float)
    return U, S, V


@qd.func
def _qd_jacobi_apply_row(k, p, q, c: float, s: float, B, Q):
    if k != p and k != q:
        b_kp = B[k, p]
        b_kq = B[k, q]
        rot_kp = c * b_kp - s * b_kq
        rot_kq = s * b_kp + c * b_kq
        B[k, p] = rot_kp
        B[p, k] = rot_kp
        B[k, q] = rot_kq
        B[q, k] = rot_kq
    q_kp = Q[k, p]
    q_kq = Q[k, q]
    Q[k, p] = c * q_kp - s * q_kq
    Q[k, q] = s * q_kp + c * q_kq
    return B, Q


@qd.func
def _qd_jacobi_rotate(p, q, B, Q, tiny: qd.template(), unroll: qd.template()):
    N = qd.static(B.n)
    b_pq = B[p, q]
    if qd.abs(b_pq) > tiny:
        tau = (B[q, q] - B[p, p]) / (2.0 * b_pq)
        t = 1.0 / (qd.abs(tau) + qd.sqrt(1.0 + tau**2))
        if tau < 0.0:
            t = -t
        c = 1.0 / qd.sqrt(1.0 + t**2)
        s = t * c
        B[p, p] = B[p, p] - t * b_pq
        B[q, q] = B[q, q] + t * b_pq
        B[p, q] = 0.0
        B[q, p] = 0.0
        if qd.static(unroll):
            for k in qd.static(range(N)):
                B, Q = _qd_jacobi_apply_row(k, p, q, c, s, B, Q)
        else:
            for k in range(N):
                B, Q = _qd_jacobi_apply_row(k, p, q, c, s, B, Q)
    return B, Q


@qd.func
def qd_symmetric_eigen(A, tolerance: float, max_sweeps: int):
    """Decompose a symmetric matrix into Q diag(eigenvalues) Q^T by cyclic Jacobi rotations.

    The sweeps stop once the off-diagonal entries have a Frobenius norm below 'tolerance' times the one of the matrix,
    or after 'max_sweeps' sweeps. A rotation is skipped where its off-diagonal entry is at most the smallest normal
    float of the simulation precision, so that rows and columns of zeros padding a smaller matrix cost no work and never
    divide by zero. Returns the eigenvalues, in no particular order, and the orthonormal eigenvectors as the columns of
    a matrix.
    """
    N = qd.static(A.n)
    is_unrolled = qd.static(N <= 4)
    TINY = qd.static(1e-37 if qd.lang.impl.get_runtime().default_fp == qd.f32 else 1e-300)
    B = A
    Q = qd.Matrix.identity(gs.qd_float, N)
    frobenius_sq = (A * A).sum()
    converged = False
    for _ in range(max_sweeps):
        if not converged:
            # Sum upper-triangle off-diagonal entries alone, since total minus diagonal cancels to rounding noise
            off_sq = gs.qd_float(0.0)
            if qd.static(is_unrolled):
                for p in qd.static(range(N - 1)):
                    for q in qd.static(range(p + 1, N)):
                        off_sq = off_sq + B[p, q] ** 2
            else:
                for p in range(N - 1):
                    for q in range(p + 1, N):
                        off_sq = off_sq + B[p, q] ** 2
            if 2.0 * off_sq <= tolerance**2 * frobenius_sq:
                converged = True
            elif qd.static(is_unrolled):
                for p in qd.static(range(N - 1)):
                    for q in qd.static(range(p + 1, N)):
                        B, Q = _qd_jacobi_rotate(p, q, B, Q, TINY, unroll=True)
            else:
                for p in range(N - 1):
                    for q in range(p + 1, N):
                        B, Q = _qd_jacobi_rotate(p, q, B, Q, TINY, unroll=False)
    eigenvalues = qd.Vector.zero(gs.qd_float, N)
    for i in qd.static(range(N)):
        eigenvalues[i] = B[i, i]
    return eigenvalues, Q


@qd.func
def qd_project_psd(A, max_rank: qd.template(), rank_tolerance: float, tolerance: float, max_sweeps: int):
    """Project a symmetric matrix onto the positive semi-definite (PSD) cone by clamping negative eigenvalues to zero.

    A matrix of rank at most 'max_rank' is first written as V T V^T, V an orthonormal basis of its range built from its
    columns by Gram-Schmidt, so that only the small matrix T gets decomposed, and the projection is rebuilt from the
    positive eigenpairs of T alone. Columns whose part outside the basis is below 'rank_tolerance' times the Frobenius
    norm of the matrix add no direction. A matrix of higher rank is decomposed whole, and returned untouched if already
    PSD. 'tolerance' and 'max_sweeps' are those of qd_symmetric_eigen. Returns the projected matrix, exactly symmetric.
    """
    N = qd.static(A.n)
    is_unrolled = qd.static(N <= 4)
    projected = qd.Matrix.zero(gs.qd_float, N, N)
    is_full_decomp_needed = True
    if qd.static(max_rank < N):
        frobenius = qd.sqrt((A * A).sum())
        basis = qd.Matrix.zero(gs.qd_float, N, max_rank)
        rank = 0
        is_low_rank = True
        for j in range(N):
            column = A[:, j]
            # Classical Gram-Schmidt alone loses orthogonality in floating point, hence a second pass
            for _ in qd.static(range(2)):
                for i_col in range(rank):
                    axis = basis[:, i_col]
                    column = column - axis.dot(column) * axis
            column_norm = column.norm()
            if column_norm > rank_tolerance * frobenius:
                if rank < max_rank:
                    basis[:, rank] = column * (1.0 / column_norm)
                    rank = rank + 1
                else:
                    is_low_rank = False

        if is_low_rank:
            is_full_decomp_needed = False
            # Padded with zeros beyond the rank, which the rotations of the decomposition skip
            reduced = qd.Matrix.zero(gs.qd_float, max_rank, max_rank)
            for j in range(rank):
                image = A @ basis[:, j]
                reduced[:, j] = basis.transpose() @ image
            eigenvalues, eigenvectors = qd_symmetric_eigen(reduced, tolerance, max_sweeps)
            for i_eig in range(rank):
                if eigenvalues[i_eig] > 0.0:
                    axis = basis @ eigenvectors[:, i_eig]
                    projected = projected + eigenvalues[i_eig] * axis.outer_product(axis)

    if is_full_decomp_needed:
        # Overflow-free LDL^T fast path certifies strict SPD for small matrices without running Jacobi sweeps
        is_spd = False
        if qd.static(N == 2):
            d0 = A[0, 0]
            if d0 > 0.0:
                a01 = A[0, 1]
                is_spd = A[1, 1] - (a01 / d0) * a01 > 0.0
        elif qd.static(N == 3):
            d0 = A[0, 0]
            if d0 > 0.0:
                a01 = A[0, 1]
                a02 = A[0, 2]
                l10 = a01 / d0
                l20 = a02 / d0
                d1 = A[1, 1] - l10 * a01
                if d1 > 0.0:
                    u21 = A[1, 2] - l20 * a01
                    d2 = A[2, 2] - l20 * a02 - (u21 / d1) * u21
                    is_spd = d2 > 0.0

        if is_spd:
            projected = A
        else:
            eigenvalues, eigenvectors = qd_symmetric_eigen(A, tolerance, max_sweeps)
            if eigenvalues.min() >= 0.0:
                projected = A
            elif qd.static(is_unrolled):
                for i_eig in qd.static(range(N)):
                    if eigenvalues[i_eig] > 0.0:
                        axis = eigenvectors[:, i_eig]
                        projected = projected + eigenvalues[i_eig] * axis.outer_product(axis)
            else:
                for i_eig in range(N):
                    if eigenvalues[i_eig] > 0.0:
                        axis = eigenvectors[:, i_eig]
                        projected = projected + eigenvalues[i_eig] * axis.outer_product(axis)
    return 0.5 * (projected + projected.transpose())


@qd.func
def qd_vec_product(v: qd.types.vector(3)):
    """Return the product of the three components of a vector."""
    return v[0] * v[1] * v[2]


@qd.func
def qd_vec_cofactor(v: qd.types.vector(3)):
    """Return the product of the other two components for each component of a 3-vector (gradient of `qd_vec_product`)."""
    return qd.Vector([v[1] * v[2], v[0] * v[2], v[0] * v[1]], dt=gs.qd_float)


@qd.func
def qd_vec_cofactor_jacobian(v: qd.types.vector(3)):
    """Return the Jacobian of `qd_vec_cofactor`, the third component off the diagonal and zero on it."""
    return qd.Matrix(
        [
            [0.0, v[2], v[1]],
            [v[2], 0.0, v[0]],
            [v[1], v[0], 0.0],
        ],
        dt=gs.qd_float,
    )


@qd.func
def qd_spatial_point_stiffness(hessian: qd.types.matrix(3, 3), r: qd.types.vector(3)):
    """Return the 6 x 6 spatial stiffness T H T^T of a symmetric 3 x 3 point stiffness H at arm r, with T = [I; [r]x]."""
    r_skew = qd_vec_to_skew(r)
    r_skew_H = r_skew @ hessian
    stiffness = qd.Matrix.zero(gs.qd_float, 6, 6)
    stiffness[:3, :3] = hessian
    stiffness[:3, 3:] = r_skew_H.transpose()
    stiffness[3:, :3] = r_skew_H
    stiffness[3:, 3:] = r_skew_H @ r_skew.transpose()
    return stiffness


@qd.func
def qd_invert_equilibrated_block(block: qd.types.matrix(3, 3), eps: float):
    """Return the equilibrated 3 x 3 block-Jacobi inverse of a diagonal Hessian block."""
    diagonal = qd.Vector([block[0, 0], block[1, 1], block[2, 2]], dt=gs.qd_float)
    scale = qd.select(diagonal > 0.0, 1.0 / qd.sqrt(qd.select(diagonal > 0.0, diagonal, 1.0)), 1.0)
    scaling = scale.outer_product(scale)
    inverse = qd.Matrix.identity(gs.qd_float, 3)
    scaled_block = block * scaling
    is_spd = (
        scaled_block[0, 0] > 0.0
        and scaled_block[0, 0] * scaled_block[1, 1] - scaled_block[0, 1] ** 2 > eps
        and scaled_block.determinant() > eps
    )
    if is_spd:
        inverse = scaled_block.inverse()
    return inverse * scaling


@qd.func
def qd_R_to_xyz(R, eps):
    """
    Convert a rotation matrix into intrinsic x-y-z Euler angles.
    """
    xyz = qd.Vector.zero(gs.qd_float, 3)

    cy = R[1:, 2].norm()
    xyz[1] = -qd.atan2(-R[0, 2], cy)
    if cy > eps:
        xyz[0] = -qd.atan2(R[1, 2], R[2, 2])
        xyz[2] = -qd.atan2(R[0, 1], R[0, 0])
    else:
        xyz[0] = 0.0
        xyz[2] = -qd.atan2(-R[1, 0], R[1, 1])
    return xyz


@qd.func
def qd_half_angle_terms(thetasq):
    """Compute cos(theta / 2), sin(theta / 2) / theta and its derivative with respect to theta divided by theta.

    The angle theta enters through its square. Below theta = 2, the three terms are evaluated by their Taylor series,
    which stay accurate and smooth down to theta = 0, where the ratio of an approximate sine (fast math on GPU) to the
    angle loses all relative accuracy and the closed form of the derivative cancels catastrophically.
    """
    cos_half = 0.0
    sinc_half = 0.0
    sinc_half_deriv = 0.0
    u = 0.25 * thetasq
    if u < 1.0:
        # Taylor coefficients in u = theta^2 / 4 of cos(theta / 2), of sin(theta / 2) / (theta / 2) and of its derivative
        # with respect to u, highest order first for Horner's rule. The truncation error stays below the double precision
        # up to u = 1.
        for coef in qd.static(tuple([(-1) ** n / math.factorial(2 * n) for n in range(8, -1, -1)])):
            cos_half = cos_half * u + coef
        for coef in qd.static(tuple([(-1) ** n / math.factorial(2 * n + 1) for n in range(8, -1, -1)])):
            sinc_half = sinc_half * u + coef
        for coef in qd.static(tuple([(-1) ** n * n / math.factorial(2 * n + 1) for n in range(9, 0, -1)])):
            sinc_half_deriv = sinc_half_deriv * u + coef
        sinc_half = 0.5 * sinc_half
        sinc_half_deriv = 0.25 * sinc_half_deriv
    else:
        theta = qd.sqrt(thetasq)
        cos_half = qd.cos(0.5 * theta)
        sinc_half = qd.sin(0.5 * theta) / theta
        sinc_half_deriv = (0.5 * cos_half - sinc_half) / thetasq
    return cos_half, sinc_half, sinc_half_deriv


@qd.func
def qd_rotvec_to_quat(rotvec):
    cos_half, sinc_half, _ = qd_half_angle_terms(rotvec.norm_sqr())
    xyz = sinc_half * rotvec
    quat = qd.Vector([cos_half, xyz[0], xyz[1], xyz[2]], dt=gs.qd_float)
    # First order quaternion normalization is accurate enough yet necessary
    return quat * (0.5 * (3.0 - quat.norm_sqr()))


@qd.func
def qd_rotvec_to_R(rotvec):
    """Convert a rotation vector to a rotation matrix by Rodrigues' formula R = I + a K + b K^2.

    K is the cross-product matrix of the rotation vector, a = sin(theta) / theta and b = (1 - cos(theta)) / theta^2,
    which the half-angle terms give as 2 sin(theta / 2) cos(theta / 2) / theta and 2 (sin(theta / 2) / theta)^2.
    """
    cos_half, sinc_half, _ = qd_half_angle_terms(rotvec.norm_sqr())
    K = qd_vec_to_skew(rotvec)
    return qd.Matrix.identity(gs.qd_float, 3) + 2.0 * sinc_half * cos_half * K + 2.0 * sinc_half**2 * K @ K


@qd.func
def qd_rotvec_to_quat_grad_rotvec(rotvec, out_grad):
    """Compute the adjoint of qd_rotvec_to_quat with respect to the rotation vector, given the quaternion gradient.

    The first-order renormalization of the forward leaves its derivative unchanged, since the quaternion it receives is
    of unit norm. With theta the norm of the rotation vector and sinc = sin(theta / 2) / theta, per component i:
        d(quat[0])/d(rotvec[i])   = -0.5 * sinc * rotvec[i]
        d(quat[1+j])/d(rotvec[i]) = delta(i, j) * sinc + rotvec[j] * (d(sinc)/d(theta) / theta) * rotvec[i]
    """
    _, sinc_half, sinc_half_deriv = qd_half_angle_terms(rotvec.norm_sqr())
    out_grad_vec = gs.qd_vec3(out_grad[1], out_grad[2], out_grad[3])
    coeff = -0.5 * sinc_half * out_grad[0] + sinc_half_deriv * out_grad_vec.dot(rotvec)
    return coeff * rotvec + sinc_half * out_grad_vec


@qd.func
def qd_quat_to_R(quat, eps):
    """
    Converts quaternion to 3x3 rotation matrix.
    """
    R = qd.Matrix.identity(gs.qd_float, 3)

    d = quat.norm_sqr()
    if d > eps:
        s = 2.0 / d
        w, x, y, z = quat
        xs, ys, zs = x * s, y * s, z * s
        wx, wy, wz = w * xs, w * ys, w * zs
        xx, xy, xz = x * xs, x * ys, x * zs
        yy, yz, zz = y * ys, y * zs, z * zs

        R = qd.Matrix(
            [
                [1.0 - (yy + zz), xy - wz, xz + wy],
                [xy + wz, 1.0 - (xx + zz), yz - wx],
                [xz - wy, yz + wx, 1.0 - (xx + yy)],
            ],
            dt=gs.qd_float,
        )

    return R


@qd.func
def qd_R_to_quat(R: qd.types.matrix(3, 3)):
    """Convert a 3x3 rotation matrix to a unit quaternion, using its largest diagonal combination for accuracy."""
    t = gs.qd_float(0.0)
    quat = qd.Vector.zero(gs.qd_float, 4)
    if R[2, 2] < 0.0:
        if R[0, 0] > R[1, 1]:
            t = 1.0 + R[0, 0] - R[1, 1] - R[2, 2]
            quat = qd.Vector([R[2, 1] - R[1, 2], t, R[1, 0] + R[0, 1], R[0, 2] + R[2, 0]], dt=gs.qd_float)
        else:
            t = 1.0 - R[0, 0] + R[1, 1] - R[2, 2]
            quat = qd.Vector([R[0, 2] - R[2, 0], R[1, 0] + R[0, 1], t, R[2, 1] + R[1, 2]], dt=gs.qd_float)
    else:
        if R[0, 0] < -R[1, 1]:
            t = 1.0 - R[0, 0] - R[1, 1] + R[2, 2]
            quat = qd.Vector([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[2, 1] + R[1, 2], t], dt=gs.qd_float)
        else:
            t = 1.0 + R[0, 0] + R[1, 1] + R[2, 2]
            quat = qd.Vector([t, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dt=gs.qd_float)
    return quat / (2.0 * qd.sqrt(t))


@qd.func
def qd_quat_to_xyz(quat, eps):
    """
    Convert a quaternion into intrinsic x-y-z Euler angles.
    """
    roll = gs.qd_float(0.0)
    pitch = gs.qd_float(0.0)
    yaw = gs.qd_float(0.0)

    quat_norm_sqr = quat.norm_sqr()
    if quat_norm_sqr > eps:
        s = 2.0 / quat_norm_sqr
        q_w, q_x, q_y, q_z = quat
        q_xs, q_ys, q_zs = q_x * s, q_y * s, q_z * s
        q_wx, q_wy, q_wz = q_w * q_xs, q_w * q_ys, q_w * q_zs
        q_xx, q_xy, q_xz = q_x * q_xs, q_x * q_ys, q_x * q_zs
        q_yy, q_yz, q_zz = q_y * q_ys, q_y * q_zs, q_z * q_zs

        sinycosp = q_wz - q_xy
        cosycosp = 1.0 - (q_yy + q_zz)
        cosp = qd.sqrt(cosycosp**2 + sinycosp**2)

        pitch = qd.atan2(q_xz + q_wy, cosp)
        if cosp > eps:
            roll = qd.atan2(q_wx - q_yz, 1.0 - (q_xx + q_yy))
            yaw = qd.atan2(sinycosp, cosycosp)
        else:
            yaw = qd.atan2(q_wz + q_xy, 1.0 - (q_xx + q_zz))

    return qd.Vector([roll, pitch, yaw], dt=gs.qd_float)


@qd.func
def qd_quat_to_xyz_grad_quat(quat, eps, out_grad):
    """Adjoint of qd_quat_to_xyz(quat, eps) with respect to quat, given the upstream Euler-angle gradient.

    Mirrors the forward branch structure: each angle is an atan2 of quadratic forms u = s * P(quat) with
    s = 2 / |quat|^2, so du/dq = s * (dP/dq - 2 P q / |quat|^2) and datan2(y, x) = (x dy - y dx) / (x^2 + y^2).
    The gradient is zero in the degenerate |quat|^2 <= eps branch (constant forward), and the roll / yaw terms
    switch to the gimbal-lock forms when cosp <= eps, matching the forward exactly.
    """
    g_quat = qd.Vector.zero(gs.qd_float, 4)
    quat_norm_sqr = quat.norm_sqr()
    if quat_norm_sqr > eps:
        s = 2.0 / quat_norm_sqr
        q_w, q_x, q_y, q_z = quat

        # u = s * P with dP/dq per quadratic form; du/dq folds the ds/dq = -2 s q / |quat|^2 term
        p_siny = q_w * q_z - q_x * q_y
        p_cosy = q_y**2 + q_z**2
        p_pitch = q_x * q_z + q_w * q_y
        p_roll_num = q_w * q_x - q_y * q_z
        p_roll_den = q_x**2 + q_y**2
        p_gimbal_num = q_w * q_z + q_x * q_y
        p_gimbal_den = q_x**2 + q_z**2
        u_siny = s * p_siny
        u_cosy = 1.0 - s * p_cosy
        u_pitch = s * p_pitch
        u_roll_num = s * p_roll_num
        u_roll_den = 1.0 - s * p_roll_den
        cosp = qd.sqrt(u_cosy**2 + u_siny**2)

        g_roll = out_grad[0]
        g_pitch = out_grad[1]
        g_yaw = out_grad[2]

        # pitch = atan2(u_pitch, cosp) with cosp = |(u_siny, u_cosy)|
        denom_pitch = u_pitch**2 + cosp**2
        g_u_pitch = g_pitch * cosp / denom_pitch
        g_cosp = -g_pitch * u_pitch / denom_pitch
        g_u_siny = gs.qd_float(0.0)
        g_u_cosy = gs.qd_float(0.0)
        if cosp > eps:
            g_u_siny = g_cosp * u_siny / cosp
            g_u_cosy = g_cosp * u_cosy / cosp

        g_u_roll_num = gs.qd_float(0.0)
        g_u_roll_den = gs.qd_float(0.0)
        g_u_gimbal_num = gs.qd_float(0.0)
        g_u_gimbal_den = gs.qd_float(0.0)
        if cosp > eps:
            # roll = atan2(u_roll_num, u_roll_den); yaw = atan2(u_siny, u_cosy)
            denom_roll = u_roll_num**2 + u_roll_den**2
            g_u_roll_num = g_roll * u_roll_den / denom_roll
            g_u_roll_den = -g_roll * u_roll_num / denom_roll
            denom_yaw = u_siny**2 + u_cosy**2
            g_u_siny = g_u_siny + g_yaw * u_cosy / denom_yaw
            g_u_cosy = g_u_cosy - g_yaw * u_siny / denom_yaw
        else:
            # Gimbal lock: roll = 0 and yaw = atan2(s * (wz + xy), 1 - s * (xx + zz))
            u_gimbal_num = s * p_gimbal_num
            u_gimbal_den = 1.0 - s * p_gimbal_den
            denom_gimbal = u_gimbal_num**2 + u_gimbal_den**2
            g_u_gimbal_num = g_yaw * u_gimbal_den / denom_gimbal
            g_u_gimbal_den = -g_yaw * u_gimbal_num / denom_gimbal

        # Fold each u = s * P (or 1 - s * P) back to quat: du/dq_k = +-s * (dP/dq_k - 2 P q_k / |quat|^2)
        d_p_siny = qd.Vector([q_z, -q_y, -q_x, q_w], dt=gs.qd_float)
        d_p_cosy = qd.Vector([0.0, 0.0, 2.0 * q_y, 2.0 * q_z], dt=gs.qd_float)
        d_p_pitch = qd.Vector([q_y, q_z, q_w, q_x], dt=gs.qd_float)
        d_p_roll_num = qd.Vector([q_x, q_w, -q_z, -q_y], dt=gs.qd_float)
        d_p_roll_den = qd.Vector([0.0, 2.0 * q_x, 2.0 * q_y, 0.0], dt=gs.qd_float)
        d_p_gimbal_num = qd.Vector([q_z, q_y, q_x, q_w], dt=gs.qd_float)
        d_p_gimbal_den = qd.Vector([0.0, 2.0 * q_x, 0.0, 2.0 * q_z], dt=gs.qd_float)
        for j in qd.static(range(4)):
            q_j = quat[j]
            g_quat[j] = (
                g_u_siny * s * (d_p_siny[j] - p_siny * s * q_j)
                - g_u_cosy * s * (d_p_cosy[j] - p_cosy * s * q_j)
                + g_u_pitch * s * (d_p_pitch[j] - p_pitch * s * q_j)
                + g_u_roll_num * s * (d_p_roll_num[j] - p_roll_num * s * q_j)
                - g_u_roll_den * s * (d_p_roll_den[j] - p_roll_den * s * q_j)
                + g_u_gimbal_num * s * (d_p_gimbal_num[j] - p_gimbal_num * s * q_j)
                - g_u_gimbal_den * s * (d_p_gimbal_den[j] - p_gimbal_den * s * q_j)
            )
    return g_quat


@qd.func
def qd_quat_to_rotvec(quat):
    """Convert a quaternion to the rotation vector of its rotation, of angle at most pi.

    Close to the identity, the ratio of the angle to the norm of the imaginary part is evaluated by the Taylor series of
    atan(y) / y in the ratio y of the norm of the imaginary part to the real part, which stays accurate and smooth down
    to the identity.
    """
    q_w = quat[0]
    q_vec = gs.qd_vec3(quat[1], quat[2], quat[3])
    s_sq = q_vec.norm_sqr()
    w_sq = q_w**2
    inv_sinc = 0.0
    if s_sq < 1e-2 * w_sq:
        ratio_sq = s_sq / w_sq
        # Taylor coefficients of atan(y) / y in y^2, highest order first, whose truncation error stays below the double
        # precision up to y^2 = 1e-2
        for coef in qd.static(tuple([(-1) ** n / (2 * n + 1) for n in range(7, -1, -1)])):
            inv_sinc = inv_sinc * ratio_sq + coef
        inv_sinc = 2.0 / qd.abs(q_w) * inv_sinc
    else:
        s = qd.sqrt(s_sq)
        inv_sinc = 2.0 * qd.atan2(s, qd.abs(q_w)) / s
    return (-1.0 if q_w < 0.0 else 1.0) * inv_sinc * q_vec


@qd.func
def qd_trans_quat_to_T(trans, quat, eps):
    T = qd.Matrix.identity(gs.qd_float, 4)
    T[:3, :3] = qd_quat_to_R(quat, eps)
    T[:3, 3] = trans
    return T


@qd.func
def qd_inv_quat(quat):
    return qd.Vector([quat[0], -quat[1], -quat[2], -quat[3]], dt=gs.qd_float)


@qd.func
def qd_quat_mul_axis(q, axis):
    return qd.Vector(
        [
            -q[1] * axis[0] - q[2] * axis[1] - q[3] * axis[2],
            +q[0] * axis[0] + q[2] * axis[2] - q[3] * axis[1],
            +q[0] * axis[1] + q[3] * axis[0] - q[1] * axis[2],
            +q[0] * axis[2] + q[1] * axis[1] - q[2] * axis[0],
        ]
    )


@qd.func
def qd_quat_mul(u, v):
    vu = u.outer_product(v)
    w = vu[0, 0] - vu[1, 1] - vu[2, 2] - vu[3, 3]
    x = vu[0, 1] + vu[1, 0] + vu[2, 3] - vu[3, 2]
    y = vu[0, 2] - vu[1, 3] + vu[2, 0] + vu[3, 1]
    z = vu[0, 3] + vu[1, 2] - vu[2, 1] + vu[3, 0]
    return qd.Vector([w, x, y, z], dt=gs.qd_float)


@qd.func
def qd_quat_mul_grad_lhs(u, v, out_grad):
    """Adjoint of qd_quat_mul(u, v) with respect to u, given the upstream gradient of its output."""
    return qd.Vector(
        [
            out_grad.dot(v),
            -out_grad[0] * v[1] + out_grad[1] * v[0] - out_grad[2] * v[3] + out_grad[3] * v[2],
            -out_grad[0] * v[2] + out_grad[1] * v[3] + out_grad[2] * v[0] - out_grad[3] * v[1],
            -out_grad[0] * v[3] - out_grad[1] * v[2] + out_grad[2] * v[1] + out_grad[3] * v[0],
        ],
        dt=gs.qd_float,
    )


@qd.func
def qd_quat_mul_grad_rhs(u, v, out_grad):
    """Adjoint of qd_quat_mul(u, v) with respect to v, given the upstream gradient of its output."""
    return qd.Vector(
        [
            out_grad.dot(u),
            -out_grad[0] * u[1] + out_grad[1] * u[0] + out_grad[2] * u[3] - out_grad[3] * u[2],
            -out_grad[0] * u[2] - out_grad[1] * u[3] + out_grad[2] * u[0] + out_grad[3] * u[1],
            -out_grad[0] * u[3] + out_grad[1] * u[2] - out_grad[2] * u[1] + out_grad[3] * u[0],
        ],
        dt=gs.qd_float,
    )


@qd.func
def qd_normalize_grad(v, out_grad, eps):
    """Adjoint of 'qd_normalize(v, eps)' with respect to 'v', given the upstream gradient of its output.

    The output stays on the unit sphere whatever the length of 'v' past 'eps', so the gradient loses its component along
    'v' and scales with the inverse of its length.
    """
    v_norm = qd.max(v.norm(), eps)
    v_hat = v / v_norm
    return (out_grad - v_hat * v_hat.dot(out_grad)) / v_norm


@qd.func
def qd_transform_quat_by_quat(v, u):
    """Transforms quat_v by quat_u.

    This is equivalent to quatmul(quat_u, quat_v) or R_u @ R_v
    """
    vec = qd_quat_mul(u, v)
    return vec.normalized()


@qd.func
def qd_transform_by_quat(v, quat):
    q_w, q_x, q_y, q_z = quat
    q_xx, q_xy, q_xz, q_wx = q_x**2, q_x * q_y, q_x * q_z, q_x * q_w
    q_yy, q_yz, q_wy = q_y**2, q_y * q_z, q_y * q_w
    q_zz, q_wz = q_z**2, q_z * q_w
    q_ww = q_w**2

    return qd.Vector(
        [
            v.x * (q_xx + q_ww - q_yy - q_zz) + v.y * (2.0 * q_xy - 2.0 * q_wz) + v.z * (2.0 * q_xz + 2.0 * q_wy),
            v.x * (2.0 * q_wz + 2.0 * q_xy) + v.y * (q_ww - q_xx + q_yy - q_zz) + v.z * (-2.0 * q_wx + 2.0 * q_yz),
            v.x * (-2.0 * q_wy + 2.0 * q_xz) + v.y * (2.0 * q_wx + 2.0 * q_yz) + v.z * (q_ww - q_xx - q_yy + q_zz),
        ],
        dt=gs.qd_float,
    ) / (q_ww + q_xx + q_yy + q_zz)


@qd.func
def qd_transform_by_quat_grad_quat(v, quat, out_grad):
    """Adjoint of qd_transform_by_quat(v, quat) with respect to quat, with v held constant.

    The forward is num(q) / |q|^2 where num is the quaternion sandwich q v q*. The full derivative applies the
    quotient rule: d(num/D) = dnum/D - num * dD/D^2 with D = |q|^2 and dD/dq = 2 q. Keeping only the numerator term
    (dnum) is correct only when q is a fixed unit quaternion; it is wrong whenever q is an optimization variable,
    even at unit length (the radial dD term is nonzero), so the denominator term must be included.
    """
    q_w, q_x, q_y, q_z = quat
    v_x, v_y, v_z = v

    d_out0_d_quat = 2.0 * qd.Vector(
        [
            q_w * v_x - q_z * v_y + q_y * v_z,
            q_x * v_x + q_y * v_y + q_z * v_z,
            -q_y * v_x + q_x * v_y + q_w * v_z,
            -q_z * v_x - q_w * v_y + q_x * v_z,
        ],
        dt=gs.qd_float,
    )
    d_out1_d_quat = 2.0 * qd.Vector(
        [
            q_z * v_x + q_w * v_y - q_x * v_z,
            q_y * v_x - q_x * v_y - q_w * v_z,
            q_x * v_x + q_y * v_y + q_z * v_z,
            q_w * v_x - q_z * v_y + q_y * v_z,
        ],
        dt=gs.qd_float,
    )
    d_out2_d_quat = 2.0 * qd.Vector(
        [
            -q_y * v_x + q_x * v_y + q_w * v_z,
            q_z * v_x + q_w * v_y - q_x * v_z,
            -q_w * v_x + q_z * v_y - q_y * v_z,
            q_x * v_x + q_y * v_y + q_z * v_z,
        ],
        dt=gs.qd_float,
    )
    d_num_d_quat = out_grad[0] * d_out0_d_quat + out_grad[1] * d_out1_d_quat + out_grad[2] * d_out2_d_quat

    # Quotient-rule denominator term: out = num / D with D = |q|^2, so d(out)/dq = dnum/dq / D - out * (2 q) / D.
    D = quat.norm_sqr()
    out = qd_transform_by_quat(v, quat)
    return d_num_d_quat / D - (2.0 / D) * out_grad.dot(out) * quat


@qd.func
def qd_inv_transform_by_quat(v, quat):
    return qd_transform_by_quat(v, qd_inv_quat(quat))


@qd.func
def qd_transform_by_T(pos, T):
    return T[:3, :3] @ pos + T[:3, 3]


@qd.func
def qd_inv_transform_by_T(pos, T):
    return T[:3, :3].transpose() @ (pos - T[:3, 3])


@qd.func
def qd_transform_by_trans_quat(pos, trans, quat):
    return qd_transform_by_quat(pos, quat) + trans


@qd.func
def qd_inv_transform_by_trans_quat(pos, trans, quat):
    return qd_transform_by_quat(pos - trans, qd_inv_quat(quat))


@qd.func
def qd_transform_aabb(
    aabb_min: qd.types.vector(3), aabb_max: qd.types.vector(3), trans: qd.types.vector(3), quat: qd.types.vector(4)
):
    """Return the box of a box transformed by a translation and a rotation, the box of its 8 transformed corners."""
    out_min = qd.Vector([qd.math.inf, qd.math.inf, qd.math.inf], dt=gs.qd_float)
    out_max = -out_min
    for i_corner in qd.static(range(8)):
        corner = qd.Vector([aabb_max[j] if (i_corner >> j) & 1 else aabb_min[j] for j in qd.static(range(3))])
        x = qd_transform_by_trans_quat(corner, trans, quat)
        out_min = qd.min(out_min, x)
        out_max = qd.max(out_max, x)
    return out_min, out_max


@qd.func
def qd_transform_motion_by_trans_quat(m_ang, m_vel, trans, quat):
    quat_inv = qd_inv_quat(quat)
    ang = qd_transform_by_quat(m_ang, quat_inv)
    vel = qd_transform_by_quat(m_vel - trans.cross(m_ang), quat_inv)
    return ang, vel


@qd.func
def qd_inv_transform_motion_by_trans_quat(m_ang, m_vel, trans, quat):
    ang = qd_transform_by_quat(m_ang, quat)
    vel = qd_transform_by_quat(m_vel, quat) + trans.cross(ang)
    return ang, vel


@qd.func
def qd_transform_pos_quat_by_trans_quat(pos, quat, t_trans, t_quat):
    new_pos = t_trans + qd_transform_by_quat(pos, t_quat)
    new_quat = qd_transform_quat_by_quat(quat, t_quat)
    return new_pos, new_quat


@qd.func
def qd_transform_pos_quat_by_trans_quat_grad_t_quat(
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    t_quat: qd.types.vector(4),
    pos_grad: qd.types.vector(3),
    quat_grad: qd.types.vector(4),
    eps: float,
):
    """Gradient of qd_transform_pos_quat_by_trans_quat with respect to the parent rotation t_quat.

    Both the rotated offset and the normalized quaternion product depend on the parent rotation.
    """
    raw_grad = qd_normalize_grad(qd_quat_mul(t_quat, quat), quat_grad, eps)
    return qd_transform_by_quat_grad_quat(pos, t_quat, pos_grad) + qd_quat_mul_grad_lhs(t_quat, quat, raw_grad)


@qd.func
def qd_transform_inertia_by_trans_quat(inertia, mass, trans, quat, eps):
    x, y, z = trans.x, trans.y, trans.z
    xx, xy, xz, yy, yz, zz = x**2, x * y, x * z, y**2, y * z, z**2
    hhT = qd.Matrix(
        [
            [yy + zz, -xy, -xz],
            [-xy, xx + zz, -yz],
            [-xz, -yz, xx + yy],
        ]
    )

    R = qd_quat_to_R(quat, eps)
    inertia_transformed = R @ inertia @ R.transpose() + hhT * mass
    mass_trans = trans * mass

    return inertia_transformed, mass_trans, mass


@qd.func
def qd_atan2_fast(y, x):
    """Compute the four-quadrant arctangent from a polynomial, within 4e-8 rad of the exact angle before rounding.

    It spares the libm call, whose cost dominates wherever many directions are binned by angle on CPU. The polynomial
    approximates the arctangent of the ratio of the smaller to the larger magnitude, in [0, 1], which the symmetries of
    the octants map back to [-pi, pi]. The axes and the diagonals get the same angles as the libm arctangent.
    """
    # The largest angle of the dtype within [-pi, pi], pi rounded down
    angle_neg_x = qd.static(
        float(np.nextafter(np.float32(math.pi), np.float32(0.0)))
        if qd.lang.impl.get_runtime().default_fp == qd.f32
        else math.pi
    )
    abs_x, abs_y = qd.abs(x), qd.abs(y)
    ratio = qd.min(abs_x, abs_y) / qd.max(qd.max(abs_x, abs_y), 1e-30)
    ratio_sqr = ratio**2
    # Odd minimax polynomial of degree 15 of the arctangent on [0, 1], evaluated by Horner's rule from its highest term
    angle = -0.0040545664
    for coef in qd.static((0.0218629568, -0.0559123287, 0.0964219782, -0.1390862994, 0.1994656579, -0.3332986081)):
        angle = angle * ratio_sqr + coef
    angle = ratio * (angle * ratio_sqr + 0.9999993356)
    # The diagonals and the negative x axis get the angles of the libm arctangent, which rounds pi / 4 to nearest and
    # the angle of the negative x axis down to the dtype so that it stays within [-pi, pi]. Directions along them sit on
    # cell boundaries wherever angles are binned in multiples of 45 degrees, so any other rounding would move a
    # direction resting exactly on a boundary to the other cell
    if ratio >= 1.0:
        angle = 0.25 * math.pi
    if abs_y > abs_x:
        angle = 0.5 * math.pi - angle
    if x < 0.0:
        if angle > 0.0:
            angle = math.pi - angle
        else:
            angle = angle_neg_x
    if y < 0.0:
        angle = -angle
    return angle


@qd.func
def qd_acos_fast(x):
    """Compute the arccosine from a polynomial, within 5e-7 rad of the exact angle in single precision.

    It spares the libm call, whose cost dominates wherever many directions are binned by angle on CPU. On [0, 1] a
    polynomial approximates acos(x) / sqrt(1 - x), which stays smooth up to 1, and acos(-x) = pi - acos(x) maps the
    negative arguments back. The arguments 0, 1 and -1 get the same angles as the libm arccosine.
    """
    # The largest angle of the dtype within [0, pi], pi rounded down
    angle_neg_one = qd.static(
        float(np.nextafter(np.float32(math.pi), np.float32(0.0)))
        if qd.lang.impl.get_runtime().default_fp == qd.f32
        else math.pi
    )
    abs_x = qd.abs(x)
    # Polynomial of degree 6 with its constant term pinned to pi / 2, evaluated by Horner's rule from its highest term
    angle = 0.002723362274
    for coef in qd.static((-0.012331481342, 0.028129120756, -0.049390362175, 0.088884094367, -0.21459604108)):
        angle = angle * abs_x + coef
    angle = qd.sqrt(1.0 - abs_x) * (angle * abs_x + 0.5 * math.pi)
    if x < 0.0:
        if angle > 0.0:
            angle = math.pi - angle
        else:
            angle = angle_neg_one
    return angle


@qd.func
def qd_normalize(v, eps):
    # The guard floors the norm, not the radicand: under the square root it would compare against a squared length and
    # bias every vector shorter than its own square root. Flooring the norm leaves any vector longer than 'eps' exactly
    # unit and still keeps a vanishing one finite.
    return v / qd.max(v.norm(), eps)


@qd.func
def qd_identity_quat():
    return qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)


@qd.func
def qd_vec3(val):
    return qd.Vector([val, val, val], dt=gs.qd_float)


@qd.func
def qd_nowhere():
    # let's inject a bit of humor here
    return qd.Vector([-2333333, -6666666, -5201314], dt=gs.qd_float)


@qd.func
def qd_tet_vol(p0, p1, p2, p3):
    return (p1 - p0).cross(p2 - p0).dot(p3 - p0) / 6.0


@qd.func
def inertial_mul(pos, inertia, mass, vel, ang):
    f_ang = inertia @ ang + pos.cross(vel)
    f_vel = mass * vel - pos.cross(ang)
    return f_ang, f_vel


@qd.func
def inertial_mul_grad(
    pos: qd.types.vector(3),
    inertia: qd.types.matrix(3, 3),
    mass: float,
    vel: qd.types.vector(3),
    ang: qd.types.vector(3),
    f_ang_grad: qd.types.vector(3),
    f_vel_grad: qd.types.vector(3),
):
    """Compute the adjoint of inertial_mul with respect to all five inputs."""
    return (
        vel.cross(f_ang_grad) + f_vel_grad.cross(ang),
        f_ang_grad.outer_product(ang),
        f_vel_grad.dot(vel),
        mass * f_vel_grad + f_ang_grad.cross(pos),
        inertia.transpose() @ f_ang_grad + pos.cross(f_vel_grad),
    )


@qd.func
def motion_cross_force(m_ang, m_vel, f_ang, f_vel):
    vel = m_ang.cross(f_vel)
    ang = m_ang.cross(f_ang) + m_vel.cross(f_vel)
    return ang, vel


@qd.func
def motion_cross_force_grad(
    m_ang: qd.types.vector(3),
    m_vel: qd.types.vector(3),
    f_ang: qd.types.vector(3),
    f_vel: qd.types.vector(3),
    ang_grad: qd.types.vector(3),
    vel_grad: qd.types.vector(3),
):
    """Compute the adjoint of motion_cross_force with respect to the motion and force vectors."""
    return (
        f_vel.cross(vel_grad) + f_ang.cross(ang_grad),
        f_vel.cross(ang_grad),
        ang_grad.cross(m_ang),
        vel_grad.cross(m_ang) + ang_grad.cross(m_vel),
    )


@qd.func
def motion_cross_motion(s_ang, s_vel, m_ang, m_vel):
    vel = s_ang.cross(m_vel) + s_vel.cross(m_ang)
    ang = s_ang.cross(m_ang)
    return ang, vel


@qd.func
def motion_cross_motion_grad(s_ang, s_vel, m_ang, m_vel, ang_grad, vel_grad):
    """Adjoint of motion_cross_motion, returning the additive gradient deltas (s_ang, s_vel, m_ang, m_vel).

    Uses the cross-product adjoint of f = a x b: a.grad += b x f.grad, b.grad += f.grad x a.
    """
    return (
        m_ang.cross(ang_grad) + m_vel.cross(vel_grad),
        m_ang.cross(vel_grad),
        ang_grad.cross(s_ang) + vel_grad.cross(s_vel),
        vel_grad.cross(s_ang),
    )


@qd.func
def qd_orthogonals(a):
    """
    Returns orthogonal vectors `b` and `c`, given a normal vector `a`.

    Note that `a` is assumed to be normalized.
    """
    b = qd.Vector.zero(gs.qd_float, 3)
    if qd.abs(a[1]) < 0.5:
        b[0] = -a[0] * a[1]
        b[1] = 1.0 - a[1] ** 2
        b[2] = -a[2] * a[1]
    else:
        b[0] = -a[0] * a[2]
        b[1] = -a[1] * a[2]
        b[2] = 1.0 - a[2] ** 2
    b = b.normalized()
    return b.cross(a), b


@qd.func
def func_joint_equality_residual(pos: float, diff: float, eq_data: qd.types.vector(18)):
    """Evaluate the residual of a joint equality constraint and the derivative of its polynomial.

    The constraint ties the displacement 'pos' of the first joint to the displacement 'diff' of the second one through
    the polynomial y - y0 = a0 + a1 * (x - x0) + a2 * (x - x0)^2 + a3 * (x - x0)^3 + a4 * (x - x0)^4, whose coefficients
    are the first five entries of 'eq_data'. Returns 'pos' minus the polynomial at 'diff', and the derivative of the
    polynomial at 'diff', the opposite of the Jacobian entry of the second joint.
    """
    residual = pos
    deriv = gs.qd_float(0.0)
    for k in qd.static(range(5)):
        diff_power = diff**k
        residual = residual - diff_power * eq_data[k]
        if qd.static(k < 4):
            deriv = deriv + eq_data[k + 1] * diff_power * (k + 1)
    return residual, deriv


@qd.func
def func_imp_params(params, neg_penetration):
    """Return `(imp, damping, stiffness, imp_raw, imp_x)` of MuJoCo's smooth impedance curve."""
    timeconst, dampratio, dmin, dmax, width, mid, power = params

    imp_x = qd.abs(neg_penetration) / width
    imp_y = gs.qd_float(1.0)
    if imp_x <= 0.0:
        imp_y = 0.0
    elif imp_x < mid:
        imp_y = (1.0 / mid ** (power - 1)) * imp_x**power
    elif imp_x < 1.0:
        imp_y = 1.0 - (1.0 / (1.0 - mid) ** (power - 1)) * (1.0 - imp_x) ** power

    imp_raw = dmin + imp_y * (dmax - dmin)
    imp = qd.math.clamp(imp_raw, dmin, dmax)

    damping = 2.0 / (dmax * timeconst)
    stiffness = 1.0 / (dmax**2 * timeconst**2 * dampratio**2)
    return imp, damping, stiffness, imp_raw, imp_x


@qd.func
def func_imp_aref(params, neg_penetration, vel, pos):
    imp, damping, stiffness, _imp_raw, _imp_x = func_imp_params(params, neg_penetration)
    aref = -damping * vel - stiffness * imp * pos
    return imp, aref


@qd.func
def func_imp_aref_grad(params, neg_penetration):
    """Replay of func_imp_aref's impedance together with its derivative w.r.t. the impedance driver.

    Returns (imp, damping, stiffness, d_imp_d_x) with x = |neg_penetration| / width: the shared factors every manual
    constraint reverse needs to chain gradients through func_imp_aref, whose outputs are
    aref = -damping * vel - stiffness * imp * pos and the impedance imp feeding diag / efc_D. d_imp_d_x is zero outside
    the smooth band (imp_raw clamped at dmin / dmax or x > 1), matching the piecewise-flat regions of the forward.
    """
    _timeconst, _dampratio, dmin, dmax, _width, mid, power = params
    imp, damping, stiffness, imp_raw, imp_x = func_imp_params(params, neg_penetration)

    imp_a_coef = 1.0 / mid ** (power - 1.0)
    imp_b_coef = 1.0 / (1.0 - mid) ** (power - 1.0)
    d_imp_y_d_x = power * imp_a_coef * imp_x ** (power - 1.0)
    if imp_x >= mid:
        d_imp_y_d_x = power * imp_b_coef * (1.0 - imp_x) ** (power - 1.0)
    d_imp_d_x = gs.qd_float(0.0)
    if imp_raw > dmin and imp_raw < dmax and imp_x <= 1.0:
        d_imp_d_x = (dmax - dmin) * d_imp_y_d_x
    return imp, damping, stiffness, d_imp_d_x


# ------------------------------------------------------------------------------------
# -------------------------------- torch and numpy -----------------------------------
# ------------------------------------------------------------------------------------


class GeomConstants(NamedTuple):
    """Constant tensors of the torch geometry helpers, on one device and for one dtype.

    Every quaternion helper evaluates multilinear forms of its inputs. A torch operation launches one kernel and costs
    several microseconds of host time, so instead of a chain of elementwise operations, one per term, the outer product
    of the inputs is contracted against a coefficient tensor by a broadcast multiply and a sum. A matmul would do it in
    one kernel, but its TensorFloat-32 (TF32) mode, which users may enable globally, rounds the operands to 10 bits.
    Rotating a vector is the exception, see '_tc_transform_by_quat'.
    """

    quat_conjugate_signs: torch.Tensor
    quat_mul: torch.Tensor
    quat_to_R: torch.Tensor
    R_to_quat: torch.Tensor
    xyz_to_quat: torch.Tensor
    xyz_to_quat_rpy: torch.Tensor
    quat_to_xyz: torch.Tensor
    quat_to_xyz_rpy: torch.Tensor
    slerp_weights_offset: torch.Tensor
    slerp_weights_slope: torch.Tensor
    slerp_weights_slope_flipped: torch.Tensor
    T_identity: torch.Tensor
    T_bottom_row: torch.Tensor


# Constant tensors of the torch geometry helpers by device and dtype. torch.compile traces a lookup in a dict, while it
# warns about any call to a function cached by functools, whose cache it bypasses.
_TC_GEOM_CONSTANTS: dict[tuple[torch.device, torch.dtype], GeomConstants] = {}
register_cache_clear(_TC_GEOM_CONSTANTS.clear)


def _tc_geom_constants(device: torch.device, dtype: torch.dtype) -> GeomConstants:
    constants = _TC_GEOM_CONSTANTS.get((device, dtype))
    if constants is None:
        # Hamilton product '(u * v)_k = sum_ij H[k, i, j] * u_i * v_j', from 'e_i * e_j = -delta_ij + eps_ijk * e_k'
        conjugate_signs = torch.tensor((1.0, -1.0, -1.0, -1.0), dtype=dtype, device=device)
        H = torch.zeros((4, 4, 4), dtype=dtype, device=device)
        H[0] = torch.diag(conjugate_signs)
        H[1:, 0, 1:] = H[1:, 1:, 0] = torch.eye(3, dtype=dtype, device=device)
        H[(3, 1, 2, 3, 1, 2), (1, 2, 3, 2, 3, 1), (2, 3, 1, 1, 2, 3)] = conjugate_signs.new_tensor(
            (1, 1, 1, -1, -1, -1)
        )

        # Column c of 'R * |q|^2' is 'q * e_c * conj(q)'. Its form symmetric in 'q_i * q_j' also inverts it, since
        # 'sum_rc C[r, c] * R[r, c] = 4 * q * q^T - I' for a unit quaternion.
        R = torch.einsum("rmj,mic,j->rcij", H, H, conjugate_signs)[1:, 1:]
        R = 0.5 * (R + R.transpose(-1, -2))

        norm_sqr, zero = torch.eye(4, dtype=dtype, device=device), torch.zeros((4, 4), dtype=dtype, device=device)

        # Quaternions '(cos, sin * e_a)' of the rotations about the axes, multiplied in the order x, y, z (z, y, x for
        # 'rpy'). The cosines and the sines of the half angles are the inputs of the trilinear forms.
        axes = torch.zeros((3, 2, 4), dtype=dtype, device=device)
        axes[:, 0, 0] = axes[(0, 1, 2), 1, (1, 2, 3)] = 1.0
        xy = torch.einsum("kij,ai,bj->kab", H, axes[0], axes[1])
        zy = torch.einsum("kij,ci,bj->kcb", H, axes[2], axes[1])

        # Operands of the arctangents giving roll, pitch and yaw: the numerators then the denominators of the regular
        # case, then of the singular one (pitch at +-pi/2, with 'atan2(0, |q|^2) = 0' as roll). The pitch denominator is
        # filled at runtime. 'rpy' gives the opposite angles of the conjugate quaternion, of transposed rotation matrix.
        quat_to_xyz, quat_to_xyz_rpy = (
            torch.stack(
                (
                    *(-sign * R_convention[1, 2], sign * R_convention[0, 2], -sign * R_convention[0, 1]),
                    *(R_convention[2, 2], zero, R_convention[0, 0]),
                    *(zero, sign * R_convention[0, 2], sign * R_convention[1, 0]),
                    *(norm_sqr, zero, R_convention[1, 1]),
                )
            )
            for R_convention, sign in ((R, 1.0), (R.transpose(0, 1), -1.0))
        )

        constants = _TC_GEOM_CONSTANTS[(device, dtype)] = GeomConstants(
            quat_conjugate_signs=conjugate_signs,
            quat_mul=H,
            quat_to_R=torch.cat((R.flatten(0, 1), norm_sqr[None])),
            R_to_quat=R,
            xyz_to_quat=torch.einsum("kij,iab,cj->kabc", H, xy, axes[2]),
            xyz_to_quat_rpy=torch.einsum("kij,icb,aj->kabc", H, zy, axes[0]),
            quat_to_xyz=quat_to_xyz,
            quat_to_xyz_rpy=quat_to_xyz_rpy,
            slerp_weights_offset=torch.tensor((1.0, 0.0, 1.0), dtype=dtype, device=device),
            slerp_weights_slope=torch.tensor((-1.0, 1.0, 0.0), dtype=dtype, device=device),
            slerp_weights_slope_flipped=torch.tensor((-1.0, -1.0, 0.0), dtype=dtype, device=device),
            T_identity=torch.eye(4, dtype=dtype, device=device),
            T_bottom_row=torch.tensor((0.0, 0.0, 0.0, 1.0), dtype=dtype, device=device),
        )
    return constants


def inv_quat(quat):
    if isinstance(quat, torch.Tensor):
        return quat * _tc_geom_constants(quat.device, quat.dtype).quat_conjugate_signs
    elif isinstance(quat, np.ndarray):
        _quat = quat.copy()
        _quat[..., 1:] *= -1
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(quat)=}")
    return _quat


def inv_T(T):
    if isinstance(T, torch.Tensor):
        T_inv = torch.zeros_like(T)
    elif isinstance(T, np.ndarray):
        T_inv = np.zeros_like(T)
    else:
        gs.raise_exception(f"the input must be torch.Tensor or np.ndarray. got: {type(T)=}")

    trans, R = T[..., :3, 3], T[..., :3, :3]
    R_inv = R.swapaxes(-1, -2)
    T_inv[..., 3, 3] = 1.0
    T_inv[..., :3, 3] = -(R_inv @ trans[..., None])[..., 0]
    T_inv[..., :3, :3] = R_inv

    return T_inv


def normalize(x, eps: float = 1e-12):
    if isinstance(x, torch.Tensor):
        return x / torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True).clamp(min=eps, max=None)
    elif isinstance(x, np.ndarray):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(x)=}")


def rot6d_to_R(d6):
    """
    Converts 6D rotation representation by Zhou et al. [1] to rotation matrix
    using Gram--Schmidt orthogonalization per Section B of [1].
    Args:
        d6: 6D rotation representation, of size (*, 6)

    Returns:
        batch of rotation matrices of size (*, 3, 3)

    [1] http://arxiv.org/abs/1812.07035
    """
    if isinstance(d6, torch.Tensor):
        a1, a2 = d6[..., :3], d6[..., 3:]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-2)
    elif isinstance(d6, np.ndarray):
        a1, a2 = d6[..., :3], d6[..., 3:]
        b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
        dot = np.sum(b1 * a2, axis=-1, keepdims=True)
        b2 = a2 - dot * b1
        b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
        b3 = np.cross(b1, b2, axis=-1)
        return np.stack((b1, b2, b3), axis=-2)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(d6)=}")


def R_to_rot6d(R):
    """
    Converts rotation matrices to 6D rotation representation by Zhou et al. [1]
    by dropping the last row. Note that 6D representation is not unique.
    Args:
        R: batch of rotation matrices of size (*, 3, 3)

    Returns:
        6D rotation representation, of size (*, 6)

    [1] http://arxiv.org/abs/1812.07035
    """
    if isinstance(R, torch.Tensor):
        return R[..., :2, :].flatten(start_dim=-2)
    elif isinstance(R, np.ndarray):
        return R[..., :2, :].reshape((*R.shape[:-2], 6))
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(R)=}")


@nb.jit(nopython=True, cache=True)
def _np_xyz_to_quat(xyz: np.ndarray, rpy: bool = False, out: np.ndarray | None = None) -> np.ndarray:
    """Compute the (qw, qx, qy, qz) Quaternion representation of a single or a
    batch of Yaw-Pitch-Roll Euler angles.

    :param xyz: N-dimensional array whose first dimension gathers the 3
                Yaw-Pitch-Roll Euler angles [Roll, Pitch, Yaw].
    :param out: Pre-allocated array in which to store the result. If not
                provided, a new array is freshly-allocated and returned, which
                is slower.
    """
    assert xyz.ndim >= 1
    if out is None:
        out_ = np.empty((*xyz.shape[:-1], 4), dtype=xyz.dtype)
    else:
        assert out.shape == (*xyz.shape[:-1], 4)
        out_ = out

    rpy2 = 0.5 * xyz
    roll2, pitch2, yaw2 = rpy2[..., 0], rpy2[..., 1], rpy2[..., 2]
    cosr, sinr = np.cos(roll2), np.sin(roll2)
    cosp, sinp = np.cos(pitch2), np.sin(pitch2)
    cosy, siny = np.cos(yaw2), np.sin(yaw2)
    sign = 1.0 if rpy else -1.0

    out_[..., 0] = cosr * cosp * cosy + sign * sinr * sinp * siny
    out_[..., 1] = sinr * cosp * cosy - sign * cosr * sinp * siny
    out_[..., 2] = cosr * sinp * cosy + sign * sinr * cosp * siny
    out_[..., 3] = cosr * cosp * siny - sign * sinr * sinp * cosy

    return out_


def _tc_xyz_to_quat(xyz: torch.Tensor, rpy: bool = False) -> torch.Tensor:
    constants = _tc_geom_constants(xyz.device, xyz.dtype)
    half = 0.5 * xyz
    cos_sin = torch.stack((half.cos(), half.sin()), dim=-2)
    cos_sin_products = cos_sin[..., :, None, None, 0] * cos_sin[..., None, :, None, 1] * cos_sin[..., None, None, :, 2]
    coefficients = constants.xyz_to_quat_rpy if rpy else constants.xyz_to_quat
    return (cos_sin_products[..., None, :, :, :] * coefficients).sum((-3, -2, -1))


def xyz_to_quat(xyz, rpy=False, degrees=False):
    if isinstance(xyz, torch.Tensor):
        if degrees:
            xyz = torch.deg2rad(xyz)
        return _tc_xyz_to_quat(xyz, rpy)
    elif isinstance(xyz, np.ndarray):
        if degrees:
            xyz = np.deg2rad(xyz)
        return _np_xyz_to_quat(xyz, rpy)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(xyz)=}")


@nb.jit(nopython=True, cache=True)
def _np_quat_to_R(quat: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Compute the Rotation Matrix representation of a single or a batch of quaternions.

    :param quat: N-dimensional array whose last dimension gathers the 4 quaternion coordinates (qw, qx, qy, qz).
    :param out: Pre-allocated array in which to store the result. If not provided, a new array is freshly-allocated and
                returned, which is slower.
    """
    assert quat.ndim >= 1
    if out is None:
        out_ = np.empty((*quat.shape[:-1], 3, 3), dtype=quat.dtype)
    else:
        assert out.shape == (*quat.shape[:-1], 3, 3)
        out_ = out

    s = 2.0 / np.sum(np.square(quat), -1)
    q_w, q_x, q_y, q_z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    q_xs, q_ys, q_zs = q_x * s, q_y * s, q_z * s
    q_wx, q_wy, q_wz = q_w * q_xs, q_w * q_ys, q_w * q_zs
    q_xx, q_xy, q_xz = q_x * q_xs, q_x * q_ys, q_x * q_zs
    q_yy, q_yz = q_y * q_ys, q_y * q_zs
    q_zz = q_z * q_zs

    out_[..., 0, 0] = 1.0 - (q_yy + q_zz)
    out_[..., 0, 1] = q_xy - q_wz
    out_[..., 0, 2] = q_xz + q_wy
    out_[..., 1, 0] = q_xy + q_wz
    out_[..., 1, 1] = 1.0 - (q_xx + q_zz)
    out_[..., 1, 2] = q_yz - q_wx
    out_[..., 2, 0] = q_xz - q_wy
    out_[..., 2, 1] = q_yz + q_wx
    out_[..., 2, 2] = 1.0 - (q_xx + q_yy)

    return out_


def _tc_quat_to_R(quat: torch.Tensor) -> torch.Tensor:
    coefficients = _tc_geom_constants(quat.device, quat.dtype).quat_to_R
    R_and_norm_sqr = (quat[..., None, :, None] * quat[..., None, None, :] * coefficients).sum((-2, -1))
    return (R_and_norm_sqr[..., :9] / R_and_norm_sqr[..., 9:]).unflatten(-1, (3, 3))


def quat_to_R(quat, *, out=None):
    # NOTE: Ignore zero-norm quaternion for efficiency

    if all(isinstance(e, torch.Tensor) for e in (quat, out) if e is not None):
        R = _tc_quat_to_R(quat)
        if out is None:
            return R
        assert out.shape == R.shape
        return out.copy_(R)
    elif all(isinstance(e, np.ndarray) for e in (quat, out) if e is not None):
        return _np_quat_to_R(quat, out=out)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(quat)=}")


@nb.jit(nopython=True, cache=True)
def _np_quat_to_xyz(quat, rpy=False, out=None):
    """Compute the Yaw-Pitch-Roll Euler angles representation of a single or a batch of quaternions.

    The Roll, Pitch and Yaw angles are guaranteed to be within range [-pi,pi], [-pi/2,pi/2], [-pi,pi], respectively.

    :param quat: N-dimensional array whose last dimension gathers the 4 quaternion coordinates (qw, qx, qy, qz).
    :param out: Pre-allocated array in which to store the result. If not provided, a new array is freshly-allocated
                and returned, which is slower.
    """
    assert quat.ndim >= 1
    if out is None:
        out_ = np.empty((*quat.shape[:-1], 3), dtype=quat.dtype)
    else:
        assert out.shape == (*quat.shape[:-1], 3)
        out_ = out

    # Flatten batch dimensions
    quat_2d = quat.reshape((-1, 4))
    out_2d = out_.reshape((-1, 3))

    s = 2.0 / np.sum(np.square(quat_2d), -1)
    q_w, q_x, q_y, q_z = quat_2d[:, 0], quat_2d[:, 1], quat_2d[:, 2], quat_2d[:, 3]
    q_xs, q_ys, q_zs = q_x * s, q_y * s, q_z * s
    q_wx, q_wy, q_wz = q_w * q_xs, q_w * q_ys, q_w * q_zs
    q_xx, q_xy, q_xz = q_x * q_xs, q_x * q_ys, q_x * q_zs
    q_yy, q_yz, q_zz = q_y * q_ys, q_y * q_zs, q_z * q_zs

    if rpy:
        sinp = q_wy - q_xz
        sinrcosp = q_wx + q_yz
        sinycosp = q_wz + q_xy
    else:
        sinp = q_xz + q_wy
        sinrcosp = q_wx - q_yz
        sinycosp = q_wz - q_xy
    cosr_cosp = 1.0 - (q_xx + q_yy)
    cosycosp = 1.0 - (q_yy + q_zz)
    cosp = np.sqrt(cosycosp**2 + sinycosp**2)

    out_2d[:, 0] = np.arctan2(sinrcosp, cosr_cosp)
    out_2d[:, 1] = np.arctan2(sinp, cosp)
    out_2d[:, 2] = np.arctan2(sinycosp, cosycosp)

    cosp_mask = cosp < gs.EPS
    if rpy:
        sinycosp_sinrsinpcosy = q_wz[cosp_mask] - q_xy[cosp_mask]
    else:
        sinycosp_sinrsinpcosy = q_wz[cosp_mask] + q_xy[cosp_mask]
    cospcosy_sinrsinpsiny = 1.0 - (q_xx[cosp_mask] + q_zz[cosp_mask])
    out_2d[cosp_mask, 0] = 0.0
    out_2d[cosp_mask, 2] = np.arctan2(sinycosp_sinrsinpcosy, cospcosy_sinrsinpsiny)

    return out_


def _tc_quat_to_xyz(quat: torch.Tensor, eps: float, rpy: bool = False) -> torch.Tensor:
    constants = _tc_geom_constants(quat.device, quat.dtype)
    coefficients = constants.quat_to_xyz_rpy if rpy else constants.quat_to_xyz
    # Operands of the arctangents of the regular and singular cases, see 'quat_to_xyz' in '_tc_geom_constants'
    operands = (quat[..., None, :, None] * quat[..., None, None, :] * coefficients).sum((-2, -1))
    operands = operands.unflatten(-1, (2, 2, 3))
    cosp = torch.hypot(operands[..., 0, 0, 2], operands[..., 0, 1, 2])
    operands = torch.where((cosp < eps)[..., None, None], operands[..., 1, :, :], operands[..., 0, :, :])
    # Writing into the output of 'where' rather than into its operands leaves those of 'hypot' intact for autograd
    operands[..., 1, 1] = cosp
    return torch.atan2(operands[..., 0, :], operands[..., 1, :])


def quat_to_xyz(quat, rpy=False, degrees=False):
    if isinstance(quat, torch.Tensor):
        rpy = _tc_quat_to_xyz(quat, gs.EPS, rpy)
        if degrees:
            rpy = torch.rad2deg(rpy)
    elif isinstance(quat, np.ndarray):
        rpy = _np_quat_to_xyz(quat, rpy)
        if degrees:
            rpy = np.rad2deg(rpy)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(quat)=}")
    return rpy


@nb.jit(nopython=True, cache=True)
def _np_R_to_quat(R, out=None):
    assert R.ndim >= 2

    if out is None:
        out_ = np.empty((*R.shape[:-2], 4), dtype=R.dtype)
    else:
        assert out.shape == (*R.shape[:-2], 4)
        out_ = out

    for i in np.ndindex(R.shape[:-2]):
        R_i = R[i]
        quat_i = out_[i]

        if R_i[2, 2] < 0.0:
            if R_i[0, 0] > R_i[1, 1]:
                t = 1.0 + R_i[0, 0] - R_i[1, 1] - R_i[2, 2]
                quat_i[0] = R_i[2, 1] - R_i[1, 2]
                quat_i[1] = t
                quat_i[2] = R_i[1, 0] + R_i[0, 1]
                quat_i[3] = R_i[0, 2] + R_i[2, 0]
            else:
                t = 1.0 - R_i[0, 0] + R_i[1, 1] - R_i[2, 2]
                quat_i[0] = R_i[0, 2] - R_i[2, 0]
                quat_i[1] = R_i[1, 0] + R_i[0, 1]
                quat_i[2] = t
                quat_i[3] = R_i[2, 1] + R_i[1, 2]
        else:
            if R_i[0, 0] < -R_i[1, 1]:
                t = 1.0 - R_i[0, 0] - R_i[1, 1] + R_i[2, 2]
                quat_i[0] = R_i[1, 0] - R_i[0, 1]
                quat_i[1] = R_i[0, 2] + R_i[2, 0]
                quat_i[2] = R_i[2, 1] + R_i[1, 2]
                quat_i[3] = t
            else:
                t = 1.0 + R_i[0, 0] + R_i[1, 1] + R_i[2, 2]
                quat_i[0] = t
                quat_i[1] = R_i[2, 1] - R_i[1, 2]
                quat_i[2] = R_i[0, 2] - R_i[2, 0]
                quat_i[3] = R_i[1, 0] - R_i[0, 1]
        quat_i /= 2.0 * np.sqrt(t)

    return out_


def _tc_R_to_quat(R: torch.Tensor) -> torch.Tensor:
    K = (R[..., :, :, None, None] * _tc_geom_constants(R.device, R.dtype).R_to_quat).sum((-4, -3))
    K.diagonal(dim1=-2, dim2=-1).add_(1.0)
    # Every row of 'K' is proportional to the quaternion. The row of the largest component is the best conditioned: the
    # scalar part when the trace is positive, otherwise the part of the largest diagonal entry, the last one on ties.
    R_diag = R.diagonal(dim1=-2, dim2=-1)
    i_row = (3 - R_diag.flip(-1).argmax(-1)).masked_fill_(R_diag.sum(-1) > 0.0, 0)
    quat = K.gather(-2, i_row[..., None, None].expand(*i_row.shape, 1, 4))[..., 0, :]
    return quat / torch.linalg.vector_norm(quat, ord=2, dim=-1, keepdim=True)


def R_to_quat(R, *, out=None):
    if all(isinstance(e, torch.Tensor) for e in (R, out) if e is not None):
        quat = _tc_R_to_quat(R)
        if out is None:
            return quat
        return out.copy_(quat)
    elif all(isinstance(e, np.ndarray) for e in (R, out) if e is not None):
        return _np_R_to_quat(R, out=out)
    else:
        gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(R)=}")


def R_to_xyz(R, rpy=False, degrees=False):
    return quat_to_xyz(R_to_quat(R), rpy=rpy, degrees=degrees)


def trans_R_to_T(trans=None, R=None, *, out=None):
    args = tuple(e for e in (trans, R) if e is not None)
    is_torch = all(isinstance(e, torch.Tensor) for e in args)
    is_numpy = not is_torch and all(isinstance(e, np.ndarray) for e in args)

    T = out
    B = () if trans is None and R is None else R.shape[:-2] if trans is None else trans.shape[:-1]
    if is_torch:
        if T is None:
            dtype = args[0].dtype if len(args) == 1 else torch.promote_types(trans.dtype, R.dtype)
            T = torch.empty((*B, 4, 4), dtype=dtype, device=args[0].device)
    elif is_numpy:
        if T is None:
            T = np.empty((*B, 4, 4), dtype=np.result_type(*args))
    else:
        gs.raise_exception(f"both of the inputs must be torch.Tensor or np.ndarray. got: {type(trans)=} and {type(R)=}")
    if B:
        assert T.shape == (*B, 4, 4)

    # Copying the identity is a single contiguous write, cheaper than the strided writes of the entries that a missing
    # input leaves to it. Once both inputs are given, the bottom row is all that remains.
    if trans is None or R is None:
        T[...] = _tc_geom_constants(T.device, T.dtype).T_identity if is_torch else np.eye(4)
    else:
        T[..., 3, :] = _tc_geom_constants(T.device, T.dtype).T_bottom_row if is_torch else (0.0, 0.0, 0.0, 1.0)
    if trans is not None:
        T[..., :3, 3] = trans
    if R is not None:
        T[..., :3, :3] = R

    return T


def R_to_T(R, *, out=None):
    return trans_R_to_T(None, R, out=out)


def trans_to_T(trans, *, out=None):
    return trans_R_to_T(trans, None, out=out)


def trans_quat_to_T(trans=None, quat=None):
    return trans_R_to_T(trans, None if quat is None else quat_to_R(quat))


def T_to_trans(T):
    return T[..., :3, 3]


def T_to_quat(T):
    return R_to_quat(T[..., :3, :3])


def T_to_trans_quat(T):
    return T_to_trans(T), T_to_quat(T)


def T_to_trans_quat_scale(T):
    """Split transforms into their translation, their rotation as a quaternion, and the 3x3 linear map their rotation
    applies after, which holds their scale and their shear.
    """
    # The rotation is proper, the linear map taking the reflection of a transform mirroring space (see 'polar')
    R, scale = polar(T[..., :3, :3])
    return T[..., :3, 3], R_to_quat(R), scale


@nb.jit(nopython=True, cache=True)
def _np_quat_mul(u, v, out=None):
    assert u.shape == v.shape
    u_2d = np.atleast_2d(u)
    v_2d = np.atleast_2d(v)

    w1, x1, y1, z1 = u_2d[..., 0], u_2d[..., 1], u_2d[..., 2], u_2d[..., 3]
    w2, x2, y2, z2 = v_2d[..., 0], v_2d[..., 1], v_2d[..., 2], v_2d[..., 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))

    if out is None:
        # Use the dtype obtained by promoting the inputs (e.g. 'ww', a pure u/v product), not 'qq', whose float64
        # literal would otherwise upcast a float32 result.
        out_ = np.empty(u_2d.shape, dtype=ww.dtype)
    else:
        assert out.shape == u.shape
        out_ = out

    out_[..., 0] = qq - ww + (z1 - y1) * (y2 - z2)
    out_[..., 1] = qq - xx + (x1 + w1) * (x2 + w2)
    out_[..., 2] = qq - yy + (w1 - x1) * (y2 + z2)
    out_[..., 3] = qq - zz + (z1 + y1) * (w2 - x2)

    out_ /= np.sqrt(np.sum(np.square(np.expand_dims(out_, -2)), -1))

    return out_.reshape(u.shape)


def _tc_quat_mul(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    coefficients = _tc_geom_constants(u.device, u.dtype).quat_mul
    quat = (u[..., None, :, None] * v[..., None, None, :] * coefficients).sum((-2, -1))
    return quat / torch.linalg.vector_norm(quat, ord=2, dim=-1, keepdim=True)


def transform_quat_by_quat(v, u):
    """
    This method transforms quat_v by quat_u.

    This is equivalent to quatmul(quat_u, quat_v) or R_u @ R_v
    """
    assert u.ndim >= 1

    if all(isinstance(e, torch.Tensor) for e in (u, v)):
        quat = _tc_quat_mul(u, v)
    elif all(isinstance(e, np.ndarray) for e in (u, v)):
        quat = _np_quat_mul(u, v, out=None)
    else:
        gs.raise_exception(f"The inputs must all be torch.Tensor or np.ndarray. got: {type(v)=} and {type(u)=}")

    return quat


@nb.jit(nopython=True, cache=True)
def _np_transform_by_quat(v, quat, out=None):
    if out is None:
        out_ = np.empty(v.shape, dtype=v.dtype)
    else:
        assert out.shape == v.shape
        out_ = out

    v_T, quat_T, out_T = v.T, quat.T, out_.T
    v_x, v_y, v_z = v_T
    q_ww, q_wx, q_wy, q_wz = quat_T[0] * quat_T
    q_xx, q_xy, q_xz = quat_T[1] * quat_T[1:]
    q_yy, q_yz = quat_T[2] * quat_T[2:]
    q_zz = quat_T[3] ** 2

    out_T[0] = v_x * (q_xx + q_ww - q_yy - q_zz) + v_y * (2.0 * q_xy - 2.0 * q_wz) + v_z * (2.0 * q_xz + 2.0 * q_wy)
    out_T[1] = v_x * (2.0 * q_wz + 2.0 * q_xy) + v_y * (q_ww - q_xx + q_yy - q_zz) + v_z * (2.0 * q_yz - 2.0 * q_wx)
    out_T[2] = v_x * (2.0 * q_xz - 2.0 * q_wy) + v_y * (2.0 * q_wx + 2.0 * q_yz) + v_z * (q_ww - q_xx - q_yy + q_zz)

    out_T /= q_ww + q_xx + q_yy + q_zz

    return out_


def _tc_transform_by_quat(v: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by quaternions with two cross products.

    The rotated vector is 'v + 2 * (q_w * t + q_vec x t) / |q|^2' with 't = q_vec x v'. Its forward launches as many
    kernels as contracting the outer product of the quaternion against 'GeomConstants.quat_to_R', while its temporaries
    hold 3 elements per vector instead of 160.
    """
    if v.ndim != quat.ndim:
        # 'torch.linalg.cross' broadcasts the shapes of its operands but requires them to have the same rank
        ndim = max(v.ndim, quat.ndim)
        v, quat = v[(None,) * (ndim - v.ndim)], quat[(None,) * (ndim - quat.ndim)]
    if v.dtype != quat.dtype:
        # 'torch.linalg.cross' requires operands of the same dtype
        dtype = torch.promote_types(v.dtype, quat.dtype)
        v, quat = v.to(dtype), quat.to(dtype)
    # The backward of 'split' concatenates the gradients in one kernel, where that of each slice fills a zero tensor
    q_w, q_vec = quat.split((1, 3), dim=-1)
    t = torch.linalg.cross(q_vec, v)
    norm_sqr = quat.square().sum(-1, keepdim=True)
    # Dividing by '|q|^2' last avoids its reciprocal, which overflows when '|q|^2' is subnormal
    return torch.addcdiv(v, torch.addcmul(torch.linalg.cross(q_vec, t), q_w, t), norm_sqr, value=2.0)


def transform_by_quat(v, quat):
    """Rotate 3D vectors by quaternions, supporting both NumPy arrays and PyTorch tensors.

    A quaternion of any nonzero norm applies the rotation of its normalized form.

    Parameters
    ----------
    v : np.ndarray | torch.Tensor
        The 3D vectors to rotate, their coordinates along the last dimension.
    quat : np.ndarray | torch.Tensor
        The quaternions, their components (w, x, y, z) along the last dimension. Must be of the same type as `v`.

    Returns
    -------
    np.ndarray | torch.Tensor
        The rotated vectors.
    """
    assert v.ndim >= 1 and quat.ndim >= 1

    if all(isinstance(e, torch.Tensor) for e in (v, quat)):
        return _tc_transform_by_quat(v, quat)
    elif all(isinstance(e, np.ndarray) for e in (v, quat)):
        return _np_transform_by_quat(v, quat, out=None)
    else:
        gs.raise_exception(f"The inputs must all be torch.Tensor or np.ndarray. got: {type(v)=} and {type(quat)=}")


def axis_angle_to_quat(angle, axis):
    if isinstance(angle, torch.Tensor) and isinstance(axis, torch.Tensor):
        theta = (0.5 * angle).unsqueeze(-1)
        xyz = normalize(axis) * theta.sin()
        w = theta.cos()
        return normalize(torch.cat([w, xyz], dim=-1))
    elif isinstance(angle, np.ndarray) and isinstance(axis, np.ndarray):
        theta = (0.5 * angle)[..., None]
        xyz = normalize(axis) * np.sin(theta)
        w = np.cos(theta)
        return normalize(np.concatenate([w, xyz], axis=-1))
    else:
        gs.raise_exception(
            f"both of the inputs must be torch.Tensor or np.ndarray. got: {type(angle)=} and {type(axis)=}"
        )


def transform_by_xyz(pos, xyz):
    return transform_by_quat(pos, xyz_to_quat(xyz))


def transform_by_trans_quat(pos, trans, quat):
    return transform_by_quat(pos, quat) + trans


def inv_transform_by_quat(pos, quat):
    return transform_by_quat(pos, inv_quat(quat))


def inv_transform_by_trans_quat(pos, trans, quat):
    return inv_transform_by_quat(pos - trans, quat)


def transform_pos_quat_by_trans_quat(pos, quat, t_trans, t_quat):
    new_pos = t_trans + transform_by_quat(pos, t_quat)
    new_quat = transform_quat_by_quat(quat, t_quat)
    return new_pos, new_quat


def inv_transform_pos_quat_by_trans_quat(pos, quat, t_trans, t_quat):
    t_quat_inv = inv_quat(t_quat)
    new_pos = transform_by_quat(pos - t_trans, t_quat_inv)
    new_quat = transform_quat_by_quat(quat, t_quat_inv)
    return new_pos, new_quat


def transform_by_R(pos, R):
    """
    Transforms 3D points by a 3x3 rotation matrix or a batch of matrices, supporting both NumPy arrays and PyTorch
    tensors.

    Parameters
    ----------
    pos: np.ndarray | torch.Tensor
        A numpy array or torch tensor of 3D points. Can be a single point (3,), a batch of points (B, 3), or a batched
        batch of points (B, N, 3).
    R: np.ndarray | torch.Tensor
        The 3x3 rotation matrix or a batch of B rotation matrices of shape (B, 3, 3). Must be of the same type as `pos`.

    Returns
    -------
        The transformed points in a shape corresponding to the input dimensions.
    """
    assert pos.shape[-1] == 3 and R.shape[-2:] == (3, 3)
    assert R.ndim - pos.ndim in (0, 1)

    B = R.shape[:-2]
    N = pos.shape[-2] if pos.ndim == R.ndim else 1
    R = R.reshape((-1, 3, 3))
    pos_ = pos.reshape((math.prod(B), N, 3))

    if all(isinstance(e, torch.Tensor) for e in (pos, R) if e is not None):
        new_pos = torch.bmm(R, pos_.swapaxes(1, 2)).swapaxes(1, 2)
    elif all(isinstance(e, np.ndarray) for e in (pos, R) if e is not None):
        new_pos = np.matmul(R, pos_.swapaxes(1, 2)).swapaxes(1, 2)
    else:
        gs.raise_exception(f"both of the inputs must be torch.Tensor or np.ndarray. got: {type(pos)=} and {type(R)=}")

    new_pos = new_pos.reshape(pos.shape)

    return new_pos


def transform_by_trans_R(pos, trans, R):
    assert trans.shape[:-1] == R.shape[:-2]
    if trans.ndim < pos.ndim:
        trans = trans[..., None, :]
    return transform_by_R(pos, R) + trans


def transform_by_T(pos, T):
    """
    Transforms 3D points by a 4x4 transformation matrix or a batch of matrices, supporting both NumPy arrays and
    PyTorch tensors.

    Parameters
    ----------
    pos: np.ndarray | torch.Tensor
        A numpy array or torch tensor of 3D points. Can be a single point (3,), a batch of points (B, 3), or a
        batched batch of points (B, N, 3).
    T: np.ndarray | torch.Tensor
        The 4x4 transformation matrix or a batch of B transformation matrices of shape (B, 4, 4). Must be of the
        same type as `pos`.

    Returns
    -------
        The transformed points in a shape corresponding to the input dimensions.
    """
    return transform_by_trans_R(pos, T[..., :3, 3], T[..., :3, :3])


def inv_transform_by_T(pos, T):
    trans, R = T[..., :3, 3], T[..., :3, :3]

    R_inv = R.swapaxes(-1, -2)
    if pos.ndim == T.ndim:
        trans = trans[..., None, :]

    return transform_by_R(pos - trans, R_inv)


def _tc_polar(A: torch.Tensor, pure_rotation: bool, side: Literal["right", "left"], eps: float):
    """Torch implementation of polar decomposition with batched support."""
    if A.ndim < 2:
        gs.raise_exception(f"Input must be at least 2D. got: {A.ndim=} dimensions")

    # Check if batched
    is_batched = A.ndim > 2
    M, N = A.shape[-2], A.shape[-1]

    # Perform SVD (supports batching automatically)
    U_svd, Sigma, Vt = torch.linalg.svd(A, full_matrices=False)

    # Normalize SVD signs for consistency: ensure the largest magnitude element in each column of U is positive
    # This resolves sign ambiguities that can differ between torch and numpy implementations
    if is_batched:
        # For batched case: max_indices shape is (*batch, N)
        max_indices = torch.argmax(torch.abs(U_svd), dim=-2)  # Shape: (*batch, N)
        # Use advanced indexing to get max values efficiently
        batch_dims = U_svd.shape[:-2]
        batch_size = math.prod(batch_dims) if batch_dims else 1
        U_flat = U_svd.reshape(batch_size, M, N)
        max_indices_flat = max_indices.reshape(batch_size, N)

        # Create batch indices for advanced indexing
        batch_idx = torch.arange(batch_size, device=U_svd.device).unsqueeze(1).expand(-1, N)  # (batch_size, N)
        col_idx = torch.arange(N, device=U_svd.device).unsqueeze(0).expand(batch_size, -1)  # (batch_size, N)
        max_vals = U_flat[batch_idx, max_indices_flat, col_idx]  # (batch_size, N)
        max_vals_abs = torch.abs(max_vals)
        signs = torch.where(max_vals_abs > eps, torch.sign(max_vals), torch.ones_like(max_vals))
        signs = signs.reshape(*batch_dims, N)
    else:
        # For single matrix case
        max_indices = torch.argmax(torch.abs(U_svd), dim=0)  # Shape: (N,)
        max_vals = U_svd[max_indices, torch.arange(N, device=U_svd.device)]  # (N,)
        max_vals_abs = torch.abs(max_vals)
        signs = torch.where(max_vals_abs > eps, torch.sign(max_vals), torch.ones_like(max_vals))

    U_svd = U_svd * signs.unsqueeze(-2) if is_batched else U_svd * signs
    Vt = Vt * signs.unsqueeze(-1) if is_batched else Vt * signs.unsqueeze(-1)

    # Handle pure_rotation: if det(U) < 0, flip signs to make it a pure rotation
    is_square = M == N
    if pure_rotation and is_square:  # Only for square matrices
        # Compute U first to check its determinant
        U_temp = U_svd @ Vt
        if is_batched:
            det_U = torch.linalg.det(U_temp)  # Shape: (*batch,)
            # Flip signs where det < 0
            flip_mask = det_U < 0
            if flip_mask.any():
                # Flipping the last column of U_svd alone turns U into a rotation, and negating the smallest singular
                # value keeps A = U_svd @ diag(Sigma) @ Vt, so that P takes the reflection
                U_svd[..., :, -1] = torch.where(flip_mask.unsqueeze(-1), -U_svd[..., :, -1], U_svd[..., :, -1])
                Sigma_last = torch.where(flip_mask, -Sigma[..., -1], Sigma[..., -1])
                Sigma = torch.cat((Sigma[..., :-1], Sigma_last[..., None]), dim=-1)
        else:
            det_U = torch.linalg.det(U_temp)
            if det_U < 0:
                # See the batched case
                U_svd[:, -1] *= -1
                Sigma = torch.cat((Sigma[:-1], -Sigma[-1:]))

    # Compute U
    U = U_svd @ Vt

    if side == "right":
        # P = Vt.T @ diag(Sigma) @ Vt
        # For batched: Vt is (*batch, N, M), need (*batch, M, N) -> transpose last two dims
        # Create diagonal matrix using torch.diag_embed for batched support
        if is_batched:
            Sigma_diag = torch.diag_embed(Sigma)  # Shape: (*batch, N, N)
            # Vt is (*batch, N, M), need Vt.T which is (*batch, M, N)
            Vt_T = Vt.transpose(-1, -2)  # Shape: (*batch, M, N)
            P = Vt_T @ Sigma_diag @ Vt  # Shape: (*batch, N, N)
        else:
            Sigma_diag = torch.diag(Sigma)  # Shape: (N, N)
            P = Vt.T @ Sigma_diag @ Vt  # Shape: (N, N)
    else:  # "left"
        # P = U_svd @ diag(Sigma) @ U_svd.T (left polar: A = P @ U)
        if is_batched:
            Sigma_diag = torch.diag_embed(Sigma)  # Shape: (*batch, M, M)
            U_svd_T = U_svd.transpose(-1, -2)  # Shape: (*batch, N, M)
            P = U_svd @ Sigma_diag @ U_svd_T  # Shape: (*batch, M, M)
        else:
            Sigma_diag = torch.diag(Sigma)  # Shape: (M, M)
            P = U_svd @ Sigma_diag @ U_svd.T  # Shape: (M, M)

    return U, P


@nb.jit(nopython=True, cache=True)
def _np_polar_core_single(A, pure_rotation: bool, side_int: int):
    """
    Numba-accelerated core computation for polar decomposition of a single matrix.

    Parameters
    ----------
    A : np.ndarray
        The matrix to decompose. Must be a 2D matrix (M, N).
    pure_rotation : bool
        If True, ensure the unitary matrix U has det(U) = 1 (pure rotation).
    side_int : int
        0 for "right", 1 for "left".

    Returns
    -------
    U : np.ndarray
        Unitary matrix.
    P : np.ndarray
        Positive semi-definite matrix.
    """
    M, N = A.shape[0], A.shape[1]

    # Perform SVD
    U_svd, Sigma, Vt = np.linalg.svd(A, full_matrices=False)

    # Normalize SVD signs for consistency: ensure the largest magnitude element in each column of U is positive
    # This resolves sign ambiguities that can differ between torch and numpy implementations
    max_indices = np.argmax(np.abs(U_svd), axis=0)  # Shape: (N,)
    signs = np.empty(N, dtype=U_svd.dtype)
    for j in range(N):
        max_val = np.abs(U_svd[max_indices[j], j])
        if max_val > gs.EPS:
            signs[j] = np.sign(U_svd[max_indices[j], j])
        else:
            signs[j] = 1.0
    U_svd = U_svd * signs
    Vt = Vt * signs[:, None]

    # Handle pure_rotation: if det(U) < 0, flip signs to make it a pure rotation
    is_square = M == N
    if pure_rotation and is_square:  # Only for square matrices
        # Compute U first to check its determinant
        U_temp = U_svd @ Vt
        det_U = np.linalg.det(U_temp)
        if det_U < 0:
            # Flipping the last column of U_svd alone turns U into a rotation, and negating the smallest singular
            # value keeps A = U_svd @ diag(Sigma) @ Vt, so that P takes the reflection
            U_svd[:, -1] *= -1
            Sigma[-1] *= -1

    # Compute U
    U = U_svd @ Vt

    if side_int == 0:  # "right"
        # P = Vt.T @ diag(Sigma) @ Vt
        # Create diagonal matrix manually for numba compatibility
        Sigma_diag = np.zeros((N, N), dtype=Sigma.dtype)
        for i in range(N):
            Sigma_diag[i, i] = Sigma[i]
        P = Vt.T @ Sigma_diag @ Vt
    else:  # "left"
        # P = U_svd @ diag(Sigma) @ U_svd.T (left polar: A = P @ U)
        # Create diagonal matrix manually for numba compatibility
        Sigma_diag = np.zeros((M, M), dtype=Sigma.dtype)
        for i in range(M):
            Sigma_diag[i, i] = Sigma[i]
        P = U_svd @ Sigma_diag @ U_svd.T

    return U, P


@nb.jit(nopython=True, cache=True)
def _np_polar_core_batched(A, pure_rotation: bool, side_int: int, U_out, P_out):
    """
    Numba-accelerated core computation for batched polar decomposition.

    Parameters
    ----------
    A : np.ndarray
        The batched matrices to decompose. Shape (*batch, M, N).
    pure_rotation : bool
        If True, ensure the unitary matrix U has det(U) = 1 (pure rotation).
    side_int : int
        0 for "right", 1 for "left".
    U_out : np.ndarray
        Output array for U, shape (*batch, M, N).
    P_out : np.ndarray
        Output array for P, shape (*batch, N, N) or (*batch, M, M) depending on side.

    Returns
    -------
    None (results written to U_out and P_out)
    """
    M, N = A.shape[-2], A.shape[-1]

    # Calculate batch size by flattening all batch dimensions
    batch_size = 1
    for i in range(A.ndim - 2):
        batch_size *= A.shape[i]

    # Flatten batch dimensions
    A_flat = A.reshape(batch_size, M, N)
    U_flat = U_out.reshape(batch_size, M, N)
    if side_int == 0:  # "right"
        P_flat = P_out.reshape(batch_size, N, N)
    else:  # "left"
        P_flat = P_out.reshape(batch_size, M, M)

    # Process each matrix in the batch
    for i in range(batch_size):
        U_i, P_i = _np_polar_core_single(A_flat[i], pure_rotation, side_int)
        U_flat[i] = U_i
        P_flat[i] = P_i


def _np_polar(A: np.ndarray, pure_rotation: bool, side: Literal["right", "left"]):
    """Numpy implementation of polar decomposition with numba acceleration and batched support."""
    if A.ndim < 2:
        gs.raise_exception(f"Input must be at least 2D. got: {A.ndim=} dimensions")

    # Convert side to int for numba compatibility
    side_int = 0 if side == "right" else 1

    # Check if batched
    is_batched = A.ndim > 2
    M, N = A.shape[-2], A.shape[-1]

    if is_batched:
        # Pre-allocate output arrays
        B = A.shape[:-2]
        U_out = np.empty((*B, M, N), dtype=A.dtype)
        if side == "right":
            P_out = np.empty((*B, N, N), dtype=A.dtype)
        else:
            P_out = np.empty((*B, M, M), dtype=A.dtype)

        # Call batched numba function
        _np_polar_core_batched(A, pure_rotation, side_int, U_out, P_out)
        return U_out, P_out
    else:
        # Call single matrix numba function
        return _np_polar_core_single(A, pure_rotation, side_int)


def polar(A, pure_rotation: bool = True, side: Literal["right", "left"] = "right"):
    """
    Compute the polar decomposition of a matrix or batch of matrices.

    Parameters
    ----------
    A : np.ndarray | torch.Tensor
        The matrix or batch of matrices to decompose. Can be:
        - Single matrix: shape (M, N)
        - Batched: shape (*batch, M, N)
    pure_rotation : bool, optional
        If True, ensure the unitary matrix U has det(U) = 1 (pure rotation), the reflection of a matrix with a negative
        determinant then going into P, which has a negative eigenvalue. If False, U has det(U) = -1 for such a matrix
        and P is positive semi-definite. Default is True.
    side : Literal['right', 'left'], optional
        The side of the decomposition. Either 'right' or 'left'. Default is 'right'.

    Returns
    -------
    tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]
        A tuple of (U, P) where:
        - U : The unitary matrix (rotation part), same shape as A (M, N) or (*batch, M, N).
        - P : The symmetric matrix (scaling part), positive semi-definite unless a reflection was moved into it (see
          `pure_rotation`). For 'right' decomposition,
          P has shape (N, N) or (*batch, N, N). For 'left' decomposition, P has shape (M, M) or (*batch, M, M).
    """
    if isinstance(A, np.ndarray):
        return _np_polar(A, pure_rotation, side)
    if isinstance(A, torch.Tensor):
        return _tc_polar(A, pure_rotation, side, gs.EPS)
    gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(A)=}")


@nb.jit(nopython=True, cache=True)
def _np_slerp(q0, q1, t):
    q0_norm = np.sqrt(np.sum(np.square(q0.reshape((-1, 4))), -1).reshape((*q0.shape[:-1], 1)))
    q0 = q0 / q0_norm
    q1_norm = np.sqrt(np.sum(np.square(q1.reshape((-1, 4))), -1).reshape((*q1.shape[:-1], 1)))
    q1 = q1 / q1_norm

    d = q0 * q1
    dot = np.sum(d.reshape((-1, 4)), -1).reshape((*d.shape[:-1], 1))
    dot_abs = np.abs(dot)
    t = t.reshape(dot.shape)

    theta = np.arccos(dot_abs)
    sin_theta_inv = 1.0 / np.sqrt(1.0 - dot_abs**2)

    is_theta_eps = dot_abs > 1.0 - gs.EPS
    s0 = np.where(is_theta_eps, 1.0 - t, np.sin((1.0 - t) * theta) * sin_theta_inv)
    s1 = np.where(is_theta_eps, t, np.sin(t * theta) * sin_theta_inv) * np.where(dot < 0.0, -1.0, 1.0)
    return s0 * q0 + s1 * q1


def _tc_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor, eps: float) -> torch.Tensor:
    constants = _tc_geom_constants(q0.device, q0.dtype)
    q0 = q0 / torch.linalg.vector_norm(q0, ord=2, dim=-1, keepdim=True)
    q1 = q1 / torch.linalg.vector_norm(q1, ord=2, dim=-1, keepdim=True)
    dot = (q0 * q1).sum(-1, keepdim=True)
    # Clamping the cosine keeps the angle at least acos(1 - eps), so that the spherical weights and their gradient stay
    # finite. Below that angle, the weights differ from the exact ones by O(eps). The bound is raised to the machine
    # epsilon of the quaternions, since '1 - eps' rounds to 1 in a lower precision than the simulation.
    angle = torch.acos(dot.abs().clamp(max=1.0 - max(eps, torch.finfo(q0.dtype).eps)))
    # Weights '1 - t' of q0 and '+-t' of q1, signed to interpolate along the shorter arc, then 1. Once multiplied by the
    # angle between q0 and q1, a single sine evaluates the numerators and the denominator of the spherical weights.
    weights_slope = torch.where(dot < 0.0, constants.slerp_weights_slope_flipped, constants.slerp_weights_slope)
    weights_linear = torch.addcmul(constants.slerp_weights_offset, t[..., None], weights_slope)
    weights_sin = torch.sin(weights_linear * angle)
    weights = weights_sin[..., :2] / weights_sin[..., 2:]
    return torch.addcmul(q0 * weights[..., :1], q1, weights[..., 1:])


def slerp(q0, q1, t):
    """
    Perform spherical linear interpolation between two quaternions.

    Parameters
    ----------
    q0 : numpy.array | torch.Tensor
        The start quaternion (w, x, y, z), can be batched.
    q1 : numpy.array | torch.Tensor
        The end quaternion (w, x, y, z), can be batched.
    t : numpy.array | torch.Tensor
        The interpolation parameter between 0 and 1.

    Returns
    -------
    numpy.array | torch.Tensor
        The interpolated quaternion (w, x, y, z).
    """
    if isinstance(q0, np.ndarray):
        return _np_slerp(q0, q1, t)
    if isinstance(q0, torch.Tensor):
        batch_shape = torch.broadcast_shapes(q0.shape[:-1], q1.shape[:-1])
        t = torch.as_tensor(t, dtype=gs.tc_float, device=q0.device).reshape(batch_shape)
        return _tc_slerp(q0, q1, t, gs.EPS)
    gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(q0)=}")


# ------------------------------------------------------------------------------------
# ------------------------------------- numpy ----------------------------------------
# ------------------------------------------------------------------------------------


def scale_to_T(scale):
    T = np.eye(4, dtype=scale.dtype)
    T[[0, 1, 2], [0, 1, 2]] = scale
    return T


@nb.jit(nopython=True, cache=True)
def _np_z_up_to_R(z, up=None, out=None):
    B = z.shape[:-1]
    if out is None:
        out_ = np.empty((*B, 3, 3), dtype=z.dtype)
    else:
        assert out.shape == (*B, 3, 3)
        out_ = out

    z_norm = np.sqrt(np.sum(np.square(z.reshape((-1, 3))), -1)).reshape(B)

    out_[..., 2] = z
    for i in np.ndindex(B):
        z_norm_i = z_norm[i]
        R = out_[i]
        x, y, z = R.T

        if z_norm_i > gs.EPS:
            z /= z_norm_i
        else:
            if up is None or abs(up[i][1]) < 0.5:
                z[:] = 0.0, 1.0, 0.0
            else:
                z[:] = 0.0, 0.0, 1.0

        if up is not None:
            x[:] = np.cross(up[i], z)
        else:
            if abs(z[2]) < 1.0 - gs.EPS:
                # up = (0.0, 0.0, 1.0)
                x[0] = z[1]
                x[1] = -z[0]
                x[2] = 0.0
            else:
                # up = (0.0, 1.0, 0.0)
                x[0] = z[2]
                x[1] = 0.0
                x[2] = -z[0]

        x_norm = np.linalg.norm(x)
        if x_norm > gs.EPS:
            x /= x_norm
            y[:] = np.cross(z, x)
        else:
            # This would only occurs if the user specified non-zero colinear z and up
            R[:] = np.eye(3, dtype=R.dtype)

    return out_


def _tc_z_up_to_R(z: torch.Tensor, up: torch.Tensor | None, eps: float) -> torch.Tensor:
    # Normalize z vectors, falling back to a fixed direction for zero-norm ones
    z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
    z = z / z_norm.clamp(min=eps)
    zero_mask = z_norm < eps
    e_y = torch.tensor((0.0, 1.0, 0.0), device=z.device, dtype=z.dtype)
    if up is None:
        z = torch.where(zero_mask, e_y, z)
    else:
        e_z = torch.tensor((0.0, 0.0, 1.0), device=z.device, dtype=z.dtype)
        up_mask = up[..., 1:2].abs() < 0.5
        z = torch.where(zero_mask & up_mask, e_y, z)
        z = torch.where(zero_mask & ~up_mask, e_z, z)

    # Compute x vectors (first column)
    if up is not None:
        x = torch.cross(torch.broadcast_to(up, z.shape), z, dim=-1)
    else:
        up_mask = z[..., 2].abs() < 1.0 - eps
        x = torch.stack(
            (
                torch.where(up_mask, z[..., 1], z[..., 2]),
                torch.where(up_mask, -z[..., 0], 0.0),
                torch.where(up_mask, 0.0, -z[..., 0]),
            ),
            dim=-1,
        )
    x_norm = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    x = x / x_norm.clamp(min=eps)

    # Fall back to identity for zero-norm x vectors
    R = torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)
    return torch.where(x_norm[..., None] < eps, torch.eye(3, device=z.device, dtype=z.dtype), R)


def z_up_to_R(z, up=None, out=None):
    if isinstance(z, torch.Tensor):
        R = _tc_z_up_to_R(z, up, gs.EPS)
        if out is None:
            return R
        return out.copy_(R)
    else:
        return _np_z_up_to_R(z, up, out)


def pos_lookat_up_to_T(pos, lookat, up):
    if all(isinstance(e, torch.Tensor) for e in (pos, lookat, up) if e is not None):
        T = torch.zeros((*pos.shape[:-1], 4, 4), dtype=pos.dtype, device=pos.device)
        T[..., 3, 3] = 1.0
        T[..., :3, 3] = pos

        z = pos - lookat
        z_up_to_R(z, up=up, out=T[..., :3, :3])
        return T
    elif all(isinstance(e, np.ndarray) for e in (pos, lookat, up) if e is not None):
        T = np.zeros((*pos.shape[:-1], 4, 4), dtype=pos.dtype)
        T[..., 3, 3] = 1.0
        T[..., :3, 3] = pos

        z = pos - lookat
        z_up_to_R(z, up=up, out=T[..., :3, :3])
        return T
    else:
        gs.raise_exception(
            f"all of the inputs must be torch.Tensor or np.ndarray. got: {type(pos)=}, {type(lookat)=}, {type(up)=}"
        )


def T_to_pos_lookat_up(T):
    pos = T[..., :3, 3]
    lookat = T[..., :3, 3] - T[..., :3, 2]
    up = T[..., :3, 1]
    return pos, lookat, up


def euler_to_quat(euler_xyz):
    return xyz_to_quat(np.asarray(euler_xyz), rpy=True, degrees=True)


@nb.jit(nopython=True, cache=True)
def _np_euler_to_R(rpy: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Compute the Rotation Matrix representation of a single or a batch of Yaw-Pitch-Roll Euler angles.

    :param rpy: N-dimensional array whose last dimension gathers the 3 Yaw-Pitch-Roll Euler angles [Roll, Pitch, Yaw].
    :param out: Pre-allocated array in which to store the result. If not provided, a new array is freshly-allocated and
                returned, which is slower.
    """
    assert rpy.ndim >= 1
    if out is None:
        out_ = np.empty((*rpy.shape[:-1], 3, 3), dtype=rpy.dtype)
    else:
        assert out.shape == (*rpy.shape[:-1], 3, 3)
        out_ = out

    cos_rpy, sin_rpy = np.cos(rpy), np.sin(rpy)
    cos_roll, cos_pitch, cos_yaw = cos_rpy[..., 0], cos_rpy[..., 1], cos_rpy[..., 2]
    sin_roll, sin_pitch, sin_yaw = sin_rpy[..., 0], sin_rpy[..., 1], sin_rpy[..., 2]

    out_[..., 0, 0] = cos_pitch * cos_yaw
    out_[..., 0, 1] = -cos_roll * sin_yaw + sin_roll * sin_pitch * cos_yaw
    out_[..., 0, 2] = sin_roll * sin_yaw + cos_roll * sin_pitch * cos_yaw
    out_[..., 1, 0] = cos_pitch * sin_yaw
    out_[..., 1, 1] = cos_roll * cos_yaw + sin_roll * sin_pitch * sin_yaw
    out_[..., 1, 2] = -sin_roll * cos_yaw + cos_roll * sin_pitch * sin_yaw
    out_[..., 2, 0] = -sin_pitch
    out_[..., 2, 1] = sin_roll * cos_pitch
    out_[..., 2, 2] = cos_roll * cos_pitch

    return out_


def euler_to_R(euler_xyz):
    return _np_euler_to_R(np.deg2rad(euler_xyz))


@nb.jit(nopython=True, cache=True)
def _np_quat_to_rotvec(quat: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    assert quat.ndim >= 1
    B = quat.shape[:-1]
    if out is None:
        out_ = np.empty((*B, 3), dtype=quat.dtype)
    else:
        assert out.shape == (*B, 3)
        out_ = out

    # Split real (qw,) and imaginary (qx, qy, qz) quaternion parts
    q_w, q_vec = quat[..., :1], np.ascontiguousarray(quat[..., 1:])

    # Close to the identity, the ratio of the angle to the norm of the imaginary part follows the Taylor series of
    # atan(y) / y (see qd_quat_to_rotvec). Each branch reads safe placeholder values where the other one applies.
    s_sq = np.sum(np.square(q_vec.reshape((-1, 3))), -1).reshape((*B, 1))
    w_sq = np.square(q_w)
    is_series = s_sq < 1e-2 * w_sq
    ratio_sq = np.where(is_series, s_sq, 0.0) / np.where(is_series, w_sq, 1.0)
    inv_sinc_series = np.zeros_like(ratio_sq)
    for coef in [(-1) ** n / (2 * n + 1) for n in range(7, -1, -1)]:
        inv_sinc_series = inv_sinc_series * ratio_sq + coef
    w_abs = np.abs(q_w)
    s = np.sqrt(np.where(is_series, 1.0, s_sq))
    inv_sinc = np.where(
        is_series, 2.0 / np.where(is_series, w_abs, 1.0) * inv_sinc_series, 2.0 * np.arctan2(s, w_abs) / s
    )
    out_[:] = np.where(q_w < 0.0, -1.0, 1.0) * inv_sinc * q_vec

    if out is None:
        return out_
    return None


def _tc_quat_to_rotvec(quat: torch.Tensor) -> torch.Tensor:
    # Same evaluation as '_np_quat_to_rotvec'
    q_w, q_vec = quat[..., :1], quat[..., 1:]
    s_sq = q_vec.square().sum(dim=-1, keepdim=True)
    w_sq = q_w.square()
    is_series = s_sq < 1e-2 * w_sq
    ratio_sq = torch.where(is_series, s_sq, 0.0) / torch.where(is_series, w_sq, 1.0)
    inv_sinc_series = torch.zeros_like(ratio_sq)
    for coef in [(-1) ** n / (2 * n + 1) for n in range(7, -1, -1)]:
        inv_sinc_series = inv_sinc_series * ratio_sq + coef
    w_abs = q_w.abs()
    s = torch.sqrt(torch.where(is_series, 1.0, s_sq))
    inv_sinc = torch.where(
        is_series, 2.0 / torch.where(is_series, w_abs, 1.0) * inv_sinc_series, 2.0 * torch.atan2(s, w_abs) / s
    )
    return torch.where(q_w < 0.0, -1.0, 1.0) * inv_sinc * q_vec


def quat_to_rotvec(quat, out=None):
    """Compute the angle-axis representation of a single or a batch of quaternions (qw, qx, qy, qz).

    The rotation vector has an angle of at most pi.

    Parameters
    ----------
    quat : torch.Tensor | np.ndarray
        N-dimensional array whose last dimension gathers the 4 quaternion coordinates (qw, qx, qy, qz).
    out : np.ndarray, optional
        Pre-allocated array into which to store the result of a numpy input, then returning None. Defaults to None,
        which allocates the returned array.

    Returns
    -------
    rotvec : torch.Tensor | np.ndarray | None
        The rotation vectors, whose last dimension gathers their 3 coordinates.
    """
    if isinstance(quat, torch.Tensor):
        return _tc_quat_to_rotvec(quat)
    if isinstance(quat, np.ndarray):
        return _np_quat_to_rotvec(quat, out)
    gs.raise_exception(f"the input must be either torch.Tensor or np.ndarray. got: {type(quat)=}")


@nb.jit(nopython=True, cache=True)
def rotvec_to_quat(rotvec: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Compute the quaternion representation (qw, qx, qy, qz) of a single or a batch of angle-axis vectors.

    :param rotvec: N-dimensional array whose last dimension gathers the 3 angle-axis components
                   angle * (ax, ay, az).
    :param out: Pre-allocated array into which to store the result. If not provided, a new array is freshly-allocated
                and returned, which is slower.
    """
    assert rotvec.ndim >= 1
    B = rotvec.shape[:-1]
    if out is None:
        out_ = np.empty((*B, 4), dtype=rotvec.dtype)
    else:
        assert out.shape == (*B, 4)
        out_ = out

    # Below an angle of 2, the half-angle terms follow their Taylor series (see qd_half_angle_terms), whose factorials
    # come from 'math.gamma' that numba supports. The closed form reads the angle clamped to that bound, so that it stays
    # finite where the series applies.
    thetasq = np.sum(np.square(rotvec.reshape((-1, 3))), -1).reshape((*B, 1))
    u = 0.25 * thetasq
    cos_half_series = np.zeros_like(u)
    for coef in [(-1.0) ** n / math.gamma(2 * n + 1) for n in range(8, -1, -1)]:
        cos_half_series = cos_half_series * u + coef
    sinc_half_series = np.zeros_like(u)
    for coef in [(-1.0) ** n / math.gamma(2 * n + 2) for n in range(8, -1, -1)]:
        sinc_half_series = sinc_half_series * u + coef
    theta = np.sqrt(np.maximum(thetasq, 4.0))
    is_series = u < 1.0
    out_[..., :1] = np.where(is_series, cos_half_series, np.cos(0.5 * theta))
    out_[..., 1:] = np.where(is_series, 0.5 * sinc_half_series, np.sin(0.5 * theta) / theta) * rotvec

    return out_


@nb.jit(nopython=True, cache=True)
def _np_unit_axis_cos_sin_to_R(x: float, y: float, z: float, c: float, s: float, R: np.ndarray) -> None:
    t = 1.0 - c
    t_xy, t_xz, t_yz = t * x * y, t * x * z, t * y * z
    R[0, 0], R[0, 1], R[0, 2] = t * x**2 + c, t_xy - s * z, t_xz + s * y
    R[1, 0], R[1, 1], R[1, 2] = t_xy + s * z, t * y**2 + c, t_yz - s * x
    R[2, 0], R[2, 1], R[2, 2] = t_xz - s * y, t_yz + s * x, t * z**2 + c


@nb.jit(nopython=True, cache=True)
def axis_angle_to_R(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Compute the rotation matrices of a single or a batch of rotations given as an axis and an angle.

    'axis' holds rotation axes of arbitrary non-zero norm. 'theta' holds one angle per axis in radians, or is a scalar
    for a single axis.
    """
    theta = np.asarray(theta)
    assert axis.shape[:-1] == theta.shape

    out = np.empty((*axis.shape[:-1], 3, 3), dtype=axis.dtype)
    for i in np.ndindex(axis.shape[:-1]):
        x, y, z = axis[i]
        axis_norm_inv = 1.0 / np.sqrt(x**2 + y**2 + z**2)
        c, s = np.cos(theta[i]), np.sin(theta[i])
        _np_unit_axis_cos_sin_to_R(x * axis_norm_inv, y * axis_norm_inv, z * axis_norm_inv, c, s, out[i])

    return out


@nb.jit(nopython=True, cache=True)
def rotvec_to_R(rotvec: np.ndarray) -> np.ndarray:
    """Compute the rotation matrices of a single or a batch of rotation vectors, whose norm is the angle in radians."""
    out = np.empty((*rotvec.shape[:-1], 3, 3), dtype=rotvec.dtype)
    for i in np.ndindex(rotvec.shape[:-1]):
        x, y, z = rotvec[i]
        theta = np.sqrt(x**2 + y**2 + z**2)
        if theta < gs.EPS:
            _np_unit_axis_cos_sin_to_R(0.0, 0.0, 1.0, 1.0, 0.0, out[i])
        else:
            theta_inv = 1.0 / theta
            c, s = np.cos(theta), np.sin(theta)
            _np_unit_axis_cos_sin_to_R(x * theta_inv, y * theta_inv, z * theta_inv, c, s, out[i])

    return out


@nb.jit(nopython=True, cache=True)
def R_to_rotvec(R: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Compute the angle-axis representation of a single or a batch of 3D rotation matrices.

    :param R: N-dimensional array whose last 2 dimensions gathers individual 3D rotation matrices.
    :param out: Pre-allocated array into which to store the result. If not provided, a new array is freshly-allocated
                and returned, which is slower.
    """
    # The quaternion path (Shepperd + arctan2) is preferred over direct Rodrigues formula theta from arccos of trace)
    # because the latter is catastrophically imprecise for near-identity rotations in float32 (the trace is ~3.0 and
    # arccos amplifies rounding).
    return _np_quat_to_rotvec(_np_R_to_quat(R), out=out)


@nb.jit(nopython=True, cache=True)
def z_to_R(v_a: np.ndarray) -> np.ndarray:
    """
    Compute the shortest rotation mapping the z-axis onto a direction, as a rotation matrix.

    It is the rotation of `z_to_quat`, whose docstring describes the handling of the degenerate directions.
    """
    out = np.empty((*v_a.shape[:-1], 3, 3), dtype=v_a.dtype)
    for i in np.ndindex(v_a.shape[:-1]):
        v_x, v_y, v_z = v_a[i]
        R = out[i]

        v_norm = np.sqrt(v_x**2 + v_y**2 + v_z**2)
        if not np.isfinite(v_norm):
            R[:] = np.nan
        elif v_norm < gs.EPS:
            _np_unit_axis_cos_sin_to_R(0.0, 0.0, 1.0, 1.0, 0.0, R)
        else:
            v_norm_inv = 1.0 / v_norm
            v_x, v_y, v_z = v_x * v_norm_inv, v_y * v_norm_inv, v_z * v_norm_inv
            transverse_sq = v_x**2 + v_y**2
            if v_z >= 0.0 or transverse_sq > 0.0:
                # Near -z, 1 + v_z loses its digits to cancellation, so use the equal (1 - v_z) / (v_x^2 + v_y^2)
                f = 1.0 / (1.0 + v_z) if v_z >= 0.0 else (1.0 - v_z) / transverse_sq
                f_xy = -f * v_x * v_y
                R[0, 0], R[0, 1], R[0, 2] = 1.0 - f * v_x**2, f_xy, v_x
                R[1, 0], R[1, 1], R[1, 2] = f_xy, 1.0 - f * v_y**2, v_y
                R[2, 0], R[2, 1], R[2, 2] = -v_x, -v_y, v_z
            else:
                _np_unit_axis_cos_sin_to_R(0.0, 1.0, 0.0, -1.0, 0.0, R)

    return out


@nb.jit(nopython=True, cache=True)
def z_to_quat(v_a: np.ndarray) -> np.ndarray:
    """
    Compute the shortest rotation mapping the z-axis onto a direction, as a quaternion (q_w, q_x, q_y, q_z).

    'v_a' holds a single or a batch of directions of arbitrary norm. A direction whose norm is below `gs.EPS` gives the
    identity. The exact -z direction gives the rotation by pi about the y-axis, out of all the shortest rotations. A
    direction with a non-finite component, or whose squared norm overflows, gives a NaN quaternion.
    """
    out = np.empty((*v_a.shape[:-1], 4), dtype=v_a.dtype)
    for i in np.ndindex(v_a.shape[:-1]):
        v_x, v_y, v_z = v_a[i]
        quat = out[i]

        v_norm = np.sqrt(v_x**2 + v_y**2 + v_z**2)
        if not np.isfinite(v_norm):
            quat[:] = np.nan
        elif v_norm < gs.EPS:
            quat[:] = 1.0, 0.0, 0.0, 0.0
        else:
            v_norm_inv = 1.0 / v_norm
            v_x, v_y, v_z = v_x * v_norm_inv, v_y * v_norm_inv, v_z * v_norm_inv
            if v_z >= 0.0:
                s = np.sqrt(2.0 * (1.0 + v_z))
                s_inv = 1.0 / s
                quat[:] = 0.5 * s, -v_y * s_inv, v_x * s_inv, 0.0
            else:
                # Near -z, 1 + v_z loses cos(theta/2) to cancellation. Recover it from the transverse norm instead.
                transverse_norm = np.sqrt(v_x**2 + v_y**2)
                if transverse_norm > 0.0:
                    sin_half_angle = np.sqrt(0.5 * (1.0 - v_z))
                    axis_scale = sin_half_angle / transverse_norm
                    quat[:] = 0.5 * transverse_norm / sin_half_angle, -v_y * axis_scale, v_x * axis_scale, 0.0
                else:
                    quat[:] = 0.0, 0.0, 1.0, 0.0

                # First order quaternion normalization is accurate enough
                quat *= 0.5 * (3.0 - (quat[0] ** 2 + quat[1] ** 2 + quat[2] ** 2))

    return out


def transform_inertia_by_T(inertia_tensor, T, mass):
    """
    Transform the inertia tensor to the new reference frame.
    """
    R = T[:3, :3]
    t = T[:3, 3]

    # Parallel axis theorem
    translation_inertia = mass * (np.dot(t, t) * np.eye(3) - np.outer(t, t))

    return R @ inertia_tensor @ R.T + translation_inertia


def spherical_to_cartesian(theta: torch.Tensor, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert spherical coordinates to Cartesian coordinates.

    Parameters
    ----------
    theta : torch.Tensor
        Horizontal angles in radians.
    phi : torch.Tensor
        Vertical angles in radians.

    Returns
    -------
    vectors : torch.Tensor
        Vectors in cartesian coordinates as tensor of shape (..., 3).
    """
    cos_phi = torch.cos(phi)

    x = torch.cos(theta) * cos_phi  # forward
    y = torch.sin(theta) * cos_phi  # left
    z = torch.sin(phi)  # up

    return torch.stack([x, y, z], dim=-1)


def random_quaternion(batch_size):
    # Generate three uniform random numbers for each quaternion in the batch
    u1, u2, u3 = np.random.rand(3, batch_size)
    q1 = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
    q2 = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2 * np.pi * u3)
    return np.stack((q1, q2, q3, q4), axis=1)


def generate_grid_points_on_plane(lo: Vec3FType, hi: Vec3FType, normal: Vec3FType, nx: int, ny: int) -> np.ndarray:
    """
    Build an nx-by-ny grid of points on the plane defined by the bounds and normal.

    Parameters
    ----------
    lo: array-like[float, float, float]
        Lower bound of the plane
    hi: array-like[float, float, float]
        Upper bound of the plane
    normal: array-like[float, float, float]
        Normal of the plane
    nx: int
        Number of grid points in x direction
    ny: int
        Number of grid points in y direction

    Returns
    -------
    grid: np.ndarray, shape (ny, nx, 3)
        Grid points on the plane
    """
    # Compute tangent axes
    normal = np.asarray(normal, dtype=gs.np_float)
    n_norm = np.linalg.norm(normal)
    if n_norm < gs.EPS:
        gs.raise_exception(f"normal must be non-zero, got: {normal}")
    normal = normal / n_norm
    t0, t1 = orthogonals(normal)

    # Compute lower and upper bounds in local basis
    rot = np.stack((t0, t1, normal), axis=0, dtype=gs.np_float)
    bounds = np.stack((lo, hi), axis=1, dtype=gs.np_float)
    (lo_u, hi_u), (lo_v, hi_v), (lo_w, hi_w) = rot @ bounds

    # Make sure that bounds are orthogonal to plane normal
    extent_w = abs(hi_w - lo_w)
    if extent_w > gs.EPS:
        gs.logger.warning(f"Bounds does not lie on a plane orthogonal to normal (normal-axis mismatch={extent_w:.6e}).")
    plane_w = 0.5 * (lo_w + hi_w)

    # Sample point grid on plane
    u_vals = np.linspace(lo_u, hi_u, num=nx, dtype=gs.np_float)
    v_vals = np.linspace(lo_v, hi_v, num=ny, dtype=gs.np_float)
    vv, uu = np.meshgrid(v_vals, u_vals, indexing="ij")
    grid = t0 * np.expand_dims(uu, axis=-1) + t1 * np.expand_dims(vv, axis=-1) + normal * plane_w

    return grid


def generate_ring_points_on_sphere(
    radius: float,
    cap_axis: tuple[float, float, float],
    n_rings: int,
    arc_spacing: float,
    return_normals: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Build ``n_rings`` concentric latitude rings on the upper spherical cap (pole at ``cap_axis``).

    Ring index 0 is the pole; ring ``n_rings - 1`` is the equatorial plane of the cap. The number of
    samples on each ring is chosen from the ring circumference and ``arc_spacing``.

    Parameters
    ----------
    radius : float
        Radius of points on the sphere, used to determine the number of points on each ring.
    cap_axis : (float, float, float)
        Unit-ish axis from sphere center toward the dome pole (probes lie on the cap around this axis).
    n_rings : int
        Number of latitude rings, including the pole as a degenerate ring.
    arc_spacing : float
        Target arc length between neighboring probes along each ring.
    return_normals : bool
        Whether to return the normal vectors of the points.

    Returns
    -------
    points : np.ndarray, shape (N, 3)
        Points on the sphere surface.
    normals : np.ndarray, shape (N, 3), optional
        Normal vectors of the points. Only returned if ``return_normals`` is True.
    """
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if n_rings < 1:
        raise ValueError(f"n_rings must be >= 1, got {n_rings}")
    if arc_spacing <= 0.0:
        raise ValueError(f"probe_arc_spacing must be positive, got {arc_spacing}")

    pole = np.asarray(cap_axis, dtype=gs.np_float)
    p_norm = float(np.linalg.norm(pole))
    if p_norm < gs.EPS:
        raise ValueError("cap_axis must be non-zero")
    pole = pole / p_norm
    t0, t1 = orthogonals(pole)

    pts: list[np.ndarray] = []
    denom = max(n_rings - 1, 1)
    for i in range(n_rings):
        theta = (i / denom) * (0.5 * np.pi)
        sin_t, cos_t = np.sin(theta), np.cos(theta)
        ring_r = radius * sin_t
        circ = 2.0 * np.pi * ring_r
        if ring_r <= radius * gs.EPS:
            n_pts = 1
        else:
            n_pts = max(3, int(np.ceil(circ / arc_spacing)))
        for j in range(n_pts):
            psi = (j / n_pts) * (2.0 * np.pi)
            direction = sin_t * (np.cos(psi) * t0 + np.sin(psi) * t1) + cos_t * pole
            pts.append(radius * direction)

    points = np.stack(pts, axis=0)
    if not return_normals:
        return points
    normals = points / radius
    return points, normals


# ------------------------------------------------------------------------------------
# ------------------------------------- misc ----------------------------------------
# ------------------------------------------------------------------------------------


def zero_pos():
    return np.zeros(3, dtype=gs.np_float)


def identity_quat():
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=gs.np_float)


def tc_zero_pos():
    return torch.zeros(3, dtype=gs.tc_float, device=gs.device)


def tc_identity_quat():
    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=gs.tc_float, device=gs.device)


def nowhere():
    # let's inject a bit of humor here
    return np.array([2333333, 6666666, 5201314], dtype=gs.np_float)


def default_solver_params():
    """
    Default constraint solver parameters ``(timeconst, dampratio, dmin, dmax, width, mid, power)``.

    The constraint reference acceleration is computed as ``aref = -b * vel - k * imp * pos``, where:

    - ``b = 2 / (dmax * timeconst)`` controls velocity damping (energy-dissipating). Depends only on ``timeconst``.
    - ``k = 1 / (dmax² * timeconst² * dampratio²)`` controls position stiffness (energy-conserving elastic spring).

    Despite its name, ``dampratio`` does **not** control damping — it scales the spring stiffness ``k``. Smaller
    ``dampratio`` yields a stiffer spring (more elastic bounce), while larger values yield a softer, more compliant
    contact. Setting ``dampratio`` to zero is forbidden as it removes the elastic restoring force entirely. Use a
    small positive value (e.g. ``0.01``) with a large ``timeconst`` (e.g. ``1.0``) for nearly undamped elastic contact.

    The impedance parameters ``(dmin, dmax, width, mid, power)`` control the depth-dependent constraint rigidity.

    Reference: https://mujoco.readthedocs.io/en/latest/modeling.html#solver-parameters
    """
    return np.array([0.0, 1.0, 9.0e-01, 9.5e-01, 1.0e-03, 5.0e-01, 2.0])


def default_dofs_kp(n=6):
    return np.full((n,), fill_value=100.0, dtype=gs.np_float)


def default_dofs_kv(n=6):
    return np.full((n,), fill_value=10.0, dtype=gs.np_float)


class SpatialHashGrid(Data, kind=DataKind.SCRATCH, shape=(HASH_SLOTS, ENVS)):
    """
    The particles of every environment sorted by the cell of a uniform grid they lie in, for neighbour queries.

    A cell of integer coordinates hashes to one of the slots, whose particles take the sorted indices from
    `slots_particle_start` to `slots_particle_start + slots_n_particles` (see func_hash_sort_particles).
    `particles_idx` is the particle each sorted index holds, and `n_particles` the number of active particles of each
    environment, which take the first sorted indices. A substep sorts the particles anew from the positions it starts
    from, which it moves afterward.
    """

    slots_n_particles: qd.Tensor = field(int)
    slots_particle_start: qd.Tensor = field(int)
    particles_idx: qd.Tensor = field(int, shape=(PARTICLES, ENVS))
    n_particles: qd.Tensor = field(int, shape=(ENVS,))
    # The particle count and the first sorted index of each span of consecutive slots, and of each group of consecutive
    # spans (see hash_grid_sizes)
    spans_n_particles: qd.Tensor = field(int, shape=(HASH_SPANS, ENVS))
    spans_particle_start: qd.Tensor = field(int, shape=(HASH_SPANS, ENVS))
    groups_n_particles: qd.Tensor = field(int, shape=(HASH_GROUPS, ENVS))
    groups_particle_start: qd.Tensor = field(int, shape=(HASH_GROUPS, ENVS))
    # The particle each sorted index holds before the particles of each slot are put in ascending order of index
    slots_particles_idx: qd.Tensor = field(int, shape=(PARTICLES, ENVS))
    cell_size: qd.Tensor = field(float, shape=(), kind=DataKind.CONSTANT)
    grid_res: qd.Tensor = field((int, 3), shape=(), kind=DataKind.CONSTANT)
    # The slot of each particle, -1 for an inactive one (see func_sort_particles_by_slot)
    particles_slot_idx: qd.Tensor = field(int, shape=(PARTICLES, ENVS))


def hash_grid_sizes(n_slots: int) -> dict[str, int]:
    """Return the sizes a spatial hash grid of a number of slots is built with (see SpatialHashGrid)."""
    # The slots split into spans of about the cube root of their number, and the spans into groups as long, which
    # keeps every part of the parallel sum of the slot sizes to that length
    part_len = math.ceil(n_slots ** (1 / 3))
    n_spans = math.ceil(n_slots / part_len)
    return dict(hash_slots=n_slots, hash_spans=n_spans, hash_groups=math.ceil(n_spans / part_len))


@qd.func
def func_hash_sort_particles(particles_pos: qd.Tensor, particles_is_active: qd.Tensor, hash_grid: SpatialHashGrid):
    """
    Sort the active particles of every environment by the slot of the hash grid their position falls in.

    Called at the top level of a kernel, whose loops it runs in parallel (see func_sort_particles_by_slot).
    """
    for i_p, i_b in qd.ndrange(particles_pos.shape[0], hash_grid.slots_n_particles.shape[1]):
        i_s = -1
        if particles_is_active[i_p, i_b]:
            i_s = func_hash_pos_to_slot(particles_pos[i_p, i_b], hash_grid)
        hash_grid.particles_slot_idx[i_p, i_b] = i_s

    func_sort_particles_by_slot(hash_grid)


@qd.func
def func_sort_particles_by_slot(hash_grid: SpatialHashGrid):
    """
    Sort the particles of every environment by the slot `particles_slot_idx` gives them, leaving out those of slot -1.

    The particles sorted take the sorted indices 0 to `n_particles - 1`, those of a slot following each other in
    ascending order of index, and `particles_idx` receives the particle of each sorted index. Called at the top level of
    a kernel, whose loops it runs in parallel.
    """
    n_slots, B = hash_grid.slots_n_particles.shape[0], hash_grid.slots_n_particles.shape[1]
    # The slot starts are all written before they are read, so the counts alone start from zero
    for i_s, i_b in qd.ndrange(n_slots, B):
        hash_grid.slots_n_particles[i_s, i_b] = 0

    for i_p, i_b in qd.ndrange(*hash_grid.particles_slot_idx.shape):
        i_s = hash_grid.particles_slot_idx[i_p, i_b]
        if i_s >= 0:
            qd.atomic_add(hash_grid.slots_n_particles[i_s, i_b], 1)

    # The slots of each environment are stored in slot order, so that the particles of neighbouring cells are close in
    # memory, and identical environments store the same particle at the same sorted index, which the parallel threads
    # running over the environments of one index read side by side. The slot starts are an exclusive prefix sum of the
    # slot sizes, summed over spans of consecutive slots and over groups of consecutive spans in parallel, so that the
    # serial part of the sum runs over the groups alone.
    n_spans, n_groups = hash_grid.spans_n_particles.shape[0], hash_grid.groups_n_particles.shape[0]
    n_slots_span = (n_slots + n_spans - 1) // n_spans
    n_spans_group = (n_spans + n_groups - 1) // n_groups
    for i_span, i_b in qd.ndrange(n_spans, B):
        n_particles = 0
        for i_s in range(i_span * n_slots_span, qd.min((i_span + 1) * n_slots_span, n_slots)):
            n_particles = n_particles + hash_grid.slots_n_particles[i_s, i_b]
        hash_grid.spans_n_particles[i_span, i_b] = n_particles

    for i_group, i_b in qd.ndrange(n_groups, B):
        n_particles = 0
        for i_span in range(i_group * n_spans_group, qd.min((i_group + 1) * n_spans_group, n_spans)):
            n_particles = n_particles + hash_grid.spans_n_particles[i_span, i_b]
        hash_grid.groups_n_particles[i_group, i_b] = n_particles

    for i_b in range(B):
        n_particles = 0
        for i_group in range(n_groups):
            hash_grid.groups_particle_start[i_group, i_b] = n_particles
            n_particles = n_particles + hash_grid.groups_n_particles[i_group, i_b]
        hash_grid.n_particles[i_b] = n_particles

    for i_group, i_b in qd.ndrange(n_groups, B):
        i_p_start = hash_grid.groups_particle_start[i_group, i_b]
        for i_span in range(i_group * n_spans_group, qd.min((i_group + 1) * n_spans_group, n_spans)):
            hash_grid.spans_particle_start[i_span, i_b] = i_p_start
            i_p_start = i_p_start + hash_grid.spans_n_particles[i_span, i_b]

    for i_span, i_b in qd.ndrange(n_spans, B):
        i_p_start = hash_grid.spans_particle_start[i_span, i_b]
        for i_s in range(i_span * n_slots_span, qd.min((i_span + 1) * n_slots_span, n_slots)):
            hash_grid.slots_particle_start[i_s, i_b] = i_p_start
            i_p_start = i_p_start + hash_grid.slots_n_particles[i_s, i_b]

    for i_p, i_b in qd.ndrange(*hash_grid.particles_slot_idx.shape):
        i_s = hash_grid.particles_slot_idx[i_p, i_b]
        if i_s >= 0:
            i_p_ = qd.atomic_add(hash_grid.slots_particle_start[i_s, i_b], 1)
            hash_grid.slots_particles_idx[i_p_, i_b] = i_p

    # The atomic increments above left every slot start at the end of its range
    for i_s, i_b in qd.ndrange(n_slots, B):
        hash_grid.slots_particle_start[i_s, i_b] = (
            hash_grid.slots_particle_start[i_s, i_b] - hash_grid.slots_n_particles[i_s, i_b]
        )

    # The atomic increments fill each slot in the order the threads reach it, which varies from one run to the next.
    # Ranking the particles of a slot by index fixes the order in which the neighbour queries sum over them, so that
    # the same state steps on bit-identically.
    for i_p, i_b in qd.ndrange(*hash_grid.particles_slot_idx.shape):
        i_s = hash_grid.particles_slot_idx[i_p, i_b]
        if i_s >= 0:
            i_p_start = hash_grid.slots_particle_start[i_s, i_b]
            rank = 0
            for i_p_ in range(i_p_start, i_p_start + hash_grid.slots_n_particles[i_s, i_b]):
                if hash_grid.slots_particles_idx[i_p_, i_b] < i_p:
                    rank += 1
            hash_grid.particles_idx[i_p_start + rank, i_b] = i_p


@qd.func
def func_hash_pos_to_cell(pos: qd.types.vector(3), hash_grid: SpatialHashGrid):
    """Return the integer coordinates of the cell of the hash grid a position lies in."""
    return qd.floor(pos / hash_grid.cell_size[None], gs.qd_int)


@qd.func
def func_hash_grid_to_slot(cell, hash_grid: SpatialHashGrid):
    """
    Return the slot of the hash grid a cell of integer coordinates hashes to.

    The grid wraps around along each axis, so that the cells of a run along an axis shorter than the resolution of the
    grid hash to distinct slots (see func_count_distinct_cells).
    """
    return func_hash_cell_to_slot(func_hash_wrap_cell(cell, hash_grid), hash_grid)


@qd.func
def func_hash_wrap_cell(cell, hash_grid: SpatialHashGrid):
    """Return the cell of integer coordinates wrapped into the grid along each axis."""
    return cell % hash_grid.grid_res[None]


@qd.func
def func_hash_cell_to_slot(cell, hash_grid: SpatialHashGrid):
    """
    Return the slot of a cell wrapped into the grid along each axis, or past it by less than one grid resolution.

    A neighbour search wraps the first cell of its run once (see func_hash_wrap_cell), and the cells after it with a
    subtraction rather than a modulo.
    """
    grid_res = hash_grid.grid_res[None]
    cell_wrapped = qd.select(cell >= grid_res, cell - grid_res, cell)
    return cell_wrapped[0] * grid_res[1] * grid_res[2] + cell_wrapped[1] * grid_res[2] + cell_wrapped[2]


@qd.func
def func_count_distinct_cells(n_cells: int, hash_grid: SpatialHashGrid):
    """
    Return how many of a run of consecutive cells along each axis hash to distinct slots, the grid wrapping around.

    A neighbour search over the run visits each slot once by looping over that many cells along each axis.
    """
    return qd.min(qd.Vector([n_cells, n_cells, n_cells], dt=gs.qd_int), hash_grid.grid_res[None])


@qd.func
def func_hash_pos_to_slot(pos: qd.types.vector(3), hash_grid: SpatialHashGrid):
    """Return the slot of the hash grid a position falls in."""
    return func_hash_grid_to_slot(func_hash_pos_to_cell(pos, hash_grid), hash_grid)


@nb.jit(nopython=True, cache=True)
def cubic_spline_1d(x, y, xv):
    """
    Evaluate a 1D cubic spline at specified points.

    Constructs a cubic spline interpolation of the input data `(x, y)` and
    evaluates it at `xv`. The spline is C² continuous and uses **not-a-knot**
    boundary conditions, producing a smooth curve that passes through all data points.

    Parameters
    ----------
    x : array_like, shape (n,)
        Strictly increasing x-coordinates of the data points.
    y : array_like, shape (n,) or (n, m)
        Corresponding y-coordinates. Multiple columns can be provided for
        simultaneous interpolation of multiple datasets.
    xv : array_like
        Points at which to evaluate the spline.

    Returns
    -------
    yv : ndarray, shape (len(xv),) or (len(xv), m)
        Interpolated values at `xv`.
    """
    assert len(x) == len(y)
    y_2d = y[:, None] if y.ndim == 1 else y
    n, m = y_2d.shape
    h = np.diff(x)

    # Not-a-knot reduces to a line through two knots and to the unique parabola through three.
    # The banded solve below needs at least four.
    c = np.zeros((n, m), dtype=gs.np_float)
    if n == 3:
        c[:] = ((y_2d[2] - y_2d[1]) / h[1] - (y_2d[1] - y_2d[0]) / h[0]) / (h[0] + h[1])
    elif n > 3:
        # Band storage: only store the non-zero diagonals
        # band[0] = 2nd lower diagonal (only element at (2, 0))
        # band[1] = 1st lower diagonal
        # band[2] = main diagonal
        # band[3] = 1st upper diagonal
        # band[4] = 2nd upper diagonal (only element at (n - 3, n - 1))
        band = np.zeros((5, n), dtype=gs.np_float)
        rhs = np.zeros((n, m), dtype=gs.np_float)

        # Not-a-knot boundary conditions
        band[2, 0], band[3, 0], band[4, 0] = h[1], -(h[0] + h[1]), h[0]
        band[0, n - 1], band[1, n - 1], band[2, n - 1] = h[-1], -(h[-2] + h[-1]), h[-2]

        # Interior points
        for i in range(1, n - 1):
            band[1, i], band[2, i], band[3, i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            rhs[i] = 3 * ((y_2d[i + 1] - y_2d[i]) / h[i] - (y_2d[i] - y_2d[i - 1]) / h[i - 1])

        # Specialized Gaussian elimination with band storage
        for k in range(n - 1):
            pivot = band[2, k]
            if k + 1 < n:
                factor = band[1, k + 1] / pivot
                band[2, k + 1] -= factor * band[3, k]
                if k + 2 < n:
                    band[3, k + 1] -= factor * band[4, k]
                rhs[k + 1] -= factor * rhs[k]
            if k == n - 3:
                factor = band[0, n - 1] / pivot
                band[1, n - 1] -= factor * band[3, k]
                band[2, n - 1] -= factor * band[4, k]
                rhs[n - 1] -= factor * rhs[k]

        # Back substitution
        c[n - 1] = rhs[n - 1] / band[2, n - 1]
        c[n - 2] = (rhs[n - 2] - band[3, n - 2] * c[n - 1]) / band[2, n - 2]
        for i in range(n - 3, -1, -1):
            c[i] = rhs[i] - band[3, i] * c[i + 1]
            if i + 2 < n and band[4, i] != 0:
                c[i] -= band[4, i] * c[i + 2]
            c[i] /= band[2, i]

    # Solve for b and d
    b = (y_2d[1:] - y_2d[:-1]) / h[:, None] - h[:, None] * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h[:, None])

    # Evaluate spline at xv
    xv = np.atleast_1d(xv)
    ix = np.clip(np.searchsorted(x[1:], xv), 0, n - 2)
    dx = (xv - x[ix])[:, None]
    return y_2d[ix] + b[ix] * dx + c[ix] * dx**2 + d[ix] * dx**3


@nb.jit(nopython=True, cache=True)
def orthogonals(a) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns orthogonal vectors `b` and `c`, given a normal vector `a`.

    Note that `a` is assumed to be normalized.
    """
    B = a.shape[:-1]

    a_1d = a.reshape((-1, 3))
    a_x, a_y, a_z = a_1d[:, 0], a_1d[:, 1], a_1d[:, 2]

    b1 = np.stack((-a_x * a_y, 1.0 - a_y**2, -a_z * a_y), axis=-1)
    b2 = np.stack((-a_x * a_z, -a_y * a_z, 1.0 - a_z**2), axis=-1)
    b_1d = np.where(np.abs(a_y).reshape((-1, 1)) < 0.5, b1, b2)
    b_1d /= np.sqrt(np.sum(np.square(b_1d), -1)).reshape((-1, 1))

    return np.cross(b_1d, a_1d).reshape((*B, 3)), b_1d.reshape((*B, 3))


@qd.func
def qd_hash01(k0, k1, k2, k3):
    """Counter-based hash to [0, 1): value depends only on the four keys, never on thread scheduling, so kernels
    drawing from it stay bitwise deterministic under any parallel execution."""
    h = qd.cast(k0, qd.u32) * qd.u32(0x9E3779B1)
    h = (h ^ qd.cast(k1, qd.u32)) * qd.u32(0x85EBCA77)
    h = (h ^ qd.cast(k2, qd.u32)) * qd.u32(0xC2B2AE3D)
    h = (h ^ qd.cast(k3, qd.u32)) * qd.u32(0x27D4EB2F)
    h = h ^ (h >> qd.u32(15))
    h = h * qd.u32(0x2C1B3C6D)
    h = h ^ (h >> qd.u32(12))
    return qd.cast(h >> qd.u32(8), gs.qd_float) * (1.0 / 16777216.0)


@qd.func
def qd_hash_randn(k0, k1, k2, k3):
    """Counter-based standard normal draw from two independent ``qd_hash01`` keys (Box-Muller transform)."""
    u1 = qd.max(qd_hash01(k0, k1, k2, k3), gs.qd_float(1.0 / 16777216.0))
    u2 = qd_hash01(k0, k1, k2, qd.cast(k3, qd.u32) ^ qd.u32(0x517CC1B7))
    return qd.sqrt(gs.qd_float(-2.0) * qd.log(u1)) * qd.cos(gs.qd_float(2.0 * math.pi) * u2)


@qd.kernel(fastcache=True)
def _kernel_hash_fill(
    k0: int,
    k1: int,
    k3_offset: int,
    k3_stride: int,
    out: qd.types.ndarray(ndim=2),
    is_normal: qd.template(),
):
    """Fill a ``(B, N)`` tensor with counter-based uniform or standard-normal draws."""
    for i_b, i_n in qd.ndrange(out.shape[0], out.shape[1]):
        k3 = k3_offset + i_n * k3_stride
        if qd.static(is_normal):
            out[i_b, i_n] = qd_hash_randn(k0, k1, i_b, k3)
        else:
            out[i_b, i_n] = qd_hash01(k0, k1, i_b, k3)


def hash_fill(
    shape: tuple[int, ...],
    k0: int,
    k1: int,
    k3_offset: int,
    k3_stride: int = 8,
    *,
    is_normal: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Allocate a tensor filled with deterministic counter-based uniform or standard-normal draws via ``qd_hash01``."""
    out = torch.empty(
        shape,
        dtype=gs.tc_float if dtype is None else dtype,
        device=gs.device if device is None else device,
    )
    _kernel_hash_fill(k0, k1, k3_offset, k3_stride, out.reshape((shape[0], -1)), is_normal=is_normal)
    if gs.backend == gs.metal:
        qd.sync()
    return out


def fisheye_angle_range(distortion):
    """Return the widest angle to the line of sight that a fisheye lens of the Kannala-Brandt model images.

    The image of a ray lies at the distance theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8) from the
    principal point, in units of the focal lengths. The lens images the angles up to pi, or up to the first angle where
    that distance stops growing, beyond which the polynomial maps two angles onto one distance.

    Parameters
    ----------
    distortion : (4,) float
        The distortion coefficients (k1, k2, k3, k4).

    Returns
    -------
    max_angle : float
        The widest angle imaged, in radians.
    max_distance : float
        The distance from the principal point at which it is imaged, in units of the focal lengths.
    """
    k1, k2, k3, k4 = distortion
    # The slope of the distance, as a polynomial of theta^2, the highest degree first
    slope_roots = np.roots((9.0 * k4, 7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0))
    slope_roots = slope_roots[(np.abs(slope_roots.imag) < 1e-12) & (slope_roots.real > 0.0)].real
    max_angle = np.sqrt(slope_roots).min(initial=np.pi)
    theta2 = max_angle**2
    max_distance = max_angle * (1.0 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))))
    return max_angle, max_distance


def fisheye_pixels_to_rays(pixels, intrinsics, distortion):
    """Return the rays that pixels of a fisheye camera see, following the Kannala-Brandt model of OpenCV.

    A ray making an angle theta with the line of sight reaches the image at the distance
    theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8) from the principal point, in units of the focal
    lengths. The angle is the root of that polynomial, which a few Newton iterations reach for the small coefficients of
    a calibrated lens.

    Parameters
    ----------
    pixels : (..., 2) float
        The positions (u, v) in the image, in pixels from its top-left corner, the rows going down.
    intrinsics : (4,) float
        The focal lengths and the principal point (fx, fy, cx, cy), in pixels.
    distortion : (4,) float
        The distortion coefficients (k1, k2, k3, k4).

    Returns
    -------
    rays : (..., 3) float
        The unit direction of the ray of each pixel, in the frame of the camera of OpenCV: z along the line of sight, x
        to the right and y down the image.
    angles : (...,) float
        The angle of each ray to the line of sight, infinite for a position that no ray reaches (see
        'fisheye_angle_range').
    """
    fx, fy, cx, cy = intrinsics
    k1, k2, k3, k4 = distortion
    xy = (pixels - np.array((cx, cy))) / np.array((fx, fy))
    theta_d = np.linalg.norm(xy, axis=-1)
    # The distance grows with the angle up to the widest one imaged, within which the Newton iterations stay
    max_angle, max_distance = fisheye_angle_range(distortion)
    theta = np.minimum(theta_d, max_angle)
    for _ in range(10):
        theta2 = theta**2
        residual = theta * (1.0 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))) - theta_d
        slope = 1.0 + theta2 * (3.0 * k1 + theta2 * (5.0 * k2 + theta2 * (7.0 * k3 + theta2 * 9.0 * k4)))
        theta = np.clip(theta - residual / np.maximum(slope, 1e-6), 0.0, max_angle)
    radial = np.divide(xy, theta_d[..., None], out=np.zeros_like(xy), where=theta_d[..., None] > 0.0)
    rays = np.concatenate((radial * np.sin(theta)[..., None], np.cos(theta)[..., None]), axis=-1)
    # A position beyond the image of the widest angle sees no ray
    angles = np.where(theta_d > max_distance, np.inf, theta)
    return rays, angles


def pixels_ray_cosine(res, intrinsics, distortion=None):
    """Return the cosine of the angle between the ray of each pixel of a camera and its line of sight.

    The cosine converts a distance along the ray of a pixel into a depth along the line of sight. It is negative for a
    fisheye ray pointing backwards.

    Parameters
    ----------
    res : tuple of int, shape (2,)
        The resolution of the camera, as (width, height).
    intrinsics : (4,) float
        The focal lengths and the principal point (fx, fy, cx, cy), in pixels.
    distortion : (4,) float, optional
        The distortion coefficients of a fisheye camera (see 'fisheye_pixels_to_rays'), None for a pinhole camera.

    Returns
    -------
    cosine : (height, width) float
        The cosine of each pixel, rows from the top of the image.
    """
    width, height = res
    fx, fy, cx, cy = intrinsics
    v, u = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
    if distortion is not None:
        rays, _ = fisheye_pixels_to_rays(np.stack((u, v), axis=-1), intrinsics, distortion)
        return rays[..., 2]
    return 1.0 / np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
