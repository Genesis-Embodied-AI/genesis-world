"""
Cloth material for thin shell/membrane simulation.

Supports both the native Incremental Potential Contact (IPC) coupler (Baraff-Witkin membrane with strain limiting and
quadratic or dihedral-angle bending) and the legacy external IPC coupler.
"""

import math
from typing import Literal

import quadrants as qd

import genesis as gs
from genesis.options.contact import ContactElement
from genesis.typing import NonNegativeFloat, PositiveFloat

from .base import Base


class Cloth(Base):
    """
    Cloth material for thin shell/membrane simulation using Incremental Potential Contact (IPC).

    When used with ``NativeIPCCouplerOptions``, the membrane resists stretch and shear separately (Baraff-Witkin) with
    cubic strain limiting under tension, and bending resists folding across interior hinges. When used with the legacy
    ``IPCCouplerOptions``, ``nu``, ``bending_stiffness``, and ``model`` configure the external backend.

    Parameters
    ----------
    E : float, optional
        Young's modulus (Pa), controlling membrane stretch stiffness. Higher values make the cloth less stretchy at the
        cost of stiffer linear solves. Defaults to 1e4.
    nu : float, optional
        Poisson's ratio (used by the legacy external IPC coupler). Defaults to 0.49.
    rho : float, optional
        Material density (kg/m^3). Defaults to 200.
    thickness : float, optional
        Half thickness of the shell (m) for mass and bending (full shell thickness is ``2 * thickness``). Defaults to
        0.001.
    shear_modulus : float | None, optional
        Effective shear modulus of the membrane (Pa) for native IPC. If None, uses ``E / 2``. Defaults to None.
    strain_limit_multiplier : float, optional
        Strength of cubic strain limiting relative to stretch stiffness under tension. Larger values keep the cloth
        closer to inextensible at the cost of a stiffer solve, and 0 disables it. Defaults to 100.
    bending : str | None, optional
        Bending model for native IPC: ``"quadratic"`` (fast, exact for flat rest shapes under small folds),
        ``"hinge"`` (dihedral angle, accurate for large folds and curved rest shapes at higher solve cost), or None for
        no bending. Defaults to ``"quadratic"``.
    bending_E : float | None, optional
        Young's modulus of bending (Pa) over the full thickness of the shell. If None, uses ``E``. Defaults to None.
    contact_thickness : float | None, optional
        Minimum contact gap maintained between the cloth and other surfaces (m). If None, uses ``thickness``. Defaults
        to None.
    bending_stiffness : float | None, optional
        Bending resistance coefficient (used by the legacy external IPC coupler). Defaults to None.
    model : str, optional
        FEM material model (kept for compatibility with the legacy external IPC coupler). Defaults to
        ``"stable_neohookean"``.
    friction_mu : float, optional
        Friction coefficient of contacts. Defaults to 0.05.
    contact_resistance : float | None, optional
        Contact stiffness override (Pa). If None, uses the coupler default. Defaults to None.
    contact_element : ContactElement | None, optional
        The contact element of the entities of this material in ``NativeIPCCouplerOptions.contact_tabular``, which
        sets their friction, contact stiffness and adhesion against every other element. If None, the default element
        of the tabular. Defaults to None.
    """

    E: PositiveFloat = 1e4
    nu: PositiveFloat = 0.49
    rho: PositiveFloat = 200.0
    thickness: PositiveFloat = 0.001
    shear_modulus: PositiveFloat | None = None
    strain_limit_multiplier: NonNegativeFloat = 100.0
    bending: Literal["quadratic", "hinge"] | None = "quadratic"
    bending_E: NonNegativeFloat | None = None
    contact_thickness: NonNegativeFloat | None = None
    bending_stiffness: NonNegativeFloat | None = None
    model: Literal["linear", "stable_neohookean", "linear_corotated"] = "stable_neohookean"
    friction_mu: NonNegativeFloat = 0.05
    contact_element: ContactElement | None = None


# ------------------------------------------------------------------------------------
# ------------------------------------ membrane --------------------------------------
# ------------------------------------------------------------------------------------

# The deformation gradient F of a triangle maps its rest plane to the world, F = [x2 - x1, x3 - x1] D^-1 with D the
# edges of the triangle at rest in its own plane. Its columns f_u and f_v are the images of the two rest axes, and its
# Hessians act on vec(F) = [f_u; f_v].


@qd.func
def func_triangle_deformation_gradient(
    x1: qd.types.vector(3), x2: qd.types.vector(3), x3: qd.types.vector(3), rest_inv: qd.types.matrix(2, 2)
):
    """Compute the 3x2 deformation gradient of a triangle from its vertices and the inverse of its rest edges."""
    return qd.Matrix.cols([x2 - x1, x3 - x1]) @ rest_inv


@qd.func
def func_baraff_witkin_energy(
    F: qd.types.matrix(3, 2), stretch_stiffness: float, shear_stiffness: float, strain_limit_multiplier: float
) -> float:
    """
    Compute the Baraff-Witkin energy density of a membrane with strain limiting.

    The stretch of each rest axis is |f| - 1, its energy the stretch squared plus 'strain_limit_multiplier' times its
    cube under tension. The shear is f_u . f_v, its energy its square. The density is 'stretch_stiffness' times the
    stretch energy plus 'shear_stiffness' times the shear energy.
    """
    f_u = F[:, 0]
    f_v = F[:, 1]
    stretch = qd.Vector([f_u.norm(), f_v.norm()]) - 1.0
    tension = qd.max(stretch, 0.0)
    shear = f_u.dot(f_v)
    stretch_energy = stretch.dot(stretch) + strain_limit_multiplier * (tension * tension).dot(tension)
    return stretch_stiffness * stretch_energy + shear_stiffness * shear * shear


@qd.func
def func_baraff_witkin_gradient_hessian(
    F: qd.types.matrix(3, 2), stretch_stiffness: float, shear_stiffness: float, strain_limit_multiplier: float
):
    """
    Compute the gradient and the positive semi-definite Hessian of the Baraff-Witkin energy density in the deformation
    gradient.

    The stretch of an axis keeps its curvature along f, and its curvature across f under tension only, where it is
    positive. The shear Hessian is projected analytically onto its positive eigenspace. Returns the 3x2 gradient and
    the 6x6 Hessian in vec(F).
    """
    EPS = qd.static(1e-30)
    f_u = F[:, 0]
    f_v = F[:, 1]
    shear = f_u.dot(f_v)

    # Stretch of each axis, independent of the other one
    gradient_u = qd.Vector.zero(gs.qd_float, 3)
    gradient_v = qd.Vector.zero(gs.qd_float, 3)
    hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    for i_axis in qd.static(range(2)):
        f = f_u if i_axis == 0 else f_v
        length = f.norm()
        if length > EPS:
            coefficient = 1.0 - 1.0 / length
            across = gs.qd_float(0.0)
            along = gs.qd_float(2.0)
            if length > 1.0:
                coefficient = coefficient + 1.5 * strain_limit_multiplier * (length + 1.0 / length - 2.0)
                across = (2.0 + 3.0 * strain_limit_multiplier * (length - 1.0)) * (length - 1.0) / length
                along = (2.0 + 3.0 * strain_limit_multiplier * (length * length - 1.0)) / length
            direction = f / length
            block = across * identity3 + along * direction.outer_product(direction)
            if i_axis == 0:
                gradient_u = 2.0 * coefficient * f
            else:
                gradient_v = 2.0 * coefficient * f
            hessian[3 * i_axis : 3 * i_axis + 3, 3 * i_axis : 3 * i_axis + 3] = stretch_stiffness * block
    gradient = stretch_stiffness * qd.Matrix.cols([gradient_u, gradient_v]) + (2.0 * shear_stiffness * shear) * (
        qd.Matrix.cols([f_v, f_u])
    )

    # Shear: the exact Hessian 2 (g g^T + I6 S), with S swapping the two columns and g = vec(F S), keeps its two
    # eigenvalues of the eigenspace of S of the sign of I6 and its largest one, along q0
    swap = qd.Matrix.zero(gs.qd_float, 6, 6)
    swap[0:3, 3:6] = identity3
    swap[3:6, 0:3] = identity3
    g = qd.Vector.zero(gs.qd_float, 6)
    g[0:3] = f_v
    g[3:6] = f_u
    norm_sq = f_u.norm_sqr() + f_v.norm_sqr()
    eigenvalue_max = 0.5 * (norm_sq + qd.sqrt(norm_sq * norm_sq + 12.0 * shear * shear))
    q0 = shear * (swap @ g) + eigenvalue_max * g
    q0_norm = q0.norm()
    if q0_norm > EPS:
        q0 = q0 / q0_norm
        sign = qd.select(shear >= 0.0, 1.0, -1.0)
        eigenspace = 0.5 * (qd.Matrix.identity(gs.qd_float, 6) + sign * swap)
        projected = eigenspace @ q0
        projected_norm_sq = projected.norm_sqr()
        shear_hessian = eigenvalue_max * q0.outer_product(q0)
        if projected_norm_sq > EPS:
            shear_hessian = shear_hessian + qd.abs(shear) * (
                eigenspace - projected.outer_product(projected) / projected_norm_sq
            )
        hessian = hessian + (2.0 * shear_stiffness) * shear_hessian
    return gradient, hessian


@qd.func
def func_triangle_gradient_hessian(
    rest_inv: qd.types.matrix(2, 2), gradient_F: qd.types.matrix(3, 2), hessian_F: qd.types.matrix(6, 6)
):
    """
    Map the gradient and the Hessian of a function of the deformation gradient of a triangle to its vertices.

    'gradient_F' and 'hessian_F' are those of func_baraff_witkin_gradient_hessian. Returns the 9-vector gradient and
    the 9x9 Hessian in the vertices (x1, x2, x3).
    """
    # Row k holds the derivative of each column of F with respect to vertex k, a multiple of the identity, and the
    # Jacobian of vec(F) in the vertices is its Kronecker product with the identity
    shape = qd.Matrix([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]) @ rest_inv
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    jacobian = qd.Matrix.zero(gs.qd_float, 6, 9)
    for i_col in qd.static(range(2)):
        for i_v in qd.static(range(3)):
            jacobian[3 * i_col : 3 * i_col + 3, 3 * i_v : 3 * i_v + 3] = shape[i_v, i_col] * identity3
    gradient_vec = qd.Vector.zero(gs.qd_float, 6)
    gradient_vec[0:3] = gradient_F[:, 0]
    gradient_vec[3:6] = gradient_F[:, 1]
    return jacobian.transpose() @ gradient_vec, jacobian.transpose() @ hessian_F @ jacobian


# ------------------------------------------------------------------------------------
# ------------------------------------- bending --------------------------------------
# ------------------------------------------------------------------------------------

# A hinge is two triangles sharing an edge, its vertices given as the rows of a 4x3 matrix: the quadratic model takes
# them as (edge0, edge1, wing0, wing1) and the dihedral model as (wing0, edge0, edge1, wing1). Gradients and Hessians
# are over the stacked vertex positions of the hinge.


@qd.func
def func_quadratic_bending_energy(
    positions: qd.types.matrix(4, 3), Q: qd.types.matrix(4, 4), stiffness: float
) -> float:
    """
    Compute the quadratic bending energy of a hinge, 1/2 k sum_ab Q_ab x_a . x_b.

    'Q' is the bending form of the hinge at rest (Bergou et al. 2006), symmetric and positive semi-definite, of zero row
    sums, and 'stiffness' k its flexural rigidity.
    """
    # Zero row sums make the energy translation invariant: positions relative to the first vertex give the same value
    # without the cancellation of absolute coordinates, which buries the decrease of the line search in rounding
    positions_rel = qd.Matrix.zero(gs.qd_float, 4, 3)
    pos_ref = positions[0, :]
    for i in qd.static(range(4)):
        positions_rel[i, :] = positions[i, :] - pos_ref
    return 0.5 * stiffness * (positions_rel * (Q @ positions_rel)).sum()


@qd.func
def func_quadratic_bending_gradient_hessian(
    positions: qd.types.matrix(4, 3), Q: qd.types.matrix(4, 4), stiffness: float
):
    """
    Compute the gradient and the Hessian of the quadratic bending energy of a hinge (see func_quadratic_bending_energy).

    The Hessian is k Q_ab times the identity, constant and positive semi-definite. Returns the 12-vector gradient and
    the 12x12 Hessian.
    """
    # Relative positions, as in func_quadratic_bending_energy
    positions_rel = qd.Matrix.zero(gs.qd_float, 4, 3)
    pos_ref = positions[0, :]
    for i in qd.static(range(4)):
        positions_rel[i, :] = positions[i, :] - pos_ref
    vertices_gradient = stiffness * (Q @ positions_rel)
    identity3 = qd.Matrix.identity(gs.qd_float, 3)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    for i in qd.static(range(4)):
        gradient[3 * i : 3 * i + 3] = vertices_gradient[i, :]
        for j in qd.static(range(4)):
            hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = (stiffness * Q[i, j]) * identity3
    return gradient, hessian


@qd.func
def func_dihedral_angle(
    x1: qd.types.vector(3), x2: qd.types.vector(3), x3: qd.types.vector(3), x4: qd.types.vector(3)
) -> float:
    """
    Compute the signed dihedral angle of a hinge (wing1, edge1, edge2, wing2), zero for a flat hinge.

    It is the angle between the normals (x2 - x1) x (x3 - x1) and (x3 - x4) x (x2 - x4) of its two triangles, signed
    about the edge x2 -> x3.
    """
    normal1 = (x2 - x1).cross(x3 - x1)
    normal2 = (x3 - x4).cross(x2 - x4)
    edge = x3 - x2
    return qd.atan2(normal1.cross(normal2).dot(edge) / edge.norm(), normal1.dot(normal2))


@qd.func
def func_dihedral_bending_energy(angle: float, rest_angle: float, weight: float, stiffness: float) -> float:
    """
    Compute the dihedral bending energy of a hinge, w k (theta - theta_rest)^2.

    'weight' w is the squared rest length of the edge over the rest area of the two triangles, and 'stiffness' k is half
    the flexural rigidity.
    """
    deviation = angle - rest_angle
    return weight * stiffness * deviation * deviation


@qd.func
def _func_projected_spectrum(F: qd.types.matrix(4, 4), eigenvalues: qd.types.vector(4)):
    """
    Project a symmetric 4x4 matrix of known eigenvalues onto its positive eigenspace, without its eigenvectors.

    The projection sums its positive eigenvalues times the spectral projector onto their eigenspace, the Lagrange
    product of (F - lam_j I) / (lam_i - lam_j) over the other eigenvalues. Eigenvalues below 1e-7 of the largest one
    count as zero, which keeps the denominators large, and two positive eigenvalues closer than 1e-9 of it share one
    projector, onto their joint eigenspace.
    """
    RATIO_ZERO = qd.static(1e-7)
    RATIO_MERGED = qd.static(1e-9)
    scale = qd.abs(eigenvalues).max()
    identity = qd.Matrix.identity(gs.qd_float, 4)
    projected = qd.Matrix.zero(gs.qd_float, 4, 4)
    for i in qd.static(range(4)):
        is_kept = eigenvalues[i] > RATIO_ZERO * scale
        for j in qd.static(range(i)):
            if eigenvalues[j] > RATIO_ZERO * scale and qd.abs(eigenvalues[i] - eigenvalues[j]) < RATIO_MERGED * scale:
                is_kept = False
        if is_kept:
            projector = identity
            for j in qd.static(range(4)):
                if qd.static(j != i):
                    is_merged = (
                        eigenvalues[j] > RATIO_ZERO * scale
                        and qd.abs(eigenvalues[i] - eigenvalues[j]) < RATIO_MERGED * scale
                    )
                    if not is_merged:
                        projector = projector @ (F - eigenvalues[j] * identity) / (eigenvalues[i] - eigenvalues[j])
            projected = projected + eigenvalues[i] * projector
    return projected


@qd.func
def func_dihedral_bending_gradient_hessian(
    positions: qd.types.matrix(4, 3), rest_angle: float, weight: float, stiffness: float
):
    """
    Compute the gradient and the positive semi-definite Hessian of the dihedral bending energy of a hinge (see
    func_dihedral_bending_energy).

    The Hessian is projected analytically (Wang et al. 2023, "Stable Discrete Bending by Analytic Eigensystem"): it is
    Z F Z^T in an invariant subspace Z spanned by eight products of a vertex weight vector with a geometric direction,
    its 8x8 core F being two 4x4 blocks of closed-form eigenvalues, each clamped to its positive part. A degenerate
    hinge (zero edge, flat triangle, or wing on the edge) gives a zero gradient and Hessian. Returns the 12-vector
    gradient and the 12x12 Hessian in the order of the rows of 'positions'.
    """
    EPS = qd.static(1e-30)
    PI = qd.static(math.pi)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    # The analysis takes the edge first then the wings: (edge1, edge2, wing1, wing2)
    p1 = positions[1, :]
    p2 = positions[2, :]
    p3 = positions[0, :]
    p4 = positions[3, :]
    edge = p2 - p1
    length = edge.norm()
    normal1 = edge.cross(p3 - p1)
    normal2 = (p1 - p2).cross(p4 - p2)
    area1 = normal1.norm()
    area2 = normal2.norm()
    altitude = (p3 - p1) - (p3 - p1).dot(edge) / (length * length) * edge
    altitude_norm = altitude.norm()
    if length > EPS and area1 > EPS and area2 > EPS and altitude_norm > EPS:
        direction = edge / length
        unit_normal1 = normal1 / area1
        unit_normal2 = normal2 / area2
        inward = -altitude / altitude_norm
        coord1 = (p3 - p1).dot(direction) / length
        coord2 = (p4 - p1).dot(direction) / length
        # The angle of the analysis is pi minus the dihedral angle, pi for a flat hinge
        angle = PI - qd.atan2(normal1.cross(normal2).dot(direction), normal1.dot(normal2))
        rest = PI - rest_angle
        stiffness_angle = 2.0 * stiffness
        moment = stiffness_angle * (angle - rest)

        weights1 = qd.Vector([coord1 - 1.0, -coord1, 1.0, 0.0]) * (length / area1)
        weights2 = qd.Vector([coord2 - 1.0, -coord2, 0.0, 1.0]) * (length / area2)
        weights_edge = qd.Vector([1.0, -1.0, 0.0, 0.0]) / length
        sin = qd.sin(angle)
        cos = qd.cos(angle)
        sin_2theta = 2.0 * sin * cos
        cos_2theta = cos * cos - sin * sin
        core1 = qd.Matrix(
            [
                [stiffness_angle, -stiffness_angle * cos, stiffness_angle * sin, moment],
                [
                    -stiffness_angle * cos,
                    stiffness_angle * cos * cos - moment * sin_2theta,
                    -0.5 * stiffness_angle * sin_2theta - moment * cos_2theta,
                    0.0,
                ],
                [
                    stiffness_angle * sin,
                    -0.5 * stiffness_angle * sin_2theta - moment * cos_2theta,
                    stiffness_angle * sin * sin + moment * sin_2theta,
                    0.0,
                ],
                [moment, 0.0, 0.0, 0.0],
            ]
        )
        core2 = moment * qd.Matrix(
            [
                [-sin * cos, sin * sin, -cos, 1.0],
                [sin * sin, sin * cos, sin, 0.0],
                [-cos, sin, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        radius = qd.sqrt(stiffness_angle * stiffness_angle + moment * moment)
        root1 = qd.sqrt(sin * sin + 4.0 * (1.0 - cos))
        root2 = qd.sqrt(sin * sin + 4.0 * (1.0 + cos))
        eigenvalues1 = qd.Vector([stiffness_angle + radius, moment, stiffness_angle - radius, -moment])
        eigenvalues2 = 0.5 * moment * qd.Vector([sin + root1, root2 - sin, sin - root1, -sin - root2])

        # The subspace of each block, column c being the product of a weight vector over the vertices with a direction
        for i_block in range(2):
            core = core1
            eigenvalues = eigenvalues1
            if i_block == 1:
                core = core2
                eigenvalues = eigenvalues2
            projected = _func_projected_spectrum(core, eigenvalues)
            basis = qd.Matrix.zero(gs.qd_float, 12, 4)
            for i_v in qd.static(range(4)):
                if i_block == 0:
                    basis[3 * i_v : 3 * i_v + 3, 0] = weights1[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 1] = weights2[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 2] = weights2[i_v] * inward
                    basis[3 * i_v : 3 * i_v + 3, 3] = weights1[i_v] * inward
                else:
                    basis[3 * i_v : 3 * i_v + 3, 0] = weights_edge[i_v] * unit_normal1
                    basis[3 * i_v : 3 * i_v + 3, 1] = weights_edge[i_v] * inward
                    basis[3 * i_v : 3 * i_v + 3, 2] = weights2[i_v] * direction
                    basis[3 * i_v : 3 * i_v + 3, 3] = weights1[i_v] * direction
            hessian = hessian + basis @ projected @ basis.transpose()
        hessian = weight * hessian
        for i_v in qd.static(range(4)):
            gradient[3 * i_v : 3 * i_v + 3] = (
                weight * moment * (weights1[i_v] * unit_normal1 + weights2[i_v] * unit_normal2)
            )

    # Back from (edge1, edge2, wing1, wing2) to the order of the rows of 'positions'
    ORDER = qd.static((2, 0, 1, 3))
    gradient_out = qd.Vector.zero(gs.qd_float, 12)
    hessian_out = qd.Matrix.zero(gs.qd_float, 12, 12)
    for i_v in qd.static(range(4)):
        i_src = qd.static(ORDER[i_v])
        gradient_out[3 * i_v : 3 * i_v + 3] = gradient[3 * i_src : 3 * i_src + 3]
        for j_v in qd.static(range(4)):
            j_src = qd.static(ORDER[j_v])
            hessian_out[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = hessian[
                3 * i_src : 3 * i_src + 3, 3 * j_src : 3 * j_src + 3
            ]
    return gradient_out, hessian_out
