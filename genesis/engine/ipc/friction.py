"""Lagged smoothed Coulomb friction of an Incremental Potential Contact (IPC) stencil.

The friction of a pair is mu * lambda * f0(|u|), lambda the normal force of its barrier at the start of the time step
and u the tangential relative displacement of its closest points over the step. The tangent plane and the closest points
are frozen at the start of the step (the lagged positions): a frame gives an orthonormal 3x2 tangent basis T and the
weights w_k of the stencil vertices in the relative displacement, which is u = T^T sum_k w_k dx_k for the displacements
dx_k of the vertices from their lagged positions. The smoothing f0 is C1, linear in |u| beyond the smoothing length
eps_vh (sliding) and quadratic below it (sticking).
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu


@qd.func
def func_point_triangle_friction_frame(
    p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
):
    """Compute the tangent basis of a point-triangle pair and the weights of its vertices (p, t1, t2, t3).

    The basis spans the plane of the triangle, its first axis along the edge t1-t2. The weights are 1 for the point and
    minus the barycentric coordinates of its projection on the plane of the triangle for the triangle vertices.
    """
    edge1 = t2 - t1
    edge2 = t3 - t1
    basis = qd.Matrix.cols([edge1.normalized(), edge1.cross(edge2).cross(edge1).normalized()])
    edges = qd.Matrix.rows([edge1, edge2])
    coords = (edges @ edges.transpose()).inverse() @ (edges @ (p - t1))
    return basis, qd.Vector([1.0, -1.0 + coords[0] + coords[1], -coords[0], -coords[1]])


@qd.func
def func_edge_edge_friction_frame(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute the tangent basis of an edge-edge pair and the weights of its vertices (ea1, ea2, eb1, eb2).

    The basis spans the plane parallel to both edges, its first axis along edge A. The weights interpolate the closest
    points of the lines of the two edges, positively on edge A and negatively on edge B. Parallel edges have no such
    plane: their friction is left out by the caller (see func_edge_edge_mollifier_threshold).
    """
    edge_a = ea2 - ea1
    edge_b = eb2 - eb1
    offset = ea1 - eb1
    basis = qd.Matrix.cols([edge_a.normalized(), edge_a.cross(edge_b).cross(edge_a).normalized()])
    edges = qd.Matrix.rows([edge_a, -edge_b])
    coords = (edges @ edges.transpose()).inverse() @ (edges @ (-offset))
    return basis, qd.Vector([1.0 - coords[0], coords[0], coords[1] - 1.0, -coords[1]])


@qd.func
def func_point_edge_friction_frame(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)):
    """Compute the tangent basis of a point-edge pair and the weights of its vertices (p, e1, e2).

    The basis is the edge direction and the normal of the plane through the point and the edge. The weights are 1 for
    the point and minus the linear coordinates of its projection on the line of the edge.
    """
    edge = e2 - e1
    basis = qd.Matrix.cols([edge.normalized(), edge.cross(p - e1).normalized()])
    coord = (p - e1).dot(edge) / edge.norm_sqr()
    return basis, qd.Vector([1.0, coord - 1.0, -coord])


@qd.func
def func_point_point_friction_frame(p1: qd.types.vector(3), p2: qd.types.vector(3)):
    """Compute the tangent basis of a point-point pair, orthogonal to the line through the points, and their weights.

    The weights are 1 and -1.
    """
    tangent1, tangent2 = gu.qd_orthogonals((p2 - p1).normalized())
    return qd.Matrix.cols([tangent1, tangent2]), qd.Vector([1.0, -1.0])


@qd.func
def func_point_halfplane_friction_frame(normal: qd.types.vector(3)):
    """Compute the tangent basis of a point against a half-plane of unit normal, and the weight of the point, 1."""
    tangent1, tangent2 = gu.qd_orthogonals(normal)
    return qd.Matrix.cols([tangent1, tangent2]), qd.Vector([1.0])


@qd.func
def _func_tangent_displacement(basis: qd.types.matrix(3, 2), weights, displacements):
    return basis.transpose() @ (displacements.transpose() @ weights)


@qd.func
def func_friction_energy(
    basis: qd.types.matrix(3, 2), weights, displacements, normal_force: float, mu: float, eps_vh: float
) -> float:
    """Compute the friction energy of a stencil over the time step.

    'basis' and 'weights' come from the frame of the stencil, 'displacements' holds the displacements of its vertices
    from their lagged positions as rows, 'normal_force' is the lagged normal force of the pair (see
    func_barrier_normal_force), 'mu' the friction coefficient and 'eps_vh' the smoothing length, the product of the
    smoothing velocity and the time step.
    """
    tangent_displacement_sq = _func_tangent_displacement(basis, weights, displacements).norm_sqr()
    eps_vh_sq = eps_vh * eps_vh
    smoothed_norm = qd.sqrt(tangent_displacement_sq)
    if tangent_displacement_sq < eps_vh_sq:
        smoothed_norm = (
            tangent_displacement_sq * (-qd.sqrt(tangent_displacement_sq) / 3.0 + eps_vh) / eps_vh_sq + eps_vh / 3.0
        )
    return mu * normal_force * smoothed_norm


@qd.func
def func_friction_gradient_hessian(
    basis: qd.types.matrix(3, 2), weights, displacements, normal_force: float, mu: float, eps_vh: float
):
    """Compute the gradient and the positive semi-definite Hessian of the friction energy of a stencil.

    The arguments are those of func_friction_energy. In the tangent plane, the Hessian is of rank one across the
    displacement when sliding, the scaled identity at rest, and full rank in between, positive definite in all three
    regimes. Both are lifted to the stencil through the weights of its vertices. Returns the gradient vector and the
    Hessian matrix over the stencil.
    """
    tangent_displacement = _func_tangent_displacement(basis, weights, displacements)
    tangent_displacement_sq = tangent_displacement.norm_sqr()
    eps_vh_sq = eps_vh * eps_vh
    scale = mu * normal_force

    # Derivative of the smoothed norm divided by the norm, and Hessian in the tangent plane
    slope = gs.qd_float(0.0)
    hessian_tangent = qd.Matrix.zero(gs.qd_float, 2, 2)
    if tangent_displacement_sq >= eps_vh_sq:
        slope = 1.0 / qd.sqrt(tangent_displacement_sq)
        across = qd.Vector([-tangent_displacement[1], tangent_displacement[0]])
        hessian_tangent = (across * (scale * slope / tangent_displacement_sq)).outer_product(across)
    else:
        slope = (-qd.sqrt(tangent_displacement_sq) + 2.0 * eps_vh) / eps_vh_sq
        if tangent_displacement_sq <= 0.0:
            hessian_tangent = (scale * slope) * qd.Matrix.identity(gs.qd_float, 2)
        else:
            curvature = (-1.0 / eps_vh_sq) / qd.sqrt(tangent_displacement_sq)
            hessian_tangent = (tangent_displacement * curvature).outer_product(tangent_displacement)
            hessian_tangent = (hessian_tangent + slope * qd.Matrix.identity(gs.qd_float, 2)) * scale
    gradient_tangent = scale * slope * tangent_displacement

    gradient_block = basis @ gradient_tangent
    hessian_block = basis @ hessian_tangent @ basis.transpose()
    N_VERTS = qd.static(weights.n)
    gradient = qd.Vector.zero(gs.qd_float, 3 * N_VERTS)
    hessian = qd.Matrix.zero(gs.qd_float, 3 * N_VERTS, 3 * N_VERTS)
    for i_v in qd.static(range(N_VERTS)):
        gradient[3 * i_v : 3 * i_v + 3] = weights[i_v] * gradient_block
        for j_v in qd.static(range(N_VERTS)):
            hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = (weights[i_v] * weights[j_v]) * hessian_block
    return gradient, hessian
