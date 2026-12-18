"""Distances between the primitives of an Incremental Potential Contact (IPC) stencil and their derivatives.

A stencil lists its vertices in a fixed order: the point then the triangle for point-triangle (PT), the two vertices of
edge A then the two of edge B for edge-edge (EE), the point then the edge for point-edge (PE). The closest feature of a
stencil is encoded as a distance flag, a bit mask of its active vertices, bit k standing for vertex k of the stencil.
Two active vertices make a point-point (PP) feature, three a point-edge one and four the full PT or EE primitive.

The classifiers branch on quantities that are exactly zero for axis-aligned, coplanar or parallel geometry, so the side
of a tie they land on depends on how each product and sum is rounded. They reproduce the classification of a strict IEEE
evaluation only when the kernel is compiled without contraction into fused multiply-adds, that is with 'fast_math' off.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu


@qd.func
def func_point_triangle_distance_flag(
    p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
) -> int:
    """Classify the feature of a triangle closest to a point, as a distance flag over the stencil (p, t1, t2, t3).

    The point is projected on each edge in the plane of the triangle, its coordinates along the edge and across it
    being solved by Cramer's rule. The flag is a PE feature when the projection falls inside an edge on its outer side,
    a PP feature when the point lies in the corner region of a vertex, and the whole PT stencil otherwise. A triangle of
    zero area gives non-finite coordinates, which classify as PT.
    """
    normal = (t2 - t1).cross(t3 - t1)
    params_along = qd.Vector.zero(gs.qd_float, 3)
    params_across = qd.Vector.zero(gs.qd_float, 3)
    corners = (t1, t2, t3)
    for k in qd.static(range(3)):
        edge = corners[(k + 1) % 3] - corners[k]
        offset = p - corners[k]
        # Columns (edge, edge x normal, normal), whose determinants are the triple products with this vector
        binormal = edge.cross(normal).cross(normal)
        det = edge.dot(binormal)
        params_along[k] = offset.dot(binormal) / det
        params_across[k] = edge.dot(offset.cross(normal)) / det

    flag = 0xF
    if params_along[0] > 0.0 and params_along[0] < 1.0 and params_across[0] >= 0.0:
        flag = 0x7
    elif params_along[1] > 0.0 and params_along[1] < 1.0 and params_across[1] >= 0.0:
        flag = 0xD
    elif params_along[2] > 0.0 and params_along[2] < 1.0 and params_across[2] >= 0.0:
        flag = 0xB
    elif params_along[0] <= 0.0 and params_along[2] >= 1.0:
        flag = 0x3
    elif params_along[1] <= 0.0 and params_along[0] >= 1.0:
        flag = 0x5
    elif params_along[2] <= 0.0 and params_along[1] >= 1.0:
        flag = 0x9
    return flag


@qd.func
def func_edge_edge_distance_flag(
    ea1: qd.types.vector(3),
    ea2: qd.types.vector(3),
    eb1: qd.types.vector(3),
    eb2: qd.types.vector(3),
    parallel_tolerance: float,
) -> int:
    """Classify closest features of two edges as a distance flag over the stencil (ea1, ea2, eb1, eb2).

    The closest points of the two supporting lines are clamped to the segments by the canonical segment-segment
    routine. Edges whose squared sine of angle is at most 'parallel_tolerance' have an indeterminate parameter along
    edge A, pinned to its first vertex, after which the clamp of the parameter along edge B and the re-clamp along edge
    A still select the closest feature. Crossing coplanar edges classify as EE at zero distance.
    """
    u = ea2 - ea1
    v = eb2 - eb1
    w = ea1 - eb1
    a = u.dot(u)
    b = u.dot(v)
    c = v.dot(v)
    d = u.dot(w)
    e = v.dot(w)
    denom = a * c - b * b
    s_num = b * e - c * d

    t_num = a * e - b * d
    t_denom = denom
    flag = 0xF
    is_parallel = a > 0.0 and c > 0.0 and denom <= parallel_tolerance * (a * c)
    if is_parallel or s_num <= 0.0:
        t_num = e
        t_denom = c
        flag = 0xD
    elif s_num >= denom:
        t_num = e + b
        t_denom = c
        flag = 0xE

    if t_num <= 0.0:
        flag = 0x5 if -d <= 0.0 else (0x6 if -d >= a else 0x7)
    elif t_num >= t_denom:
        s_num_end = -d + b
        flag = 0x9 if s_num_end <= 0.0 else (0xA if s_num_end >= a else 0xB)
    return flag


@qd.func
def func_point_edge_distance_flag(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)) -> int:
    """Classify the feature of an edge closest to a point, as a distance flag over the stencil (p, e1, e2).

    The flag is PE when the projection of the point falls strictly inside the edge, and PP with the nearer vertex
    otherwise. A collapsed edge picks the nearer of its two vertices, the first one on a tie.
    """
    edge = e2 - e1
    offset = p - e1
    edge_norm_sq = edge.dot(edge)
    flag = 0x1
    if edge_norm_sq <= 0.0:
        offset_end = p - e2
        flag = flag | (0x2 if offset.dot(offset) <= offset_end.dot(offset_end) else 0x4)
    else:
        ratio = edge.dot(offset) / edge_norm_sq
        if ratio < 1.0:
            flag = flag | 0x2
        if ratio > 0.0:
            flag = flag | 0x4
    return flag


@qd.func
def func_point_edge_distance_sq(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)) -> float:
    """Compute the squared distance from a point to the line through an edge."""
    return (e1 - p).cross(e2 - p).norm_sqr() / (e2 - e1).norm_sqr()


@qd.func
def func_point_triangle_distance_sq(
    p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
) -> float:
    """Compute the squared distance from a point to the plane of a triangle."""
    normal = (t2 - t1).cross(t3 - t1)
    offset = (p - t1).dot(normal)
    return offset * offset / normal.norm_sqr()


@qd.func
def func_edge_edge_distance_sq(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
) -> float:
    """Compute the squared distance between the lines through two edges."""
    normal = (ea2 - ea1).cross(eb2 - eb1)
    offset = (eb1 - ea1).dot(normal)
    return offset * offset / normal.norm_sqr()


@qd.func
def _func_plane_distance_sq_gradient(offset: qd.types.vector(3), u: qd.types.vector(3), v: qd.types.vector(3)):
    """Compute the gradient of the squared distance (offset . n)^2 / |n|^2 of a point to a plane, n = u x v.

    Returns the gradients with respect to 'offset', 'u' and 'v' as the rows of a matrix. With s = offset . n and
    r = offset - (s / |n|^2) n the in-plane part of the offset, they are 2 s n / |n|^2, 2 s (v x r) / |n|^2 and
    2 s (r x u) / |n|^2.
    """
    normal = u.cross(v)
    normal_norm_sq = normal.norm_sqr()
    offset_normal = offset.dot(normal)
    scale = 2.0 * offset_normal / normal_norm_sq
    offset_in_plane = offset - (offset_normal / normal_norm_sq) * normal
    return qd.Matrix.rows([scale * normal, scale * v.cross(offset_in_plane), scale * offset_in_plane.cross(u)])


@qd.func
def func_point_edge_distance_sq_gradient(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)):
    """Compute the gradient of the squared distance from a point to the line through an edge, over (p, e1, e2)."""
    offset1 = e1 - p
    offset2 = e2 - p
    edge = e2 - e1
    edge_norm_sq = edge.norm_sqr()
    cross = offset1.cross(offset2)
    distance_sq = cross.norm_sqr() / edge_norm_sq
    grad_e1 = (2.0 * offset2.cross(cross) + 2.0 * distance_sq * edge) / edge_norm_sq
    grad_e2 = (2.0 * cross.cross(offset1) - 2.0 * distance_sq * edge) / edge_norm_sq
    grad_p = -(grad_e1 + grad_e2)
    gradient = qd.Vector.zero(gs.qd_float, 9)
    gradient[0:3] = grad_p
    gradient[3:6] = grad_e1
    gradient[6:9] = grad_e2
    return gradient


@qd.func
def func_point_triangle_distance_sq_gradient(
    p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
):
    """Compute the gradient of the squared distance from a point to the plane of a triangle, over (p, t1, t2, t3)."""
    grads = _func_plane_distance_sq_gradient(p - t1, t2 - t1, t3 - t1)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    gradient[0:3] = grads[0, :]
    gradient[3:6] = -(grads[0, :] + grads[1, :] + grads[2, :])
    gradient[6:9] = grads[1, :]
    gradient[9:12] = grads[2, :]
    return gradient


@qd.func
def func_edge_edge_distance_sq_gradient(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute the gradient of the squared distance between the lines through two edges, over (ea1, ea2, eb1, eb2)."""
    grads = _func_plane_distance_sq_gradient(eb1 - ea1, ea2 - ea1, eb2 - eb1)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    gradient[0:3] = -(grads[0, :] + grads[1, :])
    gradient[3:6] = grads[1, :]
    gradient[6:9] = grads[0, :] - grads[2, :]
    gradient[9:12] = grads[2, :]
    return gradient


@qd.func
def _func_cross_norm_sq_hessian(u: qd.types.vector(3), v: qd.types.vector(3)):
    """Compute the Hessian of |u x v|^2 = |u|^2 |v|^2 - (u . v)^2 over (u, v)."""
    identity = qd.Matrix.identity(gs.qd_float, 3)
    block_uu = 2.0 * (v.norm_sqr() * identity - v.outer_product(v))
    block_vv = 2.0 * (u.norm_sqr() * identity - u.outer_product(u))
    block_uv = 4.0 * u.outer_product(v) - 2.0 * v.outer_product(u) - 2.0 * u.dot(v) * identity
    hessian = qd.Matrix.zero(gs.qd_float, 6, 6)
    hessian[0:3, 0:3] = block_uu
    hessian[0:3, 3:6] = block_uv
    hessian[3:6, 0:3] = block_uv.transpose()
    hessian[3:6, 3:6] = block_vv
    return hessian


@qd.func
def _func_vertex_hessian(variable_hessian, coefficients: qd.template()):
    """Map a Hessian over difference vectors of a stencil to its vertices.

    Each variable is a signed sum of vertices, 'coefficients[i_v][i_x]' being the coefficient (-1, 0 or 1) of vertex i_v
    in variable i_x.
    """
    N_V, N_X = qd.static(len(coefficients), len(coefficients[0]))
    hessian = qd.Matrix.zero(gs.qd_float, 3 * N_V, 3 * N_V)
    for i_v in qd.static(range(N_V)):
        for j_v in qd.static(range(N_V)):
            for i_x in qd.static(range(N_X)):
                for j_x in qd.static(range(N_X)):
                    sign = qd.static(coefficients[i_v][i_x] * coefficients[j_v][j_x])
                    if qd.static(sign > 0):
                        hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = (
                            hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3]
                            + variable_hessian[3 * i_x : 3 * i_x + 3, 3 * j_x : 3 * j_x + 3]
                        )
                    elif qd.static(sign < 0):
                        hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = (
                            hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3]
                            - variable_hessian[3 * i_x : 3 * i_x + 3, 3 * j_x : 3 * j_x + 3]
                        )
    return hessian


@qd.func
def func_point_edge_distance_sq_hessian(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)):
    """Compute the Hessian of the squared distance from a point to the line through an edge, over (p, e1, e2).

    With x = e1 - p, e = e2 - e1, N = |x x e|^2 and L = |e|^2, the squared distance is D = N / L and its Hessian over
    (x, e) is (Hess N - D Hess L - grad D grad L^T - grad L grad D^T) / L.
    """
    offset = e1 - p
    edge = e2 - e1
    edge_norm_sq = edge.norm_sqr()
    cross = offset.cross(edge)
    distance_sq = cross.norm_sqr() / edge_norm_sq
    grad_offset = 2.0 * edge.cross(cross) / edge_norm_sq
    grad_edge = (2.0 * cross.cross(offset) - 2.0 * distance_sq * edge) / edge_norm_sq
    coupling_edge = grad_edge.outer_product(2.0 * edge)
    block_edge = 2.0 * distance_sq * qd.Matrix.identity(gs.qd_float, 3) + coupling_edge + coupling_edge.transpose()
    block_offset_edge = grad_offset.outer_product(2.0 * edge)
    variable_hessian = _func_cross_norm_sq_hessian(offset, edge) / edge_norm_sq
    variable_hessian[0:3, 3:6] = variable_hessian[0:3, 3:6] - block_offset_edge / edge_norm_sq
    variable_hessian[3:6, 0:3] = variable_hessian[3:6, 0:3] - block_offset_edge.transpose() / edge_norm_sq
    variable_hessian[3:6, 3:6] = variable_hessian[3:6, 3:6] - block_edge / edge_norm_sq
    return _func_vertex_hessian(variable_hessian, ((-1, 0), (1, -1), (0, 1)))


@qd.func
def func_edge_edge_distance_sq_hessian(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute the Hessian of the squared distance between the lines through two edges, over (ea1, ea2, eb1, eb2).

    With r = eb1 - ea1, u = ea2 - ea1, v = eb2 - eb1, n = u x v, s = r . n, q = |n|^2 and a = s / q, the squared
    distance is D = s^2 / q and its Hessian over (r, u, v) is (2 / q) w w^T + 2 a Hess s - a^2 Hess q, with
    w = grad s - a grad q = (n, v x (r - 2 a n), (r - 2 a n) x u). It stays bounded as the lines meet (s -> 0).
    """
    offset = eb1 - ea1
    u = ea2 - ea1
    v = eb2 - eb1
    normal = u.cross(v)
    normal_norm_sq = normal.norm_sqr()
    ratio = offset.dot(normal) / normal_norm_sq
    shifted = offset - 2.0 * ratio * normal
    w = qd.Vector.zero(gs.qd_float, 9)
    w[0:3] = normal
    w[3:6] = v.cross(shifted)
    w[6:9] = shifted.cross(u)
    variable_hessian = (2.0 / normal_norm_sq) * w.outer_product(w)
    # s = r . (u x v) is trilinear: its Hessian has the off-diagonal blocks Hess_uv = -[r]x, Hess_ur = [v]x and
    # Hess_vr = -[u]x, [.]x being the skew-symmetric matrix of a cross product
    skew_offset = gu.qd_vec_to_skew(offset)
    skew_v = gu.qd_vec_to_skew(v)
    skew_u = gu.qd_vec_to_skew(u)
    cross_hessian = _func_cross_norm_sq_hessian(u, v)
    variable_hessian[3:6, 6:9] = variable_hessian[3:6, 6:9] - 2.0 * ratio * skew_offset
    variable_hessian[6:9, 3:6] = variable_hessian[6:9, 3:6] + 2.0 * ratio * skew_offset
    variable_hessian[3:6, 0:3] = variable_hessian[3:6, 0:3] + 2.0 * ratio * skew_v
    variable_hessian[0:3, 3:6] = variable_hessian[0:3, 3:6] - 2.0 * ratio * skew_v
    variable_hessian[6:9, 0:3] = variable_hessian[6:9, 0:3] - 2.0 * ratio * skew_u
    variable_hessian[0:3, 6:9] = variable_hessian[0:3, 6:9] + 2.0 * ratio * skew_u
    variable_hessian[3:9, 3:9] = variable_hessian[3:9, 3:9] - ratio * ratio * cross_hessian
    return _func_vertex_hessian(variable_hessian, ((-1, -1, 0), (0, 1, 0), (1, 0, -1), (0, 0, 1)))


@qd.func
def func_edge_edge_cross_norm_sq(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute squared norm of the cross product of two edges, and its gradient and Hessian over (ea1, ea2, eb1, eb2).

    It vanishes for parallel edges, which is where the mollifier of the edge-edge barrier ramps the barrier down.
    Returns the squared cross norm, its gradient vector and its Hessian matrix.
    """
    u = ea2 - ea1
    v = eb2 - eb1
    cross = u.cross(v)
    grad_u = 2.0 * v.cross(cross)
    grad_v = 2.0 * cross.cross(u)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    gradient[0:3] = -grad_u
    gradient[3:6] = grad_u
    gradient[6:9] = -grad_v
    gradient[9:12] = grad_v
    hessian = _func_vertex_hessian(_func_cross_norm_sq_hessian(u, v), ((-1, 0), (1, 0), (0, -1), (0, 1)))
    return cross.norm_sqr(), gradient, hessian


@qd.func
def _func_select_vertex(
    i_v: int, x1: qd.types.vector(3), x2: qd.types.vector(3), x3: qd.types.vector(3), x4: qd.types.vector(3)
):
    return qd.select(i_v == 0, x1, qd.select(i_v == 1, x2, qd.select(i_v == 2, x3, x4)))


@qd.func
def _func_scatter_blocks(i_v1: int, i_v2: int, i_v3: int, blocks):
    """Place the 3D blocks of a sub-stencil at their vertex slots in a 4-vertex stencil, zero elsewhere.

    The first 'blocks.n // 3' of the slots are used.
    """
    gradient = qd.Vector.zero(gs.qd_float, 12)
    slots = (i_v1, i_v2, i_v3)
    for i_v in qd.static(range(4)):
        for i_s in qd.static(range(blocks.n // 3)):
            if slots[i_s] == i_v:
                gradient[3 * i_v : 3 * i_v + 3] = blocks[3 * i_s : 3 * i_s + 3]
    return gradient


@qd.func
def _func_scatter_hessian_blocks(i_v1: int, i_v2: int, i_v3: int, blocks):
    """Place the 3x3 blocks of the Hessian of a sub-stencil at their vertex slots in a 4-vertex stencil, zero elsewhere.

    The first 'blocks.n // 3' of the slots are used.
    """
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    slots = (i_v1, i_v2, i_v3)
    for i_v in qd.static(range(4)):
        for j_v in qd.static(range(4)):
            for i_s in qd.static(range(blocks.n // 3)):
                for j_s in qd.static(range(blocks.n // 3)):
                    if slots[i_s] == i_v and slots[j_s] == j_v:
                        hessian[3 * i_v : 3 * i_v + 3, 3 * j_v : 3 * j_v + 3] = blocks[
                            3 * i_s : 3 * i_s + 3, 3 * j_s : 3 * j_s + 3
                        ]
    return hessian


@qd.func
def _func_edge_edge_feature_slots(flag: int):
    """Find the stencil slots of the closest features of an edge-edge distance flag of two or three active vertices.

    A PE feature gives the slot of its point, the active vertex of the edge with one inactive vertex, then the slots of
    the other edge. A PP feature gives the slot of the vertex of edge A, the one of edge B, then a dummy slot.
    """
    i_va = 0 if flag & 0x1 else 1
    i_vb = 2 if flag & 0x4 else 3
    i_v1, i_v2, i_v3 = i_va, i_vb, 0
    if qd.math.popcnt(flag) == 3:
        is_point_on_a = (flag & 0x3) != 0x3
        i_v1 = i_va if is_point_on_a else i_vb
        i_v2 = 2 if is_point_on_a else 0
        i_v3 = i_v2 + 1
    return i_v1, i_v2, i_v3


@qd.func
def _func_point_point_gradient(x1: qd.types.vector(3), x2: qd.types.vector(3)):
    offset = 2.0 * (x1 - x2)
    gradient = qd.Vector.zero(gs.qd_float, 6)
    gradient[0:3] = offset
    gradient[3:6] = -offset
    return gradient


@qd.func
def func_point_triangle_flagged_distance_sq(
    flag: int, p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
):
    """Compute the squared distance of the closest feature of a point-triangle stencil, and its gradient.

    The feature is given by its distance flag (see func_point_triangle_distance_flag). Returns the squared distance and
    its gradient over (p, t1, t2, t3), zero at the inactive vertices.
    """
    distance_sq = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    n_active = qd.math.popcnt(flag)
    if n_active == 4:
        distance_sq = func_point_triangle_distance_sq(p, t1, t2, t3)
        gradient = func_point_triangle_distance_sq_gradient(p, t1, t2, t3)
    else:
        # The lowest and highest active triangle vertices, the same one for a PP feature
        i_v_lo = 1 if flag & 0x2 else (2 if flag & 0x4 else 3)
        i_v_hi = 3 if flag & 0x8 else (2 if flag & 0x4 else 1)
        e1 = _func_select_vertex(i_v_lo, p, t1, t2, t3)
        e2 = _func_select_vertex(i_v_hi, p, t1, t2, t3)
        if n_active == 3:
            distance_sq = func_point_edge_distance_sq(p, e1, e2)
            gradient = _func_scatter_blocks(0, i_v_lo, i_v_hi, func_point_edge_distance_sq_gradient(p, e1, e2))
        else:
            distance_sq = (p - e1).norm_sqr()
            gradient = _func_scatter_blocks(0, i_v_lo, 0, _func_point_point_gradient(p, e1))
    return distance_sq, gradient


@qd.func
def func_edge_edge_flagged_distance_sq(
    flag: int, ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute the squared distance of the closest features of an edge-edge stencil, and its gradient.

    The features are given by their distance flag (see func_edge_edge_distance_flag). A PE feature takes as point the
    active vertex of the edge with one inactive vertex. Returns the squared distance and its gradient over
    (ea1, ea2, eb1, eb2), zero at the inactive vertices.
    """
    distance_sq = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 12)
    n_active = qd.math.popcnt(flag)
    i_v1, i_v2, i_v3 = _func_edge_edge_feature_slots(flag)
    x1 = _func_select_vertex(i_v1, ea1, ea2, eb1, eb2)
    x2 = _func_select_vertex(i_v2, ea1, ea2, eb1, eb2)
    if n_active == 4:
        distance_sq = func_edge_edge_distance_sq(ea1, ea2, eb1, eb2)
        gradient = func_edge_edge_distance_sq_gradient(ea1, ea2, eb1, eb2)
    elif n_active == 3:
        x3 = _func_select_vertex(i_v3, ea1, ea2, eb1, eb2)
        distance_sq = func_point_edge_distance_sq(x1, x2, x3)
        gradient = _func_scatter_blocks(i_v1, i_v2, i_v3, func_point_edge_distance_sq_gradient(x1, x2, x3))
    else:
        distance_sq = (x1 - x2).norm_sqr()
        gradient = _func_scatter_blocks(i_v1, i_v2, 0, _func_point_point_gradient(x1, x2))
    return distance_sq, gradient


@qd.func
def func_edge_edge_flagged_distance_sq_hessian(
    flag: int, ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Compute the Hessian of the squared distance of the closest features of an edge-edge stencil.

    The features are given by their distance flag, as for func_edge_edge_flagged_distance_sq. Returns the Hessian over
    (ea1, ea2, eb1, eb2), zero at the inactive vertices.
    """
    hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
    n_active = qd.math.popcnt(flag)
    i_v1, i_v2, i_v3 = _func_edge_edge_feature_slots(flag)
    if n_active == 4:
        hessian = func_edge_edge_distance_sq_hessian(ea1, ea2, eb1, eb2)
    elif n_active == 3:
        x1 = _func_select_vertex(i_v1, ea1, ea2, eb1, eb2)
        x2 = _func_select_vertex(i_v2, ea1, ea2, eb1, eb2)
        x3 = _func_select_vertex(i_v3, ea1, ea2, eb1, eb2)
        hessian = _func_scatter_hessian_blocks(i_v1, i_v2, i_v3, func_point_edge_distance_sq_hessian(x1, x2, x3))
    else:
        identity = 2.0 * qd.Matrix.identity(gs.qd_float, 3)
        blocks = qd.Matrix.zero(gs.qd_float, 6, 6)
        blocks[0:3, 0:3] = identity
        blocks[0:3, 3:6] = -identity
        blocks[3:6, 0:3] = -identity
        blocks[3:6, 3:6] = identity
        hessian = _func_scatter_hessian_blocks(i_v1, i_v2, 0, blocks)
    return hessian


@qd.func
def func_point_edge_flagged_distance_sq(
    flag: int, p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)
):
    """Compute the squared distance of the closest feature of a point-edge stencil, and its gradient.

    The feature is given by its distance flag (see func_point_edge_distance_flag). Returns the squared distance and its
    gradient over (p, e1, e2), zero at the inactive vertex.
    """
    distance_sq = gs.qd_float(0.0)
    gradient = qd.Vector.zero(gs.qd_float, 9)
    if qd.math.popcnt(flag) == 3:
        distance_sq = func_point_edge_distance_sq(p, e1, e2)
        gradient = func_point_edge_distance_sq_gradient(p, e1, e2)
    else:
        is_e1 = (flag & 0x2) != 0
        vertex = qd.select(is_e1, e1, e2)
        distance_sq = (p - vertex).norm_sqr()
        grad_p = 2.0 * (p - vertex)
        zero = qd.Vector.zero(gs.qd_float, 3)
        gradient[0:3] = grad_p
        gradient[3:6] = qd.select(is_e1, -grad_p, zero)
        gradient[6:9] = qd.select(is_e1, zero, -grad_p)
    return distance_sq, gradient


@qd.func
def func_edge_edge_closest_points(
    ea1: qd.types.vector(3), ea2: qd.types.vector(3), eb1: qd.types.vector(3), eb2: qd.types.vector(3)
):
    """Find the closest points of two segments, by clamping the closest points of their lines to the segments.

    A collapsed segment is treated as a point, and parallel segments pin the parameter along edge A to its first vertex
    before the clamp. Returns the distance and the closest points on edge A and on edge B.
    """
    TINY = qd.static(1e-37 if qd.lang.impl.get_runtime().default_fp == qd.f32 else 1e-300)
    dir_a = ea2 - ea1
    dir_b = eb2 - eb1
    offset = ea1 - eb1
    a = dir_a.norm_sqr()
    e = dir_b.norm_sqr()
    f = dir_b.dot(offset)
    c = dir_a.dot(offset)
    b = dir_a.dot(dir_b)
    s = gs.qd_float(0.0)
    t = gs.qd_float(0.0)
    if a <= TINY and e <= TINY:
        s = 0.0
        t = 0.0
    elif a <= TINY:
        t = qd.min(qd.max(f / e, 0.0), 1.0)
    elif e <= TINY:
        s = qd.min(qd.max(-c / a, 0.0), 1.0)
    else:
        denom = a * e - b * b
        if denom > 0.0:
            s = qd.min(qd.max((b * f - c * e) / denom, 0.0), 1.0)
        t = (b * s + f) / e
        if t < 0.0:
            t = 0.0
            s = qd.min(qd.max(-c / a, 0.0), 1.0)
        elif t > 1.0:
            t = 1.0
            s = qd.min(qd.max((b - c) / a, 0.0), 1.0)
    closest_a = ea1 + s * dir_a
    closest_b = eb1 + t * dir_b
    return (closest_a - closest_b).norm(), closest_a, closest_b


@qd.func
def func_point_triangle_closest_point(
    p: qd.types.vector(3), t1: qd.types.vector(3), t2: qd.types.vector(3), t3: qd.types.vector(3)
):
    """Find the point of a triangle closest to a point, by locating it in the Voronoi regions of the triangle features.

    Returns the distance and the closest point on the triangle.
    """
    ab = t2 - t1
    ac = t3 - t1
    ap = p - t1
    bp = p - t2
    cp = p - t3
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)
    d3 = ab.dot(bp)
    d4 = ac.dot(bp)
    d5 = ab.dot(cp)
    d6 = ac.dot(cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    closest = t1
    if d1 <= 0.0 and d2 <= 0.0:
        closest = t1
    elif d3 >= 0.0 and d4 <= d3:
        closest = t2
    elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        closest = t1 + (d1 / (d1 - d3)) * ab
    elif d6 >= 0.0 and d5 <= d6:
        closest = t3
    elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        closest = t1 + (d2 / (d2 - d6)) * ac
    elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        closest = t2 + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (t3 - t2)
    else:
        denom = 1.0 / (va + vb + vc)
        closest = t1 + ab * (vb * denom) + ac * (vc * denom)
    return (p - closest).norm(), closest


@qd.func
def func_point_edge_closest_point(p: qd.types.vector(3), e1: qd.types.vector(3), e2: qd.types.vector(3)):
    """Find the point of a segment closest to a point. A collapsed segment is treated as its first vertex.

    Returns the distance and the closest point on the segment.
    """
    TINY = qd.static(1e-37 if qd.lang.impl.get_runtime().default_fp == qd.f32 else 1e-300)
    edge = e2 - e1
    edge_norm_sq = edge.norm_sqr()
    t = gs.qd_float(0.0)
    if edge_norm_sq > TINY:
        t = qd.min(qd.max((p - e1).dot(edge) / edge_norm_sq, 0.0), 1.0)
    closest = e1 + t * edge
    return (p - closest).norm(), closest


@qd.func
def func_closest_points(points_a, points_b):
    """Find the closest points of the two sides of a contact stencil, each given as the rows of a matrix.

    The shapes of the sides select the primitives: one point against three (point-triangle), two against two
    (edge-edge), one against two (point-edge) or one against one (point-point). Returns the distance and the closest
    points on side A and on side B.
    """
    N_A, N_B = qd.static(points_a.n, points_b.n)
    closest_a = points_a[0, :]
    closest_b = points_b[0, :]
    distance = gs.qd_float(0.0)
    if qd.static(N_A == 1 and N_B == 3):
        distance, closest_b = func_point_triangle_closest_point(
            points_a[0, :], points_b[0, :], points_b[1, :], points_b[2, :]
        )
    elif qd.static(N_A == 2 and N_B == 2):
        distance, closest_a, closest_b = func_edge_edge_closest_points(
            points_a[0, :], points_a[1, :], points_b[0, :], points_b[1, :]
        )
    elif qd.static(N_A == 1 and N_B == 2):
        distance, closest_b = func_point_edge_closest_point(points_a[0, :], points_b[0, :], points_b[1, :])
    else:
        distance = (points_a[0, :] - points_b[0, :]).norm()
    return distance, closest_a, closest_b
