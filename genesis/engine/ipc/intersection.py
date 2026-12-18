"""Edge-triangle intersection test detecting penetrations that Incremental Potential Contact (IPC) must never reach."""

import quadrants as qd


@qd.func
def func_is_point_in_triangle(
    point: qd.types.vector(3),
    t1: qd.types.vector(3),
    t2: qd.types.vector(3),
    t3: qd.types.vector(3),
    tolerance: float,
) -> bool:
    """Test whether a point of the plane of a triangle lies inside it, its barycentric coordinates within a tolerance.

    A triangle whose corner at t1 has a sine below 'tolerance' contains no point.
    """
    u = t2 - t1
    v = t3 - t1
    w = point - t1
    uu = u.dot(u)
    uv = u.dot(v)
    vv = v.dot(v)
    wu = w.dot(u)
    wv = w.dot(v)
    # -|u x v|^2, compared with uu vv so that the test holds at any scale
    denom = uv * uv - uu * vv
    is_inside = False
    if qd.abs(denom) >= tolerance * tolerance * uu * vv:
        s = (uv * wv - vv * wu) / denom
        t = (uv * wu - uu * wv) / denom
        is_inside = s >= -tolerance and t >= -tolerance and s + t <= 1.0 + tolerance
    return is_inside


@qd.func
def func_is_edge_triangle_intersecting(
    t1: qd.types.vector(3),
    t2: qd.types.vector(3),
    t3: qd.types.vector(3),
    e1: qd.types.vector(3),
    e2: qd.types.vector(3),
    tolerance: float,
) -> bool:
    """Test whether a segment intersects a triangle, coplanar configurations included.

    'tolerance' is relative to the longest of the edge and the sides of the triangle, so that the test holds at any
    scale: it bounds the squared area of a degenerate triangle, which intersects nothing, the distance to the plane
    under which the edge counts as coplanar, and the barycentric coordinates of the inside tests. A coplanar edge
    intersects the triangle when one of its vertices lies inside it or it crosses one of its sides in the plane of the
    triangle, a side whose angle with the edge has a sine below 'tolerance' being parallel to it. Otherwise the point
    where the edge crosses the plane must lie inside the triangle.
    """
    u = t2 - t1
    v = t3 - t1
    w = t3 - t2
    edge = e2 - e1
    length_sq = qd.max(qd.max(edge.dot(edge), u.dot(u)), qd.max(v.dot(v), w.dot(w)))
    normal = u.cross(v)
    normal_norm_sq = normal.dot(normal)
    is_hit = False
    if normal_norm_sq > tolerance * tolerance * length_sq * length_sq:
        height1 = (e1 - t1).dot(normal)
        height2 = (e2 - t1).dot(normal)
        if not ((height1 > 0.0 and height2 > 0.0) or (height1 < 0.0 and height2 < 0.0)):
            coplanar_height = tolerance * qd.sqrt(length_sq * normal_norm_sq)
            if qd.abs(height1) <= coplanar_height and qd.abs(height2) <= coplanar_height:
                is_hit = func_is_point_in_triangle(e1, t1, t2, t3, tolerance) or func_is_point_in_triangle(
                    e2, t1, t2, t3, tolerance
                )
                corners = (t1, t2, t3)
                for k in qd.static(range(3)):
                    side = corners[(k + 1) % 3] - corners[k]
                    # Cross products projected on the normal, so that the tilt of the edge out of the plane that the
                    # coplanar band admits does not enter: in 3D it dominates the cross product of an edge parallel to
                    # a side in the plane, whose crossing coordinates then are rounding noise
                    denom = edge.cross(side).dot(normal)
                    if (
                        not is_hit
                        and denom * denom >= tolerance * tolerance * edge.dot(edge) * side.dot(side) * normal_norm_sq
                    ):
                        offset = corners[k] - e1
                        coord_edge = offset.cross(side).dot(normal) / denom
                        coord_side = offset.cross(edge).dot(normal) / denom
                        is_hit = (
                            coord_edge >= -tolerance
                            and coord_edge <= 1.0 + tolerance
                            and coord_side >= -tolerance
                            and coord_side <= 1.0 + tolerance
                        )
            else:
                t = height1 / (height1 - height2)
                if t >= 0.0 and t <= 1.0:
                    is_hit = func_is_point_in_triangle(e1 + (e2 - e1) * t, t1, t2, t3, tolerance)
    return is_hit
