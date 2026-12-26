"""Continuous Collision Detection (CCD) of Incremental Potential Contact (IPC) stencils by conservative advancement.

A stencil has two sides, each given as the rows of a matrix: one point against three (point-triangle), two against two
(edge-edge), one against two (point-edge) or one against one (point-point). Every routine advances the pair by a proven
lower bound of its time of contact per iteration, so the time it reaches is safe to return at any point. It returns 0
when the pair already violates its contact thickness at the start, 1 when the whole step is free of contact, and
otherwise a conservative time of contact, reached once the gap above the thickness has shrunk below 'eta' times its
value at the start. An iteration budget bounds the work: a pair still advancing when it is spent returns the time it
reached.
"""

import quadrants as qd

import genesis as gs
from genesis.utils.misc import qd_isfinite

from .distance import (
    func_closest_points,
    func_edge_edge_distance_flag,
    func_edge_edge_flagged_distance_sq,
    func_point_edge_distance_flag,
    func_point_edge_flagged_distance_sq,
    func_point_triangle_distance_flag,
    func_point_triangle_flagged_distance_sq,
)


@qd.func
def _func_stencil_distance_sq(points_a, points_b, parallel_tolerance: float):
    """Compute the squared distance of the closest features of a stencil.

    Edge-edge stencils are classified by func_edge_edge_distance_flag with 'parallel_tolerance'.
    """
    N_A, N_B = qd.static(points_a.n, points_b.n)
    distance_sq = gs.qd_float(0.0)
    if qd.static(N_A == 1 and N_B == 3):
        p, t1, t2, t3 = points_a[0, :], points_b[0, :], points_b[1, :], points_b[2, :]
        distance_sq, _ = func_point_triangle_flagged_distance_sq(
            func_point_triangle_distance_flag(p, t1, t2, t3), p, t1, t2, t3
        )
    elif qd.static(N_A == 2 and N_B == 2):
        ea1, ea2, eb1, eb2 = points_a[0, :], points_a[1, :], points_b[0, :], points_b[1, :]
        flag = func_edge_edge_distance_flag(ea1, ea2, eb1, eb2, parallel_tolerance)
        distance_sq, _ = func_edge_edge_flagged_distance_sq(flag, ea1, ea2, eb1, eb2)
    elif qd.static(N_A == 1 and N_B == 2):
        p, e1, e2 = points_a[0, :], points_b[0, :], points_b[1, :]
        distance_sq, _ = func_point_edge_flagged_distance_sq(func_point_edge_distance_flag(p, e1, e2), p, e1, e2)
    else:
        distance_sq = (points_a[0, :] - points_b[0, :]).norm_sqr()
    return distance_sq


@qd.func
def _func_max_row_norm(rows) -> float:
    norm_sq = rows[0, :].norm_sqr()
    for i_v in qd.static(range(1, rows.n)):
        norm_sq = qd.max(norm_sq, rows[i_v, :].norm_sqr())
    return qd.sqrt(norm_sq)


@qd.func
def _func_projected_gap(normal: qd.types.vector(3), points_a, points_b) -> float:
    """Compute the gap between the projections of the two sides on an axis, a lower bound of their distance."""
    return (points_b @ normal).min() - (points_a @ normal).max()


@qd.func
def _func_closing_rate(normal: qd.types.vector(3), displacements_a, displacements_b) -> float:
    """Compute how fast the projected gap along an axis can close, the support of the relative displacements."""
    return (displacements_a @ normal).max() - (displacements_b @ normal).min()


@qd.func
def func_directional_ccd(
    points_a, points_b, displacements_a, displacements_b, eta: float, thickness: float, max_iters: int
) -> float:
    """Compute a conservative time of contact of a stencil moving linearly, bounded by its closing rate along an axis.

    The axis n is the unit vector between the closest points of the two sides, the gap is the gap between their
    projections on n, and the closing rate is the largest approach of the projections over the step, which is never
    larger than the isotropic displacement bound and much smaller for sliding pairs. Each iteration advances by (1 -
    eta) times the gap above the thickness over the closing rate, a pair whose projections never approach being free
    over the whole step. Should rounding put the projected gap within the thickness, the isotropic bound takes over. See
    the module docstring for the contract.
    """
    is_point_point = qd.static(points_a.n == 1 and points_b.n == 1)
    positions_a = points_a
    positions_b = points_b
    distance_start = gs.qd_float(0.0)
    toc = gs.qd_float(0.0)
    toi = gs.qd_float(0.0)
    for i_iter in range(max_iters + 1):
        distance, closest_a, closest_b = func_closest_points(positions_a, positions_b)
        if i_iter == 0:
            distance_start = distance
            if distance <= thickness:
                toi = 0.0
                break
        elif distance - thickness < eta * (distance_start - thickness):
            toi = toc
            break
        if i_iter == max_iters:
            toi = toc
            break
        normal = (closest_b - closest_a) / distance
        gap = distance
        rate = _func_closing_rate(normal, displacements_a, displacements_b)
        if qd.static(not is_point_point):
            gap = _func_projected_gap(normal, positions_a, positions_b)
            if gap <= thickness:
                gap = distance
                rate = _func_max_row_norm(displacements_a) + _func_max_row_norm(displacements_b)
        if rate <= 0.0:
            toi = 1.0
            break
        step = (1.0 - eta) * (gap - thickness) / rate
        if toc + step >= 1.0:
            toi = 1.0
            break
        positions_a += displacements_a * step
        positions_b += displacements_b * step
        toc += step
    return toi


@qd.func
def func_point_halfplane_ccd(
    x: qd.types.vector(3),
    displacement: qd.types.vector(3),
    plane_point: qd.types.vector(3),
    normal: qd.types.vector(3),
    eta: float,
    thickness: float,
):
    """Compute a conservative time of contact of a point moving linearly towards a half-plane of unit normal.

    It is (1 - eta) times the time the point takes to reach the thickness at its approach speed, unclamped. A point
    moving away from or along the plane imposes no bound. Returns the time and whether the point bounds the step.
    """
    gap = normal.dot(x - plane_point) - thickness
    approach_speed = -normal.dot(displacement)
    toi = gs.qd_float(1.0)
    if approach_speed > 0.0:
        toi = gap / approach_speed * (1.0 - eta)
    return toi, approach_speed > 0.0


@qd.func
def func_candidate_reach(
    points_a,
    points_b,
    ends_a,
    ends_b,
    inflations_a,
    inflations_b,
    speeds_a,
    speeds_b,
    band: float,
    parallel_tolerance: float,
    is_directional: bool,
) -> int:
    """Decide whether a candidate stencil of the broad phase can enter the contact band during the step.

    'ends' are the positions of the vertices at the end of their trajectory over the step, 'inflations' how far their
    paths bulge out of their chords (the sagitta of a screw path, zero for a straight one), 'speeds' an upper bound of
    the distance they travel if positive (otherwise the chord length plus the inflation is taken), and 'band' the
    contact band of the pair, its scaled activation distance plus its thickness. Edge-edge stencils are classified with
    'parallel_tolerance' (see func_edge_edge_distance_flag).

    The isotropic test drops a pair farther than the band plus the largest travel of each side. With 'is_directional',
    the pairs it keeps also go through the directional test along the axis between their closest points, where the gap
    between the projections of the sides closes at most by how far each side moves towards the other. Returns 0 when
    the pair never enters the band under any step fractions of its two sides, 2 when it never does provided both sides
    take the same step fraction, and 1 when it may enter the band.
    """
    N_A, N_B = qd.static(points_a.n, points_b.n)
    distance_sq = _func_stencil_distance_sq(points_a, points_b, parallel_tolerance)
    travel_a = gs.qd_float(0.0)
    for i_v in qd.static(range(N_A)):
        travel_v = qd.select(
            speeds_a[i_v] > 0.0, speeds_a[i_v], (ends_a[i_v, :] - points_a[i_v, :]).norm() + inflations_a[i_v]
        )
        travel_a = qd.max(travel_a, travel_v)
    travel_b = gs.qd_float(0.0)
    for i_v in qd.static(range(N_B)):
        travel_v = qd.select(
            speeds_b[i_v] > 0.0, speeds_b[i_v], (ends_b[i_v, :] - points_b[i_v, :]).norm() + inflations_b[i_v]
        )
        travel_b = qd.max(travel_b, travel_v)
    reach = band + (travel_a + travel_b)
    verdict = 1
    # A non-finite reach keeps the pair
    if distance_sq >= reach * reach:
        verdict = 0
    elif is_directional and qd_isfinite(band):
        distance, closest_a, closest_b = func_closest_points(points_a, points_b)
        if distance > 0.0:
            normal = (closest_b - closest_a) / distance
            gap = _func_projected_gap(normal, points_a, points_b) - inflations_a.max() - inflations_b.max()
            closing_a = ((ends_a - points_a) @ normal).max()
            closing_b = -((ends_b - points_b) @ normal).min()
            if not (gap - qd.max(closing_a, 0.0) - qd.max(closing_b, 0.0) < band):
                verdict = 0
            elif not (gap - qd.max(closing_a + closing_b, 0.0) < band):
                verdict = 2
    return verdict


@qd.func
def func_is_point_halfplane_in_reach(
    x: qd.types.vector(3),
    end: qd.types.vector(3),
    plane_point: qd.types.vector(3),
    normal: qd.types.vector(3),
    inflation: float,
    band: float,
) -> bool:
    """Decide whether a point can enter the contact band of a half-plane of unit normal during the step.

    The signed distance of the point to the plane sweeps the interval between its values at the start and at the end
    of its trajectory, widened on both sides by the inflation of its path (see func_candidate_reach). The point is kept
    when that interval reaches above the plane and below 'band', the activation distance plus the thickness.
    """
    distance = normal.dot(x - plane_point)
    distance_change = normal.dot(end - x)
    distance_min = distance + qd.min(0.0, distance_change) - inflation
    distance_max = distance + qd.max(0.0, distance_change) + inflation
    return not (distance_max <= 0.0 or distance_min >= band)
