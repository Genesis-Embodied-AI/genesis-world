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
import genesis.utils.geom as gu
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
def _func_screw_positions(
    t: float,
    points,
    chords,
    rotation: qd.types.vector(3),
    pivot: qd.types.vector(3),
    pivot_displacement: qd.types.vector(3),
):
    """Evaluate the positions of the vertices of a side on its screw path at time t of the step.

    A side without rotation moves along its chords.
    """
    positions = points + t * chords
    if rotation.norm_sqr() > 0.0:
        quat = gu.qd_rotvec_to_quat(t * rotation)
        center = pivot + t * pivot_displacement
        for i_v in qd.static(range(points.n)):
            positions[i_v, :] = center + gu.qd_transform_by_quat_fast(points[i_v, :] - pivot, quat)
    return positions


@qd.func
def _func_advance_fraction(gap: float, rate: float, curvature: float) -> float:
    """Compute the largest fraction s of the remaining step such that s * rate + s * (1 - s) * curvature <= gap.

    The gap is positive and the curvature non-negative. Returns a value above 1 when the whole remaining step is
    certified. The smaller root takes the cancellation-free form 2 gap / (b + sqrt(disc)), which degenerates smoothly
    to gap / rate as the curvature vanishes.
    """
    fraction = gs.qd_float(2.0)
    if curvature <= 0.0:
        if rate > 0.0:
            fraction = gap / rate
    else:
        slope = rate + curvature
        if slope > 0.0:
            disc = slope * slope - 4.0 * curvature * gap
            if disc >= 0.0:
                fraction = 2.0 * gap / (slope + qd.sqrt(disc))
    return fraction


@qd.func
def func_screw_ccd(
    points_a,
    chords_a,
    rotation_a: qd.types.vector(3),
    pivot_a: qd.types.vector(3),
    pivot_displacement_a: qd.types.vector(3),
    points_b,
    chords_b,
    rotation_b: qd.types.vector(3),
    pivot_b: qd.types.vector(3),
    pivot_displacement_b: qd.types.vector(3),
    t_start: float,
    t_end: float,
    distance_start: float,
    eta: float,
    thickness: float,
    max_iters: int,
    is_same_rigid_motion: bool,
):
    """Advance a stencil whose sides move on screw paths over the part [t_start, t_end] of the step.

    Each side moves rigidly, x(t) = pivot + t * pivot_displacement + R(t * rotation) (x(0) - pivot), the chords being
    x(1) - x(0), or linearly along its chords when its rotation is zero. Each iteration evaluates the directional bound
    in both world and co-rotating frames and takes the larger certified fraction. Returns (t_reached, n_iters, status):
    0 when [t_start, t_end] is certified, 1 when the stop rule or initial thickness violation triggers, 2 when the
    iteration budget is spent.
    """
    N_A, N_B = qd.static(points_a.n, points_b.n)
    is_point_point = qd.static(N_A == 1 and N_B == 1)
    theta_a = rotation_a.norm()
    theta_b = rotation_b.norm()
    levers_a = qd.Vector.zero(gs.qd_float, N_A)
    for i_v in qd.static(range(N_A)):
        levers_a[i_v] = qd.select(theta_a > 0.0, (points_a[i_v, :] - pivot_a).norm(), gs.qd_float(0.0))
    levers_b = qd.Vector.zero(gs.qd_float, N_B)
    for i_v in qd.static(range(N_B)):
        levers_b[i_v] = qd.select(theta_b > 0.0, (points_b[i_v, :] - pivot_b).norm(), gs.qd_float(0.0))

    # The faster rotating side defines the co-rotating frame, in which its vertices stand still
    is_frame_a = theta_a >= theta_b
    frame_rotation = qd.select(is_frame_a, rotation_a, rotation_b)
    frame_pivot = qd.select(is_frame_a, pivot_a, pivot_b)
    frame_pivot_displacement = qd.select(is_frame_a, pivot_displacement_a, pivot_displacement_b)
    is_frame_active = qd.max(theta_a, theta_b) > 0.0
    is_on_frame_a = is_frame_active and (is_frame_a or is_same_rigid_motion)
    is_on_frame_b = is_frame_active and (not is_frame_a or is_same_rigid_motion)

    ends_a = points_a + chords_a
    ends_b = points_b + chords_b
    if t_end < 1.0:
        ends_a = _func_screw_positions(t_end, points_a, chords_a, rotation_a, pivot_a, pivot_displacement_a)
        ends_b = _func_screw_positions(t_end, points_b, chords_b, rotation_b, pivot_b, pivot_displacement_b)

    positions_a = points_a
    positions_b = points_b
    t = t_start
    t_reached = t_start
    n_iters = 0
    status = 2
    for i_iter in range(max_iters + 1):
        if i_iter > 0 or t_start > 0.0:
            positions_a = _func_screw_positions(t, points_a, chords_a, rotation_a, pivot_a, pivot_displacement_a)
            positions_b = _func_screw_positions(t, points_b, chords_b, rotation_b, pivot_b, pivot_displacement_b)
        distance, closest_a, closest_b = func_closest_points(positions_a, positions_b)
        t_reached = t
        if distance - thickness < eta * (distance_start - thickness) or (i_iter == 0 and distance <= thickness):
            status = 1
            break
        if i_iter == max_iters:
            break
        n_iters = i_iter + 1
        normal = (closest_b - closest_a) / distance
        span = t_end - t
        chords_rem_a = ends_a - positions_a
        chords_rem_b = ends_b - positions_b

        gap = distance
        rate = _func_closing_rate(normal, chords_rem_a, chords_rem_b)
        is_isotropic = False
        if qd.static(not is_point_point):
            gap = _func_projected_gap(normal, positions_a, positions_b)
            is_isotropic = gap <= thickness
            if is_isotropic:
                gap = distance
                rate = _func_max_row_norm(chords_rem_a) + _func_max_row_norm(chords_rem_b)
        curvature = 0.5 * (span * span) * (theta_a * theta_a * levers_a.sum() + theta_b * theta_b * levers_b.sum())

        rate_rel = rate
        curvature_rel = curvature
        if is_frame_active:
            quat_inv = gu.qd_rotvec_to_quat(-span * frame_rotation)
            frame_center = frame_pivot + t * frame_pivot_displacement
            frame_center_end = frame_pivot + t_end * frame_pivot_displacement
            frame_rotation_rem = span * frame_rotation
            theta_frame = frame_rotation_rem.norm()
            frame_axis = frame_rotation_rem
            if theta_frame > 0.0:
                frame_axis = frame_rotation_rem / theta_frame
            curvature_sum_rel = gs.qd_float(0.0)
            chords_rel_a = qd.Matrix.zero(gs.qd_float, N_A, 3)
            chords_rel_b = qd.Matrix.zero(gs.qd_float, N_B, 3)
            sides = (
                (
                    rotation_a,
                    pivot_a,
                    pivot_displacement_a,
                    theta_a,
                    levers_a,
                    chords_a,
                    positions_a,
                    ends_a,
                    is_on_frame_a,
                ),
                (
                    rotation_b,
                    pivot_b,
                    pivot_displacement_b,
                    theta_b,
                    levers_b,
                    chords_b,
                    positions_b,
                    ends_b,
                    is_on_frame_b,
                ),
            )
            for i_side in qd.static(range(2)):
                rotation, pivot, pivot_displacement, theta, levers, chords, positions, ends, is_on_frame = sides[i_side]
                if not is_on_frame:
                    rotation_rem = span * rotation
                    theta_rel = (rotation_rem - frame_rotation_rem).norm()
                    theta_sum = theta_frame + rotation_rem.norm()
                    commutator = frame_rotation_rem.cross(rotation_rem).norm()
                    for i_v in qd.static(range(chords.n)):
                        chord_rel = (
                            gu.qd_transform_by_quat_fast(ends[i_v, :] - frame_center_end, quat_inv)
                            + frame_center
                            - positions[i_v, :]
                        )
                        if qd.static(i_side == 0):
                            chords_rel_a[i_v, :] = chord_rel
                        else:
                            chords_rel_b[i_v, :] = chord_rel
                        bound = (theta_rel * theta_rel + commutator + theta_sum * theta_sum * theta_rel) * levers[i_v]
                        offset = positions[i_v, :] - frame_center
                        offset_rate = span * chords[i_v, :] - span * frame_pivot_displacement
                        if theta > 0.0:
                            offset = (pivot + t * pivot_displacement) - frame_center
                            offset_rate = span * (pivot_displacement - frame_pivot_displacement)
                        offset_across = offset.norm()
                        if theta_frame > 0.0:
                            offset_across = (offset - frame_axis * frame_axis.dot(offset)).norm()
                        bound += 2.0 * theta_frame * offset_rate.norm() + theta_frame * theta_frame * (
                            offset_across + offset_rate.norm()
                        )
                        curvature_sum_rel += bound
            curvature_rel = 0.5 * curvature_sum_rel
            if is_isotropic:
                rate_rel = _func_max_row_norm(chords_rel_a) + _func_max_row_norm(chords_rel_b)
            else:
                rate_rel = _func_closing_rate(normal, chords_rel_a, chords_rel_b)

        if (rate <= 0.0 and curvature <= 0.0) or (rate_rel <= 0.0 and curvature_rel <= 0.0):
            t_reached = t_end
            status = 0
            break
        gap_safe = (1.0 - eta) * (gap - thickness)
        fraction = _func_advance_fraction(gap_safe, rate, curvature)
        if is_frame_active:
            fraction = qd.max(fraction, _func_advance_fraction(gap_safe, rate_rel, curvature_rel))
        if t + fraction * span >= t_end:
            t_reached = t_end
            status = 0
            break
        t += fraction * span
    return t_reached, n_iters, status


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
