import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, RigidInfo
from . import utils


@qd.func
def func_capsule_capsule_contact(
    i_ga: int,
    i_gb: int,
    ga_pos: qd.types.vector(3),
    ga_quat: qd.types.vector(4),
    gb_pos: qd.types.vector(3),
    gb_quat: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """
    Analytical capsule-capsule collision detection.

    The contact derives from the two capsule poses (ga_pos/ga_quat, gb_pos/gb_quat) and radii. The poses are passed
    in rather than read from the geom state so the multi-contact loop can perturb them.

    A capsule is defined as a line segment plus a radius (swept sphere).
    Collision between two capsules reduces to:
      1. Find closest points on the two line segments (analytical)
      2. Check if distance < sum of radii
      3. Compute contact point and normal
    """
    EPS = rigid_info.EPS[None]

    # Get capsule A parameters
    pos_a = ga_pos
    quat_a = ga_quat
    radius_a = dyn_info.geoms.data[i_ga][0]
    halflength_a = 0.5 * dyn_info.geoms.data[i_ga][1]

    # Get capsule B parameters
    pos_b = gb_pos
    quat_b = gb_quat
    radius_b = dyn_info.geoms.data[i_gb][0]
    halflength_b = 0.5 * dyn_info.geoms.data[i_gb][1]

    # Capsules are aligned along local Z-axis by convention
    local_z_unit = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)

    # Get segment axes in world space
    axis_a_unit = gu.qd_transform_by_quat_fast(local_z_unit, quat_a)
    axis_b_unit = gu.qd_transform_by_quat_fast(local_z_unit, quat_b)

    # Compute segment endpoints in world space
    seg_a_v1 = pos_a - halflength_a * axis_a_unit
    seg_a_v2 = pos_a + halflength_a * axis_a_unit
    seg_b_v1 = pos_b - halflength_b * axis_b_unit
    seg_b_v2 = pos_b + halflength_b * axis_b_unit

    closest_a, closest_b = utils.func_closest_points_on_segments(seg_a_v1, seg_a_v2, seg_b_v1, seg_b_v2, EPS)

    # from B to A
    diff = closest_a - closest_b
    dist_sq = diff.dot(diff)
    combined_radius = radius_a + radius_b
    combined_radius_sq = combined_radius * combined_radius

    is_col = False
    normal_unit = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    penetration = gs.qd_float(0.0)
    if dist_sq < combined_radius_sq:
        is_col = True
        # The differentiable narrowphase replays this detection, and the derivative of the square root is infinite at
        # zero. The distance of coincident segments stays a constant zero, which keeps the gradient finite.
        dist = gs.qd_float(0.0)
        if dist_sq > 0.0:
            dist = qd.sqrt(dist_sq)

        # Compute contact normal (from B to A, pointing into geom A)
        if dist > EPS:
            normal_unit = diff / dist
        else:
            # Segments are coincident, use arbitrary perpendicular direction
            # Try cross product with axis_a first
            normal_dir = axis_a_unit.cross(axis_b_unit)
            normal_dir_len_sq = normal_dir.norm_sqr()
            if normal_dir_len_sq > EPS:
                normal_unit = normal_dir / qd.sqrt(normal_dir_len_sq)
            else:
                # Axes are parallel, use any perpendicular
                if qd.abs(axis_a_unit[0]) < 0.9:
                    normal_unit = gu.qd_i_cross_vec(axis_a_unit)
                else:
                    normal_unit = gu.qd_j_cross_vec(axis_a_unit)

        penetration = combined_radius - dist
        # Contact position at midpoint between surfaces
        contact_pos = closest_a - radius_a * normal_unit + gs.qd_float(0.5) * penetration * normal_unit

    return is_col, normal_unit, contact_pos, penetration


@qd.func
def func_sphere_sphere_contact(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """
    Analytical sphere-sphere collision detection.

    The contact derives from the two sphere centers and radii. The centers are passed in rather than read from the
    geom state so the multi-contact loop can perturb them.

    A sphere-sphere collision is a closed form:
      1. Distance between the two centers
      2. Check if distance < sum of radii
      3. Compute contact point and normal

    This avoids routing the pair through the iterative MPR/GJK+EPA path. It is also exactly differentiable, where
    EPA fails to converge on the smoothly-curved sphere-sphere Minkowski boundary.
    """
    EPS = rigid_info.EPS[None]

    radius_a = dyn_info.geoms.data[i_ga][0]
    radius_b = dyn_info.geoms.data[i_gb][0]

    # Vector from sphere B center to sphere A center (normal points into geom A, i.e. B to A).
    diff = pos_a - pos_b
    dist_sq = diff.dot(diff)
    combined_radius = radius_a + radius_b
    combined_radius_sq = combined_radius * combined_radius

    is_col = False
    normal_unit = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    penetration = gs.qd_float(0.0)
    if dist_sq < combined_radius_sq:
        is_col = True
        # See the distance of func_capsule_capsule_contact
        dist = gs.qd_float(0.0)
        if dist_sq > 0.0:
            dist = qd.sqrt(dist_sq)

        # Coincident centers keep the arbitrary default direction.
        if dist > EPS:
            normal_unit = diff / dist

        penetration = combined_radius - dist
        # Contact position at midpoint between the two surfaces
        contact_pos = pos_a - (radius_a - 0.5 * penetration) * normal_unit

    return is_col, normal_unit, contact_pos, penetration


@qd.func
def func_sphere_capsule_contact(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """
    Analytical sphere-capsule collision detection.

    The contact derives from the sphere center pos_a, the capsule pose (pos_b, quat_b), and their radii (the
    sphere orientation is unused). The poses are passed in rather than read from the geom state so the multi-contact
    loop can perturb them.

    A sphere-capsule collision reduces to:
      1. Find closest point on the capsule's line segment to sphere center
      2. Check if distance < sum of radii
      3. Compute contact point and normal
    """
    EPS = rigid_info.EPS[None]

    # Caller guarantees sphere is i_ga and capsule is i_gb (geoms are sorted by ascending type).
    sphere_center = pos_a
    capsule_center = pos_b
    capsule_quat = quat_b
    sphere_radius = dyn_info.geoms.data[i_ga][0]
    capsule_radius = dyn_info.geoms.data[i_gb][0]
    capsule_halflength = 0.5 * dyn_info.geoms.data[i_gb][1]

    # Capsule is aligned along local Z-axis
    local_z_unit = qd.Vector([0.0, 0.0, 1.0], dt=gs.qd_float)
    capsule_axis = gu.qd_transform_by_quat_fast(local_z_unit, capsule_quat)

    # Compute capsule segment endpoints
    v1 = capsule_center - capsule_halflength * capsule_axis
    v2 = capsule_center + capsule_halflength * capsule_axis

    # Find closest point on capsule segment to sphere center
    # Using parametric form: v1 + t * (v2 - v1), t in [0, 1]
    segment_vec = v2 - v1
    segment_length_sq = segment_vec.dot(segment_vec)

    # Project sphere center onto segment
    # Default for degenerate case
    t = gs.qd_float(0.5)
    if segment_length_sq > EPS:
        t = (sphere_center - v1).dot(segment_vec) / segment_length_sq
        t = qd.math.clamp(t, 0.0, 1.0)

    closest_point = v1 + t * segment_vec

    # Compute distance from sphere center to closest point
    diff = sphere_center - closest_point
    dist_sq = diff.dot(diff)
    combined_radius = sphere_radius + capsule_radius
    combined_radius_sq = combined_radius * combined_radius

    is_col = False
    normal_unit = qd.Vector([1.0, 0.0, 0.0], dt=gs.qd_float)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    penetration = gs.qd_float(0.0)
    if dist_sq < combined_radius_sq:
        is_col = True
        # See the distance of func_capsule_capsule_contact
        dist = gs.qd_float(0.0)
        if dist_sq > 0.0:
            dist = qd.sqrt(dist_sq)

        # Compute contact normal (from capsule to sphere, i.e., B to A)
        if dist > EPS:
            normal_unit = diff / dist
        else:
            # Sphere center is exactly on capsule axis
            # Use any perpendicular direction to the capsule axis
            if qd.abs(capsule_axis[0]) < 0.9:
                normal_unit = gu.qd_i_cross_vec(capsule_axis)
            else:
                normal_unit = gu.qd_j_cross_vec(capsule_axis)

        penetration = combined_radius - dist
        # Contact position at midpoint between surfaces
        contact_pos = sphere_center - (sphere_radius - 0.5 * penetration) * normal_unit

    return is_col, normal_unit, contact_pos, penetration
