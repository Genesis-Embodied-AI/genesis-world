import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, RigidInfo
from genesis.utils.data import WORKERS, Data, DataKind, field
from . import support_field
from .constants import MPR_STAGE, MPR_SUPPORT_TYPE, PORTAL_STATUS
from .contact import func_compute_geom_pair_scale
from .data import ColliderState
from .support_field import SupportFieldInfo


class MPRSimplexSupport(Data, kind=DataKind.SCRATCH, shape=(3, WORKERS)):
    """The refined Minkowski portal refinement (MPR) portal of each worker: its three support points and their difference."""

    v_a: qd.Tensor = field((float, 3))
    v_b: qd.Tensor = field((float, 3))
    v: qd.Tensor = field((float, 3))


class MPRState(Data, kind=DataKind.SCRATCH, shape=(WORKERS,)):
    """The scratch of the Minkowski portal refinement (MPR) of each worker: its portal and the status of its portal."""

    simplex_support: MPRSimplexSupport
    # The PORTAL_STATUS of the contact depth in simplex_support[0..2], NONE without a portal (see PORTAL_STATUS in
    # constants.py)
    portal_status: qd.Tensor = field(int)


class MPRInfo(Data, kind=DataKind.CONSTANT, shape=()):
    """The tolerances and the iteration cap of the Minkowski portal refinement (MPR)."""

    CCD_EPS: qd.Tensor = field(float)
    CCD_TOLERANCE: qd.Tensor = field(float)
    max_iters: qd.Tensor = field(float)


# The states MPR runs on: one per env, and those of the passes of the split narrowphase and of the terrain pass, one
# per thread, which the collider opts in when it runs them
class MPRScratch(Data, kind=DataKind.SCRATCH):
    main: MPRState = field(opt_in=True)
    contact_0: MPRState = field(opt_in=True)
    multicontact: MPRState = field(opt_in=True)


class MPR:
    def __init__(self, rigid_solver):
        self._solver = rigid_solver

        self.mpr_info = MPRInfo(
            values=dict(
                # Dimensionless, every site scaling it by the magnitudes of its own operands so the degeneracy tests
                # ignore the scene scale; it bounds when a triangle, a segment or a portal counts as degenerate, and the
                # support lookup scales it by its own factor for tie width.
                CCD_EPS=1e-5 if gs.qd_float == qd.f32 else 1e-10,
                # A fraction of the geom pair scale, turned into a length per pair: how close the portal must come to
                # the surface to count as having reached it, and the magnitude the ray is re-seeded with when the two
                # geoms' centres coincide.
                CCD_TOLERANCE=1e-6 if rigid_solver._enable_mujoco_compatibility else 1e-5,
                # Bounds that refinement, which is not otherwise guaranteed to terminate.
                max_iters=50,
            )
        )
        # The states are the fields of one struct so that the collider opts each in by name (see MPRScratch)
        scratch = MPRScratch(sizes=dict(workers=self._solver.n_envs_))
        self.mpr_state = scratch.main
        self.contact_0_mpr_state = scratch.contact_0
        self.multicontact_mpr_state = scratch.multicontact


@qd.func
def func_mpr_point_segment_dist_sq(
    point: qd.types.vector(3), v1: qd.types.vector(3), v2: qd.types.vector(3), mpr_info: MPRInfo
):
    edge = v2 - v1
    diff = point - v1
    edge_sq = edge.dot(edge)
    diff_edge = diff.dot(edge)
    t = diff_edge / edge_sq
    if t < mpr_info.CCD_EPS[None]:
        t = gs.qd_float(0.0)
    elif t > 1.0 - mpr_info.CCD_EPS[None]:
        t = gs.qd_float(1.0)
    proj = v1 + edge * t

    return (point - proj).norm_sqr(), proj


@qd.func
def func_mpr_point_tri_depth(
    point: qd.types.vector(3), v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), mpr_info: MPRInfo
):
    d1 = v2 - v1
    d2 = v3 - v1
    diff = v1 - point
    d1_sq = d1.dot(d1)
    d2_sq = d2.dot(d2)
    diff_d1 = diff.dot(d1)
    diff_d2 = diff.dot(d2)
    d1_d2 = d1.dot(d2)

    det = d2_sq * d1_sq - d1_d2 * d1_d2
    dist_sq = s = t = gs.qd_float(0.0)
    proj = gs.qd_vec3([0.0, 0.0, 0.0])
    # det = |d1|^2 * |d2|^2 - (d1 . d2)^2 = |d1 x d2|^2 is the Gram determinant of the triangle edges (length^4);
    # comparing it to its own scale d1_sq * d2_sq makes the degeneracy test the dimensionless sin^2 of the edge angle.
    # Must use <= so that degenerate (zero-length) edges are still classified as degenerate.
    if qd.abs(det) <= mpr_info.CCD_EPS[None] * d1_sq * d2_sq:
        s = t = -1.0
    else:
        s = (diff_d2 * d1_d2 - d2_sq * diff_d1) / det
        t = (-s * d1_d2 - diff_d2) / d2_sq

    if (
        (s > -mpr_info.CCD_EPS[None])
        and (s < 1.0 + mpr_info.CCD_EPS[None])
        and (t > -mpr_info.CCD_EPS[None])
        and (t < 1.0 + mpr_info.CCD_EPS[None])
        and (t + s < 1.0 + mpr_info.CCD_EPS[None])
    ):
        proj = v1 + d1 * s + d2 * t
        dist_sq = (point - proj).norm_sqr()
    else:
        dist_sq, proj = func_mpr_point_segment_dist_sq(point, v1, v2, mpr_info)
        dist_sq_edge, proj_edge = func_mpr_point_segment_dist_sq(point, v1, v3, mpr_info)
        if dist_sq_edge < dist_sq:
            dist_sq = dist_sq_edge
            proj = proj_edge

        dist_sq_edge, proj_edge = func_mpr_point_segment_dist_sq(point, v2, v3, mpr_info)
        if dist_sq_edge < dist_sq:
            dist_sq = dist_sq_edge
            proj = proj_edge

    return qd.sqrt(dist_sq), proj


@qd.func
def func_mpr_portal_dir(simplex: qd.template(), eps: float):
    edge_12 = simplex.v2 - simplex.v1
    edge_13 = simplex.v3 - simplex.v1
    return gu.qd_normalize(edge_12.cross(edge_13), eps)


@qd.func
def func_support_driver(
    i_g: int,
    i_wk: int,
    direction: qd.types.vector(3),
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    collider_state: ColliderState,
    dyn_info: DynInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    v = qd.Vector.zero(gs.qd_float, 3)
    geom_type = dyn_info.geoms.type[i_g]
    if geom_type == gs.GEOM_TYPE.SPHERE:
        v, v_local, i_v = support_field._func_support_sphere(i_g, direction, pos, quat, dyn_info, shrink=False)
    elif geom_type == gs.GEOM_TYPE.ELLIPSOID:
        v = support_field._func_support_ellipsoid(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        v = support_field._func_support_capsule(i_g, direction, pos, quat, dyn_info, shrink=False)
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        v = support_field._func_support_cylinder(i_g, direction, pos, quat, dyn_info, shrink=False)
    elif geom_type == gs.GEOM_TYPE.BOX:
        v, v_local, i_v, _ = support_field._func_support_box(i_g, direction, pos, quat, dyn_info)
    elif geom_type == gs.GEOM_TYPE.TERRAIN:
        if qd.static(collider_config.has_terrain):
            # Terrain support doesn't depend on geometry pos/quat - uses collider_state.prism
            # Terrain is global and not perturbed, so we use the global state directly
            v, _ = support_field._func_support_prism(i_wk, direction, collider_state)
    else:
        # The reference engine's fallback pipeline scans mesh vertices exhaustively for its supports, which returns the
        # first of tied vertices where the support table returns any of them (see _func_support_world).
        v, v_local, i_v = support_field._func_support_world(
            i_g,
            direction,
            pos,
            quat,
            dyn_info,
            support_field_info,
            scan_all=qd.static(rigid_config.enable_mujoco_compatibility),
        )

    return v


@qd.func
def func_compute_support(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    direction: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    dyn_info: DynInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    v_a = qd.Vector.zero(gs.qd_float, 3)
    v_b = qd.Vector.zero(gs.qd_float, 3)
    # One runtime loop over the two geoms keeps a single inlined copy of the support switch per call site
    for i_side in range(2):
        i_g = i_ga if i_side == 0 else i_gb
        side_direction = direction if i_side == 0 else -direction
        pos = pos_a if i_side == 0 else pos_b
        quat = quat_a if i_side == 0 else quat_b
        v = func_support_driver(
            i_g,
            i_wk,
            side_direction,
            pos,
            quat,
            collider_state,
            dyn_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        if i_side == 0:
            v_a = v
        else:
            v_b = v

    v = v_a - v_b
    return v, v_a, v_b


@qd.func
def func_geom_support(
    i_g: int, direction: qd.types.vector(3), pos: qd.types.vector(3), quat: qd.types.vector(4), dyn_info: DynInfo
):
    direction_local = gu.qd_inv_transform_by_quat(direction, quat)

    dot_max = gs.qd_float(-1e10)
    v = qd.Vector.zero(gs.qd_float, 3)
    i_v_max = 0

    for i_v in range(dyn_info.geoms.vert_start[i_g], dyn_info.geoms.vert_end[i_g]):
        pos_local = dyn_info.verts.init_pos[i_v]
        dot = pos_local.dot(direction_local)
        if dot > dot_max:
            v = pos_local
            dot_max = dot
            i_v_max = i_v
    v_world = gu.qd_transform_by_trans_quat(v, pos, quat)

    return v_world, i_v_max


@qd.func
def func_mpr_find_pos(
    lambda_1: float,
    lambda_2: float,
    lambda_3: float,
    simplex: qd.template(),
    mpr_info: MPRInfo,
    rigid_config: qd.template(),
):
    lambda_0 = gs.qd_float(0.0)
    lambda_sum = lambda_1 + lambda_2 + lambda_3
    lambda_abs = qd.abs(lambda_1) + qd.abs(lambda_2) + qd.abs(lambda_3)

    # Only look into the direction of the portal for consistency with penetration depth computation
    if qd.static(rigid_config.enable_mujoco_compatibility):
        t0 = simplex.v1.cross(simplex.v2).dot(simplex.v3)
        t1 = -simplex.v2.cross(simplex.v3).dot(simplex.v0)
        t2 = -simplex.v1.cross(simplex.v0).dot(simplex.v3)
        t3 = simplex.v2.cross(simplex.v1).dot(simplex.v0)
        t_sum = t0 + t1 + t2 + t3
        t_abs = qd.abs(t0) + qd.abs(t1) + qd.abs(t2) + qd.abs(t3)
        if t_sum > mpr_info.CCD_EPS[None] * t_abs:
            lambda_0, lambda_1, lambda_2, lambda_3 = t0, t1, t2, t3
            lambda_sum, lambda_abs = t_sum, t_abs

    # A portal spanning no volume along its own direction leaves every weight at zero, and the position is a ratio of
    # them: weighting the three portal vertices equally puts the contact at their centroid, which lies on the portal
    # and keeps the ratio finite.
    if lambda_sum <= mpr_info.CCD_EPS[None] * lambda_abs:
        lambda_0, lambda_1, lambda_2, lambda_3, lambda_sum = 0.0, 1.0, 1.0, 1.0, 3.0

    if qd.static(not rigid_config.enable_mujoco_compatibility):
        # The origin projecting outside the portal triangle leaves a negative weight, which extrapolates both witnesses
        # past the support points of their own geom, out of both geoms. The point of the triangle closest to the origin
        # lies on one of its edges, where the weights of its two ends place each witness on a segment of its own geom.
        if lambda_1 < 0.0 or lambda_2 < 0.0 or lambda_3 < 0.0:
            dist_sq_min = gs.qd_float(-1.0)
            for i_edge in qd.static(range(3)):
                e_v1 = simplex.v1 if qd.static(i_edge == 0) else (simplex.v2 if qd.static(i_edge == 1) else simplex.v3)
                e_v2 = simplex.v2 if qd.static(i_edge == 0) else (simplex.v3 if qd.static(i_edge == 1) else simplex.v1)
                edge = e_v2 - e_v1
                edge_sq = edge.norm_sqr()
                t = gs.qd_float(0.0)
                if edge_sq > 0.0:
                    t = qd.math.clamp(-e_v1.dot(edge) / edge_sq, 0.0, 1.0)
                dist_sq = (e_v1 + t * edge).norm_sqr()
                if dist_sq_min < 0.0 or dist_sq < dist_sq_min:
                    dist_sq_min = dist_sq
                    lambda_1 = (1.0 - t) if qd.static(i_edge == 0) else (t if qd.static(i_edge == 2) else 0.0)
                    lambda_2 = t if qd.static(i_edge == 0) else ((1.0 - t) if qd.static(i_edge == 1) else 0.0)
                    lambda_3 = t if qd.static(i_edge == 1) else ((1.0 - t) if qd.static(i_edge == 2) else 0.0)
            lambda_0, lambda_sum = 0.0, 1.0

    witness_a = lambda_0 * simplex.va0 + lambda_1 * simplex.va1 + lambda_2 * simplex.va2 + lambda_3 * simplex.va3
    witness_b = lambda_0 * simplex.vb0 + lambda_1 * simplex.vb1 + lambda_2 * simplex.vb2 + lambda_3 * simplex.vb3

    return (0.5 / lambda_sum) * (witness_a + witness_b)


@qd.func
def func_mpr_find_penetr_touch(simplex: qd.template(), eps: float):
    is_col = True
    penetration = gs.qd_float(0.0)
    normal = -gu.qd_normalize(simplex.v0, eps)
    pos = (simplex.va1 + simplex.vb1) * 0.5
    return is_col, normal, penetration, pos


@qd.func
def func_mpr_find_penetr_segment(simplex: qd.template(), eps: float):
    is_col = True
    # Anchor the contact direction to the ray (v1 - v0) rather than the raw support point: a degenerate flat-face
    # support tie can leave v1 with an arbitrary lateral offset, making its direction noise while the ray stays
    # meaningful. Fall back to v1 if both coincide (fully degenerate difference).
    direction = simplex.v1 - simplex.v0
    if direction.norm_sqr() == 0.0:
        direction = simplex.v1
    direction = gu.qd_normalize(direction, eps)
    penetration = simplex.v1.dot(direction)
    normal = -direction
    pos = (simplex.va1 + simplex.vb1) * 0.5

    return is_col, normal, penetration, pos


@qd.func
def func_guess_geoms_center(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    normal_ws: qd.types.vector(3),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mpr_info: MPRInfo,
    rigid_config: qd.template(),
):
    # MPR algorithm was initially design to check whether a pair of convex geometries was colliding. The author
    # proposed to extend its application to collision detection as it can provide the contact normal and penetration
    # depth in some cases, i.e. when the original of the Minkowski difference can be projected inside the refined
    # portal. Beyond this specific scenario, it only provides an approximation, that gets worst and worst as the
    # ray casting and portal normal are misaligned.
    # For convex shape, one can show that everything should be fine for low penetration-to-size ratio for each
    # geometry, and the probability to accurately estimate the contact point decreases as this ratio increases.
    #
    # This issue can be avoided by initializing the algorithm with the good seach direction, basically the one
    # from the previous simulation timestep would do fine, as the penetration was smaller at that time and so the
    # likely for this direction to be valid was larger. Alternatively, the direction of the linear velocity would
    # be a good option.
    #
    # Enforcing a specific search direction to vanilla MPR is not straightforward, because the direction of the ray
    # control by v0, which is defined as the difference between the respective centers of each geometry.
    # The only option is to change the way the center of each geometry are defined, so as to make the ray casting
    # from origin to v0 as colinear as possible with the direction we are interested, while remaining included in
    # their respective geometry.
    # The idea is to offset the original centers of each geometry by a ratio that corresponds to their respective
    # (rotated) bounding box size along each axe. Each center cannot be moved more than half of its bound-box size
    # along each axe. This could lead to a center that is outside the geometries if they do not collide, but
    # should be fine otherwise. Anyway, this is not a big deal in practice and MPR is robust enough to converge to
    # a meaningful solution and if the center is slightly off of each geometry. Nevertheless, if it turns out this
    # is a real issue, one way to address it is to evaluate the exact signed distance of each center wrt their
    # respective geometry. If one of the center is off, its offset from the original center is divided by 2 and the
    # signed distance is computed once again until to find a valid point. This procedure should be cheap.
    EPS = rigid_info.EPS[None]

    # Transform geometry centers to world space using thread-local pos/quat
    center_a = gu.qd_transform_by_trans_quat(dyn_info.geoms.center[i_ga], pos_a, quat_a)
    center_b = gu.qd_transform_by_trans_quat(dyn_info.geoms.center[i_gb], pos_b, quat_b)

    # Completely different center logics if a normal guess is provided
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        if (qd.abs(normal_ws) > mpr_info.CCD_EPS[None]).any():
            # Must start from the center of each bounding box
            center_a_local = 0.5 * (rigid_info.geoms_AABB0[i_ga, 7] + rigid_info.geoms_AABB0[i_ga, 0])
            center_a = gu.qd_transform_by_trans_quat(center_a_local, pos_a, quat_a)
            center_b_local = 0.5 * (rigid_info.geoms_AABB0[i_gb, 7] + rigid_info.geoms_AABB0[i_gb, 0])
            center_b = gu.qd_transform_by_trans_quat(center_b_local, pos_b, quat_b)
            delta = center_a - center_b

            # Skip offset if normal is roughly pointing in the same direction already.
            # Note that a threshold of 0.5 would probably make more sense, but this means that the center of each
            # geometry would significantly affect collision detection, which is undesirable.
            normal = delta.normalized()
            if normal_ws.cross(normal).norm() > 0.01:
                # Compute the target offset
                offset = delta.dot(normal_ws) * normal_ws - delta
                offset_norm = offset.norm()

                if offset_norm > EPS:
                    # Compute the size of the bounding boxes along the target offset direction.
                    # First, move the direction in local box frame
                    dir_offset = offset / offset_norm
                    dir_offset_local_a = gu.qd_inv_transform_by_quat(dir_offset, quat_a)
                    dir_offset_local_b = gu.qd_inv_transform_by_quat(dir_offset, quat_b)
                    box_size_a = rigid_info.geoms_AABB0[i_ga, 7] - rigid_info.geoms_AABB0[i_ga, 0]
                    box_size_b = rigid_info.geoms_AABB0[i_gb, 7] - rigid_info.geoms_AABB0[i_gb, 0]
                    length_a = box_size_a.dot(qd.abs(dir_offset_local_a))
                    length_b = box_size_b.dot(qd.abs(dir_offset_local_b))

                    # Shift the center of each geometry
                    offset_ratio = qd.min(offset_norm / (length_a + length_b), 0.5)
                    center_a = center_a + dir_offset * length_a * offset_ratio
                    center_b = center_b - dir_offset * length_b * offset_ratio

    return center_a, center_b


@qd.func
def func_mpr_contact_from_centers(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    center_a: qd.types.vector(3),
    center_b: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    EPS = rigid_info.EPS[None]
    # Floor for normalizing cross products (units of length^2) and small rays without biasing cm-scale portals
    NORM_EPS = EPS * EPS
    ccd_tol = mpr_info.CCD_TOLERANCE[None]
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        ccd_tol = mpr_info.CCD_TOLERANCE[None] * func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)

    is_col = False
    contact_pos = gs.qd_vec3([0.0, 0.0, 0.0])
    normal = gs.qd_vec3([0.0, 0.0, 0.0])
    penetration = gs.qd_float(0.0)

    # Keep the entire MPR simplex in local registers during portal discovery and refinement, flushing the three portal
    # vertices to global scratch only on a refined-portal collision.
    zero_vec = qd.Vector.zero(gs.qd_float, 3)
    simplex = qd.Struct(
        v0=center_a - center_b,
        v1=zero_vec,
        v2=zero_vec,
        v3=zero_vec,
        va0=center_a,
        va1=zero_vec,
        va2=zero_vec,
        va3=zero_vec,
        vb0=center_b,
        vb1=zero_vec,
        vb2=zero_vec,
        vb3=zero_vec,
    )

    # Every stage (see MPR_STAGE in constants.py) queries its support points through the single query of the loop below,
    # each stage setting the direction of the next query and the stage it serves.
    stage = MPR_STAGE.PORTAL_VERTEX_1
    direction = qd.Vector.zero(gs.qd_float, 3)
    i_axis = 0
    extent_best = gs.qd_float(0.0)
    direction_best = qd.Vector.zero(gs.qd_float, 3)
    if (qd.abs(simplex.v0) < ccd_tol).all():
        stage = MPR_STAGE.AXIS_PROBE
    else:
        direction = -gu.qd_normalize(simplex.v0, NORM_EPS)
    # Set by the stage that ends the loop (see MPR_SUPPORT_TYPE in constants.py)
    support_type = MPR_SUPPORT_TYPE.FACE
    # FIXME: The search of the third portal vertex can cycle when the penetration is below CCD_EPS and a geometry's
    # center lies outside its convex hull, so it gives up after a few trials
    n_trials = 0
    n_iters = 0
    while stage != MPR_STAGE.DONE:
        if stage == MPR_STAGE.AXIS_PROBE:
            direction = qd.Vector.zero(gs.qd_float, 3)
            direction[i_axis] = 1.0
        elif stage == MPR_STAGE.REFINE or stage == MPR_STAGE.PENETRATION:
            direction = func_mpr_portal_dir(simplex, NORM_EPS)
            if stage == MPR_STAGE.REFINE:
                # Pure sign test: at the boundary both outcomes are equally valid and value-continuous.
                if simplex.v1.dot(direction) > 0.0:
                    stage = MPR_STAGE.PENETRATION

        v, v_a, v_b = func_compute_support(
            i_ga,
            i_gb,
            i_wk,
            direction,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            collider_state,
            dyn_info,
            support_field_info,
            rigid_config,
            collider_config,
        )

        if stage == MPR_STAGE.AXIS_PROBE:
            extent = v.dot(direction)
            if i_axis == 0 or extent > extent_best:
                extent_best = extent
                direction_best = direction
            i_axis += 1
            if i_axis == 3:
                simplex.v0 = direction_best * (10.0 * ccd_tol)
                direction = -gu.qd_normalize(simplex.v0, NORM_EPS)
                stage = MPR_STAGE.PORTAL_VERTEX_1
        elif stage == MPR_STAGE.PORTAL_VERTEX_1:
            simplex.v1, simplex.va1, simplex.vb1 = v, v_a, v_b

            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                direction = simplex.v0.cross(simplex.v1)
                v0_sq = simplex.v0.norm_sqr()
                # The touch test must come first and independently: for a vanishing v1 both sides of the relative
                # collinearity test vanish as well, which would fall through to normalizing a zero cross product.
                if (qd.abs(simplex.v1) < mpr_info.CCD_EPS[None] * qd.sqrt(v0_sq)).all():
                    support_type = MPR_SUPPORT_TYPE.VERTEX
                    stage = MPR_STAGE.DONE
                # Relative collinearity test: |v0 x v1|^2 = |v0|^2 * |v1|^2 * sin^2(angle). An absolute epsilon
                # (length^4) would misclassify non-collinear cm-scale pairs as degenerate, fabricating deep contacts via
                # the segment path. Must use <= so that an exactly zero cross product counts as degenerate.
                elif direction.norm_sqr() <= mpr_info.CCD_EPS[None] * v0_sq * simplex.v1.norm_sqr():
                    support_type = MPR_SUPPORT_TYPE.EDGE
                    stage = MPR_STAGE.DONE
                else:
                    direction = gu.qd_normalize(direction, NORM_EPS)
                    stage = MPR_STAGE.PORTAL_VERTEX_2
        elif stage == MPR_STAGE.PORTAL_VERTEX_2:
            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                simplex.v2, simplex.va2, simplex.vb2 = v, v_a, v_b

                d1 = simplex.v1 - simplex.v0
                d2 = simplex.v2 - simplex.v0
                direction = gu.qd_normalize(d1.cross(d2), NORM_EPS)

                if direction.dot(simplex.v0) > 0:
                    simplex.v1, simplex.v2 = simplex.v2, simplex.v1
                    simplex.va1, simplex.va2 = simplex.va2, simplex.va1
                    simplex.vb1, simplex.vb2 = simplex.vb2, simplex.vb1
                    direction = -direction
                stage = MPR_STAGE.PORTAL_VERTEX_3
        elif stage == MPR_STAGE.PORTAL_VERTEX_3:
            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                is_portal_updated = False

                if simplex.v1.cross(v).dot(simplex.v0) < 0.0:
                    simplex.v2, simplex.va2, simplex.vb2 = v, v_a, v_b
                    is_portal_updated = True

                if not is_portal_updated:
                    if v.cross(simplex.v2).dot(simplex.v0) < 0.0:
                        simplex.v1, simplex.va1, simplex.vb1 = v, v_a, v_b
                        is_portal_updated = True

                if is_portal_updated:
                    d1 = simplex.v1 - simplex.v0
                    d2 = simplex.v2 - simplex.v0
                    direction = gu.qd_normalize(d1.cross(d2), NORM_EPS)
                    n_trials += 1
                    if n_trials == 15:
                        support_type = MPR_SUPPORT_TYPE.NONE
                        stage = MPR_STAGE.DONE
                else:
                    simplex.v3, simplex.va3, simplex.vb3 = v, v_a, v_b
                    stage = MPR_STAGE.REFINE
        else:
            # The refinement reaches the surface of the Minkowski difference when the new support point gains less than
            # the tolerance over at least one portal vertex along the portal normal. A portal plane through the origin
            # makes these projections pure rounding noise, whose error scales with the operands, so the tolerance has a
            # floor scaling with the vertices: without it a noise gap counts as progress, the portal re-adds a held
            # vertex, and the refinement never ends.
            support_dist = v.dot(direction)
            support_gain = qd.min(
                support_dist - simplex.v1.dot(direction),
                support_dist - simplex.v2.dot(direction),
                support_dist - simplex.v3.dot(direction),
            )
            scale = qd.max(
                qd.abs(v).sum(), qd.abs(simplex.v1).sum(), qd.abs(simplex.v2).sum(), qd.abs(simplex.v3).sum()
            )
            is_tolerance_reached = support_gain < ccd_tol + mpr_info.CCD_EPS[None] * scale

            is_portal_expanded = False
            if stage == MPR_STAGE.REFINE:
                if support_dist <= 0.0 or is_tolerance_reached:
                    support_type = MPR_SUPPORT_TYPE.NONE
                    stage = MPR_STAGE.DONE
                else:
                    is_portal_expanded = True
            elif is_tolerance_reached or n_iters > mpr_info.max_iters[None]:
                # The contact point is defined as the projection of the origin onto the portal, i.e. the closest point
                # to the origin that lies inside the portal. Let's consider the portal as an infinite plane rather than
                # a face triangle. This makes sense because the projection of the origin must be strictly included into
                # the portal triangle for it to correspond to the true penetration depth. For reference about this
                # property, see 'Collision Handling with Variable-Step Integrators' Theorem 4.2:
                # https://modiasim.github.io/Modia3D.jl/resources/documentation/CollisionHandling_Neumayr_Otter_2017.pdf
                #
                # In theory, the center should have been shifted to end up with the one and only portal satisfying this
                # condition. However, a naive implementation of this process must be avoided because it would be very
                # costly. In practice, assuming the portal is infinite provides a decent approximation of the true
                # penetration depth (it is actually a lower-bound estimate according to Theorem 4.3) and normal without
                # requiring any additional computations.
                # See: https://github.com/danfis/libccd/issues/71#issuecomment-660415008
                #
                # An improved version of MPR has been proposed to find the right portal in an efficient way.
                # See: https://arxiv.org/pdf/2304.07357
                #
                # The original paper introducing MPR algorithm is available here:
                # https://archive.org/details/game-programming-gems-7
                if qd.static(rigid_config.enable_mujoco_compatibility):
                    origin = gs.qd_vec3([0.0, 0.0, 0.0])
                    penetration, proj = func_mpr_point_tri_depth(origin, simplex.v1, simplex.v2, simplex.v3, mpr_info)
                    normal = -gu.qd_normalize(proj, NORM_EPS)
                else:
                    penetration = direction.dot(simplex.v1)
                    normal = -direction

                # Classify what the depth is worth by where the origin projects onto the portal triangle. lambda_1..3
                # are the (unnormalized) barycentric coordinates of that projection: all >= 0 means the origin projects
                # inside, so the depth is exact (Thm 4.2 -> EXACT), otherwise it is read off the plane of the triangle
                # (-> APPROXIMATE).
                lambda_1 = simplex.v2.cross(simplex.v3).dot(direction)
                lambda_2 = simplex.v3.cross(simplex.v1).dot(direction)
                lambda_3 = simplex.v1.cross(simplex.v2).dot(direction)
                lambda_sum = lambda_1 + lambda_2 + lambda_3
                lambda_abs = qd.abs(lambda_1) + qd.abs(lambda_2) + qd.abs(lambda_3)
                lambda_min = qd.min(lambda_1, qd.min(lambda_2, lambda_3))
                if not is_tolerance_reached:
                    mpr_state.portal_status[i_wk] = PORTAL_STATUS.UNCONVERGED
                elif lambda_min >= 0.0 and lambda_sum > mpr_info.CCD_EPS[None] * lambda_abs:
                    # A portal spanning no area leaves every coordinate at zero, which satisfies lambda_min >= 0, so it
                    # is excluded explicitly or a portal whose depth means nothing reads as exact.
                    mpr_state.portal_status[i_wk] = PORTAL_STATUS.EXACT
                else:
                    mpr_state.portal_status[i_wk] = PORTAL_STATUS.APPROXIMATE

                mpr_state.simplex_support.v[0, i_wk] = simplex.v1
                mpr_state.simplex_support.v[1, i_wk] = simplex.v2
                mpr_state.simplex_support.v[2, i_wk] = simplex.v3
                mpr_state.simplex_support.v_a[0, i_wk] = simplex.va1
                mpr_state.simplex_support.v_a[1, i_wk] = simplex.va2
                mpr_state.simplex_support.v_a[2, i_wk] = simplex.va3
                mpr_state.simplex_support.v_b[0, i_wk] = simplex.vb1
                mpr_state.simplex_support.v_b[1, i_wk] = simplex.vb2
                mpr_state.simplex_support.v_b[2, i_wk] = simplex.vb3

                contact_pos = func_mpr_find_pos(lambda_1, lambda_2, lambda_3, simplex, mpr_info, rigid_config)
                is_col = True
                stage = MPR_STAGE.DONE
            else:
                is_portal_expanded = True
                n_iters += 1

            if is_portal_expanded:
                # The new support point replaces the portal vertex on the side of the origin it falls on
                split_normal = v.cross(simplex.v0)
                if simplex.v1.dot(split_normal) > 0:
                    if simplex.v2.dot(split_normal) > 0:
                        simplex.v1, simplex.va1, simplex.vb1 = v, v_a, v_b
                    else:
                        simplex.v3, simplex.va3, simplex.vb3 = v, v_a, v_b
                else:
                    if simplex.v3.dot(split_normal) > 0:
                        simplex.v2, simplex.va2, simplex.vb2 = v, v_a, v_b
                    else:
                        simplex.v1, simplex.va1, simplex.vb1 = v, v_a, v_b

    if support_type == MPR_SUPPORT_TYPE.VERTEX:
        mpr_state.portal_status[i_wk] = PORTAL_STATUS.NONE
        is_col, normal, penetration, contact_pos = func_mpr_find_penetr_touch(simplex, NORM_EPS)
    elif support_type == MPR_SUPPORT_TYPE.EDGE:
        mpr_state.portal_status[i_wk] = PORTAL_STATUS.NONE
        is_col, normal, penetration, contact_pos = func_mpr_find_penetr_segment(simplex, NORM_EPS)
    return is_col, normal, penetration, contact_pos


@qd.func
def func_mpr_contact(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    normal_ws: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    center_a, center_b = func_guess_geoms_center(
        i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, normal_ws, dyn_info, rigid_info, mpr_info, rigid_config
    )
    return func_mpr_contact_from_centers(
        i_ga,
        i_gb,
        i_wk,
        center_a,
        center_b,
        pos_a,
        quat_a,
        pos_b,
        quat_b,
        collider_state,
        mpr_state,
        dyn_info,
        rigid_info,
        mpr_info,
        support_field_info,
        rigid_config,
        collider_config,
    )
