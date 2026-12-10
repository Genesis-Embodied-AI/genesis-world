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


class MPRSimplexSupport(Data, kind=DataKind.SCRATCH, shape=(4, WORKERS)):
    """The Minkowski portal refinement (MPR) simplex of each worker: support points and their difference."""

    v1: qd.Tensor = field((float, 3))
    v2: qd.Tensor = field((float, 3))
    v: qd.Tensor = field((float, 3))


class MPRState(Data, kind=DataKind.SCRATCH, shape=(WORKERS,)):
    """The scratch of the Minkowski portal refinement (MPR) of each worker: its simplex and the status of its portal."""

    simplex_support: MPRSimplexSupport
    # The PORTAL_STATUS of the contact depth in simplex_support[1..3], zero without a portal. A VALID portal seeds the
    # perturbation reconstruction and the EPA, an INVALID one forces a GJK refinement.
    portal_status: qd.Tensor = field(int)


class MPRInfo(Data, kind=DataKind.CONSTANT, shape=()):
    """The tolerances and the iteration cap of the Minkowski portal refinement (MPR)."""

    CCD_EPS: qd.Tensor = field(float)
    CCD_TOLERANCE: qd.Tensor = field(float)
    CCD_ITERATIONS: qd.Tensor = field(float)


# The states MPR runs on: one per env, and those of the passes of the split narrowphase and of the terrain pass, one
# per thread, which the collider opts in when it runs them
class MPRScratch(Data, kind=DataKind.SCRATCH):
    main: MPRState
    contact0: MPRState = field(opt_in=True)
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
                CCD_ITERATIONS=50,
            )
        )
        # The states are the fields of one struct so that the collider opts each in by name (see MPRScratch)
        scratch = MPRScratch(sizes=dict(workers=self._solver.n_envs_))
        self.mpr_state = scratch.main
        self.contact0_mpr_state = scratch.contact0
        self.multicontact_mpr_state = scratch.multicontact


@qd.func
def func_mpr_swap(i_wk: int, i_s: int, j_s: int, mpr_state: MPRState):
    mpr_state.simplex_support.v1[i_s, i_wk], mpr_state.simplex_support.v1[j_s, i_wk] = (
        mpr_state.simplex_support.v1[j_s, i_wk],
        mpr_state.simplex_support.v1[i_s, i_wk],
    )
    mpr_state.simplex_support.v2[i_s, i_wk], mpr_state.simplex_support.v2[j_s, i_wk] = (
        mpr_state.simplex_support.v2[j_s, i_wk],
        mpr_state.simplex_support.v2[i_s, i_wk],
    )
    mpr_state.simplex_support.v[i_s, i_wk], mpr_state.simplex_support.v[j_s, i_wk] = (
        mpr_state.simplex_support.v[j_s, i_wk],
        mpr_state.simplex_support.v[i_s, i_wk],
    )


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
    dist = s = t = gs.qd_float(0.0)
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
        dist = (point - proj).norm_sqr()
    else:
        dist, proj = func_mpr_point_segment_dist_sq(point, v1, v2, mpr_info)
        dist_sq, proj2 = func_mpr_point_segment_dist_sq(point, v1, v3, mpr_info)
        if dist_sq < dist:
            dist = dist_sq
            proj = proj2

        dist_sq, proj2 = func_mpr_point_segment_dist_sq(point, v2, v3, mpr_info)
        if dist_sq < dist:
            dist = dist_sq
            proj = proj2

    return qd.sqrt(dist), proj


@qd.func
def func_mpr_portal_dir(i_wk: int, mpr_state: MPRState):
    edge_12 = mpr_state.simplex_support.v[2, i_wk] - mpr_state.simplex_support.v[1, i_wk]
    edge_13 = mpr_state.simplex_support.v[3, i_wk] - mpr_state.simplex_support.v[1, i_wk]
    direction = edge_12.cross(edge_13).normalized()
    return direction


@qd.func
def func_mpr_portal_encapsules_origin(i_wk: int, direction: qd.types.vector(3), mpr_state: MPRState):
    # Pure sign test: at the boundary both outcomes are equally valid and the result is value-continuous, so any
    # epsilon would only shift the decision without protecting anything.
    dot = mpr_state.simplex_support.v[1, i_wk].dot(direction)
    return dot > 0.0


@qd.func
def func_mpr_portal_can_encapsule_origin(v: qd.types.vector(3), direction: qd.types.vector(3)):
    # Pure sign test (see func_mpr_portal_encapsules_origin).
    dot = v.dot(direction)
    return dot > 0.0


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
        v, v_local, i_v = support_field._func_support_box(i_g, direction, pos, quat, dyn_info)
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
    direction_in_init_frame = gu.qd_inv_transform_by_quat(direction, quat)

    dot_max = gs.qd_float(-1e10)
    v = qd.Vector.zero(gs.qd_float, 3)
    i_v_max = 0

    for i_v in range(dyn_info.geoms.vert_start[i_g], dyn_info.geoms.vert_end[i_g]):
        pos_local = dyn_info.verts.init_pos[i_v]
        dot = pos_local.dot(direction_in_init_frame)
        if dot > dot_max:
            v = pos_local
            dot_max = dot
            i_v_max = i_v
    v_world = gu.qd_transform_by_trans_quat(v, pos, quat)

    return v_world, i_v_max


@qd.func
def func_mpr_find_pos(i_wk: int, mpr_state: MPRState, mpr_info: MPRInfo, rigid_config: qd.template()):
    lambda_ = qd.Vector([0.0, 0.0, 0.0, 0.0], dt=gs.qd_float)

    # Only look into the direction of the portal for consistency with penetration depth computation
    if qd.static(rigid_config.enable_mujoco_compatibility):
        for i in qd.static(range(4)):
            i_s1, i_s2, i_s3 = (i % 2) + 1, (i + 2) % 4, 3 * ((i + 1) % 2)
            vec = mpr_state.simplex_support.v[i_s1, i_wk].cross(mpr_state.simplex_support.v[i_s2, i_wk])
            lambda_[i] = vec.dot(mpr_state.simplex_support.v[i_s3, i_wk]) * (1 - 2 * (((i + 1) // 2) % 2))

    lambda_sum = lambda_.sum()

    # Must use <= so that the all-zero weights of the non-mujoco-compatible path (which skips the tetrahedron
    # volumes above) still enter the portal-direction fallback.
    if lambda_sum <= mpr_info.CCD_EPS[None] * qd.abs(lambda_).sum():
        direction = func_mpr_portal_dir(i_wk, mpr_state)
        lambda_[0] = 0.0
        for i in qd.static(range(1, 4)):
            i_s1, i_s2 = i % 3 + 1, (i + 1) % 3 + 1
            vec = mpr_state.simplex_support.v[i_s1, i_wk].cross(mpr_state.simplex_support.v[i_s2, i_wk])
            lambda_[i] = vec.dot(direction)
        lambda_sum = lambda_.sum()

    # A portal spanning no volume along its own direction leaves every weight at zero, and the position is a ratio of
    # them: weighting the three portal vertices equally puts the contact at their centroid, which lies on the portal
    # and keeps the ratio finite.
    if lambda_sum <= mpr_info.CCD_EPS[None] * qd.abs(lambda_).sum():
        lambda_[0] = 0.0
        for i in qd.static(range(1, 4)):
            lambda_[i] = 1.0
        lambda_sum = 3.0

    if qd.static(not rigid_config.enable_mujoco_compatibility):
        # The origin projecting outside the portal triangle leaves a negative weight, which extrapolates both witnesses
        # past the support points of their own geom, out of both geoms. The point of the triangle closest to the origin
        # lies on one of its edges, where the weights of its two ends place each witness on a segment of its own geom.
        if lambda_[1] < 0.0 or lambda_[2] < 0.0 or lambda_[3] < 0.0:
            dist_sq_min = gs.qd_float(-1.0)
            for i_edge in qd.static(range(3)):
                i_s1, i_s2 = i_edge + 1, (i_edge + 1) % 3 + 1
                v1 = mpr_state.simplex_support.v[i_s1, i_wk]
                edge = mpr_state.simplex_support.v[i_s2, i_wk] - v1
                edge_sq = edge.norm_sqr()
                t = gs.qd_float(0.0)
                if edge_sq > 0.0:
                    t = qd.math.clamp(-v1.dot(edge) / edge_sq, 0.0, 1.0)
                dist_sq = (v1 + t * edge).norm_sqr()
                if dist_sq_min < 0.0 or dist_sq < dist_sq_min:
                    dist_sq_min = dist_sq
                    for i in qd.static(range(4)):
                        lambda_[i] = 0.0
                    lambda_[i_s1] = 1.0 - t
                    lambda_[i_s2] = t
            lambda_sum = 1.0

    witness_a = gs.qd_vec3([0.0, 0.0, 0.0])
    witness_b = gs.qd_vec3([0.0, 0.0, 0.0])
    for i in qd.static(range(4)):
        witness_a = witness_a + lambda_[i] * mpr_state.simplex_support.v1[i, i_wk]
        witness_b = witness_b + lambda_[i] * mpr_state.simplex_support.v2[i, i_wk]

    return (0.5 / lambda_sum) * (witness_a + witness_b)


@qd.func
def func_mpr_find_penetr_touch(i_wk: int, mpr_state: MPRState):
    is_col = True
    penetration = gs.qd_float(0.0)
    normal = -mpr_state.simplex_support.v[0, i_wk].normalized()
    pos = (mpr_state.simplex_support.v1[1, i_wk] + mpr_state.simplex_support.v2[1, i_wk]) * 0.5
    return is_col, normal, penetration, pos


@qd.func
def func_mpr_find_penetr_segment(i_wk: int, mpr_state: MPRState):
    is_col = True
    # Anchor the contact direction to the ray (v1 - v0) rather than the raw support point: a degenerate flat-face
    # support tie can leave v1 with an arbitrary lateral offset, making its direction noise while the ray stays
    # meaningful. Fall back to v1 if both coincide (fully degenerate difference).
    direction = mpr_state.simplex_support.v[1, i_wk] - mpr_state.simplex_support.v[0, i_wk]
    if direction.norm_sqr() == 0.0:
        direction = mpr_state.simplex_support.v[1, i_wk]
    direction = direction.normalized()
    penetration = mpr_state.simplex_support.v[1, i_wk].dot(direction)
    normal = -direction
    pos = (mpr_state.simplex_support.v1[1, i_wk] + mpr_state.simplex_support.v2[1, i_wk]) * 0.5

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
            center_a_local = 0.5 * (rigid_info.geoms_init_AABB[i_ga, 7] + rigid_info.geoms_init_AABB[i_ga, 0])
            center_a = gu.qd_transform_by_trans_quat(center_a_local, pos_a, quat_a)
            center_b_local = 0.5 * (rigid_info.geoms_init_AABB[i_gb, 7] + rigid_info.geoms_init_AABB[i_gb, 0])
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
                    box_size_a = rigid_info.geoms_init_AABB[i_ga, 7] - rigid_info.geoms_init_AABB[i_ga, 0]
                    box_size_b = rigid_info.geoms_init_AABB[i_gb, 7] - rigid_info.geoms_init_AABB[i_gb, 0]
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
    ccd_tol = mpr_info.CCD_TOLERANCE[None]
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        ccd_tol = ccd_tol * func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)

    is_col = False
    pos = gs.qd_vec3([0.0, 0.0, 0.0])
    normal = gs.qd_vec3([0.0, 0.0, 0.0])
    penetration = gs.qd_float(0.0)

    # Default for the degenerate touch/segment paths (and refine failure): a contact with no reusable refined portal.
    # The refined-portal path classifies the portal precisely once its penetration stage ends.
    mpr_state.portal_status[i_wk] = PORTAL_STATUS.NONE

    mpr_state.simplex_support.v1[0, i_wk] = center_a
    mpr_state.simplex_support.v2[0, i_wk] = center_b
    mpr_state.simplex_support.v[0, i_wk] = center_a - center_b

    # Every stage (see MPR_STAGE in constants.py) queries its support points through the single query of the loop below,
    # each stage setting the direction of the next query and the stage it serves.
    stage = MPR_STAGE.PORTAL_VERTEX_1
    direction = qd.Vector.zero(gs.qd_float, 3)
    i_axis = 0
    extent_best = gs.qd_float(0.0)
    dir_best = qd.Vector.zero(gs.qd_float, 3)
    if (qd.abs(mpr_state.simplex_support.v[0, i_wk]) < ccd_tol).all():
        stage = MPR_STAGE.AXIS_PROBE
    else:
        direction = -mpr_state.simplex_support.v[0, i_wk].normalized()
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
            direction = func_mpr_portal_dir(i_wk, mpr_state)
            if stage == MPR_STAGE.REFINE:
                if func_mpr_portal_encapsules_origin(i_wk, direction, mpr_state):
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
                dir_best = direction
            i_axis += 1
            if i_axis == 3:
                mpr_state.simplex_support.v[0, i_wk] = dir_best * (10.0 * ccd_tol)
                direction = -mpr_state.simplex_support.v[0, i_wk].normalized()
                stage = MPR_STAGE.PORTAL_VERTEX_1
        elif stage == MPR_STAGE.PORTAL_VERTEX_1:
            mpr_state.simplex_support.v1[1, i_wk] = v_a
            mpr_state.simplex_support.v2[1, i_wk] = v_b
            mpr_state.simplex_support.v[1, i_wk] = v

            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                direction = mpr_state.simplex_support.v[0, i_wk].cross(mpr_state.simplex_support.v[1, i_wk])
                # The touch test must come first and independently: for a vanishing v1 both sides of the relative
                # collinearity test vanish as well, which would fall through to normalizing a zero cross product.
                if (
                    qd.abs(mpr_state.simplex_support.v[1, i_wk])
                    < mpr_info.CCD_EPS[None] * mpr_state.simplex_support.v[0, i_wk].norm()
                ).all():
                    support_type = MPR_SUPPORT_TYPE.VERTEX
                    stage = MPR_STAGE.DONE
                # Relative collinearity test: |v0 x v1|^2 = |v0|^2 * |v1|^2 * sin^2(angle). An absolute epsilon
                # (length^4) would misclassify non-collinear cm-scale pairs as degenerate, fabricating deep contacts via
                # the segment path. Must use <= so that an exactly zero cross product counts as degenerate.
                elif (
                    direction.dot(direction)
                    <= mpr_info.CCD_EPS[None]
                    * mpr_state.simplex_support.v[0, i_wk].norm_sqr()
                    * mpr_state.simplex_support.v[1, i_wk].norm_sqr()
                ):
                    support_type = MPR_SUPPORT_TYPE.EDGE
                    stage = MPR_STAGE.DONE
                else:
                    direction = direction.normalized()
                    stage = MPR_STAGE.PORTAL_VERTEX_2
        elif stage == MPR_STAGE.PORTAL_VERTEX_2:
            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                mpr_state.simplex_support.v1[2, i_wk] = v_a
                mpr_state.simplex_support.v2[2, i_wk] = v_b
                mpr_state.simplex_support.v[2, i_wk] = v

                d1 = mpr_state.simplex_support.v[1, i_wk] - mpr_state.simplex_support.v[0, i_wk]
                d2 = mpr_state.simplex_support.v[2, i_wk] - mpr_state.simplex_support.v[0, i_wk]
                direction = d1.cross(d2)
                direction = direction.normalized()

                if direction.dot(mpr_state.simplex_support.v[0, i_wk]) > 0:
                    func_mpr_swap(i_wk, 1, 2, mpr_state)
                    direction = -direction
                stage = MPR_STAGE.PORTAL_VERTEX_3
        elif stage == MPR_STAGE.PORTAL_VERTEX_3:
            if v.dot(direction) < 0.0:
                support_type = MPR_SUPPORT_TYPE.NONE
                stage = MPR_STAGE.DONE
            else:
                is_portal_updated = False

                d1 = mpr_state.simplex_support.v[1, i_wk].cross(v)
                if d1.dot(mpr_state.simplex_support.v[0, i_wk]) < 0.0:
                    mpr_state.simplex_support.v1[2, i_wk] = v_a
                    mpr_state.simplex_support.v2[2, i_wk] = v_b
                    mpr_state.simplex_support.v[2, i_wk] = v
                    is_portal_updated = True

                if not is_portal_updated:
                    d1 = v.cross(mpr_state.simplex_support.v[2, i_wk])
                    if d1.dot(mpr_state.simplex_support.v[0, i_wk]) < 0.0:
                        mpr_state.simplex_support.v1[1, i_wk] = v_a
                        mpr_state.simplex_support.v2[1, i_wk] = v_b
                        mpr_state.simplex_support.v[1, i_wk] = v
                        is_portal_updated = True

                if is_portal_updated:
                    d1 = mpr_state.simplex_support.v[1, i_wk] - mpr_state.simplex_support.v[0, i_wk]
                    d2 = mpr_state.simplex_support.v[2, i_wk] - mpr_state.simplex_support.v[0, i_wk]
                    direction = d1.cross(d2)
                    direction = direction.normalized()
                    n_trials += 1
                    if n_trials == 15:
                        support_type = MPR_SUPPORT_TYPE.NONE
                        stage = MPR_STAGE.DONE
                else:
                    mpr_state.simplex_support.v1[3, i_wk] = v_a
                    mpr_state.simplex_support.v2[3, i_wk] = v_b
                    mpr_state.simplex_support.v[3, i_wk] = v
                    stage = MPR_STAGE.REFINE
        else:
            # The refinement reaches the surface of the Minkowski difference when the new support point gains less than
            # the tolerance over at least one portal vertex along the portal normal. A portal plane through the origin
            # makes these projections pure rounding noise, whose error scales with the operands, so the tolerance has a
            # floor scaling with the vertices: without it a noise gap counts as progress, the portal re-adds a held
            # vertex, and the refinement never ends.
            portal_v1 = mpr_state.simplex_support.v[1, i_wk]
            portal_v2 = mpr_state.simplex_support.v[2, i_wk]
            portal_v3 = mpr_state.simplex_support.v[3, i_wk]
            support_dist = v.dot(direction)
            support_gain = qd.min(
                support_dist - portal_v1.dot(direction),
                support_dist - portal_v2.dot(direction),
                support_dist - portal_v3.dot(direction),
            )
            scale = qd.max(qd.abs(v).sum(), qd.abs(portal_v1).sum(), qd.abs(portal_v2).sum(), qd.abs(portal_v3).sum())
            is_tolerance_reached = support_gain < ccd_tol + mpr_info.CCD_EPS[None] * scale

            is_portal_expanded = False
            if stage == MPR_STAGE.REFINE:
                if not func_mpr_portal_can_encapsule_origin(v, direction) or is_tolerance_reached:
                    support_type = MPR_SUPPORT_TYPE.NONE
                    stage = MPR_STAGE.DONE
                else:
                    is_portal_expanded = True
            elif is_tolerance_reached or n_iters > mpr_info.CCD_ITERATIONS[None]:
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
                    penetration, proj = func_mpr_point_tri_depth(origin, portal_v1, portal_v2, portal_v3, mpr_info)
                    normal = -proj.normalized()
                else:
                    penetration = direction.dot(portal_v1)
                    normal = -direction

                # Classify what the depth is worth by where the origin projects onto the portal triangle. lambda_1..3
                # are the (unnormalized) barycentric coordinates of that projection: all >= 0 means the origin projects
                # inside, so the depth is exact (Thm 4.2 -> EXACT), otherwise it is read off the plane of the triangle
                # (-> APPROXIMATE).
                lambda_1 = portal_v2.cross(portal_v3).dot(direction)
                lambda_2 = portal_v3.cross(portal_v1).dot(direction)
                lambda_3 = portal_v1.cross(portal_v2).dot(direction)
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

                pos = func_mpr_find_pos(i_wk, mpr_state, mpr_info, rigid_config)
                is_col = True
                stage = MPR_STAGE.DONE
            else:
                is_portal_expanded = True
                n_iters += 1

            if is_portal_expanded:
                # The new support point replaces the portal vertex on the side of the origin it falls on
                split_normal = v.cross(mpr_state.simplex_support.v[0, i_wk])
                vertex_side = mpr_state.simplex_support.v[1, i_wk].dot(split_normal)
                i_s = 0
                if vertex_side > 0:
                    vertex_side = mpr_state.simplex_support.v[2, i_wk].dot(split_normal)
                    i_s = 1 if vertex_side > 0 else 3
                else:
                    vertex_side = mpr_state.simplex_support.v[3, i_wk].dot(split_normal)
                    i_s = 2 if vertex_side > 0 else 1
                mpr_state.simplex_support.v1[i_s, i_wk] = v_a
                mpr_state.simplex_support.v2[i_s, i_wk] = v_b
                mpr_state.simplex_support.v[i_s, i_wk] = v

    if support_type == MPR_SUPPORT_TYPE.VERTEX:
        is_col, normal, penetration, pos = func_mpr_find_penetr_touch(i_wk, mpr_state)
    elif support_type == MPR_SUPPORT_TYPE.EDGE:
        is_col, normal, penetration, pos = func_mpr_find_penetr_segment(i_wk, mpr_state)
    return is_col, normal, penetration, pos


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
