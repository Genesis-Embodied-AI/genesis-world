import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.abd.inverse_kinematics import func_forward_kinematics_scratch
from genesis.engine.solvers.rigid.collider.data import ColliderState, GJKInfo, GJKState
from genesis.engine.solvers.rigid.collider.gjk import func_gjk, func_is_sphere_swept_geom
from genesis.engine.solvers.rigid.collider.mpr import (
    MPRInfo,
    MPRState,
    func_mpr_contact,
    func_mpr_contact_from_centers,
)
from genesis.engine.solvers.rigid.collider.support_field import SupportFieldInfo
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, RigidInfo
from genesis.utils.misc import qd_isfinite
from genesis.utils.sdf import SDFInfo

from .data import PLANNER_FLAG, PlannerEntityInfo, PlannerState, PlannerWorldState
from .world import func_is_outside_world_aabb, func_world_signed_distance, func_world_signed_distance_gradient


@qd.func
def func_dof_limit(
    i_q: int,
    i_b: int,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Return the live [lo, hi] joint limit vector of one local configuration coordinate."""
    i_e = planner_info.entity_idx[None]
    i_d = dyn_info.entities.dof_start[i_e] + i_q
    I_d = [i_d, i_b] if qd.static(rigid_config.batch_dofs_info) else i_d
    return dyn_info.dofs.limit[I_d]


@qd.func
def func_sample_dof_in_limit(
    i_q: int,
    i_b: int,
    sample: float,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Map a unit-interval sample into the live joint limit, falling back to +/- pi around start when unbounded."""
    lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
    lo = lim[0]
    hi = lim[1]
    if not qd_isfinite(lim):
        q0 = planner_info.qpos_start[i_q, i_b]
        lo = q0 - qd.math.pi
        hi = q0 + qd.math.pi
    return lo + sample * (hi - lo)


@qd.func
def func_planner_fk(
    i_col_out: int,
    i_col_q: int,
    i_b: int,
    qpos: qd.Tensor,
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    joints_xanchor: qd.Tensor,
    joints_xaxis: qd.Tensor,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Forward kinematics of the planned entity on planner-owned scratch columns."""
    func_forward_kinematics_scratch(
        i_col_out,
        i_col_q,
        i_b,
        planner_info.entity_idx[None],
        planner_info.link_start[None],
        planner_info.joint_start[None],
        planner_info.q_start[None],
        qpos,
        links_pos,
        links_quat,
        joints_xanchor,
        joints_xaxis,
        dyn_state,
        dyn_info,
        rigid_info,
        rigid_config,
    )


@qd.func
def func_place_spheres(
    i_col: int,
    i_b: int,
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    spheres_pos: qd.Tensor,
    planner_info: PlannerEntityInfo,
):
    """Place robot and active attached proxy spheres for one forward-kinematics column."""
    n_spheres = planner_info.n_spheres[None]
    for i_s in range(n_spheres):
        i_l = planner_info.spheres.link_idx[i_s]
        spheres_pos[i_s, i_col] = links_pos[i_l, i_col] + gu.qd_transform_by_quat(
            planner_info.spheres.pos_local[i_s], links_quat[i_l, i_col]
        )
    for i_as in range(planner_info.attach.n_spheres[None]):
        if planner_info.attach.spheres_is_active[i_as, i_b]:
            i_l = planner_info.attach.spheres_link_idx[i_as]
            spheres_pos[n_spheres + i_as, i_col] = links_pos[i_l, i_col] + gu.qd_transform_by_quat(
                planner_info.attach.spheres_pos_local[i_as, i_b], links_quat[i_l, i_col]
            )


@qd.func
def func_sphere_radius(i_s: int, i_b: int, planner_info: PlannerEntityInfo):
    """Return the radius of a proxy sphere, or zero when an attached sphere is inactive."""
    n_spheres = planner_info.n_spheres[None]
    radius = gs.qd_float(0.0)
    if i_s < n_spheres:
        radius = planner_info.spheres.radius[i_s]
    else:
        i_as = i_s - n_spheres
        if planner_info.attach.spheres_is_active[i_as, i_b]:
            radius = planner_info.attach.spheres_radius[i_as]
    return radius


@qd.func
def func_sphere_link(i_s: int, planner_info: PlannerEntityInfo):
    """Return the entity-local link index carrying a proxy sphere."""
    n_spheres = planner_info.n_spheres[None]
    i_l = gs.qd_int(0)
    if i_s < n_spheres:
        i_l = planner_info.spheres.link_idx[i_s]
    else:
        i_l = planner_info.attach.spheres_link_idx[i_s - n_spheres]
    return i_l


@qd.func
def func_hinge_cost(sd: float, eps: float):
    """Evaluate the Covariant Hamiltonian Optimization for Motion Planning (CHOMP) smooth hinge cost and derivative."""
    cost = gs.qd_float(0.0)
    dcost = gs.qd_float(0.0)
    if sd <= 0.0:
        cost = 0.5 * eps - sd
        dcost = -1.0
    elif sd < eps:
        cost = (eps - sd) ** 2 / (2.0 * eps)
        dcost = (sd - eps) / eps
    return cost, dcost


# ======================================================================================================================
# ============================================== Boundary exclusions ===================================================
# ======================================================================================================================


@qd.func
def func_is_dof_out_of_limit(
    i_q: int,
    i_b: int,
    q: float,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Return whether a coordinate exceeds its joint limits beyond any pre-existing start violation."""
    lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
    q_start = planner_info.qpos_start[i_q, i_b]
    over_start = qd.max(q_start - lim[1], 0.0)
    under_start = qd.max(lim[0] - q_start, 0.0)
    return q > lim[1] + over_start + 1e-5 or q < lim[0] - under_start - 1e-5


@qd.func
def func_apply_point_exclusion(
    sd_eff: float,
    sd_base: float,
    offset: float,
    point: qd.types.vector(3),
    anchor: qd.types.vector(3),
    ramp_dir: qd.types.vector(3),
    anchor_slack: float,
    eps: float,
    compute_grad: qd.template(),
):
    """Relax proxy clearance by a point-anchored boundary exclusion with linear drift ramp."""
    if offset < 0.0:
        drift = point - anchor
        drift_norm = drift.norm()
        ramp = qd.max(0.0, drift_norm - anchor_slack)
        sd_excused = sd_base - offset - ramp + 1e-4
        if sd_excused > sd_eff:
            sd_eff = sd_excused
            ramp_dir = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(compute_grad):
                if ramp > 0.0 and drift_norm > eps:
                    ramp_dir = drift / drift_norm
    return sd_eff, ramp_dir


@qd.func
def func_apply_pose_exclusion(
    sd_eff: float,
    sd_base: float,
    offset: float,
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    anchor_pos: qd.types.vector(3),
    anchor_quat: qd.types.vector(4),
    radius: float,
    anchor_slack: float,
):
    """Relax exact clearance by a pose-anchored boundary exclusion with linear SE(3) drift ramp."""
    if offset < 0.0:
        quat_dot = qd.abs(quat.dot(anchor_quat))
        drift = (pos - anchor_pos).norm() + 2.0 * qd.acos(qd.min(quat_dot, 1.0)) * radius
        ramp = qd.max(0.0, drift - anchor_slack)
        sd_eff = qd.max(sd_eff, sd_base - offset - ramp + 1e-4)
    return sd_eff


@qd.func
def func_proxy_world_exclusion(i_s: int, i_gw: int, i_bound: int, i_b: int, planner_info: PlannerEntityInfo):
    """Return the boundary-contact allowance and anchor of a proxy sphere and world obstacle pair."""
    offset = gs.qd_float(0.0)
    anchor = qd.Vector.zero(gs.qd_float, 3)
    excl_range = planner_info.excl.world_range[i_s, i_bound, i_b]
    for i_x in range(excl_range[0], excl_range[1]):
        if planner_info.excl.world_geom_idx[i_x, i_b] == i_gw:
            offset = qd.min(planner_info.excl.world_sd[i_x, i_b], 0.0)
            anchor = planner_info.excl.world_anchor[i_x, i_b]
    return offset, anchor


@qd.func
def func_exact_world_exclusion(i_gr: int, i_gw: int, i_bound: int, i_b: int, planner_info: PlannerEntityInfo):
    """Return the boundary-contact allowance and anchor pose of an exact robot and world geom pair."""
    offset = gs.qd_float(0.0)
    anchor_pos = qd.Vector.zero(gs.qd_float, 3)
    anchor_quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
    excl_range = planner_info.excl.exact_world_range[i_gr, i_bound, i_b]
    for i_x in range(excl_range[0], excl_range[1]):
        if planner_info.excl.exact_world_geom_idx[i_x, i_b] == i_gw:
            offset = qd.min(planner_info.excl.exact_world_sd[i_x, i_b], 0.0)
            anchor_pos = planner_info.excl.exact_world_anchor_pos[i_x, i_b]
            anchor_quat = planner_info.excl.exact_world_anchor_quat[i_x, i_b]
    return offset, anchor_pos, anchor_quat


@qd.func
def func_has_exact_world_exclusion(i_gr: int, i_gw: int, i_b: int, planner_info: PlannerEntityInfo):
    """Return whether an exact robot and world geom pair carries any boundary allowance."""
    has_excl = False
    for i_bound in range(2):
        excl_range = planner_info.excl.exact_world_range[i_gr, i_bound, i_b]
        for i_x in range(excl_range[0], excl_range[1]):
            if planner_info.excl.exact_world_geom_idx[i_x, i_b] == i_gw:
                has_excl = True
    return has_excl


# ======================================================================================================================
# =========================================== Exact geometry clearance =================================================
# ======================================================================================================================


@qd.func
def func_plane_geom_signed_distance(
    i_g: int,
    g_pos: qd.types.vector(3),
    g_quat: qd.types.vector(4),
    plane_pos: qd.types.vector(3),
    plane_quat: qd.types.vector(4),
    plane_normal_local: qd.types.vector(3),
    dyn_info: DynInfo,
):
    """Exact signed distance from a bounded geom to a plane obstacle."""
    n_world = gu.qd_transform_by_quat(plane_normal_local, plane_quat)
    d_center = (g_pos - plane_pos).dot(n_world)
    geom_type = dyn_info.geoms.type[i_g]
    geom_data = dyn_info.geoms.data[i_g]
    sd = gs.qd_float(0.0)

    if geom_type == gs.GEOM_TYPE.SPHERE:
        sd = d_center - geom_data[0]
    elif geom_type == gs.GEOM_TYPE.BOX:
        n_local = gu.qd_transform_by_quat(n_world, gu.qd_inv_quat(g_quat))
        sd = d_center - 0.5 * (
            geom_data[0] * qd.abs(n_local[0]) + geom_data[1] * qd.abs(n_local[1]) + geom_data[2] * qd.abs(n_local[2])
        )
    elif geom_type == gs.GEOM_TYPE.CAPSULE:
        axis_z = gu.qd_transform_by_quat(gs.qd_vec3(0.0, 0.0, 1.0), g_quat)
        sd = d_center - geom_data[0] - 0.5 * geom_data[1] * qd.abs(axis_z.dot(n_world))
    elif geom_type == gs.GEOM_TYPE.CYLINDER:
        axis_z = gu.qd_transform_by_quat(gs.qd_vec3(0.0, 0.0, 1.0), g_quat)
        cos_a = qd.abs(axis_z.dot(n_world))
        sin_a = qd.sqrt(qd.max(1.0 - cos_a**2, 0.0))
        sd = d_center - geom_data[0] * sin_a - 0.5 * geom_data[1] * cos_a
    else:
        n_local = gu.qd_transform_by_quat(n_world, gu.qd_inv_quat(g_quat))
        min_proj = gs.qd_float(qd.math.inf)
        for i_v in range(dyn_info.geoms.vert_start[i_g], dyn_info.geoms.vert_end[i_g]):
            min_proj = qd.min(min_proj, dyn_info.verts.init_pos[i_v].dot(n_local))
        sd = d_center + min_proj
    return sd


@qd.func
def func_convex_pair_signed_distance(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    need_depth: bool,
):
    """Exact signed distance between two convex geoms at explicit poses.

    Uses Gilbert-Johnson-Keerthi (GJK) for exact separation distance and Minkowski portal refinement (MPR) for
    penetration depth when intersecting and need_depth is set.
    """
    gjk_state.support_mesh_prev_vertex_idx[0, i_wk] = -1
    gjk_state.support_mesh_prev_vertex_idx[1, i_wk] = -1
    is_swept_a = func_is_sphere_swept_geom(i_ga, dyn_info)
    is_swept_b = func_is_sphere_swept_geom(i_gb, dyn_info)
    shrink_sphere = is_swept_a or is_swept_b
    dist = func_gjk(
        i_ga,
        i_gb,
        i_wk,
        pos_a,
        quat_a,
        pos_b,
        quat_b,
        collider_state,
        gjk_state,
        dyn_info,
        gjk_info,
        support_field_info,
        rigid_config,
        collider_config,
        overlap_only=True,
        compute_distance=True,
        shrink_sphere=shrink_sphere,
    )
    sd = gs.qd_float(-1.0)
    if dist > gjk_info.COLLISION_EPS[None]:
        sd = dist
        if shrink_sphere:
            if is_swept_a:
                sd = sd - dyn_info.geoms.data[i_ga][0]
            if is_swept_b:
                sd = sd - dyn_info.geoms.data[i_gb][0]
    elif need_depth:
        is_col, _, penetration, _ = func_mpr_contact(
            i_ga,
            i_gb,
            i_wk,
            qd.Vector.zero(gs.qd_float, 3),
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
        sd = -penetration if is_col else gs.qd_float(0.0)
    return sd


@qd.func
def func_geom_world_signed_distance(
    i_gr: int,
    i_g_robot: int,
    i_l: int,
    i_gw: int,
    i_wk: int,
    i_b: int,
    g_pos: qd.types.vector(3),
    g_quat: qd.types.vector(4),
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    collider_state: ColliderState,
    gjk_state: GJKState,
    mpr_state: MPRState,
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
    need_depth: bool,
):
    """Compute exact signed distance from one robot or attached geom to one snapshot obstacle geom.

    Uses analytic half-space distance for planes, Gilbert-Johnson-Keerthi (GJK) and Minkowski portal refinement (MPR)
    for convex obstacles, and the conservative sphere cover against the obstacle signed distance field (SDF) for
    non-convex obstacles.
    """
    i_g_obs = planner_world.geoms_idx[i_gw]
    obs_pos = planner_world.geoms_pos[i_gw, i_b]
    obs_quat = planner_world.geoms_quat[i_gw, i_b]
    sd = gs.qd_float(qd.math.inf)

    if planner_world.geoms_is_plane[i_gw]:
        plane_normal = dyn_info.geoms.data[i_g_obs][:3]
        sd = func_plane_geom_signed_distance(i_g_robot, g_pos, g_quat, obs_pos, obs_quat, plane_normal, dyn_info)
    elif planner_world.geoms_is_convex[i_gw]:
        sd = func_convex_pair_signed_distance(
            i_g_robot,
            i_g_obs,
            i_wk,
            g_pos,
            g_quat,
            obs_pos,
            obs_quat,
            collider_state,
            gjk_state,
            mpr_state,
            dyn_info,
            rigid_info,
            gjk_info,
            mpr_info,
            support_field_info,
            rigid_config,
            collider_config,
            need_depth,
        )
    else:
        if qd.static(planner_config.has_sdf_obstacles):
            if i_gr < planner_info.n_geoms[None]:
                for i_s in range(planner_info.spheres.links_start[i_l], planner_info.spheres.links_start[i_l + 1]):
                    x = links_pos[i_l, i_wk] + gu.qd_transform_by_quat(
                        planner_info.spheres.pos_local[i_s], links_quat[i_l, i_wk]
                    )
                    sd_s = (
                        func_world_signed_distance(i_gw, i_b, x, planner_world, dyn_info, sdf_info, planner_config)
                        - planner_info.spheres.radius[i_s]
                    )
                    sd = qd.min(sd, sd_s)
            else:
                for i_as in range(planner_info.attach.n_spheres[None]):
                    if planner_info.attach.spheres_is_active[i_as, i_b]:
                        i_l_a = planner_info.attach.spheres_link_idx[i_as]
                        x = links_pos[i_l_a, i_wk] + gu.qd_transform_by_quat(
                            planner_info.attach.spheres_pos_local[i_as, i_b], links_quat[i_l_a, i_wk]
                        )
                        sd_s = (
                            func_world_signed_distance(i_gw, i_b, x, planner_world, dyn_info, sdf_info, planner_config)
                            - planner_info.attach.spheres_radius[i_as]
                        )
                        sd = qd.min(sd, sd_s)
    return sd


@qd.func
def func_world_bsphere_lower_bound(
    i_gw: int,
    i_b: int,
    center: qd.types.vector(3),
    radius: float,
    margin: float,
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
):
    """Compute an exact 1-Lipschitz lower bound on clearance between a bounding sphere and a snapshot obstacle."""
    sd_lb = gs.qd_float(0.0)
    if planner_world.geoms_is_plane[i_gw]:
        i_g = planner_world.geoms_idx[i_gw]
        normal = gu.qd_transform_by_quat(dyn_info.geoms.data[i_g][:3], planner_world.geoms_quat[i_gw, i_b])
        sd_lb = (center - planner_world.geoms_pos[i_gw, i_b]).dot(normal) - radius - margin
    else:
        lo = planner_world.geoms_aabb_min[i_gw, i_b]
        hi = planner_world.geoms_aabb_max[i_gw, i_b]
        delta = qd.max(qd.max(lo - center, center - hi), 0.0)
        sd_lb = delta.norm() - radius - margin
    return sd_lb


@qd.func
def func_compute_link_travel(
    i_wk: int,
    i_b: int,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Compute cumulative per-link Lipschitz workspace travel from staged joint displacements."""
    i_l_start = planner_info.link_start[None]
    i_q_start = planner_info.q_start[None]
    for i_l in range(planner_info.n_links[None]):
        I_l = [i_l + i_l_start, i_b] if qd.static(rigid_config.batch_links_info) else i_l + i_l_start
        i_pl = dyn_info.links.parent_idx[I_l]
        travel = gs.qd_float(0.0)
        if i_pl >= i_l_start:
            travel = planner_state.fk.eval_link_travel[i_pl - i_l_start, i_wk]
        for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            if dyn_info.joints.type[I_j] != gs.JOINT_TYPE.FIXED:
                i_q = dyn_info.joints.q_start[I_j] - i_q_start
                travel = travel + planner_info.dofs_reach[i_q] * planner_state.fk.eval_qpos[i_q, i_wk]
        planner_state.fk.eval_link_travel[i_l, i_wk] = travel


@qd.func
def func_exact_clearance(
    i_wk: int,
    i_b: int,
    margin: float,
    dt_cap: float,
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    link_travel: qd.Tensor,
    collider_state: ColliderState,
    gjk_state: GJKState,
    mpr_state: MPRState,
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
    check_static: bool,
    need_depth: bool,
):
    """Compute exact minimum clearance and certified time-step fraction over robot, attached, and self geom pairs.

    Uses per-link Lipschitz travel and O(1) lowest common ancestor (LCA) relative travel with exact 1-Lipschitz
    bounding-sphere lower bounds to cull stationary and provably clear pairs before falling back to Gilbert-Johnson-
    Keerthi (GJK), Minkowski portal refinement (MPR), or signed distance field (SDF) queries.
    """
    n_links = planner_info.n_links[None]
    n_world = planner_world.n_geoms[None]
    n_robot_geoms = planner_info.n_geoms[None]
    n_attach_geoms = planner_info.attach.n_geoms[None]
    anchor_slack = planner_info.excl_anchor_slack[None]
    min_step = planner_info.sweep_min_step[None]
    min_dt = dt_cap
    min_sd = gs.qd_float(0.001) if need_depth else gs.qd_float(1.0)

    # Robot link groups and attached geoms against world obstacles, culled by per-link travel and bounding spheres
    i_l_start = planner_info.link_start[None]
    for i_group in range(n_links + n_attach_geoms):
        is_attach = i_group >= n_links
        i_l = gs.qd_int(0)
        i_gr_start = gs.qd_int(0)
        i_gr_end = gs.qd_int(0)
        is_group_active = False
        if not is_attach:
            i_l = i_group
            I_l = [i_l + i_l_start, i_b] if qd.static(rigid_config.batch_links_info) else i_l + i_l_start
            i_gr_start = planner_info.geoms.links_start[i_l]
            i_gr_end = planner_info.geoms.links_start[i_l + 1]
            is_group_active = not dyn_info.links.is_fixed[I_l] and i_gr_start < i_gr_end
        else:
            i_ag = i_group - n_links
            is_group_active = planner_info.attach.geoms_is_active[i_ag, i_b] != 0
            if is_group_active:
                i_l = planner_info.attach.geoms_link_idx[i_ag]
                i_gr_start = n_robot_geoms + i_ag
                i_gr_end = i_gr_start + 1

        travel_l = gs.qd_float(0.0) if (need_depth or not is_group_active) else link_travel[i_l, i_wk]
        if is_group_active and (check_static or travel_l > 1e-12) and (need_depth or min_sd >= 0.0):
            l_pos = links_pos[i_l, i_wk]
            l_quat = links_quat[i_l, i_wk]
            center_l = qd.Vector.zero(gs.qd_float, 3)
            r_l = gs.qd_float(0.0)
            if is_attach:
                i_ag = i_group - n_links
                center_l = l_pos + gu.qd_transform_by_quat(
                    planner_info.attach.geoms_bound_center_local[i_ag, i_b], l_quat
                )
                r_l = planner_info.attach.geoms_bound_radius[i_ag]
            else:
                center_l = l_pos + gu.qd_transform_by_quat(planner_info.spheres.links_bound_center_local[i_l], l_quat)
                r_l = planner_info.spheres.links_bound_radius[i_l]
            for i_gw in range(n_world):
                if planner_world.geoms_is_active[i_gw, i_b] and (need_depth or min_sd >= 0.0):
                    cap_l = min_sd if need_depth else min_dt * travel_l
                    lb_acc_l = qd.max(min_step, 0.25 * cap_l)
                    sd_l_lb = func_world_bsphere_lower_bound(i_gw, i_b, center_l, r_l, margin, planner_world, dyn_info)
                    if sd_l_lb < cap_l:
                        if not need_depth and sd_l_lb >= lb_acc_l and travel_l > 1e-12:
                            min_dt = qd.min(min_dt, sd_l_lb / travel_l)
                            min_sd = qd.min(min_sd, sd_l_lb)
                        else:
                            for i_gr in range(i_gr_start, i_gr_end):
                                if need_depth or min_sd >= 0.0:
                                    cap_g = min_sd if need_depth else min_dt * travel_l
                                    lb_acc_g = qd.max(min_step, 0.25 * cap_g)
                                    center_g = center_l
                                    r_g = r_l
                                    sd_g_lb = sd_l_lb
                                    if not is_attach:
                                        center_g = l_pos + gu.qd_transform_by_quat(
                                            planner_info.geoms.bound_center_local[i_gr], l_quat
                                        )
                                        r_g = planner_info.geoms.bound_radius[i_gr]
                                        sd_g_lb = func_world_bsphere_lower_bound(
                                            i_gw, i_b, center_g, r_g, margin, planner_world, dyn_info
                                        )
                                    if sd_g_lb < cap_g:
                                        if not need_depth and sd_g_lb >= lb_acc_g and travel_l > 1e-12:
                                            min_dt = qd.min(min_dt, sd_g_lb / travel_l)
                                            min_sd = qd.min(min_sd, sd_g_lb)
                                        else:
                                            is_exact_needed = True
                                            if (
                                                not need_depth
                                                and not planner_world.geoms_is_plane[i_gw]
                                                and planner_world.geoms_max_band[i_gw] > 1e6
                                            ):
                                                sd_s_lb = (
                                                    func_world_signed_distance(
                                                        i_gw,
                                                        i_b,
                                                        center_g,
                                                        planner_world,
                                                        dyn_info,
                                                        sdf_info,
                                                        planner_config,
                                                    )
                                                    - r_g
                                                    - margin
                                                )
                                                if sd_s_lb >= cap_g:
                                                    is_exact_needed = False
                                                elif sd_s_lb >= lb_acc_g and travel_l > 1e-12:
                                                    min_dt = qd.min(min_dt, sd_s_lb / travel_l)
                                                    min_sd = qd.min(min_sd, sd_s_lb)
                                                    is_exact_needed = False
                                            if is_exact_needed:
                                                g_pos = qd.Vector.zero(gs.qd_float, 3)
                                                g_quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
                                                i_g_robot = gs.qd_int(0)
                                                if is_attach:
                                                    i_ag_ = i_gr - n_robot_geoms
                                                    g_pos = l_pos + gu.qd_transform_by_quat(
                                                        planner_info.attach.geoms_offset_pos[i_ag_, i_b], l_quat
                                                    )
                                                    g_quat = gu.qd_transform_quat_by_quat(
                                                        planner_info.attach.geoms_offset_quat[i_ag_, i_b], l_quat
                                                    )
                                                    i_g_robot = planner_info.attach.geoms_idx[i_ag_]
                                                else:
                                                    g_pos = l_pos + gu.qd_transform_by_quat(
                                                        planner_info.geoms.offset_pos[i_gr], l_quat
                                                    )
                                                    g_quat = gu.qd_transform_quat_by_quat(
                                                        planner_info.geoms.offset_quat[i_gr], l_quat
                                                    )
                                                    i_g_robot = planner_info.geoms.geoms_idx[i_gr]
                                                has_excl = func_has_exact_world_exclusion(i_gr, i_gw, i_b, planner_info)
                                                need_depth_pair = need_depth or has_excl
                                                sd = func_geom_world_signed_distance(
                                                    i_gr,
                                                    i_g_robot,
                                                    i_l,
                                                    i_gw,
                                                    i_wk,
                                                    i_b,
                                                    g_pos,
                                                    g_quat,
                                                    links_pos,
                                                    links_quat,
                                                    collider_state,
                                                    gjk_state,
                                                    mpr_state,
                                                    planner_world,
                                                    dyn_info,
                                                    rigid_info,
                                                    gjk_info,
                                                    mpr_info,
                                                    support_field_info,
                                                    sdf_info,
                                                    planner_info,
                                                    rigid_config,
                                                    collider_config,
                                                    planner_config,
                                                    need_depth_pair,
                                                )
                                                sd_base = sd - margin
                                                sd_eff = sd_base
                                                if has_excl:
                                                    for i_bound in range(2):
                                                        offset, anchor_pos, anchor_quat = func_exact_world_exclusion(
                                                            i_gr, i_gw, i_bound, i_b, planner_info
                                                        )
                                                        sd_eff = func_apply_pose_exclusion(
                                                            sd_eff,
                                                            sd_base,
                                                            offset,
                                                            g_pos,
                                                            g_quat,
                                                            anchor_pos,
                                                            anchor_quat,
                                                            r_g,
                                                            anchor_slack,
                                                        )
                                                min_sd = qd.min(min_sd, sd_eff)
                                                if sd_eff < 0.0:
                                                    min_dt = gs.qd_float(0.0)
                                                elif not need_depth and travel_l > 1e-12:
                                                    min_dt = qd.min(min_dt, sd_eff / travel_l)

    # Robot self-collision pairs (exact non-penetration, O(1) relative travel via LCA)
    for i_lp in range(planner_info.self_pairs.n_link_pairs[None]):
        if need_depth or min_sd >= 0.0:
            i_la = planner_info.self_pairs.link_pairs_idx[i_lp][0]
            i_lb = planner_info.self_pairs.link_pairs_idx[i_lp][1]
            travel_p = gs.qd_float(0.0)
            if not need_depth:
                i_lca = planner_info.self_pairs.link_pairs_lca_idx[i_lp]
                t_lca = link_travel[i_lca, i_wk] if i_lca >= 0 else gs.qd_float(0.0)
                travel_p = (link_travel[i_la, i_wk] - t_lca) + (link_travel[i_lb, i_wk] - t_lca)
            if check_static or travel_p > 1e-12:
                la_pos = links_pos[i_la, i_wk]
                la_quat = links_quat[i_la, i_wk]
                lb_pos = links_pos[i_lb, i_wk]
                lb_quat = links_quat[i_lb, i_wk]
                center_a = la_pos + gu.qd_transform_by_quat(
                    planner_info.spheres.links_bound_center_local[i_la], la_quat
                )
                center_b = lb_pos + gu.qd_transform_by_quat(
                    planner_info.spheres.links_bound_center_local[i_lb], lb_quat
                )
                cap_p = min_sd if need_depth else min_dt * travel_p
                lb_acc_p = qd.max(min_step, 0.25 * cap_p)
                bound_links = (
                    (center_a - center_b).norm()
                    - planner_info.spheres.links_bound_radius[i_la]
                    - planner_info.spheres.links_bound_radius[i_lb]
                )
                if bound_links < cap_p:
                    if not need_depth and bound_links >= lb_acc_p and travel_p > 1e-12:
                        min_dt = qd.min(min_dt, bound_links / travel_p)
                        min_sd = qd.min(min_sd, bound_links)
                    else:
                        i_gp_start = planner_info.self_pairs.link_pairs_geom_start[i_lp]
                        i_gp_end = planner_info.self_pairs.link_pairs_geom_start[i_lp + 1]
                        for i_gp in range(i_gp_start, i_gp_end):
                            if need_depth or min_sd >= 0.0:
                                cap_gp = min_sd if need_depth else min_dt * travel_p
                                lb_acc_gp = qd.max(min_step, 0.25 * cap_gp)
                                i_gra = planner_info.self_pairs.geom_pairs_idx[i_gp][0]
                                i_grb = planner_info.self_pairs.geom_pairs_idx[i_gp][1]
                                center_ga = la_pos + gu.qd_transform_by_quat(
                                    planner_info.geoms.bound_center_local[i_gra], la_quat
                                )
                                center_gb = lb_pos + gu.qd_transform_by_quat(
                                    planner_info.geoms.bound_center_local[i_grb], lb_quat
                                )
                                radius_a = planner_info.geoms.bound_radius[i_gra]
                                radius_b = planner_info.geoms.bound_radius[i_grb]
                                bound_g = (center_ga - center_gb).norm() - radius_a - radius_b
                                if bound_g < cap_gp:
                                    if not need_depth and bound_g >= lb_acc_gp and travel_p > 1e-12:
                                        min_dt = qd.min(min_dt, bound_g / travel_p)
                                        min_sd = qd.min(min_sd, bound_g)
                                    else:
                                        pos_a = la_pos + gu.qd_transform_by_quat(
                                            planner_info.geoms.offset_pos[i_gra], la_quat
                                        )
                                        quat_a = gu.qd_transform_quat_by_quat(
                                            planner_info.geoms.offset_quat[i_gra], la_quat
                                        )
                                        pos_b = lb_pos + gu.qd_transform_by_quat(
                                            planner_info.geoms.offset_pos[i_grb], lb_quat
                                        )
                                        quat_b = gu.qd_transform_quat_by_quat(
                                            planner_info.geoms.offset_quat[i_grb], lb_quat
                                        )
                                        has_excl = (
                                            planner_info.excl.exact_self_offset[i_gp, 0, i_b] < 0.0
                                            or planner_info.excl.exact_self_offset[i_gp, 1, i_b] < 0.0
                                        )
                                        need_depth_pair = need_depth or has_excl
                                        i_ga = planner_info.geoms.geoms_idx[i_gra]
                                        i_gb = planner_info.geoms.geoms_idx[i_grb]
                                        sd = func_convex_pair_signed_distance(
                                            i_ga,
                                            i_gb,
                                            i_wk,
                                            pos_a,
                                            quat_a,
                                            pos_b,
                                            quat_b,
                                            collider_state,
                                            gjk_state,
                                            mpr_state,
                                            dyn_info,
                                            rigid_info,
                                            gjk_info,
                                            mpr_info,
                                            support_field_info,
                                            rigid_config,
                                            collider_config,
                                            need_depth_pair,
                                        )
                                        sd_eff = sd
                                        if has_excl:
                                            rel_pos = gu.qd_inv_transform_by_trans_quat(pos_a, pos_b, quat_b)
                                            rel_quat = gu.qd_transform_quat_by_quat(quat_a, gu.qd_inv_quat(quat_b))
                                            radius_max = qd.max(radius_a, radius_b)
                                            for i_bound in range(2):
                                                sd_eff = func_apply_pose_exclusion(
                                                    sd_eff,
                                                    sd,
                                                    planner_info.excl.exact_self_offset[i_gp, i_bound, i_b],
                                                    rel_pos,
                                                    rel_quat,
                                                    planner_info.excl.exact_self_anchor_pos[i_gp, i_bound, i_b],
                                                    planner_info.excl.exact_self_anchor_quat[i_gp, i_bound, i_b],
                                                    radius_max,
                                                    anchor_slack,
                                                )
                                        min_sd = qd.min(min_sd, sd_eff)
                                        if sd_eff < 0.0:
                                            min_dt = gs.qd_float(0.0)
                                        elif not need_depth and travel_p > 1e-12:
                                            min_dt = qd.min(min_dt, sd_eff / travel_p)

    return min_dt, min_sd


@qd.func
def func_eval_exact_clearance(
    i_wk: int,
    i_b: int,
    margin: float,
    dt_cap: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
    check_static: bool,
    need_depth: bool,
):
    """Run forward kinematics on an evaluation scratch column and compute exact clearance."""
    func_planner_fk(
        i_wk,
        i_wk,
        i_b,
        planner_state.fk.eval_qpos,
        planner_state.fk.eval_links_pos,
        planner_state.fk.eval_links_quat,
        planner_state.fk.eval_joints_xanchor,
        planner_state.fk.eval_joints_xaxis,
        dyn_state,
        dyn_info,
        rigid_info,
        planner_info,
        rigid_config,
    )
    return func_exact_clearance(
        i_wk,
        i_b,
        margin,
        dt_cap,
        planner_state.fk.eval_links_pos,
        planner_state.fk.eval_links_quat,
        planner_state.fk.eval_link_travel,
        collider_state,
        planner_state.gjk_state,
        planner_state.mpr_state,
        planner_world,
        dyn_info,
        rigid_info,
        gjk_info,
        mpr_info,
        support_field_info,
        sdf_info,
        planner_info,
        rigid_config,
        collider_config,
        planner_config,
        check_static,
        need_depth,
    )


# ======================================================================================================================
# ================================== Proxy collision cost and analytic gradient ========================================
# ======================================================================================================================


@qd.func
def func_chain_gradient(
    i_l: int,
    i_c: int,
    i_w: int,
    i_col_fk: int,
    i_b: int,
    x: qd.types.vector(3),
    grad_x: qd.types.vector(3),
    scale: float,
    joints_xanchor: qd.Tensor,
    joints_xaxis: qd.Tensor,
    grad_traj: qd.Tensor,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Project a workspace point gradient onto the joint-space trajectory gradient along the kinematic chain."""
    i_l_start = planner_info.link_start[None]
    i_j_start = planner_info.joint_start[None]
    i_q_start = planner_info.q_start[None]
    i_l_glob = i_l + i_l_start
    while i_l_glob != -1:
        I_l = [i_l_glob, i_b] if qd.static(rigid_config.batch_links_info) else i_l_glob
        if dyn_info.links.parent_idx[I_l] == -1 and dyn_info.links.is_fixed[I_l]:
            i_l_glob = -1
        else:
            for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                joint_type = dyn_info.joints.type[I_j]
                if joint_type != gs.JOINT_TYPE.FIXED:
                    i_q = dyn_info.joints.q_start[I_j] - i_q_start
                    if not planner_info.dofs_is_locked[i_q, i_b]:
                        i_j_loc = i_j - i_j_start
                        dq = gs.qd_float(0.0)
                        if joint_type == gs.JOINT_TYPE.REVOLUTE:
                            dq = (
                                joints_xaxis[i_j_loc, i_col_fk].cross(x - joints_xanchor[i_j_loc, i_col_fk]).dot(grad_x)
                            )
                        else:
                            dq = joints_xaxis[i_j_loc, i_col_fk].dot(grad_x)
                        grad_traj[i_q, i_c, i_w] = grad_traj[i_q, i_c, i_w] + scale * dq
            i_l_glob = dyn_info.links.parent_idx[I_l]


@qd.func
def func_proxy_collision_cost_or_grad(
    i_col: int,
    i_c: int,
    i_w: int,
    i_b: int,
    swp: float,
    dq_inf: float,
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    joints_xanchor: qd.Tensor,
    joints_xaxis: qd.Tensor,
    spheres_pos: qd.Tensor,
    grad_traj: qd.Tensor,
    planner_world: PlannerWorldState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
    compute_grad: qd.template(),
):
    """Compute smooth proxy-sphere collision cost and optionally analytic gradient for one forward kinematics (FK) column.

    Applies link-level bounding-sphere against obstacle axis-aligned bounding box (AABB) culling and link-pair
    bounding-sphere culling for self collision in both cost-only and gradient modes.
    """
    n_links = planner_info.n_links[None]
    n_spheres = planner_info.n_spheres[None]
    n_world = planner_world.n_geoms[None]
    d_margin = planner_info.opt_margin[None]
    eps_act_base = planner_info.eps_act[None]
    eps_self = planner_info.eps_self[None]
    w_obs = planner_info.w_obs[None]
    w_self = planner_info.w_self[None]
    anchor_slack = planner_info.excl_anchor_slack[None]
    EPS = rigid_info.EPS[None]
    cost = gs.qd_float(0.0)

    # Robot link groups and attached sphere group against world obstacles (skip fixed links)
    i_l_start = planner_info.link_start[None]
    n_groups = n_links + (1 if planner_info.attach.n_spheres[None] > 0 else 0)
    for i_group in range(n_groups):
        is_attach = i_group == n_links
        is_group_active = True
        i_s_start = n_spheres
        i_s_end = n_spheres + planner_info.attach.n_spheres[None]
        if not is_attach:
            I_l = [i_group + i_l_start, i_b] if qd.static(rigid_config.batch_links_info) else i_group + i_l_start
            is_group_active = not dyn_info.links.is_fixed[I_l]
            i_s_start = planner_info.spheres.links_start[i_group]
            i_s_end = planner_info.spheres.links_start[i_group + 1]
        if is_group_active and i_s_start < i_s_end:
            center_group = qd.Vector.zero(gs.qd_float, 3)
            band_group = gs.qd_float(0.0)
            if not is_attach:
                center_group = links_pos[i_group, i_col] + gu.qd_transform_by_quat(
                    planner_info.spheres.links_bound_center_local[i_group], links_quat[i_group, i_col]
                )
                band_group = planner_info.spheres.links_bound_radius[i_group] + d_margin + eps_act_base + swp
            for i_gw in range(n_world):
                if planner_world.geoms_is_active[i_gw, i_b] and (
                    is_attach or not func_is_outside_world_aabb(i_gw, i_b, center_group, band_group, planner_world)
                ):
                    eps_act = qd.min(eps_act_base, planner_world.geoms_max_band[i_gw])
                    for i_s in range(i_s_start, i_s_end):
                        radius = func_sphere_radius(i_s, i_b, planner_info)
                        if radius > 0.0:
                            x = spheres_pos[i_s, i_col]
                            band = radius + d_margin + eps_act_base + swp
                            if not func_is_outside_world_aabb(i_gw, i_b, x, band, planner_world):
                                sd = func_world_signed_distance(
                                    i_gw, i_b, x, planner_world, dyn_info, sdf_info, planner_config
                                )
                                sd_base = sd - radius - d_margin
                                sd_eff = sd_base - swp
                                ramp_dir = qd.Vector.zero(gs.qd_float, 3)
                                for i_bound in range(2):
                                    offset, anchor = func_proxy_world_exclusion(i_s, i_gw, i_bound, i_b, planner_info)
                                    sd_eff, ramp_dir = func_apply_point_exclusion(
                                        sd_eff,
                                        sd_base,
                                        offset,
                                        x,
                                        anchor,
                                        ramp_dir,
                                        anchor_slack,
                                        EPS,
                                        compute_grad,
                                    )
                                hinge, dhinge = func_hinge_cost(sd_eff, eps_act)
                                if hinge > 0.0:
                                    cost = cost + w_obs * hinge
                                    if qd.static(compute_grad):
                                        normal = func_world_signed_distance_gradient(
                                            i_gw,
                                            i_b,
                                            x,
                                            planner_world,
                                            dyn_info,
                                            rigid_info,
                                            sdf_info,
                                            planner_config,
                                        )
                                        i_l_s = func_sphere_link(i_s, planner_info)
                                        grad_x = normal - ramp_dir
                                        scale = w_obs * dhinge
                                        func_chain_gradient(
                                            i_l_s,
                                            i_c,
                                            i_w,
                                            i_col,
                                            i_b,
                                            x,
                                            grad_x,
                                            scale,
                                            joints_xanchor,
                                            joints_xaxis,
                                            grad_traj,
                                            dyn_info,
                                            planner_info,
                                            rigid_config,
                                        )

    # Self-collision sphere pairs, culled per link pair
    for i_lp in range(planner_info.self_pairs.n_link_pairs[None]):
        i_la = planner_info.self_pairs.link_pairs_idx[i_lp][0]
        i_lb = planner_info.self_pairs.link_pairs_idx[i_lp][1]
        center_a = links_pos[i_la, i_col] + gu.qd_transform_by_quat(
            planner_info.spheres.links_bound_center_local[i_la], links_quat[i_la, i_col]
        )
        center_b = links_pos[i_lb, i_col] + gu.qd_transform_by_quat(
            planner_info.spheres.links_bound_center_local[i_lb], links_quat[i_lb, i_col]
        )
        bound_links = (
            (center_a - center_b).norm()
            - planner_info.spheres.links_bound_radius[i_la]
            - planner_info.spheres.links_bound_radius[i_lb]
            - eps_act_base
            - eps_self
        )
        if bound_links < 0.0:
            i_p_start = planner_info.self_pairs.link_pairs_sphere_start[i_lp]
            i_p_end = planner_info.self_pairs.link_pairs_sphere_start[i_lp + 1]
            for i_p in range(i_p_start, i_p_end):
                i_sa = planner_info.self_pairs.sphere_pairs_idx[i_p][0]
                i_sb = planner_info.self_pairs.sphere_pairs_idx[i_p][1]
                radius_a = func_sphere_radius(i_sa, i_b, planner_info)
                radius_b = func_sphere_radius(i_sb, i_b, planner_info)
                if radius_a > 0.0 and radius_b > 0.0:
                    delta = spheres_pos[i_sa, i_col] - spheres_pos[i_sb, i_col]
                    dist = delta.norm()
                    swp_pair = qd.min(0.5 * planner_info.self_pairs.sphere_pairs_reach[i_p] * dq_inf, eps_act_base)
                    sd_base = dist - radius_a - radius_b
                    sd_eff = sd_base - swp_pair
                    ramp_dir = qd.Vector.zero(gs.qd_float, 3)
                    for i_bound in range(2):
                        sd_eff, ramp_dir = func_apply_point_exclusion(
                            sd_eff,
                            sd_base,
                            planner_info.excl.self_offset[i_p, i_bound, i_b],
                            delta,
                            planner_info.excl.self_anchor[i_p, i_bound, i_b],
                            ramp_dir,
                            anchor_slack,
                            EPS,
                            compute_grad,
                        )
                    hinge, dhinge = func_hinge_cost(sd_eff, eps_self)
                    if hinge > 0.0:
                        cost = cost + w_self * hinge
                        if qd.static(compute_grad):
                            if dist > EPS:
                                normal = delta / dist
                                i_la_s = func_sphere_link(i_sa, planner_info)
                                i_lb_s = func_sphere_link(i_sb, planner_info)
                                grad_a = normal - ramp_dir
                                grad_b = ramp_dir - normal
                                scale = w_self * dhinge
                                func_chain_gradient(
                                    i_la_s,
                                    i_c,
                                    i_w,
                                    i_col,
                                    i_b,
                                    spheres_pos[i_sa, i_col],
                                    grad_a,
                                    scale,
                                    joints_xanchor,
                                    joints_xaxis,
                                    grad_traj,
                                    dyn_info,
                                    planner_info,
                                    rigid_config,
                                )
                                func_chain_gradient(
                                    i_lb_s,
                                    i_c,
                                    i_w,
                                    i_col,
                                    i_b,
                                    spheres_pos[i_sb, i_col],
                                    grad_b,
                                    scale,
                                    joints_xanchor,
                                    joints_xaxis,
                                    grad_traj,
                                    dyn_info,
                                    planner_info,
                                    rigid_config,
                                )
    return cost


@qd.func
def func_pose_cost(
    i_col: int,
    i_b: int,
    links_pos: qd.Tensor,
    links_quat: qd.Tensor,
    planner_info: PlannerEntityInfo,
):
    """Compute the terminal pose cost of the goal link for Cartesian goals."""
    i_l = planner_info.goal_link_idx[None] - planner_info.link_start[None]
    err_pos = links_pos[i_l, i_col] - planner_info.goal_pos[i_b]
    quat_rel = gu.qd_transform_quat_by_quat(gu.qd_inv_quat(links_quat[i_l, i_col]), planner_info.goal_quat[i_b])
    err_rot = gu.qd_quat_to_rotvec(quat_rel)
    return planner_info.w_pose_pos[None] * err_pos.norm_sqr() + planner_info.w_pose_rot[None] * err_rot.norm_sqr()


@qd.func
def func_knot_cost_gradient(
    i_c: int,
    i_w: int,
    i_col: int,
    i_b: int,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Compute the total cost and joint-space gradient of one trajectory knot from cached forward kinematics (FK)."""
    n_knots = planner_info.n_knots[None]
    n_qs = planner_info.n_qs[None]

    for i_q in range(n_qs):
        planner_state.traj.grad[i_q, i_c, i_w] = 0.0

    # Stop-gradient sweep allowance bounded by the activation band (identical to func_trajectory_cost)
    swp = gs.qd_float(0.0)
    dq_inf = gs.qd_float(0.0)
    for i_q in range(n_qs):
        q = planner_state.traj.qpos[i_q, i_c, i_w]
        if i_w > 0:
            dq_prev = qd.abs(q - planner_state.traj.qpos[i_q, i_c, i_w - 1])
            swp = qd.max(swp, 0.5 * planner_info.dofs_reach[i_q] * dq_prev)
            dq_inf = qd.max(dq_inf, dq_prev)
        if i_w < n_knots - 1:
            dq_next = qd.abs(planner_state.traj.qpos[i_q, i_c, i_w + 1] - q)
            swp = qd.max(swp, 0.5 * planner_info.dofs_reach[i_q] * dq_next)
            dq_inf = qd.max(dq_inf, dq_next)
    swp = qd.min(swp, planner_info.eps_act[None])

    cost = func_proxy_collision_cost_or_grad(
        i_col,
        i_c,
        i_w,
        i_b,
        swp,
        dq_inf,
        planner_state.fk.links_pos,
        planner_state.fk.links_quat,
        planner_state.fk.joints_xanchor,
        planner_state.fk.joints_xaxis,
        planner_state.fk.spheres_pos,
        planner_state.traj.grad,
        planner_world,
        dyn_info,
        rigid_info,
        sdf_info,
        planner_info,
        rigid_config,
        collider_config,
        planner_config,
        compute_grad=True,
    )

    # Smoothness (velocity + acceleration + jerk), joint limits, and posture regularizer
    w_vel = planner_info.w_vel[None]
    w_acc = planner_info.w_acc[None]
    w_jerk = planner_info.w_jerk[None]
    w_lim = planner_info.w_lim[None]
    w_posture = planner_info.w_posture[None]
    frac = qd.cast(i_w, gs.qd_float) / qd.cast(n_knots - 1, gs.qd_float)

    for i_q in range(n_qs):
        if not planner_info.dofs_is_locked[i_q, i_b]:
            q = planner_state.traj.qpos[i_q, i_c, i_w]
            g_acc_jerk = gs.qd_float(0.0)
            if i_w < n_knots - 1:
                vel_next = planner_state.traj.qpos[i_q, i_c, i_w + 1] - q
                cost = cost + w_vel * vel_next**2
                g_acc_jerk = g_acc_jerk - 2.0 * w_vel * vel_next
            if i_w > 0:
                vel_prev = q - planner_state.traj.qpos[i_q, i_c, i_w - 1]
                g_acc_jerk = g_acc_jerk + 2.0 * w_vel * vel_prev
            for dw in qd.static(range(-1, 2)):
                i_wc = i_w + dw
                if 1 <= i_wc < n_knots - 1:
                    acc = (
                        planner_state.traj.qpos[i_q, i_c, i_wc - 1]
                        - 2.0 * planner_state.traj.qpos[i_q, i_c, i_wc]
                        + planner_state.traj.qpos[i_q, i_c, i_wc + 1]
                    )
                    coeff = gs.qd_float(-2.0 if dw == 0 else 1.0)
                    if dw == 0:
                        cost = cost + w_acc * acc**2
                    g_acc_jerk = g_acc_jerk + 2.0 * w_acc * acc * coeff
            for dw in qd.static(range(-1, 3)):
                i_wc = i_w - dw
                if 1 <= i_wc < n_knots - 2:
                    jerk = (
                        planner_state.traj.qpos[i_q, i_c, i_wc + 2]
                        - 3.0 * planner_state.traj.qpos[i_q, i_c, i_wc + 1]
                        + 3.0 * planner_state.traj.qpos[i_q, i_c, i_wc]
                        - planner_state.traj.qpos[i_q, i_c, i_wc - 1]
                    )
                    coeff = gs.qd_float(-1.0)
                    if dw == 2:
                        coeff = 1.0
                    elif dw == 1:
                        coeff = -3.0
                    elif dw == 0:
                        coeff = 3.0
                        cost = cost + w_jerk * jerk**2
                    g_acc_jerk = g_acc_jerk + 2.0 * w_jerk * jerk * coeff
            lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
            over = q - lim[1]
            under = lim[0] - q
            if over > 0.0:
                cost = cost + w_lim * over**2
                g_acc_jerk = g_acc_jerk + 2.0 * w_lim * over
            if under > 0.0:
                cost = cost + w_lim * under**2
                g_acc_jerk = g_acc_jerk - 2.0 * w_lim * under
            ref = (
                planner_info.qpos_start[i_q, i_b]
                + (planner_info.qpos_goal[i_q, i_b] - planner_info.qpos_start[i_q, i_b]) * frac
            )
            cost = cost + w_posture * (q - ref) ** 2
            g_acc_jerk = g_acc_jerk + 2.0 * w_posture * (q - ref)
            planner_state.traj.grad[i_q, i_c, i_w] = planner_state.traj.grad[i_q, i_c, i_w] + g_acc_jerk

    if planner_info.has_pose_goal[None] and i_w == n_knots - 1:
        i_l = planner_info.goal_link_idx[None] - planner_info.link_start[None]
        err_pos = planner_state.fk.links_pos[i_l, i_col] - planner_info.goal_pos[i_b]
        quat_rel = gu.qd_transform_quat_by_quat(
            gu.qd_inv_quat(planner_state.fk.links_quat[i_l, i_col]), planner_info.goal_quat[i_b]
        )
        err_rot = gu.qd_quat_to_rotvec(quat_rel)
        w_pos = planner_info.w_pose_pos[None]
        w_rot = planner_info.w_pose_rot[None]
        cost = cost + w_pos * err_pos.norm_sqr() + w_rot * err_rot.norm_sqr()
        scale_pos = 2.0 * w_pos
        func_chain_gradient(
            i_l,
            i_c,
            i_w,
            i_col,
            i_b,
            planner_state.fk.links_pos[i_l, i_col],
            err_pos,
            scale_pos,
            planner_state.fk.joints_xanchor,
            planner_state.fk.joints_xaxis,
            planner_state.traj.grad,
            dyn_info,
            planner_info,
            rigid_config,
        )
        i_l_glob = i_l + planner_info.link_start[None]
        i_j_start = planner_info.joint_start[None]
        i_q_start = planner_info.q_start[None]
        while i_l_glob != -1:
            I_l = [i_l_glob, i_b] if qd.static(rigid_config.batch_links_info) else i_l_glob
            if dyn_info.links.parent_idx[I_l] == -1 and dyn_info.links.is_fixed[I_l]:
                i_l_glob = -1
            else:
                for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
                    I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
                    if dyn_info.joints.type[I_j] == gs.JOINT_TYPE.REVOLUTE:
                        i_q = dyn_info.joints.q_start[I_j] - i_q_start
                        if not planner_info.dofs_is_locked[i_q, i_b]:
                            planner_state.traj.grad[i_q, i_c, i_w] = planner_state.traj.grad[i_q, i_c, i_w] - (
                                2.0 * w_rot * planner_state.fk.joints_xaxis[i_j - i_j_start, i_col].dot(err_rot)
                            )
                i_l_glob = dyn_info.links.parent_idx[I_l]

    planner_state.traj.cost_wp[i_c, i_w] = cost


# ======================================================================================================================
# ========================================= Boundary exclusions kernel =================================================
# ======================================================================================================================


@qd.func
def func_merge_boundary_exclusions(
    i_wk: int,
    i_b: int,
    i_bound: int,
    contact_band: float,
    depth_max: float,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Record proxy-sphere and exact-geom contacts at one boundary configuration (0 = start, 1 = goal)."""
    n_world = planner_world.n_geoms[None]
    n_all_spheres = planner_info.n_spheres[None] + planner_info.attach.n_spheres[None]
    n_robot_geoms = planner_info.n_geoms[None]
    max_proxy_excl = planner_info.excl.world_geom_idx.shape[0]
    max_exact_excl = planner_info.excl.exact_world_geom_idx.shape[0]
    d_margin_opt = planner_info.opt_margin[None]
    d_margin_cert = planner_info.safety_margin[None]
    is_overflow = gs.qd_int(0)

    # 1. Proxy-sphere world exclusions (for smooth optimizer, skipping fixed links)
    i_l_start = planner_info.link_start[None]
    n_spheres = planner_info.n_spheres[None]
    eps_act_base = planner_info.eps_act[None]
    eps_self = planner_info.eps_self[None]
    for i_s in range(n_all_spheres):
        radius = func_sphere_radius(i_s, i_b, planner_info)
        is_sphere_movable = True
        if i_s < n_spheres:
            i_l_s = planner_info.spheres.link_idx[i_s]
            I_l_s = [i_l_s + i_l_start, i_b] if qd.static(rigid_config.batch_links_info) else i_l_s + i_l_start
            is_sphere_movable = not dyn_info.links.is_fixed[I_l_s]
        if radius > 0.0 and is_sphere_movable:
            x = planner_state.fk.eval_spheres_pos[i_s, i_wk]
            band = radius + d_margin_opt + eps_act_base
            for i_gw in range(n_world):
                if planner_world.geoms_is_active[i_gw, i_b] and not func_is_outside_world_aabb(
                    i_gw, i_b, x, band, planner_world
                ):
                    eps_act = qd.min(eps_act_base, planner_world.geoms_max_band[i_gw])
                    sd = func_world_signed_distance(i_gw, i_b, x, planner_world, dyn_info, sdf_info, planner_config)
                    raw = sd - radius
                    sd_eff = raw - d_margin_opt - eps_act
                    if sd_eff < 0.0 and raw > -depth_max:
                        n_world_excl = planner_info.excl.n_world[i_b]
                        excl_range = planner_info.excl.world_range[i_s, i_bound, i_b]
                        if n_world_excl < max_proxy_excl:
                            planner_info.excl.world_geom_idx[n_world_excl, i_b] = i_gw
                            planner_info.excl.world_sd[n_world_excl, i_b] = sd_eff
                            planner_info.excl.world_anchor[n_world_excl, i_b] = x
                            i_x_start = n_world_excl if excl_range[1] == excl_range[0] else excl_range[0]
                            planner_info.excl.world_range[i_s, i_bound, i_b] = qd.Vector(
                                [i_x_start, n_world_excl + 1], dt=gs.qd_int
                            )
                            planner_info.excl.n_world[i_b] = n_world_excl + 1
                        else:
                            is_overflow = 1

    # 2. Proxy-sphere self exclusions (direct O(1) slot per pair and boundary)
    for i_p in range(planner_info.self_pairs.n_sphere_pairs[None]):
        i_sa = planner_info.self_pairs.sphere_pairs_idx[i_p][0]
        i_sb = planner_info.self_pairs.sphere_pairs_idx[i_p][1]
        radius_a = func_sphere_radius(i_sa, i_b, planner_info)
        radius_b = func_sphere_radius(i_sb, i_b, planner_info)
        if radius_a > 0.0 and radius_b > 0.0:
            delta = planner_state.fk.eval_spheres_pos[i_sa, i_wk] - planner_state.fk.eval_spheres_pos[i_sb, i_wk]
            raw = delta.norm() - radius_a - radius_b
            sd_eff = raw - eps_self
            if sd_eff < 0.0 and raw > -depth_max:
                planner_info.excl.self_offset[i_p, i_bound, i_b] = sd_eff
                planner_info.excl.self_anchor[i_p, i_bound, i_b] = delta

    # 3. Exact-geom world exclusions (for certification)
    n_total_geoms = n_robot_geoms + planner_info.attach.n_geoms[None]
    for i_gr in range(n_total_geoms):
        is_active = True
        i_l = gs.qd_int(0)
        i_g_robot = gs.qd_int(0)
        g_pos = qd.Vector.zero(gs.qd_float, 3)
        g_quat = qd.Vector([1.0, 0.0, 0.0, 0.0], dt=gs.qd_float)
        center_g = qd.Vector.zero(gs.qd_float, 3)
        r_g = gs.qd_float(0.0)
        if i_gr < n_robot_geoms:
            i_l = planner_info.geoms.link_idx[i_gr]
            I_l = [i_l + i_l_start, i_b] if qd.static(rigid_config.batch_links_info) else i_l + i_l_start
            is_active = not dyn_info.links.is_fixed[I_l]
            if is_active:
                l_pos = planner_state.fk.eval_links_pos[i_l, i_wk]
                l_quat = planner_state.fk.eval_links_quat[i_l, i_wk]
                i_g_robot = planner_info.geoms.geoms_idx[i_gr]
                g_pos = l_pos + gu.qd_transform_by_quat(planner_info.geoms.offset_pos[i_gr], l_quat)
                g_quat = gu.qd_transform_quat_by_quat(planner_info.geoms.offset_quat[i_gr], l_quat)
                center_g = l_pos + gu.qd_transform_by_quat(planner_info.geoms.bound_center_local[i_gr], l_quat)
                r_g = planner_info.geoms.bound_radius[i_gr]
        else:
            i_ag = i_gr - n_robot_geoms
            is_active = planner_info.attach.geoms_is_active[i_ag, i_b] != 0
            if is_active:
                i_l = planner_info.attach.geoms_link_idx[i_ag]
                l_pos = planner_state.fk.eval_links_pos[i_l, i_wk]
                l_quat = planner_state.fk.eval_links_quat[i_l, i_wk]
                i_g_robot = planner_info.attach.geoms_idx[i_ag]
                g_pos = l_pos + gu.qd_transform_by_quat(planner_info.attach.geoms_offset_pos[i_ag, i_b], l_quat)
                g_quat = gu.qd_transform_quat_by_quat(planner_info.attach.geoms_offset_quat[i_ag, i_b], l_quat)
                center_g = l_pos + gu.qd_transform_by_quat(
                    planner_info.attach.geoms_bound_center_local[i_ag, i_b], l_quat
                )
                r_g = planner_info.attach.geoms_bound_radius[i_ag]
        if is_active:
            band_g = r_g + d_margin_cert
            for i_gw in range(n_world):
                if planner_world.geoms_is_active[i_gw, i_b] and not func_is_outside_world_aabb(
                    i_gw, i_b, center_g, band_g, planner_world
                ):
                    sd = func_geom_world_signed_distance(
                        i_gr,
                        i_g_robot,
                        i_l,
                        i_gw,
                        i_wk,
                        i_b,
                        g_pos,
                        g_quat,
                        planner_state.fk.eval_links_pos,
                        planner_state.fk.eval_links_quat,
                        collider_state,
                        planner_state.gjk_state,
                        planner_state.mpr_state,
                        planner_world,
                        dyn_info,
                        rigid_info,
                        gjk_info,
                        mpr_info,
                        support_field_info,
                        sdf_info,
                        planner_info,
                        rigid_config,
                        collider_config,
                        planner_config,
                        need_depth=True,
                    )
                    sd_eff = sd - d_margin_cert
                    if sd_eff < 0.0 and sd < contact_band and sd > -depth_max:
                        n_exact = planner_info.excl.n_exact_world[i_b]
                        excl_range = planner_info.excl.exact_world_range[i_gr, i_bound, i_b]
                        if n_exact < max_exact_excl:
                            planner_info.excl.exact_world_geom_idx[n_exact, i_b] = i_gw
                            planner_info.excl.exact_world_sd[n_exact, i_b] = sd_eff
                            planner_info.excl.exact_world_anchor_pos[n_exact, i_b] = g_pos
                            planner_info.excl.exact_world_anchor_quat[n_exact, i_b] = g_quat
                            i_x_start = n_exact if excl_range[1] == excl_range[0] else excl_range[0]
                            planner_info.excl.exact_world_range[i_gr, i_bound, i_b] = qd.Vector(
                                [i_x_start, n_exact + 1], dt=gs.qd_int
                            )
                            planner_info.excl.n_exact_world[i_b] = n_exact + 1
                        else:
                            is_overflow = 1

    # 4. Exact-geom self exclusions (direct O(1) slot per pair and boundary)
    for i_gp in range(planner_info.self_pairs.n_geom_pairs[None]):
        i_gra = planner_info.self_pairs.geom_pairs_idx[i_gp][0]
        i_grb = planner_info.self_pairs.geom_pairs_idx[i_gp][1]
        i_la = planner_info.geoms.link_idx[i_gra]
        i_lb = planner_info.geoms.link_idx[i_grb]
        la_pos = planner_state.fk.eval_links_pos[i_la, i_wk]
        la_quat = planner_state.fk.eval_links_quat[i_la, i_wk]
        lb_pos = planner_state.fk.eval_links_pos[i_lb, i_wk]
        lb_quat = planner_state.fk.eval_links_quat[i_lb, i_wk]
        center_a = la_pos + gu.qd_transform_by_quat(planner_info.geoms.bound_center_local[i_gra], la_quat)
        center_b = lb_pos + gu.qd_transform_by_quat(planner_info.geoms.bound_center_local[i_grb], lb_quat)
        if (center_a - center_b).norm() - planner_info.geoms.bound_radius[i_gra] - planner_info.geoms.bound_radius[
            i_grb
        ] < 0.0:
            pos_a = la_pos + gu.qd_transform_by_quat(planner_info.geoms.offset_pos[i_gra], la_quat)
            quat_a = gu.qd_transform_quat_by_quat(planner_info.geoms.offset_quat[i_gra], la_quat)
            pos_b = lb_pos + gu.qd_transform_by_quat(planner_info.geoms.offset_pos[i_grb], lb_quat)
            quat_b = gu.qd_transform_quat_by_quat(planner_info.geoms.offset_quat[i_grb], lb_quat)
            sd = func_convex_pair_signed_distance(
                planner_info.geoms.geoms_idx[i_gra],
                planner_info.geoms.geoms_idx[i_grb],
                i_wk,
                pos_a,
                quat_a,
                pos_b,
                quat_b,
                collider_state,
                planner_state.gjk_state,
                planner_state.mpr_state,
                dyn_info,
                rigid_info,
                gjk_info,
                mpr_info,
                support_field_info,
                rigid_config,
                collider_config,
                need_depth=True,
            )
            if sd < 0.0 and sd > -depth_max:
                planner_info.excl.exact_self_offset[i_gp, i_bound, i_b] = sd
                planner_info.excl.exact_self_anchor_pos[i_gp, i_bound, i_b] = gu.qd_inv_transform_by_trans_quat(
                    pos_a, pos_b, quat_b
                )
                planner_info.excl.exact_self_anchor_quat[i_gp, i_bound, i_b] = gu.qd_transform_quat_by_quat(
                    quat_a, gu.qd_inv_quat(quat_b)
                )

    return is_overflow


@qd.func
def func_boundary_exclusions(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
    include_goal: qd.template(),
):
    """Collect start (and optionally goal) boundary-contact exclusions for every planned environment."""
    n_bounds = qd.static(2 if include_goal else 1)

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        if not planner_state.envs_is_solved[i_b]:
            n_all_spheres = planner_info.n_spheres[None] + planner_info.attach.n_spheres[None]
            n_all_geoms = planner_info.n_geoms[None] + planner_info.attach.n_geoms[None]
            n_qs = planner_info.n_qs[None]
            planner_info.excl.n_world[i_b] = 0
            planner_info.excl.n_exact_world[i_b] = 0
            for i_s in range(n_all_spheres):
                planner_info.excl.world_range[i_s, 0, i_b] = qd.Vector([0, 0], dt=gs.qd_int)
                planner_info.excl.world_range[i_s, 1, i_b] = qd.Vector([0, 0], dt=gs.qd_int)
            for i_gr in range(n_all_geoms):
                planner_info.excl.exact_world_range[i_gr, 0, i_b] = qd.Vector([0, 0], dt=gs.qd_int)
                planner_info.excl.exact_world_range[i_gr, 1, i_b] = qd.Vector([0, 0], dt=gs.qd_int)
            for i_p in range(planner_info.self_pairs.n_sphere_pairs[None]):
                planner_info.excl.self_offset[i_p, 0, i_b] = 0.0
                planner_info.excl.self_offset[i_p, 1, i_b] = 0.0
            for i_gp in range(planner_info.self_pairs.n_geom_pairs[None]):
                planner_info.excl.exact_self_offset[i_gp, 0, i_b] = 0.0
                planner_info.excl.exact_self_offset[i_gp, 1, i_b] = 0.0

            is_overflow = gs.qd_int(0)
            for i_bound in range(n_bounds):
                for i_q in range(n_qs):
                    if i_bound == 0:
                        planner_state.fk.eval_qpos[i_q, i_b_] = planner_info.qpos_start[i_q, i_b]
                    else:
                        planner_state.fk.eval_qpos[i_q, i_b_] = planner_info.qpos_goal[i_q, i_b]
                func_planner_fk(
                    i_b_,
                    i_b_,
                    i_b,
                    planner_state.fk.eval_qpos,
                    planner_state.fk.eval_links_pos,
                    planner_state.fk.eval_links_quat,
                    planner_state.fk.eval_joints_xanchor,
                    planner_state.fk.eval_joints_xaxis,
                    dyn_state,
                    dyn_info,
                    rigid_info,
                    planner_info,
                    rigid_config,
                )
                func_place_spheres(
                    i_b_,
                    i_b,
                    planner_state.fk.eval_links_pos,
                    planner_state.fk.eval_links_quat,
                    planner_state.fk.eval_spheres_pos,
                    planner_info,
                )
                contact_band = qd.math.inf if i_bound == 0 else planner_info.excl_contact_band[None]
                depth_max = qd.math.inf if i_bound == 0 else planner_info.excl_depth_max[None]
                is_overflow = is_overflow | func_merge_boundary_exclusions(
                    i_b_,
                    i_b,
                    i_bound,
                    contact_band,
                    depth_max,
                    collider_state,
                    planner_world,
                    planner_state,
                    dyn_info,
                    rigid_info,
                    gjk_info,
                    mpr_info,
                    support_field_info,
                    sdf_info,
                    planner_info,
                    rigid_config,
                    collider_config,
                    planner_config,
                )
            if is_overflow != 0:
                planner_state.errno[i_b] = planner_state.errno[i_b] | int(RIGID_ERROR_CODE.OVERFLOW_PLANNER_EXCLUSIONS)


# ======================================================================================================================
# =============================== Continuous-time swept certification (Conservative Advancement) =======================
# ======================================================================================================================


@qd.func
def func_certify_interval_traj(
    i_c: int,
    i_w: int,
    i_wk: int,
    i_b: int,
    margin: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Certify one continuous linear segment between consecutive trajectory knots.

    Uses Lipschitz conservative advancement from per-degree of freedom (DOF) workspace reach bounds: each collision-free
    sample certifies an interval around it with zero gap, falling back to a minimum step floor near grazing contacts.
    """
    n_qs = planner_info.n_qs[None]
    min_step = planner_info.sweep_min_step[None]
    reach = gs.qd_float(0.0)
    for i_q in range(n_qs):
        dq = qd.abs(planner_state.traj.qpos[i_q, i_c, i_w + 1] - planner_state.traj.qpos[i_q, i_c, i_w])
        planner_state.fk.eval_qpos[i_q, i_wk] = dq
        reach = reach + planner_info.dofs_reach[i_q] * dq
    func_compute_link_travel(i_wk, i_b, planner_state, dyn_info, planner_info, rigid_config)

    min_sd = gs.qd_float(qd.math.inf)
    is_free = True
    if reach <= 1e-9:
        for i_q in range(n_qs):
            planner_state.fk.eval_qpos[i_q, i_wk] = planner_state.traj.qpos[i_q, i_c, i_w]
        _, sd = func_eval_exact_clearance(
            i_wk,
            i_b,
            margin,
            0.0,
            dyn_state,
            collider_state,
            planner_world,
            planner_state,
            dyn_info,
            rigid_info,
            gjk_info,
            mpr_info,
            support_field_info,
            sdf_info,
            planner_info,
            rigid_config,
            collider_config,
            planner_config,
            check_static=True,
            need_depth=False,
        )
        min_sd = sd
        is_free = sd >= 0.0
    else:
        dt_floor = min_step / reach
        t = gs.qd_float(0.0)
        is_done = False
        check_static = True
        while is_free and not is_done:
            for i_q in range(n_qs):
                q0 = planner_state.traj.qpos[i_q, i_c, i_w]
                q1 = planner_state.traj.qpos[i_q, i_c, i_w + 1]
                planner_state.fk.eval_qpos[i_q, i_wk] = q0 + t * (q1 - q0)
            dt_rem = 1.0 - t
            dt_adv, sd = func_eval_exact_clearance(
                i_wk,
                i_b,
                margin,
                dt_rem,
                dyn_state,
                collider_state,
                planner_world,
                planner_state,
                dyn_info,
                rigid_info,
                gjk_info,
                mpr_info,
                support_field_info,
                sdf_info,
                planner_info,
                rigid_config,
                collider_config,
                planner_config,
                check_static,
                need_depth=False,
            )
            check_static = False
            min_sd = qd.min(min_sd, sd)
            if sd < 0.0:
                is_free = False
            elif dt_adv >= dt_rem:
                is_done = True
            else:
                t = t + qd.max(dt_adv, dt_floor)
                if t >= 1.0 - 1e-7:
                    is_done = True
    return is_free, min_sd


@qd.func
def func_validate(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Certify every candidate trajectory cooperatively across the lanes of a thread block.

    Each lane certifies its stride of knot segments with continuous-time Lipschitz conservative advancement, joint-limit
    checks, and boundary-reaching checks, combining lane verdicts through subgroup reductions.
    """
    BLOCK_DIM = qd.static(planner_config.block_dim)
    LOG2_BLOCK_DIM = qd.static(planner_config.log2_block_dim)
    n_knots = planner_state.traj.qpos.shape[2]
    n_qs = planner_state.traj.qpos.shape[0]
    n_seeds = planner_state.traj.cost.shape[0] // planner_state.envs_is_solved.shape[0]
    n_segs = n_knots - 1
    n_cand = envs_idx.shape[0] * n_seeds

    qd.loop_config(serialize=qd.static(planner_config.serialize), block_dim=BLOCK_DIM)
    for i_c, tid in qd.ndrange(n_cand, BLOCK_DIM):
        i_b = envs_idx[i_c // n_seeds]
        if not planner_state.envs_is_solved[i_b]:
            margin = planner_info.safety_margin[None]
            i_wk = i_c * BLOCK_DIM + tid
            flags = gs.qd_int(0)
            min_sd = gs.qd_float(qd.math.inf)

            # Joint-limit check on knots owned by this lane
            n_knot_chunks = (n_knots + BLOCK_DIM - 1) // BLOCK_DIM
            for i_chunk_ in range(n_knot_chunks):
                i_w = i_chunk_ * BLOCK_DIM + tid
                if i_w < n_knots:
                    for i_q in range(n_qs):
                        q = planner_state.traj.qpos[i_q, i_c, i_w]
                        if func_is_dof_out_of_limit(i_q, i_b, q, dyn_info, planner_info, rigid_config):
                            flags = flags | int(PLANNER_FLAG.JOINT_LIMIT)

            # Continuous-time swept collision certification on segments owned by this lane
            if qd.static(not planner_config.ignore_collision):
                n_seg_chunks = (n_segs + BLOCK_DIM - 1) // BLOCK_DIM
                for i_chunk_ in range(n_seg_chunks):
                    i_seg = i_chunk_ * BLOCK_DIM + tid
                    is_check = i_seg < n_segs
                    if qd.static(BLOCK_DIM == 1):
                        is_check = is_check and (flags & int(PLANNER_FLAG.COLLISION)) == 0
                    if is_check:
                        is_free, sd_seg = func_certify_interval_traj(
                            i_c,
                            i_seg,
                            i_wk,
                            i_b,
                            margin,
                            dyn_state,
                            collider_state,
                            planner_world,
                            planner_state,
                            dyn_info,
                            rigid_info,
                            gjk_info,
                            mpr_info,
                            support_field_info,
                            sdf_info,
                            planner_info,
                            rigid_config,
                            collider_config,
                            planner_config,
                        )
                        min_sd = qd.min(min_sd, sd_seg)
                        if not is_free:
                            flags = flags | int(PLANNER_FLAG.COLLISION)

            # Combine verdicts across lanes
            if qd.static(BLOCK_DIM > 1):
                min_sd = su.qd_block_min(min_sd)
                has_col = su.qd_block_any((flags & int(PLANNER_FLAG.COLLISION)) != 0, LOG2_BLOCK_DIM)
                has_lim = su.qd_block_any((flags & int(PLANNER_FLAG.JOINT_LIMIT)) != 0, LOG2_BLOCK_DIM)
                flags = gs.qd_int(0)
                if has_col:
                    flags = flags | int(PLANNER_FLAG.COLLISION)
                if has_lim:
                    flags = flags | int(PLANNER_FLAG.JOINT_LIMIT)

            # Boundary checks and result write on lane 0
            if tid == 0:
                for i_q in range(n_qs):
                    if qd.abs(planner_state.traj.qpos[i_q, i_c, 0] - planner_info.qpos_start[i_q, i_b]) > 1e-4:
                        flags = flags | int(PLANNER_FLAG.GOAL_TOL)
                if planner_info.has_pose_goal[None]:
                    for i_q in range(n_qs):
                        planner_state.fk.eval_qpos[i_q, i_wk] = planner_state.traj.qpos[i_q, i_c, n_knots - 1]
                    func_planner_fk(
                        i_wk,
                        i_wk,
                        i_b,
                        planner_state.fk.eval_qpos,
                        planner_state.fk.eval_links_pos,
                        planner_state.fk.eval_links_quat,
                        planner_state.fk.eval_joints_xanchor,
                        planner_state.fk.eval_joints_xaxis,
                        dyn_state,
                        dyn_info,
                        rigid_info,
                        planner_info,
                        rigid_config,
                    )
                    i_l = planner_info.goal_link_idx[None] - planner_info.link_start[None]
                    err_pos = planner_state.fk.eval_links_pos[i_l, i_wk] - planner_info.goal_pos[i_b]
                    quat_rel = gu.qd_transform_quat_by_quat(
                        planner_state.fk.eval_links_quat[i_l, i_wk], gu.qd_inv_quat(planner_info.goal_quat[i_b])
                    )
                    err_rot = gu.qd_quat_to_rotvec(quat_rel)
                    if (
                        err_pos.norm() > planner_info.goal_tol_pos[None]
                        or err_rot.norm() > planner_info.goal_tol_rot[None]
                    ):
                        flags = flags | int(PLANNER_FLAG.GOAL_TOL)
                else:
                    for i_q in range(n_qs):
                        if (
                            qd.abs(planner_state.traj.qpos[i_q, i_c, n_knots - 1] - planner_info.qpos_goal[i_q, i_b])
                            > 1e-4
                        ):
                            flags = flags | int(PLANNER_FLAG.GOAL_TOL)
                planner_state.cands_valid_flags[i_c] = flags
                planner_state.cands_min_clearance[i_c] = min_sd


# ======================================================================================================================
# =============================== Cartesian goal resolution (in-register 6x6 Cholesky IK) ==============================
# ======================================================================================================================


@qd.func
def func_halton(i_draw: int, base: int):
    """Compute the low-discrepancy radical-inverse Halton sample in [0, 1) for a draw index and prime base."""
    digit = i_draw
    inv_base = gs.qd_float(1.0) / qd.cast(base, gs.qd_float)
    scale = inv_base
    sample = gs.qd_float(0.0)
    while digit > 0:
        sample = sample + scale * qd.cast(digit % base, gs.qd_float)
        digit = digit // base
        scale = scale * inv_base
    return sample


@qd.func
def func_solve_dls_step_6x6(
    i_wk: int,
    i_b: int,
    ee_pos: qd.types.vector(3),
    err_pos: qd.types.vector(3),
    err_rot: qd.types.vector(3),
    damping_sq: float,
    max_step: float,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Apply one damped least squares (DLS) inverse kinematics (IK) step via in-register 6x6 Cholesky factorization.

    Assembles J J^T + damping^2 I directly along the kinematic chain from the goal link to the root without materializing
    the Jacobian or any global scratch matrix, solves for y = (J J^T + damping^2 I)^-1 e, and updates eval_qpos.
    """
    i_j_start = planner_info.joint_start[None]
    i_q_start = planner_info.q_start[None]
    i_l_goal = planner_info.goal_link_idx[None]

    A = qd.Matrix.zero(gs.qd_float, 6, 6)
    for i in qd.static(range(6)):
        A[i, i] = damping_sq

    # Pass 1: accumulate J J^T along the chain from goal link to root
    i_l = i_l_goal
    while i_l != -1:
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            if joint_type == gs.JOINT_TYPE.REVOLUTE or joint_type == gs.JOINT_TYPE.PRISMATIC:
                i_q = dyn_info.joints.q_start[I_j] - i_q_start
                if not planner_info.dofs_is_locked[i_q, i_b]:
                    i_j_loc = i_j - i_j_start
                    axis = planner_state.fk.eval_joints_xaxis[i_j_loc, i_wk]
                    col = qd.Vector.zero(gs.qd_float, 6)
                    if joint_type == gs.JOINT_TYPE.REVOLUTE:
                        trans = axis.cross(ee_pos - planner_state.fk.eval_joints_xanchor[i_j_loc, i_wk])
                        for i in qd.static(range(3)):
                            col[i] = trans[i]
                            col[i + 3] = axis[i]
                    else:
                        for i in qd.static(range(3)):
                            col[i] = axis[i]
                    for i in qd.static(range(6)):
                        for j in qd.static(range(i + 1)):
                            A[i, j] = A[i, j] + col[i] * col[j]
        i_l = dyn_info.links.parent_idx[I_l]

    # In-place lower Cholesky L L^T = A in registers
    L = qd.Matrix.zero(gs.qd_float, 6, 6)
    for i in qd.static(range(6)):
        for j in qd.static(range(i + 1)):
            acc = A[i, j]
            for k in qd.static(range(j)):
                acc = acc - L[i, k] * L[j, k]
            if i == j:
                L[i, i] = qd.sqrt(qd.max(acc, damping_sq))
            else:
                L[i, j] = acc / L[j, j]

    # Forward then backward substitution: L L^T y = err
    y = qd.Vector([err_pos[0], err_pos[1], err_pos[2], err_rot[0], err_rot[1], err_rot[2]], dt=gs.qd_float)
    for i in qd.static(range(6)):
        acc = y[i]
        for k in qd.static(range(i)):
            acc = acc - L[i, k] * y[k]
        y[i] = acc / L[i, i]
    for i in qd.static(range(5, -1, -1)):
        acc = y[i]
        for k in qd.static(range(i + 1, 6)):
            acc = acc - L[k, i] * y[k]
        y[i] = acc / L[i, i]

    # Pass 2: dq = J^T y along the same chain, clamped to step and joint limits
    i_l = i_l_goal
    while i_l != -1:
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        for i_j in range(dyn_info.links.joint_start[I_l], dyn_info.links.joint_end[I_l]):
            I_j = [i_j, i_b] if qd.static(rigid_config.batch_joints_info) else i_j
            joint_type = dyn_info.joints.type[I_j]
            if joint_type == gs.JOINT_TYPE.REVOLUTE or joint_type == gs.JOINT_TYPE.PRISMATIC:
                i_q = dyn_info.joints.q_start[I_j] - i_q_start
                if not planner_info.dofs_is_locked[i_q, i_b]:
                    i_j_loc = i_j - i_j_start
                    axis = planner_state.fk.eval_joints_xaxis[i_j_loc, i_wk]
                    dq = gs.qd_float(0.0)
                    if joint_type == gs.JOINT_TYPE.REVOLUTE:
                        trans = axis.cross(ee_pos - planner_state.fk.eval_joints_xanchor[i_j_loc, i_wk])
                        for i in qd.static(range(3)):
                            dq = dq + trans[i] * y[i] + axis[i] * y[i + 3]
                    else:
                        for i in qd.static(range(3)):
                            dq = dq + axis[i] * y[i]
                    lim = func_dof_limit(i_q, i_b, dyn_info, planner_info, rigid_config)
                    planner_state.fk.eval_qpos[i_q, i_wk] = qd.math.clamp(
                        planner_state.fk.eval_qpos[i_q, i_wk] + qd.math.clamp(dq, -max_step, max_step),
                        lim[0],
                        lim[1],
                    )
        i_l = dyn_info.links.parent_idx[I_l]


@qd.func
def func_resolve_goal(
    envs_idx: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_world: PlannerWorldState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    sdf_info: SDFInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    planner_config: qd.template(),
):
    """Resolve the Cartesian goal of every unsolved env via Halton-restarted damped least squares (DLS) inverse kinematics (IK).

    Each restart converges independently using register-resident 6x6 Cholesky steps and is certified at exact geometry.
    Each env adopts the closest-to-start acceptable restart, preferring collision-free branches over contact-rich ones,
    and explores alternative IK branches on retry attempts.
    """
    HALTON_BASES = qd.static((2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37))
    N_HALTON = qd.static(len(HALTON_BASES))
    n_envs = envs_idx.shape[0]
    n_qs = planner_state.traj.qpos.shape[0]
    n_goal_cols = planner_state.goal_flags.shape[0]
    n_total_envs = planner_state.envs_is_solved.shape[0]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(n_envs):
        i_b = envs_idx[i_b_]
        planner_state.envs_goal_resolve_score[i_b] = 1e30

    qd.loop_config(serialize=qd.static(planner_config.serialize))
    for i_col in range(n_envs * (n_goal_cols // n_total_envs)):
        n_restarts = n_goal_cols // n_total_envs
        i_b_ = i_col // n_restarts
        i_r = i_col % n_restarts
        i_b = envs_idx[i_b_]
        is_reconsider = planner_state.pass_idx[None] >= 2
        planner_state.goal_flags[i_col] = -1
        if not planner_state.envs_is_solved[i_b] and (is_reconsider or not planner_state.envs_is_goal_free[i_b]):
            i_l_goal_loc = planner_info.goal_link_idx[None] - planner_info.link_start[None]
            margin = planner_info.safety_margin[None]
            damping_sq = planner_info.goal_ik_damping[None] ** 2
            max_step = planner_info.goal_ik_max_step[None]
            pos_tol_ik = planner_info.goal_ik_pos_tol[None]
            rot_tol_ik = planner_info.goal_ik_rot_tol[None]
            n_ik_iters = planner_info.goal_ik_iters[None]
            i_draw = planner_state.pass_idx[None] * n_restarts + i_r
            for i_q in range(n_qs):
                q = planner_info.qpos_start[i_q, i_b]
                if i_draw > 0 and not planner_info.dofs_is_locked[i_q, i_b]:
                    base = gs.qd_int(2)
                    for i_base in qd.static(range(N_HALTON)):
                        if i_q % N_HALTON == i_base:
                            base = qd.static(HALTON_BASES[i_base])
                    sample = func_halton(i_draw, base)
                    q = func_sample_dof_in_limit(i_q, i_b, sample, dyn_info, planner_info, rigid_config)
                planner_state.fk.eval_qpos[i_q, i_col] = q

            for _ in range(n_ik_iters):
                func_planner_fk(
                    i_col,
                    i_col,
                    i_b,
                    planner_state.fk.eval_qpos,
                    planner_state.fk.eval_links_pos,
                    planner_state.fk.eval_links_quat,
                    planner_state.fk.eval_joints_xanchor,
                    planner_state.fk.eval_joints_xaxis,
                    dyn_state,
                    dyn_info,
                    rigid_info,
                    planner_info,
                    rigid_config,
                )
                ee_pos = planner_state.fk.eval_links_pos[i_l_goal_loc, i_col]
                ee_quat = planner_state.fk.eval_links_quat[i_l_goal_loc, i_col]
                err_pos = planner_info.goal_pos[i_b] - ee_pos
                err_rot = gu.qd_quat_to_rotvec(
                    gu.qd_transform_quat_by_quat(gu.qd_inv_quat(ee_quat), planner_info.goal_quat[i_b])
                )
                if err_pos.norm() <= pos_tol_ik and err_rot.norm() <= rot_tol_ik:
                    break
                func_solve_dls_step_6x6(
                    i_col,
                    i_b,
                    ee_pos,
                    err_pos,
                    err_rot,
                    damping_sq,
                    max_step,
                    planner_state,
                    dyn_info,
                    planner_info,
                    rigid_config,
                )

            # Final FK, pose tolerance, and joint-limit checks before exact collision certification
            func_planner_fk(
                i_col,
                i_col,
                i_b,
                planner_state.fk.eval_qpos,
                planner_state.fk.eval_links_pos,
                planner_state.fk.eval_links_quat,
                planner_state.fk.eval_joints_xanchor,
                planner_state.fk.eval_joints_xaxis,
                dyn_state,
                dyn_info,
                rigid_info,
                planner_info,
                rigid_config,
            )
            flags = gs.qd_int(0)
            for i_q in range(n_qs):
                q = planner_state.fk.eval_qpos[i_q, i_col]
                planner_state.goal_qpos[i_q, i_col] = q
                if func_is_dof_out_of_limit(i_q, i_b, q, dyn_info, planner_info, rigid_config):
                    flags = flags | int(PLANNER_FLAG.JOINT_LIMIT)

            err_pos_cert = planner_state.fk.eval_links_pos[i_l_goal_loc, i_col] - planner_info.goal_pos[i_b]
            quat_rel_cert = gu.qd_transform_quat_by_quat(
                planner_state.fk.eval_links_quat[i_l_goal_loc, i_col], gu.qd_inv_quat(planner_info.goal_quat[i_b])
            )
            err_rot_cert = gu.qd_quat_to_rotvec(quat_rel_cert)
            if (
                err_pos_cert.norm() > planner_info.goal_tol_pos[None]
                or err_rot_cert.norm() > planner_info.goal_tol_rot[None]
            ):
                flags = flags | int(PLANNER_FLAG.GOAL_TOL)

            sd = gs.qd_float(0.0)
            if qd.static(not planner_config.ignore_collision):
                if flags == 0:
                    _, sd = func_exact_clearance(
                        i_col,
                        i_b,
                        margin,
                        0.0,
                        planner_state.fk.eval_links_pos,
                        planner_state.fk.eval_links_quat,
                        planner_state.fk.eval_link_travel,
                        collider_state,
                        planner_state.gjk_state,
                        planner_state.mpr_state,
                        planner_world,
                        dyn_info,
                        rigid_info,
                        gjk_info,
                        mpr_info,
                        support_field_info,
                        sdf_info,
                        planner_info,
                        rigid_config,
                        collider_config,
                        planner_config,
                        check_static=True,
                        need_depth=True,
                    )
                    if sd < 0.0:
                        flags = flags | int(PLANNER_FLAG.COLLISION)
            planner_state.goal_flags[i_col] = flags
            planner_state.goal_clearance[i_col] = sd

    # Adopt closest-to-start acceptable branch per environment (diversifying away from prior failed branch on retry)
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(n_envs):
        n_restarts = n_goal_cols // n_total_envs
        i_b = envs_idx[i_b_]
        is_reconsider = planner_state.pass_idx[None] >= 2
        if not planner_state.envs_is_solved[i_b] and (is_reconsider or not planner_state.envs_is_goal_free[i_b]):
            margin = planner_info.safety_margin[None]
            i_best = gs.qd_int(-1)
            best_score = gs.qd_float(1e30)
            for i_r in range(n_restarts):
                i_col = i_b_ * n_restarts + i_r
                flags = planner_state.goal_flags[i_col]
                is_ok = (
                    flags >= 0
                    and (flags & int(PLANNER_FLAG.GOAL_TOL)) == 0
                    and (flags & int(PLANNER_FLAG.JOINT_LIMIT)) == 0
                )
                if qd.static(not planner_config.ignore_collision):
                    if is_ok:
                        is_ok = planner_state.goal_clearance[i_col] + margin > -planner_info.goal_real_pen_max[None]
                if is_ok:
                    dist = gs.qd_float(0.0)
                    dist_prev = gs.qd_float(0.0)
                    for i_q in range(n_qs):
                        q_cand = planner_state.goal_qpos[i_q, i_col]
                        dist = dist + qd.abs(q_cand - planner_info.qpos_start[i_q, i_b])
                        dist_prev = dist_prev + qd.abs(q_cand - planner_info.qpos_goal[i_q, i_b])
                    if is_reconsider and dist_prev < 0.25:
                        dist = dist + 1e3
                    if qd.static(not planner_config.ignore_collision):
                        if (flags & int(PLANNER_FLAG.COLLISION)) != 0:
                            dist = dist + 1e6
                    if dist < best_score:
                        best_score = dist
                        i_best = i_col
            if i_best != -1 and best_score < planner_state.envs_goal_resolve_score[i_b]:
                planner_state.envs_goal_resolve_score[i_b] = best_score
                if best_score < 1e6:
                    planner_state.envs_is_goal_free[i_b] = True
                for i_q in range(n_qs):
                    planner_info.qpos_goal[i_q, i_b] = planner_state.goal_qpos[i_q, i_best]


@qd.kernel(fastcache=True)
def kernel_eval_em_arc(
    envs_idx: qd.types.ndarray(),
    knots_qpos: qd.types.ndarray(),
    seg_arc: qd.types.ndarray(),
    dyn_state: DynState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
):
    """Compute per-segment rigid-body earth-mover transport distances along planned knot trajectories."""
    n_knots = knots_qpos.shape[1]
    n_qs = knots_qpos.shape[2]

    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        n_links = planner_info.n_links[None]
        total_mass = gs.qd_float(0.0)
        for i_l in range(n_links):
            total_mass = total_mass + planner_info.links_mass[i_l]
        inv_mass = gs.qd_float(1.0) / qd.max(total_mass, rigid_info.EPS[None])

        for i_w in range(n_knots):
            i_wk = 2 * i_b_ + (i_w % 2)
            i_wk_prev = 2 * i_b_ + (1 - (i_w % 2))
            for i_q in range(n_qs):
                planner_state.fk.eval_qpos[i_q, i_wk] = knots_qpos[i_b_, i_w, i_q]
            func_planner_fk(
                i_wk,
                i_wk,
                i_b,
                planner_state.fk.eval_qpos,
                planner_state.fk.eval_links_pos,
                planner_state.fk.eval_links_quat,
                planner_state.fk.eval_joints_xanchor,
                planner_state.fk.eval_joints_xaxis,
                dyn_state,
                dyn_info,
                rigid_info,
                planner_info,
                rigid_config,
            )
            if i_w > 0:
                energy_sq = gs.qd_float(0.0)
                for i_l in range(n_links):
                    link_mass = planner_info.links_mass[i_l]
                    if link_mass > 0.0:
                        pos_delta = (
                            planner_state.fk.eval_links_pos[i_l, i_wk] - planner_state.fk.eval_links_pos[i_l, i_wk_prev]
                        )
                        quat_rel = gu.qd_transform_quat_by_quat(
                            planner_state.fk.eval_links_quat[i_l, i_wk],
                            gu.qd_inv_quat(planner_state.fk.eval_links_quat[i_l, i_wk_prev]),
                        )
                        rot_delta = gu.qd_quat_to_rotvec(quat_rel)
                        energy_sq = energy_sq + link_mass * (
                            pos_delta.norm_sqr() + planner_info.links_gyration_sq[i_l] * rot_delta.norm_sqr()
                        )
                seg_arc[i_b_, i_w - 1] = qd.sqrt(energy_sq * inv_mass)


@qd.kernel(fastcache=True)
def kernel_detect_held_contacts(
    envs_idx: qd.types.ndarray(),
    held_geoms_idx: qd.types.ndarray(),
    held_entity_idx: qd.types.ndarray(),
    contact_tol: float,
    link_min_sd: qd.types.ndarray(),
    link_normal: qd.types.ndarray(),
    dyn_state: DynState,
    collider_state: ColliderState,
    planner_state: PlannerState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    planner_info: PlannerEntityInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """Compute exact minimum signed distance and contact normal between robot links and candidate held geoms."""
    qd.loop_config(serialize=qd.static(rigid_config.para_level < gs.PARA_LEVEL.PARTIAL))
    for i_b_ in range(envs_idx.shape[0]):
        i_b = envs_idx[i_b_]
        i_l_start = planner_info.link_start[None]
        n_links = planner_info.n_links[None]
        EPS = rigid_info.EPS[None]
        col_eps = gjk_info.COLLISION_EPS[None]

        for i_hg in range(held_geoms_idx.shape[0]):
            i_g_held = held_geoms_idx[i_hg]
            i_h = held_entity_idx[i_hg]
            h_pos = dyn_state.geoms.pos[i_g_held, i_b]
            h_quat = dyn_state.geoms.quat[i_g_held, i_b]

            aabb_min = gu.qd_transform_by_trans_quat(rigid_info.geoms_AABB0[i_g_held, 0], h_pos, h_quat)
            aabb_max = aabb_min
            for i_corner in range(1, 8):
                corner = gu.qd_transform_by_trans_quat(rigid_info.geoms_AABB0[i_g_held, i_corner], h_pos, h_quat)
                aabb_min = qd.min(aabb_min, corner)
                aabb_max = qd.max(aabb_max, corner)

            for i_l in range(n_links):
                i_l_glob = i_l + i_l_start
                I_l = [i_l_glob, i_b] if qd.static(rigid_config.batch_links_info) else i_l_glob
                i_gr_start = planner_info.geoms.links_start[i_l]
                i_gr_end = planner_info.geoms.links_start[i_l + 1]
                if not dyn_info.links.is_fixed[I_l] and i_gr_start < i_gr_end:
                    l_pos = dyn_state.links.pos[i_l_glob, i_b]
                    l_quat = dyn_state.links.quat[i_l_glob, i_b]
                    center_l = l_pos + gu.qd_transform_by_quat(
                        planner_info.spheres.links_bound_center_local[i_l], l_quat
                    )
                    r_l = planner_info.spheres.links_bound_radius[i_l]
                    delta_l = qd.max(qd.max(aabb_min - center_l, center_l - aabb_max), 0.0)
                    if delta_l.norm() - r_l < contact_tol:
                        for i_gr in range(i_gr_start, i_gr_end):
                            center_g = l_pos + gu.qd_transform_by_quat(
                                planner_info.geoms.bound_center_local[i_gr], l_quat
                            )
                            r_g = planner_info.geoms.bound_radius[i_gr]
                            delta_g = qd.max(qd.max(aabb_min - center_g, center_g - aabb_max), 0.0)
                            if delta_g.norm() - r_g < contact_tol:
                                i_g_robot = planner_info.geoms.geoms_idx[i_gr]
                                g_pos = dyn_state.geoms.pos[i_g_robot, i_b]
                                g_quat = dyn_state.geoms.quat[i_g_robot, i_b]

                                planner_state.gjk_state.support_mesh_prev_vertex_idx[0, i_b_] = -1
                                planner_state.gjk_state.support_mesh_prev_vertex_idx[1, i_b_] = -1
                                is_swept_a = func_is_sphere_swept_geom(i_g_robot, dyn_info)
                                is_swept_b = func_is_sphere_swept_geom(i_g_held, dyn_info)
                                shrink_sphere = is_swept_a or is_swept_b
                                dist = func_gjk(
                                    i_g_robot,
                                    i_g_held,
                                    i_b_,
                                    g_pos,
                                    g_quat,
                                    h_pos,
                                    h_quat,
                                    collider_state,
                                    planner_state.gjk_state,
                                    dyn_info,
                                    gjk_info,
                                    support_field_info,
                                    rigid_config,
                                    collider_config,
                                    overlap_only=False,
                                    compute_distance=True,
                                    shrink_sphere=shrink_sphere,
                                )
                                sd = gs.qd_float(qd.math.inf)
                                normal = qd.Vector.zero(gs.qd_float, 3)
                                has_normal = False
                                if dist > col_eps:
                                    sd = dist
                                    if shrink_sphere:
                                        if is_swept_a:
                                            sd = sd - dyn_info.geoms.data[i_g_robot][0]
                                        if is_swept_b:
                                            sd = sd - dyn_info.geoms.data[i_g_held][0]
                                    if sd < contact_tol:
                                        diff = (
                                            planner_state.gjk_state.witness.point_b[0, i_b_]
                                            - planner_state.gjk_state.witness.point_a[0, i_b_]
                                        )
                                        diff_norm = diff.norm()
                                        if diff_norm > EPS:
                                            normal = diff / diff_norm
                                            has_normal = True
                                else:
                                    is_col, mpr_normal, penetration, contact_pos = func_mpr_contact(
                                        i_g_robot,
                                        i_g_held,
                                        i_b_,
                                        qd.Vector.zero(gs.qd_float, 3),
                                        g_pos,
                                        g_quat,
                                        h_pos,
                                        h_quat,
                                        collider_state,
                                        planner_state.mpr_state,
                                        dyn_info,
                                        rigid_info,
                                        mpr_info,
                                        support_field_info,
                                        rigid_config,
                                        collider_config,
                                    )
                                    if is_col:
                                        # For elongated shapes grasped near one end, center-to-center MPR shoots its
                                        # ray along the long axis instead of the shallow contact face. Re-centering
                                        # either geom toward the overlap point aligns the ray with the true face normal
                                        # and yields a strictly smaller penetration depth.
                                        best_pen = penetration
                                        best_nx, best_ny, best_nz = mpr_normal[0], mpr_normal[1], mpr_normal[2]
                                        center_a = gu.qd_transform_by_trans_quat(
                                            dyn_info.geoms.center[i_g_robot], g_pos, g_quat
                                        )
                                        center_b = gu.qd_transform_by_trans_quat(
                                            dyn_info.geoms.center[i_g_held], h_pos, h_quat
                                        )
                                        is_col_b, n_b, pen_b, _pos_b = func_mpr_contact_from_centers(
                                            i_g_robot,
                                            i_g_held,
                                            i_b_,
                                            center_a,
                                            0.98 * contact_pos + 0.02 * center_b,
                                            g_pos,
                                            g_quat,
                                            h_pos,
                                            h_quat,
                                            collider_state,
                                            planner_state.mpr_state,
                                            dyn_info,
                                            rigid_info,
                                            mpr_info,
                                            support_field_info,
                                            rigid_config,
                                            collider_config,
                                        )
                                        if is_col_b and pen_b < best_pen:
                                            best_pen = pen_b
                                            best_nx, best_ny, best_nz = n_b[0], n_b[1], n_b[2]
                                        is_col_a, n_a, pen_a, _pos_a = func_mpr_contact_from_centers(
                                            i_g_robot,
                                            i_g_held,
                                            i_b_,
                                            0.98 * contact_pos + 0.02 * center_a,
                                            center_b,
                                            g_pos,
                                            g_quat,
                                            h_pos,
                                            h_quat,
                                            collider_state,
                                            planner_state.mpr_state,
                                            dyn_info,
                                            rigid_info,
                                            mpr_info,
                                            support_field_info,
                                            rigid_config,
                                            collider_config,
                                        )
                                        if is_col_a and pen_a < best_pen:
                                            best_pen = pen_a
                                            best_nx, best_ny, best_nz = n_a[0], n_a[1], n_a[2]
                                        sd = -best_pen
                                        best_normal = gs.qd_vec3(best_nx, best_ny, best_nz)
                                        n_norm = best_normal.norm()
                                        if n_norm > EPS:
                                            # MPR normal points from geom B to geom A; negate to point robot -> held
                                            normal = -best_normal / n_norm
                                            has_normal = True
                                    else:
                                        # Exact kissing contact (dist <= col_eps, zero penetration): nudge geom A along
                                        # (h_pos - g_pos) across the separating hyperplane so MPR recovers the exact
                                        # surface normal for any convex shape.
                                        sd = gs.qd_float(0.0)
                                        diff = h_pos - g_pos
                                        diff_norm = diff.norm()
                                        if diff_norm > EPS:
                                            nudge_pos = g_pos + (1e-4 / diff_norm) * diff
                                            is_col_nudge, nudge_normal, _pen_nudge, _pos_nudge = func_mpr_contact(
                                                i_g_robot,
                                                i_g_held,
                                                i_b_,
                                                qd.Vector.zero(gs.qd_float, 3),
                                                nudge_pos,
                                                g_quat,
                                                h_pos,
                                                h_quat,
                                                collider_state,
                                                planner_state.mpr_state,
                                                dyn_info,
                                                rigid_info,
                                                mpr_info,
                                                support_field_info,
                                                rigid_config,
                                                collider_config,
                                            )
                                            if is_col_nudge:
                                                n_norm = nudge_normal.norm()
                                                if n_norm > EPS:
                                                    normal = -nudge_normal / n_norm
                                                    has_normal = True
                                            if not has_normal:
                                                normal = diff / diff_norm
                                                has_normal = True
                                if has_normal and sd < contact_tol and sd < link_min_sd[i_b_, i_h, i_l]:
                                    link_min_sd[i_b_, i_h, i_l] = sd
                                    for i_d in qd.static(range(3)):
                                        link_normal[i_b_, i_h, i_l, i_d] = normal[i_d]
