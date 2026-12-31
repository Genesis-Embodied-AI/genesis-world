"""Non-convex rigid collision narrowphase over quadratic B-spline signed distance fields (SDF).

Curved mesh pairs scan vertices with fused transforms and run Frank-Wolfe minimization on large faces. Flat polyhedral,
coarse-grid, and smooth-primitive pairs traverse mesh linear bounding volume hierarchies (LBVH) with exact
closest-triangle refinement and edge-edge corner tracing. Both paths reduce witnesses into 26 normal cones x 4 slots.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.sdf as sdf
import genesis.utils.simt as su
from genesis.engine.bvh import PackedInstances, func_aabb_intersects_aabb
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, GeomsInfo, RigidInfo
from genesis.utils.raycast_qd import (
    TRI_REGION,
    closest_point_on_triangle,
    closest_point_on_triangle_with_region,
    triangle_face_normal,
)
from genesis.utils.sdf import SDFInfo

from .constants import CONTACT_SLOT, MESH_REFINE_MODE, NONCONVEX_PAIR_FLAG
from .contact import (
    func_compute_geom_pair_scale,
    func_reserve_contacts,
    func_set_contact,
    func_smooth_surface_point,
)
from .data import ColliderInfo, ColliderState


@qd.func
def _func_point_aabb_dist_sq(
    pos: qd.types.vector(3), aabb_min: qd.types.vector(3), aabb_max: qd.types.vector(3)
) -> float:
    offset = qd.max(aabb_min - pos, 0.0) + qd.max(pos - aabb_max, 0.0)
    return offset.norm_sqr()


@qd.func
def _func_exact_mesh_sd_and_normal(
    i_gb: int,
    pos_b: qd.types.vector(3),
    radius_max: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    meshes_trees: PackedInstances,
):
    """Compute exact signed distance and outward normal to a watertight mesh using its LBVH."""
    # Depth of a 30-bit Morton LBVH plus leaf-index tie-break is bounded well below 64 levels.
    STACK_SIZE = qd.static(64)
    EPS = rigid_info.EPS[None]
    is_found = False
    sd_exact = 0.0
    normal_exact = qd.Vector.zero(gs.qd_float, 3)

    i_tree = meshes_trees.instances_tree_idx[i_gb]
    if i_tree >= 0 and collider_info.mesh_pseudonormals.geoms_refine_mode[i_gb] != int(MESH_REFINE_MODE.NONE):
        best_dist_sq = radius_max**2
        i_f_best = -1
        best_region = int(TRI_REGION.FACE)
        best_closest = qd.Vector.zero(gs.qd_float, 3)

        leaf_base = meshes_trees.instances_leaf_base[i_gb]
        leaf_offset = meshes_trees.trees_leaf_offset[i_tree]
        i_node_root = meshes_trees.trees_root_idx[i_tree]

        stack = qd.Vector.zero(gs.qd_int, STACK_SIZE)
        stack[0] = i_node_root
        n_stack = 1
        while n_stack > 0:
            n_stack -= 1
            i_node = stack[n_stack]
            node_min = meshes_trees.tree.nodes_min[0, i_node]
            node_max = meshes_trees.tree.nodes_max[0, i_node]
            if _func_point_aabb_dist_sq(pos_b, node_min, node_max) < best_dist_sq:
                i_left = meshes_trees.tree.nodes_left_idx[0, i_node]
                if i_left < 0:
                    i_leaf = meshes_trees.tree.leaves_idx[0, i_node - leaf_offset]
                    i_f = leaf_base + i_leaf
                    fv = dyn_info.faces.verts_idx[i_f]
                    v0 = dyn_info.verts.init_pos[fv[0]]
                    v1 = dyn_info.verts.init_pos[fv[1]]
                    v2 = dyn_info.verts.init_pos[fv[2]]
                    closest_tri, region = closest_point_on_triangle_with_region(pos_b, v0, v1, v2)
                    dist_sq = (pos_b - closest_tri).norm_sqr()
                    if dist_sq < best_dist_sq:
                        best_dist_sq = dist_sq
                        i_f_best = i_f
                        best_region = region
                        best_closest = closest_tri
                else:
                    i_right = meshes_trees.tree.nodes_right_idx[0, i_node]
                    dist_sq_left = _func_point_aabb_dist_sq(
                        pos_b, meshes_trees.tree.nodes_min[0, i_left], meshes_trees.tree.nodes_max[0, i_left]
                    )
                    dist_sq_right = _func_point_aabb_dist_sq(
                        pos_b, meshes_trees.tree.nodes_min[0, i_right], meshes_trees.tree.nodes_max[0, i_right]
                    )
                    # Push the farther child first so the closer child pops first and shrinks best_dist_sq early
                    if dist_sq_left < dist_sq_right:
                        if dist_sq_right < best_dist_sq and n_stack < STACK_SIZE:
                            stack[n_stack] = i_right
                            n_stack += 1
                        if dist_sq_left < best_dist_sq and n_stack < STACK_SIZE:
                            stack[n_stack] = i_left
                            n_stack += 1
                    else:
                        if dist_sq_left < best_dist_sq and n_stack < STACK_SIZE:
                            stack[n_stack] = i_left
                            n_stack += 1
                        if dist_sq_right < best_dist_sq and n_stack < STACK_SIZE:
                            stack[n_stack] = i_right
                            n_stack += 1

        if i_f_best >= 0:
            is_found = True
            fv = dyn_info.faces.verts_idx[i_f_best]
            pn_v_offset = (
                collider_info.mesh_pseudonormals.geoms_vert_pnormal_start[i_gb] - dyn_info.geoms.vert_start[i_gb]
            )
            pn_f_offset = (
                collider_info.mesh_pseudonormals.geoms_face_pnormal_start[i_gb] - dyn_info.geoms.face_start[i_gb]
            )
            normal_pseudo = qd.Vector.zero(gs.qd_float, 3)
            if best_region == int(TRI_REGION.FACE):
                v0 = dyn_info.verts.init_pos[fv[0]]
                v1 = dyn_info.verts.init_pos[fv[1]]
                v2 = dyn_info.verts.init_pos[fv[2]]
                normal_pseudo = triangle_face_normal(v0, v1, v2, EPS)
            elif best_region <= int(TRI_REGION.V2):
                i_v_pn = fv[best_region - int(TRI_REGION.V0)] + pn_v_offset
                normal_pseudo = collider_info.mesh_pseudonormals.verts_pnormal[i_v_pn]
            else:
                i_edge = best_region - int(TRI_REGION.EDGE_01)
                normal_pseudo = collider_info.mesh_pseudonormals.edges_pnormal[i_f_best + pn_f_offset, i_edge]

            diff = pos_b - best_closest
            if best_region == int(TRI_REGION.FACE):
                # On a triangle interior the exact normal is the face normal, avoiding fp32 distance cancellation
                sd_exact = diff.dot(normal_pseudo)
                normal_exact = normal_pseudo
            else:
                dist = qd.sqrt(best_dist_sq)
                sign = 1.0 if diff.dot(normal_pseudo) >= 0.0 else -1.0
                sd_exact = sign * dist
                if dist > EPS:
                    normal_exact = (sign / dist) * diff
                else:
                    normal_exact = normal_pseudo

    return is_found, sd_exact, normal_exact


@qd.func
def _func_refine_near_surface(
    j_gb: int,
    pos_b: qd.types.vector(3),
    sd_grid: float,
    grad_grid: qd.types.vector(3),
    h_max_b: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    meshes_trees: PackedInstances,
    is_refine_b: bool,
):
    """Normalize a grid SDF gradient and refine with exact closest-triangle LBVH inside the near-surface band."""
    # Near-surface band [-1.5h, +0.5h] around the zero level set where grid-voxel rounding and concave-corner Gibbs
    # overshoots distort B-spline values. Search radius |sd| + 0.65h covers half a voxel diagonal of discretization error.
    BAND_LO_CELLS = qd.static(-1.5)
    BAND_HI_CELLS = qd.static(0.5)
    SEARCH_PAD_CELLS = qd.static(0.65)
    EPS = rigid_info.EPS[None]

    sd = sd_grid
    normal_b = qd.Vector.zero(gs.qd_float, 3)
    is_valid = False
    grad_norm = grad_grid.norm()
    if grad_norm > EPS:
        normal_b = grad_grid / grad_norm
        is_valid = True

    if is_refine_b and sd_grid < BAND_HI_CELLS * h_max_b and sd_grid > BAND_LO_CELLS * h_max_b:
        radius_max = qd.abs(sd_grid) + SEARCH_PAD_CELLS * h_max_b
        is_found, sd_exact, normal_exact = _func_exact_mesh_sd_and_normal(
            j_gb, pos_b, radius_max, dyn_info, rigid_info, collider_info, meshes_trees
        )
        if is_found:
            sd = sd_exact
            normal_b = normal_exact
            is_valid = True

    return is_valid, sd, normal_b


@qd.func
def _func_normal_to_cone_26(normal_local: qd.types.vector(3)) -> int:
    """Map a unit normal to one of 26 symmetric Voronoi cones on the unit sphere."""
    # Midpoint threshold 1 / sqrt(6) ~= 0.4082483 separates face normals (+-1,0,0), edge normals, and corner normals
    INV_SQRT6 = qd.static(0.40824829046386307)
    axis_bin = qd.select(normal_local < -INV_SQRT6, 0, qd.select(normal_local > INV_SQRT6, 2, 1))
    i_cell = axis_bin.dot(qd.Vector([9, 3, 1], dt=gs.qd_int))
    return i_cell if i_cell < 13 else i_cell - 1


@qd.func
def _func_cone_tangent_basis(i_cone: int):
    """Return a deterministic orthonormal tangent basis for a normal cone in the canonical frame."""
    i_cell = i_cone if i_cone < 13 else i_cone + 1
    axis = qd.cast((i_cell // qd.Vector([9, 3, 1], dt=gs.qd_int)) % 3 - 1, gs.qd_float)
    return gu.qd_orthogonals(axis / axis.norm())


@qd.func
def _func_is_smooth_primitive(geom_type: int) -> bool:
    return (
        geom_type == gs.GEOM_TYPE.SPHERE
        or geom_type == gs.GEOM_TYPE.ELLIPSOID
        or geom_type == gs.GEOM_TYPE.CAPSULE
        or geom_type == gs.GEOM_TYPE.CYLINDER
    )


@qd.func
def _func_map_hit_to_cone(
    pos_b: qd.types.vector(3),
    sd: float,
    normal_b: qd.types.vector(3),
    phase: qd.template(),
):
    """Map a penetrating witness to world pose, cone index, and tangent-plane coordinates."""
    penetration = -sd
    contact_b = pos_b + 0.5 * penetration * normal_b
    pos_w = gu.qd_transform_by_trans_quat(contact_b, phase.pos_jb, phase.quat_jb)
    normal_w = phase.phase_sign * gu.qd_transform_by_quat(normal_b, phase.quat_jb)
    normal_in_a = gu.qd_inv_transform_by_quat(normal_w, phase.quat_a)
    i_cone = _func_normal_to_cone_26(normal_in_a)
    pos_in_a = gu.qd_inv_transform_by_trans_quat(pos_w, phase.pos_a, phase.quat_a) - phase.center_a_local
    tangent_u, tangent_v = _func_cone_tangent_basis(i_cone)
    return qd.Struct(
        i_cone=i_cone,
        pen=penetration,
        proj_u=pos_in_a.dot(tangent_u),
        proj_v=pos_in_a.dot(tangent_v),
        pos=pos_w,
        normal=normal_w,
    )


@qd.func
def _func_fw_triangle_vs_sdf(
    j_gb: int,
    seed_hint_b: qd.types.vector(3),
    accept_margin: float,
    geom_scale: float,
    tri: qd.template(),
    geoms_info: GeomsInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    is_curved_only: qd.template(),
):
    """Minimize a geometry's signed distance over a triangle via Frank-Wolfe iterations through one SDF call site."""
    N_FW_ITERS = qd.static(8 if is_curved_only else 6)
    EPS = rigid_info.EPS[None]
    fw_tol = qd.max(1e-7 * geom_scale, EPS)
    # Test the projected center hint only when the triangle spans a significant fraction of the paired geom scale
    hint_min_radius = (0.25 if qd.static(is_curved_only) else 0.05) * geom_scale

    is_cand = False
    pos_min = tri.v0
    sd_best = gs.qd_float(1e30)
    grad_min = qd.Vector.zero(gs.qd_float, 3)
    sd_v0 = gs.qd_float(1.0)
    sd_v1 = gs.qd_float(1.0)
    sd_v2 = gs.qd_float(1.0)
    type_jb = geoms_info.type[j_gb]

    is_exact_sphere = False
    if qd.static(not is_curved_only):
        is_exact_sphere = type_jb == gs.GEOM_TYPE.SPHERE

    if is_exact_sphere:
        # Exact closest-point solve for a sphere avoids fp32 cancellation when a small sphere rests on a large face
        radius_sph = geoms_info.data[j_gb][0]
        closest_pt, region = closest_point_on_triangle_with_region(
            qd.Vector.zero(gs.qd_float, 3), tri.v0, tri.v1, tri.v2
        )
        if region == int(TRI_REGION.FACE):
            dist_plane = tri.v0.dot(tri.normal)
            pos_min = dist_plane * tri.normal
            sd_best = qd.abs(dist_plane) - radius_sph
            grad_min = -tri.normal if dist_plane <= 0.0 else tri.normal
        else:
            pos_min = closest_pt
            sd_best = closest_pt.norm() - radius_sph
            grad_min = gu.qd_normalize(closest_pt, EPS)
        if sd_best < accept_margin:
            sd_v0 = tri.v0.norm() - radius_sph
            sd_v1 = tri.v1.norm() - radius_sph
            sd_v2 = tri.v2.norm() - radius_sph
            is_cand = True
    else:
        # Symmetric centroid keeps flat-resting ties centered on the triangle (no bias toward one edge)
        tri_center = (tri.v0 + tri.v1 + tri.v2) * (1.0 / 3.0)
        tri_radius = qd.sqrt(
            qd.max(
                qd.max((tri.v0 - tri_center).norm_sqr(), (tri.v1 - tri_center).norm_sqr()),
                (tri.v2 - tri_center).norm_sqr(),
            )
        )

        # Conservative Lipschitz early reject; proxy SDF outside the grid is not 1-Lipschitz (see _func_proxy_sdf)
        is_cull_valid = True
        is_passed_fast = True
        if type_jb == gs.GEOM_TYPE.MESH or type_jb == gs.GEOM_TYPE.ELLIPSOID:
            pos_sdf_center = sdf.func_mesh_to_sdf(j_gb, tri_center, sdf_info)
            is_cull_valid = not sdf.func_is_outside_sdf_grid(j_gb, pos_sdf_center, sdf_info)
            if (
                is_cull_valid
                and sdf_info.geoms_info.sdf_tile_idx_start[j_gb] >= 0
                and sdf.func_sdf_fast_lower_bound(j_gb, pos_sdf_center, sdf_info) > (tri_radius + accept_margin)
            ):
                is_passed_fast = False

        if is_passed_fast:
            # Single-call-site state machine: state == 0 evaluates seeds (eval_grad=False) — centroid, vertices, and on
            # large faces the three edge midpoints and interior hint so a long edge bridging a narrow rim cannot miss
            # its minimum; state == 1 fetches initial gradient at best seed; state == 2 probes alpha_try; state == 3
            # probes quadratic alpha_quad (carrying grad_cand directly into the next iteration).
            n_seeds = 8 if (qd.static(is_curved_only) or tri_radius > hint_min_radius) else 4
            state = 0
            i_seed = 0
            i_iter = 0
            pos_eval = tri_center
            step_dir = qd.Vector.zero(gs.qd_float, 3)
            grad_dot_dir = 0.0
            alpha_try = 1.0
            alpha_best = 0.0
            sd_cand = gs.qd_float(1e30)
            grad_cand = qd.Vector.zero(gs.qd_float, 3)
            has_grad = False

            for _ in range(8 + 1 + 2 * N_FW_ITERS):
                is_eval_grad = state > 0
                sd_eval = 0.0
                grad_eval = qd.Vector.zero(gs.qd_float, 3)
                if qd.static(is_curved_only):
                    sd_eval, grad_eval = sdf.func_sdf_box_or_mesh_local(
                        j_gb, pos_eval, geoms_info, sdf_info, EPS, need_grad=True, eval_grad=is_eval_grad
                    )
                else:
                    sd_eval, grad_eval = sdf.func_sdf_and_grad_local(
                        j_gb, pos_eval, geoms_info, rigid_info, sdf_info, eval_grad=is_eval_grad
                    )
                if state == 0:
                    if i_seed == 0:
                        if is_cull_valid and sd_eval > tri_radius + accept_margin:
                            break
                    elif i_seed == 1:
                        sd_v0 = sd_eval
                    elif i_seed == 2:
                        sd_v1 = sd_eval
                    elif i_seed == 3:
                        sd_v2 = sd_eval
                    if sd_eval < sd_best:
                        sd_best = sd_eval
                        pos_min = pos_eval
                    i_seed = i_seed + 1
                    if i_seed < n_seeds:
                        if i_seed == 1:
                            pos_eval = tri.v0
                        elif i_seed == 2:
                            pos_eval = tri.v1
                        elif i_seed == 3:
                            pos_eval = tri.v2
                        elif i_seed == 4:
                            pos_eval = 0.5 * (tri.v0 + tri.v1)
                        elif i_seed == 5:
                            pos_eval = 0.5 * (tri.v1 + tri.v2)
                        elif i_seed == 6:
                            pos_eval = 0.5 * (tri.v2 + tri.v0)
                        else:
                            pos_eval = closest_point_on_triangle(seed_hint_b, tri.v0, tri.v1, tri.v2)
                    else:
                        state = 1
                        pos_eval = pos_min
                else:
                    is_setup_next = False
                    if state == 1:
                        sd_best = sd_eval
                        grad_min = grad_eval
                        has_grad = True
                        is_setup_next = True
                    else:
                        if sd_eval < sd_cand:
                            sd_cand = sd_eval
                            alpha_best = alpha_try
                            grad_cand = grad_eval
                        is_do_quad = False
                        if state == 2:
                            denom = 2.0 * (sd_eval - sd_best - grad_dot_dir * alpha_try)
                            if denom > EPS * geom_scale:
                                alpha_quad = qd.math.clamp(-grad_dot_dir * alpha_try**2 / denom, 0.0, 1.0)
                                if qd.abs(alpha_quad - alpha_try) > 0.05 * alpha_try:
                                    pos_eval = pos_min + alpha_quad * step_dir
                                    alpha_try = alpha_quad
                                    state = 3
                                    is_do_quad = True
                        if not is_do_quad:
                            if sd_cand < sd_best - fw_tol:
                                pos_min = pos_min + alpha_best * step_dir
                                sd_best = sd_cand
                                grad_min = grad_cand
                                i_iter = i_iter + 1
                                if i_iter < N_FW_ITERS:
                                    is_setup_next = True
                                else:
                                    break
                            else:
                                break
                    if is_setup_next:
                        dot0 = grad_min.dot(tri.v0)
                        dot1 = grad_min.dot(tri.v1)
                        dot2 = grad_min.dot(tri.v2)
                        vert_fw = tri.v0
                        if dot1 < dot0 and dot1 <= dot2:
                            vert_fw = tri.v1
                        elif dot2 < dot0:
                            vert_fw = tri.v2
                        step_dir = vert_fw - pos_min
                        grad_dot_dir = grad_min.dot(step_dir)
                        is_margin_reachable = True
                        if qd.static(is_curved_only):
                            is_margin_reachable = (sd_best - step_dir.norm()) < accept_margin
                        if grad_dot_dir >= -fw_tol or not is_margin_reachable:
                            break
                        alpha_try = 2.0 / (i_iter + 2.0)
                        if geoms_info.type[j_gb] != gs.GEOM_TYPE.PLANE:
                            # Clip the step to j_gb's local AABB exit so large triangles do not overshoot small bodies
                            aabb_min_b = rigid_info.geoms_AABB0[j_gb, 0]
                            aabb_max_b = rigid_info.geoms_AABB0[j_gb, 7]
                            aabb_far = qd.select(step_dir >= 0.0, aabb_max_b, aabb_min_b)
                            is_axis_active = qd.abs(step_dir) > EPS
                            safe_dir = qd.select(is_axis_active, step_dir, 1.0)
                            t_axis = qd.select(is_axis_active, (aabb_far - pos_min) / safe_dir, alpha_try)
                            t_exit = qd.select(t_axis > EPS, t_axis, alpha_try).min()
                            alpha_try = qd.min(alpha_try, t_exit)
                        alpha_best = 0.0
                        sd_cand = sd_best
                        grad_cand = grad_min
                        pos_eval = pos_min + alpha_try * step_dir
                        state = 2

            if has_grad and sd_best < accept_margin:
                is_cand = True

    return qd.Struct(
        is_cand=is_cand,
        pos=pos_min,
        sd=sd_best,
        grad=grad_min,
        sd_v0=sd_v0,
        sd_v1=sd_v1,
        sd_v2=sd_v2,
        is_refined=False,
        normal=qd.Vector.zero(gs.qd_float, 3),
    )


@qd.func
def _func_load_triangle(i_f: int, phase: qd.template(), dyn_info: DynInfo, rigid_info: RigidInfo):
    """Load a face of the source geometry in the local frame of the target geometry."""
    fv = dyn_info.faces.verts_idx[i_f]
    v0 = gu.qd_transform_by_trans_quat(dyn_info.verts.init_pos[fv[0]], phase.trans_ab, phase.quat_ab)
    v1 = gu.qd_transform_by_trans_quat(dyn_info.verts.init_pos[fv[1]], phase.trans_ab, phase.quat_ab)
    v2 = gu.qd_transform_by_trans_quat(dyn_info.verts.init_pos[fv[2]], phase.trans_ab, phase.quat_ab)
    return qd.Struct(v0=v0, v1=v1, v2=v2, normal=triangle_face_normal(v0, v1, v2, rigid_info.EPS[None]))


@qd.func
def _func_is_segment_inside_box_face_slab(
    va: qd.types.vector(3),
    vb: qd.types.vector(3),
    normal_b: qd.types.vector(3),
    box_half_ext: qd.types.vector(3),
    edge_normal_cos: float,
) -> bool:
    """Return whether segment [va, vb] lies strictly inside the single-face Voronoi slab of normal_b on a box.

    For each tangential axis k != n, f_k(p) = (h_k - |p_k|) + min(s_n * p_n - h_n, 0) is concave. When s_n * p_n > 0
    and f_k(p) > 0 at both endpoints, every point on [va, vb] has constant face normal s_n * e_n and cannot cross a box
    edge.
    """
    is_inside = False
    n_abs = qd.abs(normal_b)
    if n_abs[0] > edge_normal_cos or n_abs[1] > edge_normal_cos or n_abs[2] > edge_normal_cos:
        is_x = n_abs[0] >= n_abs[1] and n_abs[0] >= n_abs[2]
        is_y = (not is_x) and (n_abs[1] >= n_abs[2])
        s_n = 1.0 if (normal_b[0] if is_x else (normal_b[1] if is_y else normal_b[2])) >= 0.0 else -1.0
        h_n = box_half_ext[0] if is_x else (box_half_ext[1] if is_y else box_half_ext[2])
        h_1 = box_half_ext[1] if is_x else (box_half_ext[2] if is_y else box_half_ext[0])
        h_2 = box_half_ext[2] if is_x else (box_half_ext[0] if is_y else box_half_ext[1])
        pa_n = s_n * (va[0] if is_x else (va[1] if is_y else va[2]))
        pb_n = s_n * (vb[0] if is_x else (vb[1] if is_y else vb[2]))
        if pa_n > 0.0 and pb_n > 0.0:
            pa_1 = va[1] if is_x else (va[2] if is_y else va[0])
            pb_1 = vb[1] if is_x else (vb[2] if is_y else vb[0])
            pa_2 = va[2] if is_x else (va[0] if is_y else va[1])
            pb_2 = vb[2] if is_x else (vb[0] if is_y else vb[1])
            da_in = qd.min(pa_n - h_n, 0.0)
            db_in = qd.min(pb_n - h_n, 0.0)
            if (
                h_1 - qd.abs(pa_1) + da_in > 0.0
                and h_2 - qd.abs(pa_2) + da_in > 0.0
                and h_1 - qd.abs(pb_1) + db_in > 0.0
                and h_2 - qd.abs(pb_2) + db_in > 0.0
            ):
                is_inside = True
    return is_inside


@qd.func
def _func_eval_sub_candidate(
    i_sub: int,
    i_f: int,
    tri: qd.template(),
    fw: qd.template(),
    phase: qd.template(),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
):
    """Evaluate one triangle sub-candidate (Frank-Wolfe minimizer, vertex, or edge-trace corner).

    Returns the hit, then whether the witness penetrates and its refined normal. The edge traces of a triangle read both
    for its Frank-Wolfe minimizer in 'fw.is_refined' and 'fw.normal', so this sub-candidate goes first.
    """
    # Sub-candidate slot ranges: 0 is the Frank-Wolfe minimizer, 1..3 the triangle vertices, 4..9 edge-trace witnesses
    SUB_FW = qd.static(0)
    SUB_VERT_END = qd.static(3)
    SUB_EDGE_START = qd.static(4)
    # Skew-edge descent requires |n . e_hat| > 0.15 (~81 deg) for stable Newton stepping. Coplanar face tracking
    # requires normal agreement > 0.95 (~18 deg), and internal seam detection requires alignment > 0.999 (~2.5 deg).
    EDGE_DESCENT_COS = qd.static(0.15)
    EDGE_NORMAL_COS = qd.static(0.95)
    COPLANAR_SEAM_COS = qd.static(0.999)
    # An edge leaving the target above 30 deg surfaces within twice the penetration of its start, which the vertices and
    # the Frank-Wolfe minimizer already sample
    EDGE_LEAVING_COS = qd.static(0.5)
    BACKFACE_COS_MAX = qd.static(0.5)

    EPS = rigid_info.EPS[None]
    vert_dedup_sq = (1e-4 * phase.diag_ja) ** 2
    hit = qd.Struct(
        i_cone=-1,
        pen=gs.qd_float(0.0),
        proj_u=gs.qd_float(0.0),
        proj_v=gs.qd_float(0.0),
        pos=qd.Vector.zero(gs.qd_float, 3),
        normal=qd.Vector.zero(gs.qd_float, 3),
    )

    is_edge_sub = False
    is_active = False
    is_need_sdf = False
    pos_probe = fw.pos
    sd_probe = fw.sd
    grad_probe = fw.grad

    # Edge-trace state (used only when is_edge_sub is True)
    edge_a = qd.Vector.zero(gs.qd_float, 3)
    edge_dir = qd.Vector.zero(gs.qd_float, 3)
    edge_len = 0.0
    step_tol = 0.0
    seed_nudge = 0.0
    s_start = 0.0
    pos_start = qd.Vector.zero(gs.qd_float, 3)
    is_seed_ok = False
    sd_seed = 0.0
    normal_seed = qd.Vector.zero(gs.qd_float, 3)
    s_max = 0.0
    s_lo = 0.0
    s_hi = 0.0
    sd_hi = 0.0
    s_best = 0.0
    sd_best = 0.0
    normal_best = qd.Vector.zero(gs.qd_float, 3)
    is_bisecting = False
    is_hi_boundary = True
    is_edge_hit = False

    if i_sub == SUB_FW:
        is_active = True
    elif i_sub <= SUB_VERT_END:
        vert_b = tri.v0 if i_sub == 1 else (tri.v1 if i_sub == 2 else tri.v2)
        sd_vert = fw.sd_v0 if i_sub == 1 else (fw.sd_v1 if i_sub == 2 else fw.sd_v2)
        if sd_vert < phase.accept_margin and (vert_b - fw.pos).norm_sqr() > vert_dedup_sq:
            is_active = True
            is_need_sdf = True
            pos_probe = vert_b
    elif (
        phase.is_polyhedral_pair
        and dyn_info.geoms.type[phase.j_gb] != gs.GEOM_TYPE.PLANE
        and fw.is_refined
        and fw.sd < phase.accept_margin
        and (fw.sd_v0 >= 0.0 or fw.sd_v1 >= 0.0 or fw.sd_v2 >= 0.0)
    ):
        # Trace along the 3 triangle edges in both directions to capture exact edge-edge intersection corners
        i_edge = (i_sub - SUB_EDGE_START) // 2
        i_dir = (i_sub - SUB_EDGE_START) % 2
        edge_a = tri.v0 if i_edge == 0 else (tri.v1 if i_edge == 1 else tri.v2)
        edge_b = tri.v1 if i_edge == 0 else (tri.v2 if i_edge == 1 else tri.v0)
        sd_a = fw.sd_v0 if i_edge == 0 else (fw.sd_v1 if i_edge == 1 else fw.sd_v2)
        sd_b = fw.sd_v1 if i_edge == 0 else (fw.sd_v2 if i_edge == 1 else fw.sd_v0)
        if i_dir == 1:
            edge_a, edge_b = edge_b, edge_a
            sd_a, sd_b = sd_b, sd_a
        if sd_b >= -phase.accept_margin:
            is_box_interior_edge = dyn_info.geoms.type[
                phase.j_gb
            ] == gs.GEOM_TYPE.BOX and _func_is_segment_inside_box_face_slab(
                edge_a, edge_b, fw.normal, 0.5 * dyn_info.geoms.data[phase.j_gb][:3], EDGE_NORMAL_COS
            )
            if not is_box_interior_edge:
                edge_vec = edge_b - edge_a
                edge_len = edge_vec.norm()
                if edge_len > EPS and edge_vec.dot(fw.normal) < EDGE_LEAVING_COS * edge_len:
                    is_edge_sub = True
                    is_active = True
                    edge_dir = edge_vec / edge_len
                    step_tol = qd.max(1e-4 * edge_len, EPS)
                    seed_nudge = 0.05 * phase.h_max_b if phase.h_max_b > EPS else 1e-3 * edge_len
                    s_start = 0.0 if sd_a < 0.0 else qd.math.clamp((fw.pos - edge_a).dot(edge_dir), 0.0, edge_len)
                    pos_start = edge_a + s_start * edge_dir

    # Unified 9-step state machine keeping a single func_sdf_and_grad_local and a single _func_refine_near_surface
    # call site across FW, vertex, smooth-primitive projection, and edge-trace evaluations.
    sub_pos_b = fw.pos
    sub_sd = 0.0
    sub_normal_b = qd.Vector.zero(gs.qd_float, 3)
    is_valid = False
    for i_step in range(9):
        if not is_active:
            break
        is_eval_step = False
        s_try = 0.0
        if not is_edge_sub:
            is_eval_step = True
        else:
            is_need_sdf = True
            if i_step == 0:
                is_eval_step = True
                pos_probe = edge_a + s_start * edge_dir
            elif i_step <= 2:
                if is_seed_ok and sd_seed >= 0.0:
                    proj_n = normal_seed.dot(edge_dir)
                    if qd.abs(proj_n) > EDGE_DESCENT_COS:
                        s_next = qd.math.clamp(s_start - (sd_seed + seed_nudge) / proj_n, 0.0, edge_len)
                        if qd.abs(s_next - s_start) > step_tol:
                            s_start = s_next
                            is_eval_step = True
                            pos_probe = edge_a + s_start * edge_dir
            elif i_step == 3:
                if is_seed_ok and sd_seed < 0.0 and normal_seed.dot(fw.normal) > EDGE_NORMAL_COS:
                    pos_start = edge_a + s_start * edge_dir
                    s_max = edge_len - s_start
                    # Clip ray pos_start + s * edge_dir to j_gb's local AABB
                    if dyn_info.geoms.type[phase.j_gb] != gs.GEOM_TYPE.PLANE:
                        aabb_min_b = rigid_info.geoms_AABB0[phase.j_gb, 0]
                        aabb_max_b = rigid_info.geoms_AABB0[phase.j_gb, 7]
                        aabb_far = qd.select(edge_dir >= 0.0, aabb_max_b, aabb_min_b)
                        is_axis_active = qd.abs(edge_dir) > EPS
                        safe_dir = qd.select(is_axis_active, edge_dir, 1.0)
                        t_slab = qd.select(is_axis_active, qd.max((aabb_far - pos_start) / safe_dir, 0.0), s_max)
                        s_max = qd.min(s_max, t_slab.min())
                    s_best = 0.0
                    sd_best = sd_seed
                    normal_best = normal_seed
                    is_edge_hit = True
                    if s_max > step_tol:
                        s_try = s_max
                        pos_probe = pos_start + s_try * edge_dir
                        is_eval_step = True
                    else:
                        is_active = False
                else:
                    is_active = False
            elif is_bisecting:
                span = s_hi - s_lo
                if span > step_tol:
                    step_back = qd.max(qd.max(sd_hi, 0.0), 0.25 * span)
                    s_try = qd.max(s_lo + 0.1 * span, s_hi - step_back)
                    pos_probe = pos_start + s_try * edge_dir
                    is_eval_step = True
                else:
                    is_active = False

        if is_eval_step:
            is_refine_step = True
            if is_need_sdf:
                sd_probe, grad_probe = sdf.func_sdf_and_grad_local(
                    phase.j_gb, pos_probe, dyn_info.geoms, rigid_info, sdf_info
                )
                if not is_edge_sub and i_step == 0 and sd_probe >= phase.accept_margin:
                    is_refine_step = False
                    is_active = False
            if is_refine_step:
                is_ok_p, sd_p, normal_p = _func_refine_near_surface(
                    phase.j_gb,
                    pos_probe,
                    sd_probe,
                    grad_probe,
                    phase.h_max_b,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    meshes_trees,
                    phase.is_refine_b,
                )
                if not is_edge_sub:
                    if i_step == 0 and phase.is_smooth_ja and is_ok_p:
                        normal_pre_w = gu.qd_transform_by_quat(normal_p, phase.quat_jb)
                        pos_pre_w = gu.qd_transform_by_trans_quat(pos_probe, phase.pos_jb, phase.quat_jb)
                        is_smooth_hit, surf_w = func_smooth_surface_point(
                            phase.j_ga, normal_pre_w, pos_pre_w, phase.pos_ja, phase.quat_ja, dyn_info, rigid_config
                        )
                        if is_smooth_hit:
                            pos_probe = gu.qd_inv_transform_by_trans_quat(surf_w, phase.pos_jb, phase.quat_jb)
                            is_need_sdf = True
                        else:
                            sub_pos_b = pos_probe
                            sub_sd = sd_p
                            sub_normal_b = normal_p
                            is_valid = True
                            is_active = False
                    else:
                        sub_pos_b = pos_probe
                        sub_sd = sd_p
                        sub_normal_b = normal_p
                        is_valid = is_ok_p
                        is_active = False
                elif i_step <= 2:
                    is_seed_ok = is_ok_p
                    sd_seed = sd_p
                    normal_seed = normal_p
                elif i_step == 3:
                    if is_ok_p and sd_p < 0.0 and normal_p.dot(fw.normal) > EDGE_NORMAL_COS:
                        s_best = s_max
                        sd_best = sd_p
                        normal_best = normal_p
                        is_active = False
                    else:
                        s_lo = 0.0
                        s_hi = s_max
                        sd_hi = sd_p
                        is_hi_boundary = not (is_ok_p and normal_p.dot(fw.normal) > EDGE_NORMAL_COS)
                        # Each face region of a convex box is convex; an AABB-clipped segment whose endpoints share the
                        # same face normal never crosses a box edge, so bisection cannot locate a boundary corner.
                        if is_hi_boundary or dyn_info.geoms.type[phase.j_gb] != gs.GEOM_TYPE.BOX:
                            is_bisecting = True
                        else:
                            is_active = False
                else:
                    if is_ok_p and sd_p < 0.0 and normal_p.dot(fw.normal) > EDGE_NORMAL_COS:
                        s_lo = s_try
                        s_best = s_try
                        sd_best = sd_p
                        normal_best = normal_p
                    else:
                        s_hi = s_try
                        sd_hi = sd_p
                        is_hi_boundary = not (is_ok_p and normal_p.dot(fw.normal) > EDGE_NORMAL_COS)

    if is_edge_sub and is_edge_hit and is_hi_boundary:
        sub_pos_b = pos_start + s_best * edge_dir
        sub_sd = sd_best
        sub_normal_b = normal_best
        is_valid = True

    if is_valid and sub_sd < 0.0 and tri.normal.dot(sub_normal_b) < BACKFACE_COS_MAX:
        # The interior of a planar patch includes the seams between its coplanar triangles.
        # Only a true edge or vertex can support a normal tilted away from the face.
        is_flat_seam_artifact = False
        refine_mode = collider_info.mesh_pseudonormals.geoms_refine_mode[phase.j_ga]
        is_flat_patch = phase.is_polyhedral_pair and refine_mode == int(MESH_REFINE_MODE.FLAT)
        if not phase.is_smooth_ja and (
            is_flat_patch or (not phase.is_polyhedral_pair and refine_mode != int(MESH_REFINE_MODE.NONE))
        ):
            fv_a = dyn_info.faces.verts_idx[i_f]
            face_n_a = triangle_face_normal(
                dyn_info.verts.init_pos[fv_a[0]],
                dyn_info.verts.init_pos[fv_a[1]],
                dyn_info.verts.init_pos[fv_a[2]],
                EPS,
            )
            i_f_pn = (
                i_f
                - dyn_info.geoms.face_start[phase.j_ga]
                + collider_info.mesh_pseudonormals.geoms_face_pnormal_start[phase.j_ga]
            )
            area2 = -(tri.v2 - tri.v0).dot((tri.v1 - tri.v0).cross(tri.normal))
            if area2 > EPS:
                is_face = True
                for i_edge in range(3):
                    va_e = tri.v0 if i_edge == 0 else (tri.v1 if i_edge == 1 else tri.v2)
                    vb_e = tri.v1 if i_edge == 0 else (tri.v2 if i_edge == 1 else tri.v0)
                    edge_v = vb_e - va_e
                    out_in_plane = edge_v.cross(tri.normal)
                    if -(sub_pos_b - va_e).dot(out_in_plane) < 1e-3 * area2:
                        edge_n = collider_info.mesh_pseudonormals.edges_pnormal[i_f_pn, i_edge]
                        if is_flat_patch:
                            # A shallow crease can be the only support. Scale the normal difference by the triangle
                            # altitude (area2 / edge length) so narrow triangles do not amplify vertex roundoff.
                            # Allow for rounding both endpoints and the two independently computed normals.
                            height_tol = 4.0 * EPS * phase.diag_ja
                            if (face_n_a - edge_n).norm_sqr() * area2**2 > edge_v.norm_sqr() * height_tol**2:
                                is_face = False
                        elif face_n_a.dot(edge_n) > COPLANAR_SEAM_COS:
                            if sub_normal_b.dot(out_in_plane) < -1e-3 * edge_v.norm():
                                is_flat_seam_artifact = True
                # A tilted face has no stationary point inside a planar patch.
                # The reverse query checks the opposing vertices and edges.
                if is_flat_patch and is_face:
                    # For opposing unit normals, the squared sum is twice the error in alignment.
                    is_flat_seam_artifact = (tri.normal + sub_normal_b).norm_sqr() > 2.0 * EPS

        if not is_flat_seam_artifact:
            hit = _func_map_hit_to_cone(sub_pos_b, sub_sd, sub_normal_b, phase)

    return hit, is_valid and sub_sd < 0.0, sub_normal_b


@qd.func
def _func_pair_phase_setup(
    j_ga: int,
    j_gb: int,
    pos_ja: qd.types.vector(3),
    quat_ja: qd.types.vector(4),
    pos_jb: qd.types.vector(3),
    quat_jb: qd.types.vector(4),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    center_a_local: qd.types.vector(3),
    phase_sign: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
    is_refine_b: bool,
    is_polyhedral_pair: bool,
):
    """Compute per-phase transforms, search margin, and query AABB in the source geometry's local frame."""
    is_smooth_ja = _func_is_smooth_primitive(dyn_info.geoms.type[j_ga])
    diag_ja = (rigid_info.geoms_AABB0[j_ga, 7] - rigid_info.geoms_AABB0[j_ga, 0]).norm()
    h_max_b = 0.0
    if dyn_info.geoms.type[j_gb] == gs.GEOM_TYPE.MESH:
        h_max_b = sdf_info.geoms_info.sdf_cell_size[j_gb].max()

    accept_margin = 0.0
    if is_smooth_ja:
        radius_ja = dyn_info.geoms.data[j_ga][0]
        if dyn_info.geoms.type[j_ga] == gs.GEOM_TYPE.ELLIPSOID:
            radius_ja = dyn_info.geoms.data[j_ga][:3].max()
        # 8% of radius covers the sagitta between a tessellated smooth-primitive chord and its analytic surface
        accept_margin = qd.max(accept_margin, 0.08 * radius_ja)
    if is_refine_b:
        # 0.35 cells ensures near-surface candidates slightly outside the grid zero-level still enter LBVH refinement
        accept_margin = qd.max(accept_margin, 0.35 * h_max_b)

    quat_jb_inv = gu.qd_inv_quat(quat_jb)
    quat_ab = gu.qd_transform_quat_by_quat(quat_ja, quat_jb_inv)
    trans_ab = gu.qd_transform_by_quat(pos_ja - pos_jb, quat_jb_inv)

    query_min = qd.Vector([1e30, 1e30, 1e30], dt=gs.qd_float)
    query_max = qd.Vector([-1e30, -1e30, -1e30], dt=gs.qd_float)
    if dyn_info.geoms.type[j_gb] == gs.GEOM_TYPE.PLANE:
        query_min = rigid_info.geoms_AABB0[j_ga, 0]
        query_max = rigid_info.geoms_AABB0[j_ga, 7]
    else:
        quat_ba = gu.qd_inv_quat(quat_ab)
        trans_ba = -gu.qd_transform_by_quat(trans_ab, quat_ba)
        for i_corner in qd.static(range(8)):
            corner_in_ja = gu.qd_transform_by_trans_quat(rigid_info.geoms_AABB0[j_gb, i_corner], trans_ba, quat_ba)
            query_min = qd.min(query_min, corner_in_ja)
            query_max = qd.max(query_max, corner_in_ja)
        query_min = query_min - accept_margin
        query_max = query_max + accept_margin

    return qd.Struct(
        j_ga=j_ga,
        j_gb=j_gb,
        pos_ja=pos_ja,
        quat_ja=quat_ja,
        pos_jb=pos_jb,
        quat_jb=quat_jb,
        pos_a=pos_a,
        quat_a=quat_a,
        center_a_local=center_a_local,
        phase_sign=phase_sign,
        trans_ab=trans_ab,
        quat_ab=quat_ab,
        query_min=query_min,
        query_max=query_max,
        h_max_b=h_max_b,
        accept_margin=accept_margin,
        diag_ja=diag_ja,
        is_smooth_ja=is_smooth_ja,
        is_refine_b=is_refine_b,
        is_polyhedral_pair=is_polyhedral_pair,
    )


@qd.func
def _func_is_bvh_node_kept(
    node_min: qd.types.vector(3),
    node_max: qd.types.vector(3),
    phase: qd.template(),
    dyn_info: DynInfo,
    sdf_info: SDFInfo,
) -> bool:
    """Return whether a BVH node may overlap the target geometry using a conservative sphere-vs-SDF test."""
    is_kept = True
    type_jb = dyn_info.geoms.type[phase.j_gb]
    if type_jb != gs.GEOM_TYPE.PLANE:
        node_center_ja = 0.5 * (node_min + node_max)
        node_radius = 0.5 * (node_max - node_min).norm()
        node_center_jb = gu.qd_transform_by_trans_quat(node_center_ja, phase.trans_ab, phase.quat_ab)
        if type_jb == gs.GEOM_TYPE.MESH or type_jb == gs.GEOM_TYPE.ELLIPSOID:
            pos_sdf = gu.qd_transform_by_T(node_center_jb, sdf_info.geoms_info.T_mesh_to_sdf[phase.j_gb])
            if not sdf.func_is_outside_sdf_grid(phase.j_gb, pos_sdf, sdf_info):
                if sdf.func_sdf_coarse_cull(phase.j_gb, pos_sdf, sdf_info) > node_radius + phase.accept_margin:
                    is_kept = False
        else:
            sd_node = sdf.func_sdf_val_local(phase.j_gb, node_center_jb, dyn_info.geoms, sdf_info)
            if sd_node > node_radius + phase.accept_margin:
                is_kept = False
    return is_kept


@qd.func
def _func_map_local_vertex_hit(
    i_phase: int,
    sd: float,
    v_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    normal_b: qd.types.vector(3),
    normal_in_jga: qd.types.vector(3),
    center_a_local: qd.types.vector(3),
):
    """Map a penetrating vertex witness into i_ga's local frame and return its cone-quadrant slot and payload."""
    hit_pen = -sd
    hit_normal_in_a = normal_in_jga
    hit_pos_in_a = v_a + 0.5 * hit_pen * hit_normal_in_a - center_a_local
    if i_phase != 0:
        hit_normal_in_a = -normal_b
        hit_pos_in_a = pos_b + 0.5 * hit_pen * normal_b - center_a_local
    i_cone = _func_normal_to_cone_26(hit_normal_in_a)
    tangent_u, tangent_v = _func_cone_tangent_basis(i_cone)
    proj_u = hit_pos_in_a.dot(tangent_u)
    proj_v = hit_pos_in_a.dot(tangent_v)
    i_quad = (1 if proj_u >= 0.0 else 0) * 2 + (1 if proj_v >= 0.0 else 0)
    return i_cone * 4 + i_quad, hit_pen, hit_pos_in_a, hit_normal_in_a


@qd.func
def _func_merge_cone_halves(i_cone: int, sh_slots: qd.template()):
    """Merge the two pairs of adjacent quadrant slots of a single cone in place."""
    for i_half in qd.static(range(2)):
        i_slot_0 = i_cone * 4 + i_half * 2
        i_slot_1 = i_slot_0 + 1
        w_1 = sh_slots[i_slot_1, CONTACT_SLOT.W]
        if w_1 > 0.0:
            sh_slots[i_slot_0, CONTACT_SLOT.W] = sh_slots[i_slot_0, CONTACT_SLOT.W] + w_1
            if sh_slots[i_slot_1, CONTACT_SLOT.PEN] > sh_slots[i_slot_0, CONTACT_SLOT.PEN]:
                sh_slots[i_slot_0, CONTACT_SLOT.PEN] = sh_slots[i_slot_1, CONTACT_SLOT.PEN]
            for j in qd.static(range(3)):
                sh_slots[i_slot_0, CONTACT_SLOT.POS + j] = (
                    sh_slots[i_slot_0, CONTACT_SLOT.POS + j] + sh_slots[i_slot_1, CONTACT_SLOT.POS + j]
                )
                sh_slots[i_slot_0, CONTACT_SLOT.NORMAL + j] = (
                    sh_slots[i_slot_0, CONTACT_SLOT.NORMAL + j] + sh_slots[i_slot_1, CONTACT_SLOT.NORMAL + j]
                )
            sh_slots[i_slot_1, CONTACT_SLOT.W] = 0.0
            sh_slots[i_slot_1, CONTACT_SLOT.PEN] = 0.0


@qd.func
def _func_emit_slot_contacts(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_pair_: int,
    tid: int,
    n_initial_emitted: int,
    tol: float,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    center_a_local: qd.types.vector(3),
    slots_data: qd.template(),
    emit: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_local_a_frame: qd.template(),
    is_coop: qd.template(),
    BLOCK_DIM: qd.template(),
    is_weighted: bool,
    errno: qd.Tensor,
):
    """Emit up to MAX_CONTACTS deduplicated slot contacts, parallelizing cone reduction and contact writes on GPU."""
    N_CONES = qd.static(26)
    N_SLOTS = qd.static(N_CONES * 4)
    # Past 8 active cones (> 32 quadrant slots, nearing the 40-contact pair cap), merge 4 quadrants into 2 halves per
    # cone so all active normal directions around an extended contact ring stay represented symmetrically.
    MAX_FULL_QUAD_CONES = qd.static(8)
    # Reject degenerate averaged normals whose constituent witnesses nearly canceled each other
    MIN_MEAN_NORMAL_NORM = qd.static(0.1)
    # For flat pairs, drop grazing extreme slots shallower than 10% of their cone's deepest witness
    FLAT_CONE_MIN_DEPTH_RATIO = qd.static(0.1)
    MAX_CONTACTS = qd.static(
        collider_config.max_contacts_per_nonconvex_pair if rigid_config.enable_multi_contact else 1
    )
    use_atomic = qd.static(rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL)

    n_active_cones = 0
    is_single_warp = qd.static(is_coop and BLOCK_DIM == 32)
    if qd.static(is_coop and not is_single_warp):
        if tid < 2:
            emit.meta[tid] = 0
        qd.simt.block.sync()
    for i_chunk_ in range((N_CONES + BLOCK_DIM - 1) // BLOCK_DIM):
        i_cone = i_chunk_ * BLOCK_DIM + tid
        if i_cone < N_CONES:
            i_slot_start = i_cone * 4
            if is_weighted:
                if (
                    slots_data[i_slot_start, CONTACT_SLOT.W]
                    + slots_data[i_slot_start + 1, CONTACT_SLOT.W]
                    + slots_data[i_slot_start + 2, CONTACT_SLOT.W]
                    + slots_data[i_slot_start + 3, CONTACT_SLOT.W]
                    > 0.0
                ):
                    if qd.static(is_coop and not is_single_warp):
                        qd.atomic_add(emit.meta[0], 1)
                    else:
                        n_active_cones += 1
            else:
                cone_pen_max = qd.max(
                    qd.max(slots_data[i_slot_start, CONTACT_SLOT.PEN], slots_data[i_slot_start + 1, CONTACT_SLOT.PEN]),
                    qd.max(
                        slots_data[i_slot_start + 2, CONTACT_SLOT.PEN], slots_data[i_slot_start + 3, CONTACT_SLOT.PEN]
                    ),
                )
                if cone_pen_max > 0.0:
                    if qd.static(is_coop and not is_single_warp):
                        qd.atomic_add(emit.meta[0], 1)
                    else:
                        n_active_cones += 1
                    min_pen = FLAT_CONE_MIN_DEPTH_RATIO * cone_pen_max
                    for i_ext in qd.static(range(4)):
                        if slots_data[i_slot_start + i_ext, CONTACT_SLOT.PEN] < min_pen:
                            slots_data[i_slot_start + i_ext, CONTACT_SLOT.PEN] = 0.0
    if qd.static(is_single_warp):
        n_active_cones = su.qd_block_sum(n_active_cones)
        su.qd_warp_sync(rigid_config.backend)
    elif qd.static(is_coop):
        qd.simt.block.sync()
        n_active_cones = emit.meta[0]

    if n_active_cones > 0 and n_initial_emitted < MAX_CONTACTS:
        # Merge adjacent quadrant pairs in place when many cones are active (multi-contact weighted pairs)
        if qd.static(MAX_CONTACTS > 1):
            if is_weighted and n_active_cones > MAX_FULL_QUAD_CONES:
                for i_chunk_ in range((N_CONES + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_cone = i_chunk_ * BLOCK_DIM + tid
                    if i_cone < N_CONES:
                        _func_merge_cone_halves(i_cone, slots_data)
                if qd.static(is_single_warp):
                    su.qd_warp_sync(rigid_config.backend)
                elif qd.static(is_coop):
                    qd.simt.block.sync()

        # Normalize surviving weighted slots in place and count valid candidates
        n_valid = 0
        for i_chunk_ in range((N_SLOTS + BLOCK_DIM - 1) // BLOCK_DIM):
            i_slot = i_chunk_ * BLOCK_DIM + tid
            if i_slot < N_SLOTS:
                if is_weighted:
                    w_slot = slots_data[i_slot, CONTACT_SLOT.W]
                    if w_slot > 0.0:
                        inv_w = 1.0 / w_slot
                        normal_mean = qd.Vector(
                            [slots_data[i_slot, CONTACT_SLOT.NORMAL + j] * inv_w for j in qd.static(range(3))],
                            dt=gs.qd_float,
                        )
                        normal_norm = normal_mean.norm()
                        if normal_norm > MIN_MEAN_NORMAL_NORM:
                            normal_unit = normal_mean / normal_norm
                            for j in qd.static(range(3)):
                                pos_mean_j = slots_data[i_slot, CONTACT_SLOT.POS + j] * inv_w
                                if qd.static(not is_local_a_frame):
                                    pos_mean_j = pos_a[j] + pos_mean_j
                                slots_data[i_slot, CONTACT_SLOT.POS + j] = pos_mean_j
                                slots_data[i_slot, CONTACT_SLOT.NORMAL + j] = normal_unit[j]
                            if qd.static(is_coop and not is_single_warp):
                                qd.atomic_add(emit.meta[1], 1)
                            else:
                                n_valid += 1
                        else:
                            slots_data[i_slot, CONTACT_SLOT.PEN] = 0.0
                    else:
                        slots_data[i_slot, CONTACT_SLOT.PEN] = 0.0
                elif slots_data[i_slot, CONTACT_SLOT.PEN] > 0.0:
                    if qd.static(is_coop and not is_single_warp):
                        qd.atomic_add(emit.meta[1], 1)
                    else:
                        n_valid += 1
        if qd.static(is_single_warp):
            n_valid = su.qd_block_sum(n_valid)
            su.qd_warp_sync(rigid_config.backend)
        elif qd.static(is_coop):
            qd.simt.block.sync()
            n_valid = emit.meta[1]

        if n_valid > 0:
            tol_sq = tol**2
            n_added = 0
            i_c_start = 0
            # Emit slots strictly deepest-first so spatial deduplication always preserves the deepest witness
            # (e.g. collapsing all 4 diagonal extreme slots around a curved apex onto the single deepest contact).
            if qd.static(is_coop):
                # Warp 0 runs register-cached parallel argmax + parallel duplicate check across all 32 lanes
                # (4 slots/lane), avoiding shared-memory writes and syncs during selection.
                if tid < 32:
                    lane_pens = qd.Vector.zero(gs.qd_float, 4)
                    for k in qd.static(range(4)):
                        i_slot = tid + k * 32
                        if i_slot < N_SLOTS:
                            lane_pens[k] = slots_data[i_slot, CONTACT_SLOT.PEN]
                    n_emitted = n_initial_emitted
                    for _ in range(n_valid):
                        if n_emitted < MAX_CONTACTS:
                            lane_pen = gs.qd_float(0.0)
                            lane_slot = N_SLOTS
                            for k in qd.static(range(4)):
                                p_k = lane_pens[k]
                                if p_k > lane_pen:
                                    lane_pen = p_k
                                    lane_slot = tid + k * 32
                            pen_pick = su.qd_block_max(lane_pen)
                            if pen_pick > 0.0:
                                i_slot_pick = su.qd_block_min(lane_slot if lane_pen >= pen_pick else N_SLOTS)
                                if i_slot_pick % 32 == tid:
                                    k_pick = i_slot_pick // 32
                                    for k in qd.static(range(4)):
                                        if k == k_pick:
                                            lane_pens[k] = 0.0
                                pos_slot = qd.Vector(
                                    [slots_data[i_slot_pick, CONTACT_SLOT.POS + j] for j in qd.static(range(3))],
                                    dt=gs.qd_float,
                                )
                                is_lane_dup = False
                                for i_chunk_ in range((n_emitted + 31) // 32):
                                    i_emitted_ = i_chunk_ * 32 + tid
                                    if i_emitted_ < n_emitted:
                                        prev_pos = qd.Vector(
                                            [emit.pos[i_emitted_, j] for j in qd.static(range(3))], dt=gs.qd_float
                                        )
                                        if (pos_slot - prev_pos).norm_sqr() < tol_sq:
                                            is_lane_dup = True
                                if not su.qd_block_any(is_lane_dup):
                                    if tid == 0:
                                        for j in qd.static(range(3)):
                                            emit.pos[n_emitted, j] = pos_slot[j]
                                        emit.idx[n_added] = i_slot_pick
                                    su.qd_warp_sync(rigid_config.backend)
                                    n_emitted += 1
                                    n_added += 1

                    if tid == 0 and n_added > 0:
                        i_c_start = func_reserve_contacts(
                            i_b, n_added, collider_state, collider_info, use_atomic=use_atomic, errno=errno
                        )
                    if qd.static(is_single_warp):
                        i_c_start = su.qd_block_shuffle(i_c_start, 0)
                    elif tid == 0:
                        emit.meta[0] = n_added
                        emit.meta[1] = i_c_start
            else:
                n_emitted = n_initial_emitted
                for _ in range(n_valid):
                    if n_emitted < MAX_CONTACTS:
                        i_slot_pick = -1
                        pen_pick = gs.qd_float(0.0)
                        for i_slot in range(N_SLOTS):
                            pen_s = slots_data[i_slot, CONTACT_SLOT.PEN]
                            if pen_s > pen_pick:
                                pen_pick = pen_s
                                i_slot_pick = i_slot
                        if i_slot_pick >= 0:
                            # Negate rather than zero so subsequent picks skip it while emit recovers pen via abs
                            slots_data[i_slot_pick, CONTACT_SLOT.PEN] = -pen_pick
                            pos_slot = qd.Vector(
                                [slots_data[i_slot_pick, CONTACT_SLOT.POS + j] for j in qd.static(range(3))],
                                dt=gs.qd_float,
                            )
                            is_dup = False
                            for i_emitted_ in range(n_emitted):
                                prev_pos = qd.Vector(
                                    [emit.pos[i_emitted_, j] for j in qd.static(range(3))], dt=gs.qd_float
                                )
                                if (pos_slot - prev_pos).norm_sqr() < tol_sq:
                                    is_dup = True
                            if not is_dup:
                                for j in qd.static(range(3)):
                                    emit.pos[n_emitted, j] = pos_slot[j]
                                emit.idx[n_added] = i_slot_pick
                                n_emitted += 1
                                n_added += 1

                if n_added > 0:
                    i_c_start = func_reserve_contacts(
                        i_b, n_added, collider_state, collider_info, use_atomic=use_atomic, errno=errno
                    )

            if qd.static(is_coop and not is_single_warp):
                qd.simt.block.sync()
                n_added = emit.meta[0]
                i_c_start = emit.meta[1]

            if n_added > 0:
                # The contacts have no backward pass, see func_contact_mpr_terrain
                if qd.static(rigid_config.requires_grad):
                    if tid == 0:
                        errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.UNSUPPORTED_COLLISION_PAIR
                max_raw_contacts = collider_info.max_raw_contacts[None]
                for i_chunk_ in range((n_added + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_added_ = i_chunk_ * BLOCK_DIM + tid
                    i_c = i_c_start + i_added_
                    if i_added_ < n_added and i_c < max_raw_contacts:
                        i_slot_pick = emit.idx[i_added_]
                        pen_pick = qd.abs(slots_data[i_slot_pick, CONTACT_SLOT.PEN])
                        pos_slot = qd.Vector(
                            [slots_data[i_slot_pick, CONTACT_SLOT.POS + j] for j in qd.static(range(3))], dt=gs.qd_float
                        )
                        normal_slot = qd.Vector(
                            [slots_data[i_slot_pick, CONTACT_SLOT.NORMAL + j] for j in qd.static(range(3))],
                            dt=gs.qd_float,
                        )
                        pos_w = pos_slot
                        normal_w = normal_slot
                        if qd.static(is_local_a_frame):
                            pos_w = gu.qd_transform_by_trans_quat(pos_slot + center_a_local, pos_a, quat_a)
                            normal_w = gu.qd_transform_by_quat(normal_slot, quat_a)
                        func_set_contact(
                            i_ga,
                            i_gb,
                            i_b,
                            i_c,
                            i_pair_,
                            normal_w,
                            pos_w,
                            pen_pick,
                            dyn_state,
                            collider_state,
                            dyn_info,
                            rigid_info,
                            errno,
                        )


@qd.func
def _func_accumulate_curved_slot(
    i_slot_hit: int,
    hit_pen: float,
    hit_pos: qd.types.vector(3),
    hit_normal: qd.types.vector(3),
    sh_slots: qd.template(),
):
    w_hit = hit_pen**2
    sh_slots[i_slot_hit, CONTACT_SLOT.W] = sh_slots[i_slot_hit, CONTACT_SLOT.W] + w_hit
    if hit_pen > sh_slots[i_slot_hit, CONTACT_SLOT.PEN]:
        sh_slots[i_slot_hit, CONTACT_SLOT.PEN] = hit_pen
    for j in qd.static(range(3)):
        sh_slots[i_slot_hit, CONTACT_SLOT.POS + j] = sh_slots[i_slot_hit, CONTACT_SLOT.POS + j] + w_hit * hit_pos[j]
        sh_slots[i_slot_hit, CONTACT_SLOT.NORMAL + j] = (
            sh_slots[i_slot_hit, CONTACT_SLOT.NORMAL + j] + w_hit * hit_normal[j]
        )


@qd.func
def _func_block_scan_coop(
    tid: int,
    val: int,
    sh_warp_counts: qd.template(),
    BLOCK_DIM: qd.template(),
):
    """Deterministic inclusive prefix sum and block total across one or more 32-lane warps."""
    WARP_SIZE = qd.static(32)
    N_WARPS = qd.static(BLOCK_DIM // WARP_SIZE)
    incl, warp_total = su.qd_block_scan(val)
    res_incl = incl
    res_total = warp_total
    if qd.static(N_WARPS > 1):
        i_warp = tid // WARP_SIZE
        i_lane = tid % WARP_SIZE
        if i_lane == WARP_SIZE - 1:
            sh_warp_counts[i_warp] = warp_total
        qd.simt.block.sync()
        warp_offset = 0
        block_total = 0
        for w in qd.static(range(N_WARPS)):
            w_cnt = sh_warp_counts[w]
            if w < i_warp:
                warp_offset = warp_offset + w_cnt
            block_total = block_total + w_cnt
        qd.simt.block.sync()
        res_incl = warp_offset + incl
        res_total = block_total
    return res_incl, res_total


@qd.func
def _func_flush_curved_hits_coop(
    tid: int,
    i_slot_hit: int,
    hit_pen: float,
    hit_pos: qd.types.vector(3),
    hit_normal: qd.types.vector(3),
    sh_slots: qd.template(),
    stage: qd.template(),
    BLOCK_DIM: qd.template(),
) -> int:
    """Compact and accumulate curved-pass hits in deterministic ascending thread order without float atomics."""
    is_hit = 1 if i_slot_hit >= 0 else 0
    incl, total_hits = _func_block_scan_coop(tid, is_hit, stage.warp_counts, BLOCK_DIM=BLOCK_DIM)
    if total_hits > 0:
        if i_slot_hit >= 0:
            i_dst = incl - 1
            stage.slot[i_dst] = i_slot_hit
            stage.pen[i_dst] = hit_pen
            for j in qd.static(range(3)):
                stage.pos[i_dst, j] = hit_pos[j]
                stage.normal[i_dst, j] = hit_normal[j]
        qd.simt.block.sync()
        if tid == 0:
            for i_h in range(total_hits):
                pos_h = qd.Vector([stage.pos[i_h, j] for j in qd.static(range(3))], dt=gs.qd_float)
                normal_h = qd.Vector([stage.normal[i_h, j] for j in qd.static(range(3))], dt=gs.qd_float)
                _func_accumulate_curved_slot(stage.slot[i_h], stage.pen[i_h], pos_h, normal_h, sh_slots)
        qd.simt.block.sync()
    return total_hits


@qd.func
def _func_load_curved_vert_pos(i_v_pn: int, collider_info: ColliderInfo) -> qd.types.vector(3):
    return qd.Vector(
        [
            collider_info.mesh_pseudonormals.curved_verts_pos[0, i_v_pn],
            collider_info.mesh_pseudonormals.curved_verts_pos[1, i_v_pn],
            collider_info.mesh_pseudonormals.curved_verts_pos[2, i_v_pn],
        ],
        dt=gs.qd_float,
    )


@qd.func
def _func_eval_curved_vert_hit(
    i_phase: int,
    i_v_pn: int,
    i_ga: int,
    sd: float,
    v_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    normal_b: qd.types.vector(3),
    normal_in_jga: qd.types.vector(3),
    dyn_info: DynInfo,
    collider_info: ColliderInfo,
):
    # Backface rejection cos < 0.25 (~75 deg) filters vertices exiting through the far side of thin features
    VERT_BACKFACE_COS_MAX = qd.static(0.25)
    i_slot_hit = -1
    hit_pen = 0.0
    hit_pos_in_a = qd.Vector.zero(gs.qd_float, 3)
    hit_normal_in_a = qd.Vector.zero(gs.qd_float, 3)
    vp = qd.Vector(
        [
            collider_info.mesh_pseudonormals.curved_verts_pnormal[0, i_v_pn],
            collider_info.mesh_pseudonormals.curved_verts_pnormal[1, i_v_pn],
            collider_info.mesh_pseudonormals.curved_verts_pnormal[2, i_v_pn],
        ],
        dt=gs.qd_float,
    )
    if vp.dot(normal_in_jga) < VERT_BACKFACE_COS_MAX:
        i_slot_hit, hit_pen, hit_pos_in_a, hit_normal_in_a = _func_map_local_vertex_hit(
            i_phase, sd, v_a, pos_b, normal_b, normal_in_jga, dyn_info.geoms.center[i_ga]
        )
    return i_slot_hit, hit_pen, hit_pos_in_a, hit_normal_in_a


@qd.func
def _func_curved_verts_pair_loop(
    i_sb: int,
    tid: int,
    sh_slots: qd.template(),
    stage: qd.template(),
    emit: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    B: int,
    n_splits: int,
    max_broad_pairs: int,
    is_coop: qd.template(),
    BLOCK_DIM: qd.template(),
    errno: qd.Tensor,
):
    N_SLOTS = qd.static(26 * 4)
    CHUNK_SIZE = qd.static(32)
    N_WARPS = qd.static(BLOCK_DIM // CHUNK_SIZE if is_coop else 1)
    EPS = rigid_info.EPS[None]
    i_warp = tid // CHUNK_SIZE if qd.static(is_coop) else 0
    i_lane = tid % CHUNK_SIZE if qd.static(is_coop) else 0
    i_split, i_b = i_sb // B, i_sb % B
    n_pairs = qd.min(collider_state.n_broad_pairs[i_b], max_broad_pairs)
    i_pair_start = i_split * n_pairs // n_splits if qd.static(is_coop) else i_split
    i_pair_end = (i_split + 1) * n_pairs // n_splits if qd.static(is_coop) else qd.min(i_split + 1, n_pairs)

    for i_pair_ in range(i_pair_start, i_pair_end):
        broad_pair = collider_state.broad_pairs_idx[i_pair_, i_b]
        i_ga, i_gb = broad_pair[0], broad_pair[1]
        i_pair = collider_info.geom_pair_idx[i_ga, i_gb]
        pair_flags = collider_info.valid_pairs_nonconvex_flags[i_pair]
        if (pair_flags & int(NONCONVEX_PAIR_FLAG.IS_NONCONVEX)) != 0 and (
            pair_flags & int(NONCONVEX_PAIR_FLAG.IS_REFINED)
        ) == 0:
            if i_ga > i_gb:
                i_ga, i_gb = i_gb, i_ga
            if (pair_flags & int(NONCONVEX_PAIR_FLAG.SWAP)) != 0:
                i_ga, i_gb = i_gb, i_ga

            for i_chunk_ in range((N_SLOTS + BLOCK_DIM - 1) // BLOCK_DIM):
                i_slot = i_chunk_ * BLOCK_DIM + tid
                if i_slot < N_SLOTS:
                    for j in qd.static(range(CONTACT_SLOT.STRIDE)):
                        sh_slots[i_slot, j] = 0.0
            if qd.static(is_coop):
                qd.simt.block.sync()

            for i_phase in range(2):
                j_ga = i_ga if i_phase == 0 else i_gb
                j_gb = i_gb if i_phase == 0 else i_ga
                if dyn_info.geoms.type[j_ga] != gs.GEOM_TYPE.PLANE:
                    pos_ja = dyn_state.geoms.pos[j_ga, i_b]
                    quat_ja = dyn_state.geoms.quat[j_ga, i_b]
                    pos_jb = dyn_state.geoms.pos[j_gb, i_b]
                    quat_jb = dyn_state.geoms.quat[j_gb, i_b]

                    quat_jb_inv = gu.qd_inv_quat(quat_jb)
                    quat_ab = gu.qd_transform_quat_by_quat(quat_ja, quat_jb_inv)
                    trans_ab = gu.qd_transform_by_quat(pos_ja - pos_jb, quat_jb_inv)
                    R_ab = gu.qd_quat_to_R(quat_ab, EPS)

                    type_jb = dyn_info.geoms.type[j_gb]
                    i_vchunk_start = collider_info.mesh_pseudonormals.geoms_vert_chunk_start[j_ga]
                    n_vchunks = collider_info.mesh_pseudonormals.geoms_vert_chunk_end[j_ga] - i_vchunk_start
                    i_v_pn_start = collider_info.mesh_pseudonormals.geoms_vert_pnormal_start[j_ga]
                    n_verts = dyn_info.geoms.vert_end[j_ga] - dyn_info.geoms.vert_start[j_ga]
                    n_lane_iters = qd.static(1 if is_coop else CHUNK_SIZE)

                    # Split chunk loops by target geometry type so mutually exclusive transforms never share live
                    # registers across the inner vertex evaluation.
                    if type_jb == gs.GEOM_TYPE.PLANE:
                        plane_n_b = dyn_info.geoms.data[j_gb][:3]
                        plane_n_in_a = R_ab.transpose() @ plane_n_b
                        plane_d0 = trans_ab.dot(plane_n_b)
                        for i_chunk_ in range((n_vchunks + N_WARPS - 1) // N_WARPS):
                            i_slot_hit = -1
                            hit_pen = 0.0
                            hit_pos = qd.Vector.zero(gs.qd_float, 3)
                            hit_normal = qd.Vector.zero(gs.qd_float, 3)
                            i_vchunk_ = i_chunk_ * N_WARPS + i_warp
                            if i_vchunk_ < n_vchunks:
                                i_vchunk = i_vchunk_start + i_vchunk_
                                chunk_center_a = collider_info.mesh_pseudonormals.vert_chunks_center[i_vchunk]
                                chunk_radius = collider_info.mesh_pseudonormals.vert_chunks_radius[i_vchunk]
                                if chunk_center_a.dot(plane_n_in_a) + plane_d0 <= chunk_radius:
                                    i_v_chunk_base = i_vchunk_ * CHUNK_SIZE
                                    for i_lane_ in range(n_lane_iters):
                                        i_v_local = i_v_chunk_base + (i_lane if qd.static(is_coop) else i_lane_)
                                        if i_v_local < n_verts:
                                            i_v_pn = i_v_pn_start + i_v_local
                                            v_a = _func_load_curved_vert_pos(i_v_pn, collider_info)
                                            sd = v_a.dot(plane_n_in_a) + plane_d0
                                            if sd < 0.0:
                                                i_slot_hit, hit_pen, hit_pos, hit_normal = _func_eval_curved_vert_hit(
                                                    i_phase,
                                                    i_v_pn,
                                                    i_ga,
                                                    sd,
                                                    v_a,
                                                    qd.Vector.zero(gs.qd_float, 3),
                                                    plane_n_b,
                                                    plane_n_in_a,
                                                    dyn_info,
                                                    collider_info,
                                                )
                                                if qd.static(not is_coop):
                                                    if i_slot_hit >= 0:
                                                        _func_accumulate_curved_slot(
                                                            i_slot_hit, hit_pen, hit_pos, hit_normal, sh_slots
                                                        )
                            if qd.static(is_coop):
                                _func_flush_curved_hits_coop(
                                    tid,
                                    i_slot_hit,
                                    hit_pen,
                                    hit_pos,
                                    hit_normal,
                                    sh_slots,
                                    stage,
                                    BLOCK_DIM=BLOCK_DIM,
                                )
                    elif type_jb == gs.GEOM_TYPE.BOX:
                        box_half_ext = 0.5 * dyn_info.geoms.data[j_gb][:3]
                        for i_chunk_ in range((n_vchunks + N_WARPS - 1) // N_WARPS):
                            i_slot_hit = -1
                            hit_pen = 0.0
                            hit_pos = qd.Vector.zero(gs.qd_float, 3)
                            hit_normal = qd.Vector.zero(gs.qd_float, 3)
                            i_vchunk_ = i_chunk_ * N_WARPS + i_warp
                            if i_vchunk_ < n_vchunks:
                                i_vchunk = i_vchunk_start + i_vchunk_
                                chunk_center_a = collider_info.mesh_pseudonormals.vert_chunks_center[i_vchunk]
                                chunk_radius = collider_info.mesh_pseudonormals.vert_chunks_radius[i_vchunk]
                                chunk_center_b = R_ab @ chunk_center_a + trans_ab
                                if (qd.abs(chunk_center_b) <= box_half_ext + chunk_radius).all():
                                    i_v_chunk_base = i_vchunk_ * CHUNK_SIZE
                                    for i_lane_ in range(n_lane_iters):
                                        i_v_local = i_v_chunk_base + (i_lane if qd.static(is_coop) else i_lane_)
                                        if i_v_local < n_verts:
                                            i_v_pn = i_v_pn_start + i_v_local
                                            v_a = _func_load_curved_vert_pos(i_v_pn, collider_info)
                                            pos_b = R_ab @ v_a + trans_ab
                                            if (qd.abs(pos_b) < box_half_ext).all():
                                                sd, grad_b = sdf.func_box_sdf_and_grad(
                                                    pos_b, box_half_ext, EPS, need_grad=True
                                                )
                                                grad_norm = grad_b.norm()
                                                if sd < 0.0 and grad_norm > EPS:
                                                    normal_b = grad_b / grad_norm
                                                    normal_in_jga = R_ab.transpose() @ normal_b
                                                    i_slot_hit, hit_pen, hit_pos, hit_normal = (
                                                        _func_eval_curved_vert_hit(
                                                            i_phase,
                                                            i_v_pn,
                                                            i_ga,
                                                            sd,
                                                            v_a,
                                                            pos_b,
                                                            normal_b,
                                                            normal_in_jga,
                                                            dyn_info,
                                                            collider_info,
                                                        )
                                                    )
                                                    if qd.static(not is_coop):
                                                        if i_slot_hit >= 0:
                                                            _func_accumulate_curved_slot(
                                                                i_slot_hit, hit_pen, hit_pos, hit_normal, sh_slots
                                                            )
                            if qd.static(is_coop):
                                _func_flush_curved_hits_coop(
                                    tid,
                                    i_slot_hit,
                                    hit_pen,
                                    hit_pos,
                                    hit_normal,
                                    sh_slots,
                                    stage,
                                    BLOCK_DIM=BLOCK_DIM,
                                )
                    else:
                        # Fold diagonal T_mesh_to_sdf (1 / cell_size) into R_ab and trans_ab once per phase, and cull
                        # both chunks and individual vertices against j_gb's exact mesh AABB (clamped to the SDF grid)
                        # to skip the 20% SDF padding band around every mesh.
                        T_sdf = sdf_info.geoms_info.T_mesh_to_sdf[j_gb]
                        sdf_scale = qd.Vector([T_sdf[0, 0], T_sdf[1, 1], T_sdf[2, 2]], dt=gs.qd_float)
                        R_a_to_sdf = qd.Matrix(
                            [
                                [sdf_scale[0] * R_ab[0, 0], sdf_scale[0] * R_ab[0, 1], sdf_scale[0] * R_ab[0, 2]],
                                [sdf_scale[1] * R_ab[1, 0], sdf_scale[1] * R_ab[1, 1], sdf_scale[1] * R_ab[1, 2]],
                                [sdf_scale[2] * R_ab[2, 0], sdf_scale[2] * R_ab[2, 1], sdf_scale[2] * R_ab[2, 2]],
                            ],
                            dt=gs.qd_float,
                        )
                        trans_a_to_sdf = trans_ab * sdf_scale + T_sdf[:3, 3]
                        i_tile_idx_start_b = sdf_info.geoms_info.sdf_tile_idx_start[j_gb]
                        aabb_min_sdf = qd.max(rigid_info.geoms_AABB0[j_gb, 0] * sdf_scale + T_sdf[:3, 3], 0.0)
                        aabb_max_sdf = qd.min(
                            rigid_info.geoms_AABB0[j_gb, 7] * sdf_scale + T_sdf[:3, 3],
                            qd.cast(sdf_info.geoms_info.sdf_res[j_gb] - 1, gs.qd_float),
                        )

                        for i_chunk_ in range((n_vchunks + N_WARPS - 1) // N_WARPS):
                            i_slot_hit = -1
                            hit_pen = 0.0
                            hit_pos = qd.Vector.zero(gs.qd_float, 3)
                            hit_normal = qd.Vector.zero(gs.qd_float, 3)
                            i_vchunk_ = i_chunk_ * N_WARPS + i_warp
                            if i_vchunk_ < n_vchunks:
                                i_vchunk = i_vchunk_start + i_vchunk_
                                chunk_center_a = collider_info.mesh_pseudonormals.vert_chunks_center[i_vchunk]
                                chunk_radius = collider_info.mesh_pseudonormals.vert_chunks_radius[i_vchunk]
                                chunk_center_sdf = R_a_to_sdf @ chunk_center_a + trans_a_to_sdf
                                d_aabb_b = (
                                    qd.max(aabb_min_sdf - chunk_center_sdf, 0.0)
                                    + qd.max(chunk_center_sdf - aabb_max_sdf, 0.0)
                                ) * sdf_info.geoms_info.sdf_cell_size[j_gb]
                                is_chunk_active = d_aabb_b.norm_sqr() <= chunk_radius**2
                                # Sparse grids carry tile_min bounds; dense grids are compact and skip coarse-grid cull
                                if is_chunk_active and i_tile_idx_start_b >= 0:
                                    if (chunk_center_sdf > 0.0).all() and (
                                        chunk_center_sdf < qd.cast(sdf_info.geoms_info.sdf_res[j_gb] - 1, gs.qd_float)
                                    ).all():
                                        if sdf.func_sdf_fast_lower_bound(j_gb, chunk_center_sdf, sdf_info) > (
                                            chunk_radius
                                        ):
                                            is_chunk_active = False
                                if is_chunk_active:
                                    i_v_chunk_base = i_vchunk_ * CHUNK_SIZE
                                    for i_lane_ in range(n_lane_iters):
                                        i_v_local = i_v_chunk_base + (i_lane if qd.static(is_coop) else i_lane_)
                                        if i_v_local < n_verts:
                                            i_v_pn = i_v_pn_start + i_v_local
                                            v_a = _func_load_curved_vert_pos(i_v_pn, collider_info)
                                            pos_sdf = R_a_to_sdf @ v_a + trans_a_to_sdf
                                            if (pos_sdf > aabb_min_sdf).all() and (pos_sdf < aabb_max_sdf).all():
                                                is_below = False
                                                sd_val = 0.0
                                                grad_b = qd.Vector.zero(gs.qd_float, 3)
                                                if qd.static(is_coop):
                                                    is_below, sd_val, grad_b = sdf.func_true_sdf_if_negative_precomp(
                                                        j_gb,
                                                        i_tile_idx_start_b,
                                                        pos_sdf,
                                                        sdf_info,
                                                        need_grad=True,
                                                    )
                                                else:
                                                    is_below, _, _ = sdf.func_true_sdf_if_negative_precomp(
                                                        j_gb,
                                                        i_tile_idx_start_b,
                                                        pos_sdf,
                                                        sdf_info,
                                                        need_grad=False,
                                                    )
                                                    if is_below:
                                                        _, sd_val, grad_b = sdf.func_true_sdf_if_negative_precomp(
                                                            j_gb,
                                                            i_tile_idx_start_b,
                                                            pos_sdf,
                                                            sdf_info,
                                                            need_grad=True,
                                                        )
                                                if is_below:
                                                    grad_norm = grad_b.norm()
                                                    if grad_norm > EPS:
                                                        cell_size_b = sdf_info.geoms_info.sdf_cell_size[j_gb]
                                                        normal_b = grad_b / grad_norm
                                                        normal_in_jga = R_a_to_sdf.transpose() @ (
                                                            normal_b * cell_size_b
                                                        )
                                                        pos_b = (
                                                            pos_sdf - sdf_info.geoms_info.T_mesh_to_sdf[j_gb][:3, 3]
                                                        ) * cell_size_b
                                                        i_slot_hit, hit_pen, hit_pos, hit_normal = (
                                                            _func_eval_curved_vert_hit(
                                                                i_phase,
                                                                i_v_pn,
                                                                i_ga,
                                                                sd_val,
                                                                v_a,
                                                                pos_b,
                                                                normal_b,
                                                                normal_in_jga,
                                                                dyn_info,
                                                                collider_info,
                                                            )
                                                        )
                                                        if qd.static(not is_coop):
                                                            if i_slot_hit >= 0:
                                                                _func_accumulate_curved_slot(
                                                                    i_slot_hit, hit_pen, hit_pos, hit_normal, sh_slots
                                                                )
                            if qd.static(is_coop):
                                _func_flush_curved_hits_coop(
                                    tid,
                                    i_slot_hit,
                                    hit_pen,
                                    hit_pos,
                                    hit_normal,
                                    sh_slots,
                                    stage,
                                    BLOCK_DIM=BLOCK_DIM,
                                )

            if qd.static(is_coop):
                qd.simt.block.sync()
            pos_a = dyn_state.geoms.pos[i_ga, i_b]
            quat_a = dyn_state.geoms.quat[i_ga, i_b]
            tol = collider_info.MC_TOLERANCE[None] * func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
            _func_emit_slot_contacts(
                i_ga,
                i_gb,
                i_b,
                i_pair_,
                tid,
                0,
                tol,
                pos_a,
                quat_a,
                dyn_info.geoms.center[i_ga],
                sh_slots,
                emit,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                is_local_a_frame=True,
                is_coop=is_coop,
                BLOCK_DIM=BLOCK_DIM,
                is_weighted=True,
                errno=errno,
            )
            if qd.static(is_coop):
                qd.simt.block.sync()


@qd.func
def _func_eval_curved_face_hit(
    i_ga: int,
    j_gb: int,
    i_b: int,
    v0_b: qd.types.vector(3),
    v1_b: qd.types.vector(3),
    v2_b: qd.types.vector(3),
    phase_sign: float,
    pair_scale: float,
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    sdf_info: SDFInfo,
):
    """Run Frank-Wolfe on one large triangle in j_gb's local frame and return any penetrating interior hit."""
    BACKFACE_COS_MAX = qd.static(0.5)
    EPS = rigid_info.EPS[None]
    i_slot_hit = -1
    hit_pen = 0.0
    hit_pos_rel = qd.Vector.zero(gs.qd_float, 3)
    hit_normal_w = qd.Vector.zero(gs.qd_float, 3)
    tri = qd.Struct(v0=v0_b, v1=v1_b, v2=v2_b, normal=qd.Vector.zero(gs.qd_float, 3))
    fw = _func_fw_triangle_vs_sdf(
        j_gb,
        dyn_info.geoms.center[j_gb],
        accept_margin=0.0,
        geom_scale=pair_scale,
        tri=tri,
        geoms_info=dyn_info.geoms,
        rigid_info=rigid_info,
        sdf_info=sdf_info,
        is_curved_only=True,
    )
    if fw.is_cand:
        grad_norm = fw.grad.norm()
        if grad_norm > EPS:
            normal_b = fw.grad / grad_norm
            tri_normal_b = triangle_face_normal(v0_b, v1_b, v2_b, EPS)
            if tri_normal_b.dot(normal_b) < BACKFACE_COS_MAX:
                pos_a = dyn_state.geoms.pos[i_ga, i_b]
                phase = qd.Struct(
                    pos_jb=dyn_state.geoms.pos[j_gb, i_b],
                    quat_jb=dyn_state.geoms.quat[j_gb, i_b],
                    pos_a=pos_a,
                    quat_a=dyn_state.geoms.quat[i_ga, i_b],
                    center_a_local=dyn_info.geoms.center[i_ga],
                    phase_sign=phase_sign,
                )
                hit = _func_map_hit_to_cone(fw.pos, fw.sd, normal_b, phase)
                i_quad = (1 if hit.proj_u >= 0.0 else 0) * 2 + (1 if hit.proj_v >= 0.0 else 0)
                # Accumulate offsets from pos_a so fp32 weighted sums stay translation-invariant
                i_slot_hit = hit.i_cone * 4 + i_quad
                hit_pen = hit.pen
                hit_pos_rel = hit.pos - pos_a
                hit_normal_w = hit.normal
    return i_slot_hit, hit_pen, hit_pos_rel, hit_normal_w


@qd.func
def _func_merge_existing_slot_contact(
    i_c_ex_: int,
    i_ga: int,
    i_b: int,
    n_existing: int,
    tol_sq: float,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    center_a_local: qd.types.vector(3),
    sh_slots: qd.template(),
    emit: qd.template(),
    collider_state: ColliderState,
    is_ex_half_merged: bool,
):
    """Merge a large-face slot colliding with an existing vertex-pass contact unless blending creates a duplicate."""
    MIN_MEAN_NORMAL_NORM = qd.static(0.1)
    i_c = emit.idx[i_c_ex_]
    c_pos_w = collider_state.contact_data.pos[i_c, i_b]
    c_normal_w = collider_state.contact_data.normal[i_c, i_b]
    c_pen = collider_state.contact_data.penetration[i_c, i_b]
    sign_ex = 1.0 if collider_state.contact_data.geom_a_idx[i_c, i_b] == i_ga else -1.0
    c_normal_in_a = gu.qd_inv_transform_by_quat(sign_ex * c_normal_w, quat_a)
    c_pos_in_a = gu.qd_inv_transform_by_trans_quat(c_pos_w, pos_a, quat_a) - center_a_local
    i_cone_ex = _func_normal_to_cone_26(c_normal_in_a)
    tu_ex, tv_ex = _func_cone_tangent_basis(i_cone_ex)
    i_half_ex = 1 if c_pos_in_a.dot(tu_ex) >= 0.0 else 0
    i_quad_ex = i_half_ex * 2 + (0 if is_ex_half_merged else (1 if c_pos_in_a.dot(tv_ex) >= 0.0 else 0))
    i_slot_ex = i_cone_ex * 4 + i_quad_ex
    w_slot = sh_slots[i_slot_ex, CONTACT_SLOT.W]
    if w_slot > 0.0:
        pen_slot = sh_slots[i_slot_ex, CONTACT_SLOT.PEN]
        w_ex = c_pen**2
        w_tot = w_ex + w_slot
        inv_w = 1.0 / w_tot
        c_pos_rel = c_pos_w - pos_a
        pos_blended = qd.Vector(
            [
                pos_a[j] + (w_ex * c_pos_rel[j] + sh_slots[i_slot_ex, CONTACT_SLOT.POS + j]) * inv_w
                for j in qd.static(range(3))
            ],
            dt=gs.qd_float,
        )
        normal_blended = qd.Vector(
            [
                (w_ex * c_normal_w[j] + sign_ex * sh_slots[i_slot_ex, CONTACT_SLOT.NORMAL + j]) * inv_w
                for j in qd.static(range(3))
            ],
            dt=gs.qd_float,
        )
        normal_norm = normal_blended.norm()
        if normal_norm > MIN_MEAN_NORMAL_NORM:
            is_dup = False
            for i_other_ in range(n_existing):
                if i_other_ != i_c_ex_:
                    other_pos = qd.Vector([emit.pos[i_other_, j] for j in qd.static(range(3))], dt=gs.qd_float)
                    if (pos_blended - other_pos).norm_sqr() < tol_sq:
                        is_dup = True
            if not is_dup:
                collider_state.contact_data.pos[i_c, i_b] = pos_blended
                collider_state.contact_data.normal[i_c, i_b] = normal_blended / normal_norm
                collider_state.contact_data.penetration[i_c, i_b] = qd.max(c_pen, pen_slot)
                for j in qd.static(range(3)):
                    emit.pos[i_c_ex_, j] = pos_blended[j]
        sh_slots[i_slot_ex, CONTACT_SLOT.W] = 0.0
        sh_slots[i_slot_ex, CONTACT_SLOT.PEN] = 0.0


@qd.func
def _func_curved_faces_pair_loop(
    i_sb: int,
    tid: int,
    sh_slots: qd.template(),
    stage: qd.template(),
    emit: qd.template(),
    sh_fw_idx: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    B: int,
    n_splits: int,
    max_broad_pairs: int,
    is_coop: qd.template(),
    BLOCK_DIM: qd.template(),
    errno: qd.Tensor,
):
    N_SLOTS = qd.static(26 * 4)
    FW_FLUSH_THRESH = qd.static(BLOCK_DIM * 2)
    MAX_FULL_QUAD_CONES = qd.static(8)
    MAX_CONTACTS = qd.static(
        collider_config.max_contacts_per_nonconvex_pair if rigid_config.enable_multi_contact else 1
    )
    EPS = rigid_info.EPS[None]
    i_split, i_b = i_sb // B, i_sb % B
    n_pairs = qd.min(collider_state.n_broad_pairs[i_b], max_broad_pairs)
    i_pair_start = i_split * n_pairs // n_splits if qd.static(is_coop) else i_split
    i_pair_end = (i_split + 1) * n_pairs // n_splits if qd.static(is_coop) else qd.min(i_split + 1, n_pairs)

    for i_pair_ in range(i_pair_start, i_pair_end):
        broad_pair = collider_state.broad_pairs_idx[i_pair_, i_b]
        i_ga, i_gb = broad_pair[0], broad_pair[1]
        i_pair = collider_info.geom_pair_idx[i_ga, i_gb]
        pair_flags = collider_info.valid_pairs_nonconvex_flags[i_pair]
        if (pair_flags & int(NONCONVEX_PAIR_FLAG.IS_NONCONVEX)) != 0 and (
            pair_flags & int(NONCONVEX_PAIR_FLAG.IS_REFINED)
        ) == 0:
            if i_ga > i_gb:
                i_ga, i_gb = i_gb, i_ga
            if (pair_flags & int(NONCONVEX_PAIR_FLAG.SWAP)) != 0:
                i_ga, i_gb = i_gb, i_ga

            n_large_a = (
                collider_info.mesh_pseudonormals.geoms_large_face_end[i_ga]
                - collider_info.mesh_pseudonormals.geoms_large_face_start[i_ga]
            )
            n_large_b = (
                collider_info.mesh_pseudonormals.geoms_large_face_end[i_gb]
                - collider_info.mesh_pseudonormals.geoms_large_face_start[i_gb]
            )
            has_work = (n_large_a > 0 and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.PLANE) or (
                n_large_b > 0 and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE
            )
            if has_work:
                pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)

                has_hit = 0
                if qd.static(is_coop):
                    if tid < 5:
                        emit.meta[tid] = 0
                    for i_chunk_ in range((N_SLOTS + BLOCK_DIM - 1) // BLOCK_DIM):
                        i_slot = i_chunk_ * BLOCK_DIM + tid
                        if i_slot < N_SLOTS:
                            for j in qd.static(range(CONTACT_SLOT.STRIDE)):
                                sh_slots[i_slot, j] = 0.0
                    qd.simt.block.sync()
                else:
                    for i_slot in range(N_SLOTS):
                        for j in qd.static(range(CONTACT_SLOT.STRIDE)):
                            sh_slots[i_slot, j] = 0.0

                for i_phase in range(2):
                    j_ga = i_ga if i_phase == 0 else i_gb
                    j_gb = i_gb if i_phase == 0 else i_ga
                    i_f_large_start = collider_info.mesh_pseudonormals.geoms_large_face_start[j_ga]
                    n_large_faces = collider_info.mesh_pseudonormals.geoms_large_face_end[j_ga] - i_f_large_start
                    if (
                        n_large_faces > 0
                        and dyn_info.geoms.type[j_ga] != gs.GEOM_TYPE.PLANE
                        and dyn_info.geoms.type[j_gb] != gs.GEOM_TYPE.PLANE
                    ):
                        # Compute R_ab and trans_ab without keeping world poses live across Frank-Wolfe; reload poses
                        # from L1-cached dyn_state only on the rare interior hits and at contact emission.
                        quat_jb_inv = gu.qd_inv_quat(dyn_state.geoms.quat[j_gb, i_b])
                        quat_ab = gu.qd_transform_quat_by_quat(dyn_state.geoms.quat[j_ga, i_b], quat_jb_inv)
                        trans_ab = gu.qd_transform_by_quat(
                            dyn_state.geoms.pos[j_ga, i_b] - dyn_state.geoms.pos[j_gb, i_b], quat_jb_inv
                        )
                        R_ab = gu.qd_quat_to_R(quat_ab, EPS)
                        phase_sign = 1.0 if i_phase == 0 else -1.0

                        n_face_chunks = (n_large_faces + BLOCK_DIM - 1) // BLOCK_DIM
                        for i_chunk_ in range(n_face_chunks):
                            i_f_large_ = i_chunk_ * BLOCK_DIM + tid
                            is_fw_cand = False
                            i_f = -1
                            if i_f_large_ < n_large_faces:
                                i_f = collider_info.mesh_pseudonormals.large_faces_idx[i_f_large_start + i_f_large_]
                                fv = dyn_info.faces.verts_idx[i_f]
                                v0_b = R_ab @ dyn_info.verts.init_pos[fv[0]] + trans_ab
                                v1_b = R_ab @ dyn_info.verts.init_pos[fv[1]] + trans_ab
                                v2_b = R_ab @ dyn_info.verts.init_pos[fv[2]] + trans_ab
                                tri_min = qd.min(qd.min(v0_b, v1_b), v2_b)
                                tri_max = qd.max(qd.max(v0_b, v1_b), v2_b)
                                if func_aabb_intersects_aabb(
                                    tri_min,
                                    tri_max,
                                    rigid_info.geoms_AABB0[j_gb, 0],
                                    rigid_info.geoms_AABB0[j_gb, 7],
                                ):
                                    if qd.static(is_coop):
                                        is_fw_cand = True
                                    else:
                                        i_slot_hit, hit_pen, hit_pos_rel, hit_normal_w = _func_eval_curved_face_hit(
                                            i_ga,
                                            j_gb,
                                            i_b,
                                            v0_b,
                                            v1_b,
                                            v2_b,
                                            phase_sign,
                                            pair_scale,
                                            dyn_state,
                                            dyn_info,
                                            rigid_info,
                                            sdf_info,
                                        )
                                        if i_slot_hit >= 0:
                                            _func_accumulate_curved_slot(
                                                i_slot_hit, hit_pen, hit_pos_rel, hit_normal_w, sh_slots
                                            )
                                            has_hit = 1

                            # Compact AABB-passing faces deterministically and flush every 2 chunks (at most
                            # 2 * BLOCK_DIM = 128 new entries while n_fw < 128, so 256-entry sh_fw_idx cannot overflow).
                            if qd.static(is_coop):
                                fw_val = 1 if is_fw_cand else 0
                                fw_incl, fw_total = _func_block_scan_coop(
                                    tid, fw_val, stage.warp_counts, BLOCK_DIM=BLOCK_DIM
                                )
                                if fw_total > 0:
                                    n_fw_base = emit.meta[4]
                                    if is_fw_cand:
                                        sh_fw_idx[n_fw_base + fw_incl - 1] = i_f
                                    qd.simt.block.sync()
                                    if tid == 0:
                                        emit.meta[4] = n_fw_base + fw_total
                                    qd.simt.block.sync()
                                if (i_chunk_ & 1) == 1 or i_chunk_ == n_face_chunks - 1:
                                    n_fw = emit.meta[4]
                                    if n_fw >= FW_FLUSH_THRESH or (i_chunk_ == n_face_chunks - 1 and n_fw > 0):
                                        for i_fw_chunk in range((n_fw + BLOCK_DIM - 1) // BLOCK_DIM):
                                            i_slot_hit = -1
                                            hit_pen = 0.0
                                            hit_pos_rel = qd.Vector.zero(gs.qd_float, 3)
                                            hit_normal_w = qd.Vector.zero(gs.qd_float, 3)
                                            i_fw = i_fw_chunk * BLOCK_DIM + tid
                                            if i_fw < n_fw:
                                                i_f_fw = sh_fw_idx[i_fw]
                                                fv = dyn_info.faces.verts_idx[i_f_fw]
                                                v0_b = R_ab @ dyn_info.verts.init_pos[fv[0]] + trans_ab
                                                v1_b = R_ab @ dyn_info.verts.init_pos[fv[1]] + trans_ab
                                                v2_b = R_ab @ dyn_info.verts.init_pos[fv[2]] + trans_ab
                                                i_slot_hit, hit_pen, hit_pos_rel, hit_normal_w = (
                                                    _func_eval_curved_face_hit(
                                                        i_ga,
                                                        j_gb,
                                                        i_b,
                                                        v0_b,
                                                        v1_b,
                                                        v2_b,
                                                        phase_sign,
                                                        pair_scale,
                                                        dyn_state,
                                                        dyn_info,
                                                        rigid_info,
                                                        sdf_info,
                                                    )
                                                )
                                            n_fw_hits = _func_flush_curved_hits_coop(
                                                tid,
                                                i_slot_hit,
                                                hit_pen,
                                                hit_pos_rel,
                                                hit_normal_w,
                                                sh_slots,
                                                stage,
                                                BLOCK_DIM=BLOCK_DIM,
                                            )
                                            if n_fw_hits > 0 and tid == 0:
                                                emit.meta[2] = 1
                                        qd.simt.block.sync()
                                        if tid == 0:
                                            emit.meta[4] = 0
                                        qd.simt.block.sync()

                if qd.static(is_coop):
                    has_hit = emit.meta[2]

                if has_hit != 0:
                    pos_a = dyn_state.geoms.pos[i_ga, i_b]
                    quat_a = dyn_state.geoms.quat[i_ga, i_b]
                    tol = collider_info.MC_TOLERANCE[None] * pair_scale
                    center_a_local = dyn_info.geoms.center[i_ga]
                    # Collect contacts already emitted for this pair by the vertex pass, merge any colliding cone slots
                    # in place, and seed the deduplication buffer so vertex + large-face passes match a single pass.
                    n_contacts_hib = collider_state.n_contacts_hibernated[i_b]
                    n_contacts = collider_state.n_contacts_curved_verts[i_b]
                    n_live = qd.max(n_contacts - n_contacts_hib, 0)
                    n_existing = 0
                    ex_cone_mask = 0
                    if qd.static(is_coop):
                        if tid == 0:
                            emit.meta[2] = 0
                        qd.simt.block.sync()
                        for i_chunk_ in range((n_live + BLOCK_DIM - 1) // BLOCK_DIM):
                            i_c = n_contacts_hib + i_chunk_ * BLOCK_DIM + tid
                            is_ex_match = False
                            c_cone_bit = 0
                            if i_c < n_contacts:
                                c_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                                c_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                                if (c_ga == i_ga and c_gb == i_gb) or (c_ga == i_gb and c_gb == i_ga):
                                    is_ex_match = True
                                    c_normal_w = collider_state.contact_data.normal[i_c, i_b]
                                    sign_ex = 1.0 if c_ga == i_ga else -1.0
                                    c_normal_in_a = gu.qd_inv_transform_by_quat(sign_ex * c_normal_w, quat_a)
                                    c_cone_bit = 1 << _func_normal_to_cone_26(c_normal_in_a)
                            ex_val = 1 if is_ex_match else 0
                            ex_incl, ex_total = _func_block_scan_coop(
                                tid, ex_val, stage.warp_counts, BLOCK_DIM=BLOCK_DIM
                            )
                            if ex_total > 0:
                                n_ex_base = emit.meta[3]
                                if is_ex_match:
                                    i_ex = n_ex_base + ex_incl - 1
                                    if i_ex < MAX_CONTACTS:
                                        emit.idx[i_ex] = i_c
                                        qd.atomic_or(emit.meta[2], c_cone_bit)
                                qd.simt.block.sync()
                                if tid == 0:
                                    emit.meta[3] = n_ex_base + ex_total
                                qd.simt.block.sync()
                        n_existing = qd.min(emit.meta[3], MAX_CONTACTS)
                        ex_cone_mask = emit.meta[2]
                    else:
                        for i_c in range(n_contacts_hib, n_contacts):
                            c_ga = collider_state.contact_data.geom_a_idx[i_c, i_b]
                            c_gb = collider_state.contact_data.geom_b_idx[i_c, i_b]
                            if (c_ga == i_ga and c_gb == i_gb) or (c_ga == i_gb and c_gb == i_ga):
                                if n_existing < MAX_CONTACTS:
                                    emit.idx[n_existing] = i_c
                                    c_normal_w = collider_state.contact_data.normal[i_c, i_b]
                                    sign_ex = 1.0 if c_ga == i_ga else -1.0
                                    c_normal_in_a = gu.qd_inv_transform_by_quat(sign_ex * c_normal_w, quat_a)
                                    ex_cone_mask = ex_cone_mask | (1 << _func_normal_to_cone_26(c_normal_in_a))
                                    n_existing += 1

                    n_ex_cones = 0
                    for i_cone in range(26):
                        n_ex_cones += (ex_cone_mask >> i_cone) & 1
                    is_ex_half_merged = False
                    if qd.static(MAX_CONTACTS > 1):
                        is_ex_half_merged = n_ex_cones > MAX_FULL_QUAD_CONES
                    if is_ex_half_merged:
                        if qd.static(is_coop):
                            if tid < 26:
                                _func_merge_cone_halves(tid, sh_slots)
                            qd.simt.block.sync()
                        else:
                            for i_cone in range(26):
                                _func_merge_cone_halves(i_cone, sh_slots)

                    # Seed dedup buffer with existing vertex-pass contacts before merging colliding large-face slots
                    # sequentially so an in-place blend cannot move one contact within tol of another existing contact.
                    for i_chunk_ in range((n_existing + BLOCK_DIM - 1) // BLOCK_DIM):
                        i_c_ex_ = i_chunk_ * BLOCK_DIM + tid
                        if i_c_ex_ < n_existing:
                            i_c = emit.idx[i_c_ex_]
                            c_pos_w = collider_state.contact_data.pos[i_c, i_b]
                            for j in qd.static(range(3)):
                                emit.pos[i_c_ex_, j] = c_pos_w[j]
                    if qd.static(is_coop):
                        qd.simt.block.sync()

                    is_merge_owner = True
                    if qd.static(is_coop):
                        is_merge_owner = tid == 0
                    if is_merge_owner:
                        tol_sq = tol**2
                        for i_c_ex_ in range(n_existing):
                            _func_merge_existing_slot_contact(
                                i_c_ex_,
                                i_ga,
                                i_b,
                                n_existing,
                                tol_sq,
                                pos_a,
                                quat_a,
                                center_a_local,
                                sh_slots,
                                emit,
                                collider_state,
                                is_ex_half_merged=is_ex_half_merged,
                            )
                    if qd.static(is_coop):
                        qd.simt.block.sync()

                    if qd.static(MAX_CONTACTS == 1):
                        if n_existing == 1:
                            # With a single contact allowed per pair, replace the vertex-pass contact in place if a
                            # non-colliding large-face slot is strictly deeper.
                            is_owner = True
                            if qd.static(is_coop):
                                is_owner = tid == 0
                            if is_owner:
                                MIN_MEAN_NORMAL_NORM = qd.static(0.1)
                                i_c_0 = emit.idx[0]
                                pen_best = collider_state.contact_data.penetration[i_c_0, i_b]
                                i_slot_best = -1
                                normal_best = qd.Vector.zero(gs.qd_float, 3)
                                pos_best = qd.Vector.zero(gs.qd_float, 3)
                                for i_slot in range(N_SLOTS):
                                    w_slot = sh_slots[i_slot, CONTACT_SLOT.W]
                                    pen_slot = sh_slots[i_slot, CONTACT_SLOT.PEN]
                                    if w_slot > 0.0 and pen_slot > pen_best:
                                        inv_w = 1.0 / w_slot
                                        normal_mean = qd.Vector(
                                            [
                                                sh_slots[i_slot, CONTACT_SLOT.NORMAL + j] * inv_w
                                                for j in qd.static(range(3))
                                            ],
                                            dt=gs.qd_float,
                                        )
                                        normal_norm = normal_mean.norm()
                                        if normal_norm > MIN_MEAN_NORMAL_NORM:
                                            pen_best = pen_slot
                                            i_slot_best = i_slot
                                            normal_best = normal_mean / normal_norm
                                            pos_best = qd.Vector(
                                                [
                                                    pos_a[j] + sh_slots[i_slot, CONTACT_SLOT.POS + j] * inv_w
                                                    for j in qd.static(range(3))
                                                ],
                                                dt=gs.qd_float,
                                            )
                                if i_slot_best >= 0:
                                    sign_ex = (
                                        1.0 if collider_state.contact_data.geom_a_idx[i_c_0, i_b] == i_ga else -1.0
                                    )
                                    collider_state.contact_data.pos[i_c_0, i_b] = pos_best
                                    collider_state.contact_data.normal[i_c_0, i_b] = sign_ex * normal_best
                                    collider_state.contact_data.penetration[i_c_0, i_b] = pen_best
                            if qd.static(is_coop):
                                qd.simt.block.sync()

                    if n_existing < MAX_CONTACTS:
                        _func_emit_slot_contacts(
                            i_ga,
                            i_gb,
                            i_b,
                            i_pair_,
                            tid,
                            n_existing,
                            tol,
                            pos_a,
                            quat_a,
                            center_a_local,
                            sh_slots,
                            emit,
                            dyn_state,
                            collider_state,
                            dyn_info,
                            rigid_info,
                            collider_info,
                            rigid_config,
                            collider_config,
                            is_local_a_frame=False,
                            is_coop=is_coop,
                            BLOCK_DIM=BLOCK_DIM,
                            is_weighted=True,
                            errno=errno,
                        )
                        if qd.static(is_coop):
                            qd.simt.block.sync()


@qd.func
def _func_narrowphase_nonconvex_curved(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Non-convex narrowphase for curved mesh pairs: split Morton-chunk vertex scan and large-face Frank-Wolfe.

    Splitting vertex scanning from large-face Frank-Wolfe keeps the hot vertex kernel free of 5-primitive SDF dispatch
    and local-memory register spills while matching CPU and GPU up to floating-point rounding and reduction order.
    """
    N_CONES = qd.static(26)
    N_SLOTS = qd.static(N_CONES * 4)
    MAX_CONTACTS = qd.static(
        collider_config.max_contacts_per_nonconvex_pair if rigid_config.enable_multi_contact else 1
    )
    is_coop = qd.static(rigid_config.backend != gs.cpu and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL)
    BLOCK_DIM = qd.static(64 if is_coop else 1)
    B = collider_state.active_links_idx.shape[1]
    max_broad_pairs = collider_state.broad_pairs_idx.shape[0]
    # The pairs of an env are cut into splits, every pair detected by one block whose warps share its chunks. Pair costs
    # span orders of magnitude, so the splits outnumber the blocks the GPU holds at once 8 times, capped by the pairs an
    # env can hold, a block done early taking the next one. They run split by split over the envs, which keeps the
    # loaded splits of envs with few pairs side by side.
    n_splits = (
        qd.max(qd.min((8 * collider_config.n_gpu_cores // BLOCK_DIM + B - 1) // B, max_broad_pairs), 1)
        if qd.static(is_coop)
        else max_broad_pairs
    )

    qd.loop_config(
        name="narrowphase_nonconvex_curved_verts",
        serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
        block_dim=qd.static(BLOCK_DIM if is_coop else None),
    )
    # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
    for i_sb, tid in qd.ndrange(n_splits * B, BLOCK_DIM):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_sb % B], qd.u1)
        if qd.static(is_coop):
            sh_slots = qd.simt.block.SharedArray((N_SLOTS, CONTACT_SLOT.STRIDE), gs.qd_float)
            sh_stage = qd.Struct(
                slot=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
                pen=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                pos=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                normal=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                warp_counts=qd.simt.block.SharedArray((BLOCK_DIM // 32,), gs.qd_int),
            )
            sh_emit = qd.Struct(
                pos=qd.simt.block.SharedArray((MAX_CONTACTS, 3), gs.qd_float),
                idx=qd.simt.block.SharedArray((MAX_CONTACTS,), gs.qd_int),
                meta=qd.simt.block.SharedArray((2,), gs.qd_int),
            )
            if is_active:
                _func_curved_verts_pair_loop(
                    i_sb,
                    tid,
                    sh_slots,
                    sh_stage,
                    sh_emit,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=True,
                    BLOCK_DIM=BLOCK_DIM,
                    errno=errno,
                )
        else:
            if is_active:
                slots = qd.Matrix.zero(gs.qd_float, N_SLOTS, CONTACT_SLOT.STRIDE)
                stage = None
                emit = qd.Struct(
                    pos=qd.Matrix.zero(gs.qd_float, MAX_CONTACTS, 3),
                    idx=qd.Vector.zero(gs.qd_int, MAX_CONTACTS),
                    meta=qd.Vector.zero(gs.qd_int, 2),
                )
                _func_curved_verts_pair_loop(
                    i_sb,
                    tid,
                    slots,
                    stage,
                    emit,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=False,
                    BLOCK_DIM=BLOCK_DIM,
                    errno=errno,
                )

    qd.loop_config(
        name="snapshot_curved_verts_n_contacts",
        serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
    )
    for i_b in range(B):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_b], qd.u1)
        if is_active:
            collider_state.n_contacts_curved_verts[i_b] = qd.min(
                collider_state.n_contacts[i_b], collider_info.max_raw_contacts[None]
            )

    qd.loop_config(
        name="narrowphase_nonconvex_curved_faces",
        serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
        block_dim=qd.static(BLOCK_DIM if is_coop else None),
    )
    for i_sb, tid in qd.ndrange(n_splits * B, BLOCK_DIM):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_sb % B], qd.u1)
        if qd.static(is_coop):
            sh_slots = qd.simt.block.SharedArray((N_SLOTS, CONTACT_SLOT.STRIDE), gs.qd_float)
            sh_stage = qd.Struct(
                slot=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
                pen=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                pos=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                normal=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                warp_counts=qd.simt.block.SharedArray((BLOCK_DIM // 32,), gs.qd_int),
            )
            # meta: [0] n_active_cones / n_added, [1] n_valid / i_c_start, [2] has_hit / ex_cone_mask,
            # [3] n_existing pair contacts, [4] n_fw compacted candidates
            sh_emit = qd.Struct(
                pos=qd.simt.block.SharedArray((MAX_CONTACTS, 3), gs.qd_float),
                idx=qd.simt.block.SharedArray((MAX_CONTACTS,), gs.qd_int),
                meta=qd.simt.block.SharedArray((5,), gs.qd_int),
            )
            sh_fw_idx = qd.simt.block.SharedArray((BLOCK_DIM * 4,), gs.qd_int)
            if is_active:
                _func_curved_faces_pair_loop(
                    i_sb,
                    tid,
                    sh_slots,
                    sh_stage,
                    sh_emit,
                    sh_fw_idx,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=True,
                    BLOCK_DIM=BLOCK_DIM,
                    errno=errno,
                )
        else:
            if is_active:
                slots = qd.Matrix.zero(gs.qd_float, N_SLOTS, CONTACT_SLOT.STRIDE)
                stage = None
                emit = qd.Struct(
                    pos=qd.Matrix.zero(gs.qd_float, MAX_CONTACTS, 3),
                    idx=qd.Vector.zero(gs.qd_int, MAX_CONTACTS),
                    meta=qd.Vector.zero(gs.qd_int, 5),
                )
                sh_fw_idx = None
                _func_curved_faces_pair_loop(
                    i_sb,
                    tid,
                    slots,
                    stage,
                    emit,
                    sh_fw_idx,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=False,
                    BLOCK_DIM=BLOCK_DIM,
                    errno=errno,
                )


@qd.func
def _func_accumulate_refined_slot(
    pos_a: qd.types.vector(3),
    tilt_gain: float,
    hit: qd.template(),
    slots: qd.template(),
    is_polyhedral_pair: bool,
):
    """Accumulate a refined witness into 4 diagonal extreme slots + deepest anchor (polyhedral) or weighted quadrant."""
    if is_polyhedral_pair:
        INV_SQRT2 = qd.static(0.7071067811865476)
        diag_gain = tilt_gain * INV_SQRT2
        i_slot_start = hit.i_cone * 4
        for i_ext in qd.static(range(4)):
            sign_u = -1.0 if i_ext < 2 else 1.0
            sign_v = -1.0 if (i_ext % 2) == 0 else 1.0
            score = hit.pen + diag_gain * (sign_u * hit.proj_u + sign_v * hit.proj_v)
            i_slot = i_slot_start + i_ext
            if slots.data[i_slot, CONTACT_SLOT.PEN] <= 0.0 or score > slots.score[i_slot]:
                slots.score[i_slot] = score
                slots.data[i_slot, CONTACT_SLOT.PEN] = hit.pen
                for j in qd.static(range(3)):
                    slots.data[i_slot, CONTACT_SLOT.POS + j] = hit.pos[j]
                    slots.data[i_slot, CONTACT_SLOT.NORMAL + j] = hit.normal[j]
        if hit.pen > slots.deepest[hit.i_cone, CONTACT_SLOT.PEN]:
            slots.deepest[hit.i_cone, CONTACT_SLOT.PEN] = hit.pen
            for j in qd.static(range(3)):
                slots.deepest[hit.i_cone, CONTACT_SLOT.POS + j] = hit.pos[j]
                slots.deepest[hit.i_cone, CONTACT_SLOT.NORMAL + j] = hit.normal[j]
    else:
        i_quad = (1 if hit.proj_u >= 0.0 else 0) * 2 + (1 if hit.proj_v >= 0.0 else 0)
        i_slot = hit.i_cone * 4 + i_quad
        w_hit = hit.pen**2
        # Center weighted sums on pos_a so fp32 sums stay translation-invariant
        pos_rel = hit.pos - pos_a
        slots.data[i_slot, CONTACT_SLOT.W] = slots.data[i_slot, CONTACT_SLOT.W] + w_hit
        if hit.pen > slots.data[i_slot, CONTACT_SLOT.PEN]:
            slots.data[i_slot, CONTACT_SLOT.PEN] = hit.pen
        for j in qd.static(range(3)):
            slots.data[i_slot, CONTACT_SLOT.POS + j] = slots.data[i_slot, CONTACT_SLOT.POS + j] + w_hit * pos_rel[j]
            slots.data[i_slot, CONTACT_SLOT.NORMAL + j] = (
                slots.data[i_slot, CONTACT_SLOT.NORMAL + j] + w_hit * hit.normal[j]
            )


@qd.func
def _func_accumulate_refined_hits_coop(
    tid: int,
    pos_a: qd.types.vector(3),
    tilt_gain: float,
    hit: qd.template(),
    slots: qd.template(),
    rigid_config: qd.template(),
    is_polyhedral_pair: bool,
):
    """Reduce a 32-lane wave of refined witnesses directly into cone slots using warp-level SIMT primitives."""
    if is_polyhedral_pair:
        active_mask = su.qd_block_ballot(hit.i_cone >= 0)
        if active_mask != 0:
            INV_SQRT2 = qd.static(0.7071067811865476)
            diag_gain = tilt_gain * INV_SQRT2
            rem_mask = active_mask
            while rem_mask != 0:
                i_leader = qd.cast(qd.math.ffs(rem_mask), gs.qd_int) - 1
                i_cone_cur = su.qd_block_shuffle(hit.i_cone, i_leader)
                is_cur = hit.i_cone == i_cone_cur
                cur_mask = su.qd_block_ballot(is_cur)
                rem_mask = rem_mask ^ cur_mask

                i_slot_start = i_cone_cur * 4
                for i_ext in qd.static(range(4)):
                    sign_u = -1.0 if i_ext < 2 else 1.0
                    sign_v = -1.0 if (i_ext % 2) == 0 else 1.0
                    score = (
                        hit.pen + diag_gain * (sign_u * hit.proj_u + sign_v * hit.proj_v)
                        if is_cur
                        else gs.qd_float(-1e30)
                    )
                    max_score = su.qd_block_max(score)
                    i_slot = i_slot_start + i_ext
                    if slots.data[i_slot, CONTACT_SLOT.PEN] <= 0.0 or max_score > slots.score[i_slot]:
                        win_mask = su.qd_block_ballot(is_cur and score >= max_score)
                        i_win = qd.cast(qd.math.ffs(win_mask), gs.qd_int) - 1
                        if tid == i_win:
                            slots.score[i_slot] = score
                            slots.data[i_slot, CONTACT_SLOT.PEN] = hit.pen
                            for j in qd.static(range(3)):
                                slots.data[i_slot, CONTACT_SLOT.POS + j] = hit.pos[j]
                                slots.data[i_slot, CONTACT_SLOT.NORMAL + j] = hit.normal[j]

                pen_cur = hit.pen if is_cur else gs.qd_float(0.0)
                max_pen = su.qd_block_max(pen_cur)
                if max_pen > slots.deepest[i_cone_cur, CONTACT_SLOT.PEN]:
                    win_mask = su.qd_block_ballot(is_cur and pen_cur >= max_pen)
                    i_win = qd.cast(qd.math.ffs(win_mask), gs.qd_int) - 1
                    if tid == i_win:
                        slots.deepest[i_cone_cur, CONTACT_SLOT.PEN] = hit.pen
                        for j in qd.static(range(3)):
                            slots.deepest[i_cone_cur, CONTACT_SLOT.POS + j] = hit.pos[j]
                            slots.deepest[i_cone_cur, CONTACT_SLOT.NORMAL + j] = hit.normal[j]
            su.qd_warp_sync(rigid_config.backend)
    else:
        i_quad = (1 if hit.proj_u >= 0.0 else 0) * 2 + (1 if hit.proj_v >= 0.0 else 0)
        i_slot_lane = hit.i_cone * 4 + i_quad if hit.i_cone >= 0 else -1
        active_mask = su.qd_block_ballot(i_slot_lane >= 0)
        if active_mask != 0:
            w_lane = hit.pen**2 if i_slot_lane >= 0 else gs.qd_float(0.0)
            pos_rel = hit.pos - pos_a
            rem_mask = active_mask
            while rem_mask != 0:
                i_leader = qd.cast(qd.math.ffs(rem_mask), gs.qd_int) - 1
                i_slot_cur = su.qd_block_shuffle(i_slot_lane, i_leader)
                is_cur = i_slot_lane == i_slot_cur
                cur_mask = su.qd_block_ballot(is_cur)
                rem_mask = rem_mask ^ cur_mask

                w_sum = su.qd_block_sum(w_lane if is_cur else gs.qd_float(0.0))
                pen_max = su.qd_block_max(hit.pen if is_cur else gs.qd_float(0.0))
                if tid == 0:
                    slots.data[i_slot_cur, CONTACT_SLOT.W] = slots.data[i_slot_cur, CONTACT_SLOT.W] + w_sum
                    if pen_max > slots.data[i_slot_cur, CONTACT_SLOT.PEN]:
                        slots.data[i_slot_cur, CONTACT_SLOT.PEN] = pen_max
                for j in qd.static(range(3)):
                    pos_j = su.qd_block_sum(w_lane * pos_rel[j] if is_cur else gs.qd_float(0.0))
                    nrm_j = su.qd_block_sum(w_lane * hit.normal[j] if is_cur else gs.qd_float(0.0))
                    if tid == 0:
                        slots.data[i_slot_cur, CONTACT_SLOT.POS + j] = (
                            slots.data[i_slot_cur, CONTACT_SLOT.POS + j] + pos_j
                        )
                        slots.data[i_slot_cur, CONTACT_SLOT.NORMAL + j] = (
                            slots.data[i_slot_cur, CONTACT_SLOT.NORMAL + j] + nrm_j
                        )
            su.qd_warp_sync(rigid_config.backend)


@qd.func
def _func_refined_pair_loop(
    i_sb: int,
    tid: int,
    bvh: qd.template(),
    sh_cands: qd.template(),
    sh_tasks: qd.template(),
    slots: qd.template(),
    emit: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    B: int,
    n_splits: int,
    max_broad_pairs: int,
    is_coop: qd.template(),
    BLOCK_DIM: qd.template(),
    STACK_CAP: qd.template(),
    STACK_MULTI_POP_LIMIT: qd.template(),
    errno: qd.Tensor,
):
    N_CONES = qd.static(26)
    N_SLOTS = qd.static(N_CONES * 4)
    DEEPEST_MATCH_RATIO = qd.static(0.99)
    EDGE_LEAVING_COS = qd.static(0.95)
    EDGE_NORMAL_COS = qd.static(0.85)
    # First edge trace among the sub-candidates of a triangle, see _func_eval_sub_candidate
    SUB_EDGE_START = qd.static(4)
    EPS = rigid_info.EPS[None]
    i_split, i_b = i_sb // B, i_sb % B
    n_pairs = qd.min(collider_state.n_broad_pairs[i_b], max_broad_pairs)
    i_pair_start = i_split * n_pairs // n_splits if qd.static(is_coop) else i_split
    i_pair_end = (i_split + 1) * n_pairs // n_splits if qd.static(is_coop) else qd.min(i_split + 1, n_pairs)

    for i_pair_ in range(i_pair_start, i_pair_end):
        broad_pair = collider_state.broad_pairs_idx[i_pair_, i_b]
        i_ga, i_gb = broad_pair[0], broad_pair[1]
        i_pair = collider_info.geom_pair_idx[i_ga, i_gb]
        pair_flags = collider_info.valid_pairs_nonconvex_flags[i_pair]
        if (pair_flags & int(NONCONVEX_PAIR_FLAG.IS_NONCONVEX)) != 0 and (
            pair_flags & int(NONCONVEX_PAIR_FLAG.IS_REFINED)
        ) != 0:
            if i_ga > i_gb:
                i_ga, i_gb = i_gb, i_ga
            if (pair_flags & int(NONCONVEX_PAIR_FLAG.SWAP)) != 0:
                i_ga, i_gb = i_gb, i_ga

            pos_a = dyn_state.geoms.pos[i_ga, i_b]
            quat_a = dyn_state.geoms.quat[i_ga, i_b]
            pos_b = dyn_state.geoms.pos[i_gb, i_b]
            quat_b = dyn_state.geoms.quat[i_gb, i_b]
            pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
            tol = collider_info.MC_TOLERANCE[None] * pair_scale
            # Support tilt matches the coplanarity pruning tolerance: flat patches up to this tilt keep all 4
            # boundary corners, while any sphere of radius R stays within tilt_gain * R < MC_TOLERANCE * sqrt(3) * R
            # of its apex and collapses onto the single deepest contact during deepest-first deduplication.
            tilt_gain = qd.max(collider_info.contact_pruning_tolerance[None], collider_info.MC_TOLERANCE[None])
            center_a_local = dyn_info.geoms.center[i_ga]
            is_polyhedral_pair = not (
                _func_is_smooth_primitive(dyn_info.geoms.type[i_ga])
                or _func_is_smooth_primitive(dyn_info.geoms.type[i_gb])
            )
            n_subs = 10 if is_polyhedral_pair else SUB_EDGE_START

            if qd.static(is_coop):
                for i_chunk_ in range((N_SLOTS + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_slot = i_chunk_ * BLOCK_DIM + tid
                    if i_slot < N_SLOTS:
                        slots.score[i_slot] = -1e30
                        for j in qd.static(range(CONTACT_SLOT.STRIDE)):
                            slots.data[i_slot, j] = 0.0
                for i_chunk_ in range((N_CONES + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_cone = i_chunk_ * BLOCK_DIM + tid
                    if i_cone < N_CONES:
                        slots.deepest[i_cone, CONTACT_SLOT.PEN] = 0.0
                su.qd_warp_sync(rigid_config.backend)
            else:
                for i_slot in range(N_SLOTS):
                    slots.score[i_slot] = -1e30
                    for j in qd.static(range(CONTACT_SLOT.STRIDE)):
                        slots.data[i_slot, j] = 0.0
                for i_cone in range(N_CONES):
                    slots.deepest[i_cone, CONTACT_SLOT.PEN] = 0.0

            for i_phase in range(2):
                j_ga = i_ga if i_phase == 0 else i_gb
                j_gb = i_gb if i_phase == 0 else i_ga
                if dyn_info.geoms.type[j_ga] != gs.GEOM_TYPE.PLANE:
                    pos_ja = pos_a if i_phase == 0 else pos_b
                    quat_ja = quat_a if i_phase == 0 else quat_b
                    pos_jb = pos_b if i_phase == 0 else pos_a
                    quat_jb = quat_b if i_phase == 0 else quat_a
                    phase_sign = 1.0 if i_phase == 0 else -1.0
                    is_refine_b = (
                        (pair_flags & int(NONCONVEX_PAIR_FLAG.REFINE_B)) != 0
                        if i_phase == 0
                        else (pair_flags & int(NONCONVEX_PAIR_FLAG.REFINE_A)) != 0
                    )
                    phase = _func_pair_phase_setup(
                        j_ga,
                        j_gb,
                        pos_ja,
                        quat_ja,
                        pos_jb,
                        quat_jb,
                        pos_a,
                        quat_a,
                        center_a_local,
                        phase_sign,
                        dyn_info,
                        rigid_info,
                        sdf_info,
                        is_refine_b,
                        is_polyhedral_pair,
                    )
                    seed_hint_b = dyn_info.geoms.center[j_gb]
                    i_f_start = dyn_info.geoms.face_start[j_ga]
                    n_faces_ga = dyn_info.geoms.face_end[j_ga] - i_f_start
                    i_tree = meshes_trees.instances_tree_idx[j_ga]

                    if qd.static(is_coop):
                        # Small meshes (e.g. boxes with 12 faces) fit in one wave without BVH stack overhead
                        is_direct_faces = n_faces_ga <= BLOCK_DIM or i_tree < 0
                        n_stack = 0
                        n_leaves = 0
                        if is_direct_faces:
                            n_leaves = n_faces_ga
                            if tid < n_faces_ga:
                                bvh.leaves_idx[tid] = i_f_start + tid
                        else:
                            if tid == 0:
                                bvh.stack[0] = meshes_trees.trees_root_idx[i_tree]
                            n_stack = 1
                        su.qd_warp_sync(rigid_config.backend)

                        leaf_base = meshes_trees.instances_leaf_base[j_ga] if i_tree >= 0 else i_f_start
                        leaf_offset = meshes_trees.trees_leaf_offset[i_tree] if i_tree >= 0 else 0
                        vert_dedup_sq = (1e-4 * phase.diag_ja) ** 2
                        is_edge_stage = is_polyhedral_pair and dyn_info.geoms.type[j_gb] != gs.GEOM_TYPE.PLANE
                        n_stages = 3 if is_edge_stage else 2

                        while n_stack > 0 or n_leaves > 0:
                            if n_stack > 0 and n_leaves < BLOCK_DIM:
                                n_pop_max = BLOCK_DIM if n_stack <= STACK_MULTI_POP_LIMIT else 1
                                n_pop = qd.min(n_stack, n_pop_max)
                                i_stack_base = n_stack - n_pop
                                i_node = bvh.stack[i_stack_base + tid] if tid < n_pop else -1
                                su.qd_warp_sync(rigid_config.backend)
                                is_leaf_push = False
                                leaf_face = -1
                                is_node_push = False
                                child_right = -1
                                child_left = -1
                                if i_node >= 0:
                                    node_min = meshes_trees.tree.nodes_min[0, i_node]
                                    node_max = meshes_trees.tree.nodes_max[0, i_node]
                                    if func_aabb_intersects_aabb(node_min, node_max, phase.query_min, phase.query_max):
                                        if _func_is_bvh_node_kept(node_min, node_max, phase, dyn_info, sdf_info):
                                            i_left = meshes_trees.tree.nodes_left_idx[0, i_node]
                                            if i_left < 0:
                                                i_leaf = meshes_trees.tree.leaves_idx[0, i_node - leaf_offset]
                                                is_leaf_push = True
                                                leaf_face = leaf_base + i_leaf
                                            else:
                                                is_node_push = True
                                                child_right = meshes_trees.tree.nodes_right_idx[0, i_node]
                                                child_left = i_left
                                leaf_incl, leaf_total = su.qd_block_scan(1 if is_leaf_push else 0)
                                stack_incl, stack_total = su.qd_block_scan(2 if is_node_push else 0)
                                if is_leaf_push:
                                    bvh.leaves_idx[n_leaves + leaf_incl - 1] = leaf_face
                                if is_node_push:
                                    i_stack_write = i_stack_base + stack_incl - 2
                                    bvh.stack[i_stack_write] = child_right
                                    bvh.stack[i_stack_write + 1] = child_left
                                n_leaves = n_leaves + leaf_total
                                n_stack = i_stack_base + stack_total
                                su.qd_warp_sync(rigid_config.backend)

                            if n_leaves >= BLOCK_DIM or (n_stack == 0 and n_leaves > 0):
                                n_wave = qd.min(n_leaves, BLOCK_DIM)
                                i_leaf_start = n_leaves - n_wave
                                i_f = bvh.leaves_idx[i_leaf_start + tid] if tid < n_wave else -1
                                n_leaves = i_leaf_start
                                su.qd_warp_sync(rigid_config.backend)

                                tri = qd.Struct(
                                    v0=qd.Vector.zero(gs.qd_float, 3),
                                    v1=qd.Vector.zero(gs.qd_float, 3),
                                    v2=qd.Vector.zero(gs.qd_float, 3),
                                    normal=qd.Vector.zero(gs.qd_float, 3),
                                )
                                fw = qd.Struct(
                                    is_cand=False,
                                    pos=qd.Vector.zero(gs.qd_float, 3),
                                    sd=gs.qd_float(1.0),
                                    grad=qd.Vector.zero(gs.qd_float, 3),
                                    sd_v0=gs.qd_float(1.0),
                                    sd_v1=gs.qd_float(1.0),
                                    sd_v2=gs.qd_float(1.0),
                                    is_refined=False,
                                    normal=qd.Vector.zero(gs.qd_float, 3),
                                )
                                if i_f >= 0:
                                    tri = _func_load_triangle(i_f, phase, dyn_info, rigid_info)
                                    fw = _func_fw_triangle_vs_sdf(
                                        j_gb,
                                        seed_hint_b,
                                        phase.accept_margin,
                                        pair_scale,
                                        tri,
                                        dyn_info.geoms,
                                        rigid_info,
                                        sdf_info,
                                        is_curved_only=False,
                                    )

                                # Compact candidate triangles, then execute homogeneous waves: FW refinement (stage 0),
                                # active vertex sub-candidates (stage 1), and active edge traces (stage 2).
                                cand_incl, n_cands = su.qd_block_scan(1 if fw.is_cand else 0)
                                if n_cands > 0:
                                    if fw.is_cand:
                                        i_cand = cand_incl - 1
                                        sh_cands.faces_idx[i_cand] = i_f
                                        sh_cands.sd[i_cand] = fw.sd
                                        sh_cands.sd_v0[i_cand] = fw.sd_v0
                                        sh_cands.sd_v1[i_cand] = fw.sd_v1
                                        sh_cands.sd_v2[i_cand] = fw.sd_v2
                                        for j in qd.static(range(3)):
                                            sh_cands.pos[i_cand, j] = fw.pos[j]
                                            sh_cands.grad[i_cand, j] = fw.grad[j]
                                    su.qd_warp_sync(rigid_config.backend)

                                    sub_masks = 0
                                    for i_stage in range(n_stages):
                                        n_tasks = 0
                                        if i_stage == 0:
                                            n_tasks = n_cands
                                        else:
                                            stage_mask = (
                                                (sub_masks >> 1) & 0x7 if i_stage == 1 else (sub_masks >> 4) & 0x3F
                                            )
                                            sub_base = 1 if i_stage == 1 else SUB_EDGE_START
                                            n_lane = 0
                                            for k in qd.static(range(6)):
                                                n_lane = n_lane + ((stage_mask >> k) & 1)
                                            task_incl, n_tasks = su.qd_block_scan(n_lane)
                                            if n_tasks > 0:
                                                i_dst = task_incl - n_lane
                                                for k in qd.static(range(6)):
                                                    if ((stage_mask >> k) & 1) != 0:
                                                        sh_tasks[i_dst] = (tid << 4) | (sub_base + k)
                                                        i_dst = i_dst + 1
                                                su.qd_warp_sync(rigid_config.backend)

                                        for i_chunk_ in range((n_tasks + BLOCK_DIM - 1) // BLOCK_DIM):
                                            i_task = i_chunk_ * BLOCK_DIM + tid
                                            hit = qd.Struct(
                                                i_cone=-1,
                                                pen=gs.qd_float(0.0),
                                                proj_u=gs.qd_float(0.0),
                                                proj_v=gs.qd_float(0.0),
                                                pos=qd.Vector.zero(gs.qd_float, 3),
                                                normal=qd.Vector.zero(gs.qd_float, 3),
                                            )
                                            if i_task < n_tasks:
                                                i_cand = tid
                                                i_sub = 0
                                                if i_stage != 0:
                                                    packed = sh_tasks[i_task]
                                                    i_cand = packed >> 4
                                                    i_sub = packed & 0xF
                                                i_f = sh_cands.faces_idx[i_cand]
                                                tri = _func_load_triangle(i_f, phase, dyn_info, rigid_info)
                                                fw.sd = sh_cands.sd[i_cand]
                                                fw.sd_v0 = sh_cands.sd_v0[i_cand]
                                                fw.sd_v1 = sh_cands.sd_v1[i_cand]
                                                fw.sd_v2 = sh_cands.sd_v2[i_cand]
                                                fw.is_refined = i_stage == 2
                                                for j in qd.static(range(3)):
                                                    fw.pos[j] = sh_cands.pos[i_cand, j]
                                                    fw.grad[j] = sh_cands.grad[i_cand, j]
                                                    fw.normal[j] = sh_cands.normal[i_cand, j]
                                                hit, is_refined, normal = _func_eval_sub_candidate(
                                                    i_sub,
                                                    i_f,
                                                    tri,
                                                    fw,
                                                    phase,
                                                    dyn_info,
                                                    rigid_info,
                                                    collider_info,
                                                    sdf_info,
                                                    meshes_trees,
                                                    rigid_config,
                                                )
                                                if i_stage == 0:
                                                    for j in qd.static(range(3)):
                                                        sh_cands.normal[i_cand, j] = normal[j]
                                                    # Pre-filter active vertex and edge sub-candidates while tri and fw
                                                    # are resident in registers so later waves run without idle lanes.
                                                    if (
                                                        fw.sd_v0 < phase.accept_margin
                                                        and (tri.v0 - fw.pos).norm_sqr() > vert_dedup_sq
                                                    ):
                                                        sub_masks = sub_masks | (1 << 1)
                                                    if (
                                                        fw.sd_v1 < phase.accept_margin
                                                        and (tri.v1 - fw.pos).norm_sqr() > vert_dedup_sq
                                                    ):
                                                        sub_masks = sub_masks | (1 << 2)
                                                    if (
                                                        fw.sd_v2 < phase.accept_margin
                                                        and (tri.v2 - fw.pos).norm_sqr() > vert_dedup_sq
                                                    ):
                                                        sub_masks = sub_masks | (1 << 3)
                                                    if (
                                                        is_edge_stage
                                                        and is_refined
                                                        and fw.sd < phase.accept_margin
                                                        and (fw.sd_v0 >= 0.0 or fw.sd_v1 >= 0.0 or fw.sd_v2 >= 0.0)
                                                    ):
                                                        is_box_jb = dyn_info.geoms.type[j_gb] == gs.GEOM_TYPE.BOX
                                                        box_half_jb = 0.5 * dyn_info.geoms.data[j_gb][:3]
                                                        for i_edge in qd.static(range(3)):
                                                            va = (
                                                                tri.v0
                                                                if i_edge == 0
                                                                else (tri.v1 if i_edge == 1 else tri.v2)
                                                            )
                                                            vb = (
                                                                tri.v1
                                                                if i_edge == 0
                                                                else (tri.v2 if i_edge == 1 else tri.v0)
                                                            )
                                                            sd_a = (
                                                                fw.sd_v0
                                                                if i_edge == 0
                                                                else (fw.sd_v1 if i_edge == 1 else fw.sd_v2)
                                                            )
                                                            sd_b = (
                                                                fw.sd_v1
                                                                if i_edge == 0
                                                                else (fw.sd_v2 if i_edge == 1 else fw.sd_v0)
                                                            )
                                                            if not (
                                                                is_box_jb
                                                                and _func_is_segment_inside_box_face_slab(
                                                                    va, vb, normal, box_half_jb, EDGE_NORMAL_COS
                                                                )
                                                            ):
                                                                edge_vec = vb - va
                                                                edge_len = edge_vec.norm()
                                                                if edge_len > EPS:
                                                                    dot_n = edge_vec.dot(normal)
                                                                    if (
                                                                        sd_b >= -phase.accept_margin
                                                                        and dot_n < EDGE_LEAVING_COS * edge_len
                                                                    ):
                                                                        sub_masks = sub_masks | (
                                                                            1 << (SUB_EDGE_START + i_edge * 2)
                                                                        )
                                                                    if (
                                                                        sd_a >= -phase.accept_margin
                                                                        and -dot_n < EDGE_LEAVING_COS * edge_len
                                                                    ):
                                                                        sub_masks = sub_masks | (
                                                                            1 << (SUB_EDGE_START + i_edge * 2 + 1)
                                                                        )
                                            _func_accumulate_refined_hits_coop(
                                                tid,
                                                pos_a,
                                                tilt_gain,
                                                hit,
                                                slots,
                                                rigid_config,
                                                is_polyhedral_pair,
                                            )
                                    su.qd_warp_sync(rigid_config.backend)
                    else:
                        if i_tree >= 0:
                            leaf_base = meshes_trees.instances_leaf_base[j_ga]
                            leaf_offset = meshes_trees.trees_leaf_offset[i_tree]
                            bvh.stack[0] = meshes_trees.trees_root_idx[i_tree]
                            n_stack = 1
                            while n_stack > 0:
                                n_stack -= 1
                                i_node = bvh.stack[n_stack]
                                node_min = meshes_trees.tree.nodes_min[0, i_node]
                                node_max = meshes_trees.tree.nodes_max[0, i_node]
                                if func_aabb_intersects_aabb(node_min, node_max, phase.query_min, phase.query_max):
                                    if _func_is_bvh_node_kept(node_min, node_max, phase, dyn_info, sdf_info):
                                        i_left = meshes_trees.tree.nodes_left_idx[0, i_node]
                                        if i_left < 0:
                                            i_leaf = meshes_trees.tree.leaves_idx[0, i_node - leaf_offset]
                                            i_f = leaf_base + i_leaf
                                            tri = _func_load_triangle(i_f, phase, dyn_info, rigid_info)
                                            fw = _func_fw_triangle_vs_sdf(
                                                j_gb,
                                                seed_hint_b,
                                                phase.accept_margin,
                                                pair_scale,
                                                tri,
                                                dyn_info.geoms,
                                                rigid_info,
                                                sdf_info,
                                                is_curved_only=False,
                                            )
                                            if fw.is_cand:
                                                for i_sub in range(n_subs):
                                                    hit, is_refined, normal = _func_eval_sub_candidate(
                                                        i_sub,
                                                        i_f,
                                                        tri,
                                                        fw,
                                                        phase,
                                                        dyn_info,
                                                        rigid_info,
                                                        collider_info,
                                                        sdf_info,
                                                        meshes_trees,
                                                        rigid_config,
                                                    )
                                                    if i_sub == 0:
                                                        fw.is_refined = is_refined
                                                        fw.normal = normal
                                                    if hit.i_cone >= 0:
                                                        _func_accumulate_refined_slot(
                                                            pos_a, tilt_gain, hit, slots, is_polyhedral_pair
                                                        )
                                        else:
                                            if n_stack + 2 <= STACK_CAP:
                                                bvh.stack[n_stack] = meshes_trees.tree.nodes_right_idx[0, i_node]
                                                bvh.stack[n_stack + 1] = i_left
                                                n_stack += 2

            if qd.static(is_coop):
                su.qd_warp_sync(rigid_config.backend)
            if is_polyhedral_pair:
                for i_chunk_ in range((N_CONES + BLOCK_DIM - 1) // BLOCK_DIM):
                    i_cone = i_chunk_ * BLOCK_DIM + tid
                    if i_cone < N_CONES:
                        pen_deep = slots.deepest[i_cone, CONTACT_SLOT.PEN]
                        if pen_deep > 0.0:
                            i_slot_start = i_cone * 4
                            max_ext_pen = 0.0
                            min_dist_sq = gs.qd_float(1e30)
                            i_ext_replace = 0
                            pos_deep = qd.Vector(
                                [slots.deepest[i_cone, CONTACT_SLOT.POS + j] for j in qd.static(range(3))],
                                dt=gs.qd_float,
                            )
                            # Replace an empty slot first, otherwise the spatially nearest extreme slot so the deepest
                            # witness stays outside the triangle of the remaining three slots and survives hull pruning.
                            for i_ext in qd.static(range(4)):
                                i_slot = i_slot_start + i_ext
                                p_e = slots.data[i_slot, CONTACT_SLOT.PEN]
                                if p_e > max_ext_pen:
                                    max_ext_pen = p_e
                                if p_e <= 0.0:
                                    min_dist_sq = -1.0
                                    i_ext_replace = i_ext
                                elif min_dist_sq >= 0.0:
                                    pos_e = qd.Vector(
                                        [slots.data[i_slot, CONTACT_SLOT.POS + j] for j in qd.static(range(3))],
                                        dt=gs.qd_float,
                                    )
                                    d_sq = (pos_e - pos_deep).norm_sqr()
                                    if d_sq < min_dist_sq:
                                        min_dist_sq = d_sq
                                        i_ext_replace = i_ext
                            if max_ext_pen < DEEPEST_MATCH_RATIO * pen_deep:
                                i_dst = i_slot_start + i_ext_replace
                                slots.data[i_dst, CONTACT_SLOT.PEN] = pen_deep
                                for j in qd.static(range(3)):
                                    slots.data[i_dst, CONTACT_SLOT.POS + j] = slots.deepest[
                                        i_cone, CONTACT_SLOT.POS + j
                                    ]
                                    slots.data[i_dst, CONTACT_SLOT.NORMAL + j] = slots.deepest[
                                        i_cone, CONTACT_SLOT.NORMAL + j
                                    ]
                if qd.static(is_coop):
                    su.qd_warp_sync(rigid_config.backend)
            _func_emit_slot_contacts(
                i_ga,
                i_gb,
                i_b,
                i_pair_,
                tid,
                0,
                tol,
                pos_a,
                quat_a,
                center_a_local,
                slots.data,
                emit,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                rigid_config,
                collider_config,
                is_local_a_frame=False,
                is_coop=is_coop,
                BLOCK_DIM=BLOCK_DIM,
                is_weighted=not is_polyhedral_pair,
                errno=errno,
            )
            if qd.static(is_coop):
                su.qd_warp_sync(rigid_config.backend)


@qd.func
def _func_narrowphase_nonconvex_refined(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Non-convex narrowphase for flat, coarse-SDF, and smooth-primitive pairs using BVH + exact LBVH refinement.

    Matches CPU and GPU up to floating-point rounding and tie-breaking among equal extreme scores.
    """
    N_CONES = qd.static(26)
    N_SLOTS = qd.static(N_CONES * 4)
    MAX_CONTACTS = qd.static(
        collider_config.max_contacts_per_nonconvex_pair if rigid_config.enable_multi_contact else 1
    )
    is_coop = qd.static(rigid_config.backend != gs.cpu and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL)
    BLOCK_DIM = qd.static(32 if is_coop else 1)
    # In coop mode, switching from 32-node pops to 1-node pops once n_stack exceeds STACK_CAP - 2*BLOCK_DIM - 64 (=384)
    # caps the stack at 384 + 32 + tree_depth(<=62) = 478 < 512 for any mesh up to 2^32 faces. LEAF_CAP = 64 holds at
    # most 31 carried-over leaves plus 32 newly popped leaves = 63 < 64.
    STACK_CAP = qd.static(512 if is_coop else 64)
    STACK_MULTI_POP_LIMIT = qd.static(STACK_CAP - 2 * BLOCK_DIM - 64)
    LEAF_CAP = qd.static(64 if is_coop else 1)

    B = collider_state.active_links_idx.shape[1]
    max_broad_pairs = collider_state.broad_pairs_idx.shape[0]
    n_splits = (
        qd.max(qd.min((8 * collider_config.n_gpu_cores // BLOCK_DIM + B - 1) // B, max_broad_pairs), 1)
        if qd.static(is_coop)
        else max_broad_pairs
    )

    qd.loop_config(
        name="narrowphase_nonconvex_refined",
        serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
        block_dim=qd.static(BLOCK_DIM if is_coop else None),
    )
    # FIXME: quadrants#1223 - 3D ndrange unpacks outer-to-inner with signed floor-div, inflating register usage.
    for i_sb, tid in qd.ndrange(n_splits * B, BLOCK_DIM):
        is_active = True
        if qd.static(is_masked):
            is_active = qd.cast(envs_mask[i_sb % B], qd.u1)
        if qd.static(is_coop):
            sh_bvh = qd.Struct(
                stack=qd.simt.block.SharedArray((STACK_CAP,), gs.qd_int),
                leaves_idx=qd.simt.block.SharedArray((LEAF_CAP,), gs.qd_int),
            )
            sh_cands = qd.Struct(
                faces_idx=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int),
                sd=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                sd_v0=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                sd_v1=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                sd_v2=qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float),
                pos=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                grad=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
                normal=qd.simt.block.SharedArray((BLOCK_DIM, 3), gs.qd_float),
            )
            sh_tasks = qd.simt.block.SharedArray((BLOCK_DIM * 6,), gs.qd_int)
            sh_slots = qd.Struct(
                data=qd.simt.block.SharedArray((N_SLOTS, CONTACT_SLOT.STRIDE), gs.qd_float),
                score=qd.simt.block.SharedArray((N_SLOTS,), gs.qd_float),
                deepest=qd.simt.block.SharedArray((N_CONES, CONTACT_SLOT.STRIDE), gs.qd_float),
            )
            sh_emit = qd.Struct(
                pos=qd.simt.block.SharedArray((MAX_CONTACTS, 3), gs.qd_float),
                idx=qd.simt.block.SharedArray((MAX_CONTACTS,), gs.qd_int),
            )
            if is_active:
                _func_refined_pair_loop(
                    i_sb,
                    tid,
                    sh_bvh,
                    sh_cands,
                    sh_tasks,
                    sh_slots,
                    sh_emit,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    meshes_trees,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=True,
                    BLOCK_DIM=BLOCK_DIM,
                    STACK_CAP=STACK_CAP,
                    STACK_MULTI_POP_LIMIT=STACK_MULTI_POP_LIMIT,
                    errno=errno,
                )
        else:
            if is_active:
                bvh = qd.Struct(stack=qd.Vector.zero(gs.qd_int, STACK_CAP))
                sh_cands = None
                sh_tasks = None
                slots = qd.Struct(
                    data=qd.Matrix.zero(gs.qd_float, N_SLOTS, CONTACT_SLOT.STRIDE),
                    score=qd.Vector.zero(gs.qd_float, N_SLOTS),
                    deepest=qd.Matrix.zero(gs.qd_float, N_CONES, CONTACT_SLOT.STRIDE),
                )
                emit = qd.Struct(
                    pos=qd.Matrix.zero(gs.qd_float, MAX_CONTACTS, 3),
                    idx=qd.Vector.zero(gs.qd_int, MAX_CONTACTS),
                )
                _func_refined_pair_loop(
                    i_sb,
                    tid,
                    bvh,
                    sh_cands,
                    sh_tasks,
                    slots,
                    emit,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    sdf_info,
                    meshes_trees,
                    rigid_config,
                    collider_config,
                    B,
                    n_splits,
                    max_broad_pairs,
                    is_coop=False,
                    BLOCK_DIM=BLOCK_DIM,
                    STACK_CAP=STACK_CAP,
                    STACK_MULTI_POP_LIMIT=STACK_MULTI_POP_LIMIT,
                    errno=errno,
                )


@qd.func
def func_narrowphase_nonconvex_vs_nonterrain(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    sdf_info: SDFInfo,
    meshes_trees: PackedInstances,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Detect non-convex non-terrain contacts via the curved-mesh and refined-mesh narrowphase passes."""
    if qd.static(collider_config.has_nonconvex_nonterrain):
        # enable_multi_contact controls how many contacts each pass emits per pair (1 vs
        # max_contacts_per_nonconvex_pair); the dispatch is unconditional so disabling multi-contact never drops
        # collisions.
        _func_narrowphase_nonconvex_curved(
            envs_mask,
            dyn_state,
            collider_state,
            dyn_info,
            rigid_info,
            collider_info,
            sdf_info,
            rigid_config,
            collider_config,
            is_masked,
            errno,
        )
        _func_narrowphase_nonconvex_refined(
            envs_mask,
            dyn_state,
            collider_state,
            dyn_info,
            rigid_info,
            collider_info,
            sdf_info,
            meshes_trees,
            rigid_config,
            collider_config,
            is_masked,
            errno,
        )
