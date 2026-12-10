import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from . import contact, epa, gjk as GJK
from .data import ColliderInfo, ColliderState, DiffContactInput, GJKInfo, GJKState
from .support_field import SupportFieldInfo


@qd.func
def func_gjk_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    pos_tol: float,
    normal_tol: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Detect multiple possible contact points between two geometries using GJK and EPA algorithms, and compute weights
    of the contact points for differentiability.

    We first run the GJK algorithm to find the minimum distance between the two geometries. If the distance is
    smaller than the collision epsilon, we consider the geometries colliding. If they are colliding, we run the extended
    EPA algorithm in the original configuration and the original EPA algorithm for multiple perturbed configurations.
    In this way, we can find multiple possible contact points.

    For each of the contact points, we first gather the non-differentiable contact data as follows:

    - Local position of the three vertices from the two geometries that form the face on the Minkowski difference.
    - Local position of the single vertex from the two geometries that form the support point for the face above.
    - Validity of the contact point (i.e., the face is not degenerate and the projection of the origin falls within the
    face). The contact point is valid only when the differentiable contact data can be computed in numerically stable
    way in both the forward and backward passes, and when it lies on both geometries.

    Then, for each of the valid contact points, we compute the differentiable contact data as follows:

    - Contact position
    - Contact normal
    - Penetration depth
    - Weight of the contact point: It is multiplied by the penetration depth to get the differentiable penetration depth.

    Note that these terms can be computed from the non-differentiable contact data in a differentiable way. Therefore,
    we store the non-differentiable contact data along with the differentiable contact data for the backward pass.
    """

    # Clear the cache to prepare for this GJK-EPA run.
    GJK.func_clear_cache(i_b, gjk_state)

    gjk_state.n_diff_contact_inputs[i_b] = 0

    # Thread-local copies for perturbation (stored in registers, not global state)
    pos_a_local = pos_a
    quat_a_local = quat_a
    pos_b_local = pos_b
    quat_b_local = quat_b

    # Axis to rotate the geometry for perturbation
    axis_1 = qd.Vector.zero(gs.qd_float, 3)
    axis_2 = qd.Vector.zero(gs.qd_float, 3)

    # Default contact point and penetration in the original configuration
    default_contact_pos = gs.qd_vec3(0.0, 0.0, 0.0)
    default_penetration = gs.qd_float(0.0)
    has_default_contact = False

    # 4 (small) + 4 (large) perturbated configurations
    n_perturbations = 8

    # Detect multiple possible contact points and gather the non-differentiable contact data.
    for i_det in range(1 + n_perturbations):
        # First iteration: Detect contact in default configuration.
        # 2,3,4,5: Detect contacts in slightly perturbed configuration.
        # 6,7,8,9: Detect contacts in more perturbed configuration.
        if i_det > 0:
            # Reset to the default configuration
            pos_a_local = pos_a
            quat_a_local = quat_a
            pos_b_local = pos_b
            quat_b_local = quat_b

            # Perturbation axis must not be aligned with the principal axes of inertia the geometry,
            # otherwise it would be more sensitive to ill-conditionning.
            axis = (2 * (i_det % 2) - 1) * axis_1 + (1 - 2 * ((i_det // 2) % 2)) * axis_2
            angle = 1e-2 * (100 ** ((i_det - 1) // 4))
            quat_rot = gu.qd_rotvec_to_quat(angle * axis)

            # Apply perturbation to local variables
            pos_a_local, quat_a_local = contact.func_rotate_frame(
                pos_a_local, quat_a_local, default_contact_pos, quat_rot
            )
            pos_b_local, quat_b_local = contact.func_rotate_frame(
                pos_b_local, quat_b_local, default_contact_pos, gu.qd_inv_quat(quat_rot)
            )

        gjk_status = GJK.func_safe_gjk(
            i_ga,
            i_gb,
            i_b,
            pos_a_local,
            quat_a_local,
            pos_b_local,
            quat_b_local,
            collider_state,
            gjk_state,
            dyn_info,
            rigid_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )

        if gjk_status == GJK.GJK_RETURN_CODE.INTERSECT:
            # Initialize polytope
            gjk_state.polytope.n_verts[i_b] = 0
            gjk_state.polytope.n_faces[i_b] = 0
            gjk_state.polytope.n_faces_map[i_b] = 0
            gjk_state.polytope.n_horizon_edges[i_b] = 0

            # Construct the initial polytope from the GJK simplex
            epa.func_safe_epa_init(i_b, gjk_state, gjk_info)

            if i_det == 0:
                # In default configuration, we use the extended EPA algorithm to find multiple contact points.
                n_epa_iters_left = gjk_info.epa_max_iterations[None]
                while n_epa_iters_left > 0:
                    i_f, n_iters = func_extended_epa(
                        i_ga,
                        i_gb,
                        i_b,
                        pos_a_local,
                        quat_a_local,
                        pos_b_local,
                        quat_b_local,
                        n_epa_iters_left,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        rigid_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                    n_epa_iters_left -= n_iters

                    if i_f == -1:
                        break

                    # Mark the face as visited
                    gjk_state.polytope_faces.is_visited[i_f, i_b] = 1

                    # Compute penetration depth
                    witness_a = gjk_state.witness.point_a[0, i_b]
                    witness_b = gjk_state.witness.point_b[0, i_b]

                    normal = witness_b - witness_a
                    penetration = normal.norm()

                    # If the penetration depth is larger than the (default EPA depth + eps), we can ignore this contact
                    # because the weight of the contact point would be 0.
                    if has_default_contact and (
                        penetration > default_penetration + collider_info.diff_contact_eps_distance[None]
                    ):
                        continue

                    # Add input data for differentiable contact detection
                    func_add_diff_contact_input(
                        i_ga,
                        i_gb,
                        i_b,
                        i_f,
                        pos_a_local,
                        quat_a_local,
                        pos_b_local,
                        quat_b_local,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        collider_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )

                    # The faces coplanar with the deepest one tie with it, and only the one holding the projection of
                    # the origin yields a contact on both geometries, so an invalid face gives way to the next one.
                    i_c_added = gjk_state.n_diff_contact_inputs[i_b] - 1
                    if gjk_state.diff_contact_input.is_valid[i_c_added, i_b] == 0:
                        gjk_state.n_diff_contact_inputs[i_b] = i_c_added
                        continue

                    if not has_default_contact:
                        default_contact_pos = 0.5 * (witness_a + witness_b)
                        default_penetration = penetration

                        # The witness points coincide at zero penetration, so the axes follow the face, whose outward
                        # normal points against the contact normal.
                        axis_1, axis_2 = func_contact_orthogonals(
                            i_ga,
                            i_gb,
                            i_b,
                            -gjk_state.polytope_faces.normal[i_f, i_b],
                            dyn_state,
                            dyn_info,
                            rigid_info,
                        )

                        has_default_contact = True

                    # Break the loop if we found enough contact points for default configuration. As we can find at most
                    # 8 contact points for perturbed configurations, we can find at most max_contacts_per_pair - 8
                    # contact points for default configuration.
                    if gjk_state.n_diff_contact_inputs[i_b] >= (gjk_info.max_contacts_per_pair[None] - n_perturbations):
                        break

                # If we failed to find the default contact point, we do not add any contact point.
                if not has_default_contact:
                    break
            else:
                i_f = epa.func_safe_epa(
                    i_ga,
                    i_gb,
                    i_b,
                    pos_a_local,
                    quat_a_local,
                    pos_b_local,
                    quat_b_local,
                    collider_state,
                    gjk_state,
                    dyn_info,
                    rigid_info,
                    gjk_info,
                    support_field_info,
                    rigid_config,
                    collider_config,
                )
                if i_f == -1:
                    continue

                # Add input data for differentiable contact detection
                func_add_diff_contact_input(
                    i_ga,
                    i_gb,
                    i_b,
                    i_f,
                    pos_a,
                    quat_a,
                    pos_b,
                    quat_b,
                    collider_state,
                    gjk_state,
                    dyn_info,
                    collider_info,
                    gjk_info,
                    support_field_info,
                    rigid_config,
                    collider_config,
                )

        elif i_det == 0:
            # If there was no intersection at the default configuration, we do not add any contact point.
            break

    # Compute the differentiable contact data from the non-differentiable data.
    n_contacts = 0
    for i_c in range(gjk_state.n_diff_contact_inputs[i_b]):
        # We ignore the contact point if it is not numerically stable.
        if gjk_state.diff_contact_input.is_valid[i_c, i_b] == 0:
            continue

        # Compute the differentiable contact data.
        ref_penetration = -1.0
        if i_c > 0:
            ref_penetration = default_penetration
        contact_pos, contact_normal, penetration, weight = func_differentiable_contact(
            i_ga, i_gb, i_b, i_c, ref_penetration, dyn_state, diff_contact_input, collider_info
        )
        if i_c == 0:
            default_penetration = penetration

        # We ignore the contact point if the weight is 0.
        if weight == 0.0:
            if i_c == 0:
                # This will not happen, but we keep this for safety.
                break
            else:
                continue

        diff_penetration = penetration * weight

        # Check if there is any duplicate contact point.
        j_c_duplicate = -1
        for j_c in range(n_contacts):
            contact_pos_prev = gjk_state.contact_pos[j_c, i_b]
            contact_normal_prev = gjk_state.normal[j_c, i_b]

            if (contact_pos - contact_pos_prev).norm() > pos_tol:
                continue
            if contact_normal.dot(contact_normal_prev) < (1.0 - normal_tol):
                continue
            j_c_duplicate = j_c
            break

        j_c_insert = n_contacts
        if j_c_duplicate != -1:
            # If it is duplicate and the prev. penetration depth is smaller, we replace the duplicate contact point.
            if gjk_state.diff_penetration[j_c_duplicate, i_b] < diff_penetration:
                j_c_insert = j_c_duplicate
            else:
                continue

        if i_c > 0 and j_c_insert == 0:
            # We keep the first contact point as the reference contact point.
            continue

        # Update the differentiable contact data.
        gjk_state.contact_pos[j_c_insert, i_b] = contact_pos
        gjk_state.normal[j_c_insert, i_b] = contact_normal
        gjk_state.diff_penetration[j_c_insert, i_b] = diff_penetration

        # Update the non-differentiable contact data for the backward pass.
        gjk_state.diff_contact_input.local_pos_a1[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_a1[i_c, i_b]
        gjk_state.diff_contact_input.local_pos_a2[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_a2[i_c, i_b]
        gjk_state.diff_contact_input.local_pos_a3[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_a3[i_c, i_b]
        gjk_state.diff_contact_input.local_pos_b1[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_b1[i_c, i_b]
        gjk_state.diff_contact_input.local_pos_b2[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_b2[i_c, i_b]
        gjk_state.diff_contact_input.local_pos_b3[j_c_insert, i_b] = gjk_state.diff_contact_input.local_pos_b3[i_c, i_b]
        gjk_state.diff_contact_input.support_local_pos_a[j_c_insert, i_b] = (
            gjk_state.diff_contact_input.support_local_pos_a[i_c, i_b]
        )
        gjk_state.diff_contact_input.support_local_pos_b[j_c_insert, i_b] = (
            gjk_state.diff_contact_input.support_local_pos_b[i_c, i_b]
        )
        gjk_state.diff_contact_input.ref_idx[j_c_insert, i_b] = 0
        if j_c_insert == 0:
            gjk_state.diff_contact_input.ref_penetration[j_c_insert, i_b] = penetration

        if j_c_insert == n_contacts:
            n_contacts += 1

        if n_contacts >= gjk_info.max_contacts_per_pair[None]:
            break

    gjk_state.n_contacts[i_b] = n_contacts
    gjk_state.is_col[i_b] = n_contacts > 0
    gjk_state.is_multi_contact[i_b] = True


@qd.func
def func_extended_epa(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    max_iters: int,
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Extended version of safe EPA algorithm to find multiple possible contact points for differentiable contact detection.

    While the original safe EPA algorithm finds the farthest boundary face on the Minkowski difference, this function
    can be used to find nearly-farthest boundary faces on the Minkowski difference. When the configurations of the
    geoms are slightly perturbed, the farthest boundary face could change to one of the nearly-farthest boundary faces.
    Therefore, we use this function to find such nearly-farthest boundary faces for differentiability.
    """
    tolerance = gjk_info.tolerance[None]
    i_f_nearest = gs.qd_int(-1)

    is_discrete = GJK.func_is_discrete_geoms(i_ga, i_gb, dyn_info)
    if is_discrete:
        # If the geoms are discrete, we do not use tolerance.
        tolerance = rigid_info.EPS[None]

    n_iters = 0
    is_converged = False
    while n_iters < max_iters:
        n_iters += 1

        # Find the polytope face with the smallest distance to the origin
        lower_sq = gjk_info.FLOAT_MAX_SQ[None]
        i_f_nearest = -1

        for i_f_ in range(gjk_state.polytope.n_faces_map[i_wk]):
            i_f = gjk_state.polytope_map_faces_idx[i_f_, i_wk]
            if gjk_state.polytope_faces.is_visited[i_f, i_wk] == 1:
                continue

            face_dist_sq = gjk_state.polytope_faces.dist_sq[i_f, i_wk]
            if face_dist_sq < lower_sq:
                lower_sq = face_dist_sq
                i_f_nearest = i_f

        if i_f_nearest == -1:
            break

        # Find a new support point v_new from the nearest face's normal
        lower = qd.sqrt(lower_sq)
        dir = gjk_state.polytope_faces.normal[i_f_nearest, i_wk]
        i_v_new = epa.func_epa_support(
            i_ga,
            i_gb,
            i_wk,
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            dir,
            1.0,
            collider_state,
            gjk_state,
            dyn_info,
            gjk_info,
            support_field_info,
            rigid_config,
            collider_config,
        )
        v_new = gjk_state.polytope_verts.mink[i_v_new, i_wk]

        # The upper bound of depth at k-th iteration
        upper = v_new.dot(dir)

        # If the upper bound and lower bound are close enough, we can stop the algorithm
        if (upper - lower) < tolerance:
            is_converged = True
            break

        if is_discrete:
            is_repeated = False
            for i_v in range(gjk_state.polytope.n_verts[i_wk]):
                if i_v == i_v_new:
                    continue
                elif (
                    gjk_state.polytope_verts.vert_a_idx[i_v, i_wk] == gjk_state.polytope_verts.vert_a_idx[i_v_new, i_wk]
                    and gjk_state.polytope_verts.vert_b_idx[i_v, i_wk]
                    == gjk_state.polytope_verts.vert_b_idx[i_v_new, i_wk]
                ):
                    # The vertex v_new is already in the polytope, so we do not need to add it again.
                    is_repeated = True
                    break
            if is_repeated:
                i_f_nearest = -1
                break

        gjk_state.polytope.horizon_w[i_wk] = v_new

        # Compute horizon
        horizon_status = epa.func_epa_horizon(
            i_wk, i_f_nearest, i_v_new, gjk_state, gjk_info, rounding_eps=rigid_info.EPS[None]
        )

        if horizon_status:
            # There was an error in the horizon construction, so the horizon edge is not a closed loop.
            i_f_nearest = -1
            break

        if gjk_state.polytope.n_horizon_edges[i_wk] < 3:
            # Should not happen, because at least three edges should be in the horizon from one deleted face.
            i_f_nearest = -1
            break

        # Check if the memory space is enough for attaching new faces
        n_faces = gjk_state.polytope.n_faces[i_wk]
        n_edges = gjk_state.polytope.n_horizon_edges[i_wk]
        if n_faces + n_edges >= gjk_info.max_polytope_faces[None]:
            # If the polytope is full, we cannot insert new faces
            i_f_nearest = -1
            break

        # Attach the new faces
        attach_status = GJK.RETURN_CODE.SUCCESS
        for i_edge_ in range(n_edges):
            # Face id of the current face to attach
            i_f = n_faces + i_edge_
            # Face id of the next face to attach
            i_f_next = n_faces + (i_edge_ + 1) % n_edges

            i_f_horizon = gjk_state.polytope_horizon_data.face_idx[i_edge_, i_wk]
            i_edge = gjk_state.polytope_horizon_data.edge_idx[i_edge_, i_wk]

            i_v1 = gjk_state.polytope_faces.verts_idx[i_f_horizon, i_wk][i_edge]
            i_v2 = gjk_state.polytope_faces.verts_idx[i_f_horizon, i_wk][(i_edge + 1) % 3]

            # Change the adjacent face index of the existing face
            gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk][i_edge] = i_f

            # Attach the new face.
            # If this if the first face, will be adjacent to the face that will be attached last.
            i_f_prev = i_f - 1 if (i_edge_ > 0) else n_faces + n_edges - 1

            attach_status = epa.func_safe_attach_face_to_polytope(
                i_wk, i_v_new, i_v2, i_v1, i_f_next, i_f_horizon, i_f_prev, gjk_state, gjk_info
            )
            if attach_status != GJK.RETURN_CODE.SUCCESS:
                # Unrecoverable numerical issue
                break

            # Store face in the map
            i_f_ = gjk_state.polytope.n_faces_map[i_wk]
            gjk_state.polytope_map_faces_idx[i_f_, i_wk] = i_f
            gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f_
            gjk_state.polytope.n_faces_map[i_wk] += 1

        if attach_status != GJK.RETURN_CODE.SUCCESS:
            i_f_nearest = -1
            break

        # Clear the horizon data for the next iteration
        gjk_state.polytope.n_horizon_edges[i_wk] = 0

        if (gjk_state.polytope.n_faces_map[i_wk] == 0) or (i_f_nearest == -1):
            # No face candidate left
            i_f_nearest = -1
            break

    if is_converged:
        # Remove the last vertex from the polytope, because it was added because of this boundary face
        gjk_state.polytope.n_verts[i_wk] -= 1
    else:
        i_f_nearest = -1

    if i_f_nearest != -1:
        # Nearest face found
        dist_sq = gjk_state.polytope_faces.dist_sq[i_f_nearest, i_wk]
        status = epa.func_safe_epa_witness(i_wk, i_f_nearest, gjk_state, gjk_info)
        if status == GJK.RETURN_CODE.SUCCESS:
            gjk_state.n_witnesses[i_wk] = 1
            gjk_state.distance[i_wk] = -qd.sqrt(dist_sq)
        else:
            # Failed to compute witness points, so the geoms are not colliding
            gjk_state.n_witnesses[i_wk] = 0
            gjk_state.distance[i_wk] = 0.0
            i_f_nearest = -1
    else:
        # No face found, so the geoms are not colliding
        gjk_state.n_witnesses[i_wk] = 0
        gjk_state.distance[i_wk] = 0.0

    return i_f_nearest, n_iters


@qd.func
def func_add_diff_contact_input(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    i_f: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    collider_state: ColliderState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    collider_info: ColliderInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """
    Prepare the (non-differentiable) contact data that can be used for computing the differentiable contact data later.
    Therefore, this function is not differentiable.
    """
    i_c = gjk_state.n_diff_contact_inputs[i_wk]

    i_v1 = gjk_state.polytope_faces.verts_idx[i_f, i_wk][0]
    i_v2 = gjk_state.polytope_faces.verts_idx[i_f, i_wk][1]
    i_v3 = gjk_state.polytope_faces.verts_idx[i_f, i_wk][2]

    # Define the face (possibly) on the boundary of the Minkowski difference in the default configuration
    minkowski_1 = gs.qd_vec3(0.0, 0.0, 0.0)
    minkowski_2 = gs.qd_vec3(0.0, 0.0, 0.0)
    minkowski_3 = gs.qd_vec3(0.0, 0.0, 0.0)

    for i_v_ in qd.static(range(3)):
        i_v = i_v1
        if i_v_ == 1:
            i_v = i_v2
        elif i_v_ == 2:
            i_v = i_v3

        mink = func_compute_minkowski_point(
            pos_a,
            quat_a,
            pos_b,
            quat_b,
            gjk_state.polytope_verts.local_pos_a[i_v, i_wk],
            gjk_state.polytope_verts.local_pos_b[i_v, i_wk],
        )
        if i_v_ == 0:
            minkowski_1 = mink
        elif i_v_ == 1:
            minkowski_2 = mink
        elif i_v_ == 2:
            minkowski_3 = mink

    # Check validity of this contact. The contact is valid if the contact information could be computed in numerically
    # stable way in both the forward and backward pass.
    # (a) Check if the face is degenerate.
    normal = func_plane_normal(minkowski_1, minkowski_2, minkowski_3)
    normal_norm = normal.norm()
    is_face_degenerate = normal_norm < gjk_info.diff_contact_min_normal_norm[None]

    # (b) Check if the projection of the origin falls within the face. Outside of it, its affine coordinates extrapolate
    # the witness points beyond both geometries.
    is_origin_outside_face = False
    if not is_face_degenerate:
        proj_orig = func_project_origin_to_plane(minkowski_1, minkowski_2, minkowski_3, normal)
        affine_coords = func_triangle_affine_coords(minkowski_1, minkowski_2, minkowski_3, normal, proj_orig)
        is_origin_outside_face = affine_coords.min() < -collider_info.diff_contact_eps_affine[None]

    # The face is wound so that its normal points outward, as EPA oriented it from the whole polytope, the face plane
    # holding the origin at zero penetration and leaving its center no side to tell. The differentiable contact reads
    # the orientation from the winding of the vertices stored below.
    if normal.dot(gjk_state.polytope_faces.normal[i_f, i_wk]) < 0.0:
        i_v_swap = i_v2
        i_v2 = i_v3
        i_v3 = i_v_swap
        normal = -normal
    if normal_norm > gjk_info.FLOAT_MIN[None]:
        normal = normal.normalized()

    # Compute the support point along the face normal.
    v_a, v_b, v_a_local, v_b_local, i_va, i_vb, mink = GJK.func_support(
        i_ga,
        i_gb,
        i_wk,
        normal,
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
        shrink_sphere=False,
    )

    gjk_state.diff_contact_input.local_pos_a1[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v1, i_wk]
    gjk_state.diff_contact_input.local_pos_a2[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v2, i_wk]
    gjk_state.diff_contact_input.local_pos_a3[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v3, i_wk]
    gjk_state.diff_contact_input.local_pos_b1[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v1, i_wk]
    gjk_state.diff_contact_input.local_pos_b2[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v2, i_wk]
    gjk_state.diff_contact_input.local_pos_b3[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v3, i_wk]
    gjk_state.diff_contact_input.support_local_pos_a[i_c, i_wk] = v_a_local
    gjk_state.diff_contact_input.support_local_pos_b[i_c, i_wk] = v_b_local
    gjk_state.diff_contact_input.is_valid[i_c, i_wk] = not (is_face_degenerate or is_origin_outside_face)
    gjk_state.n_diff_contact_inputs[i_wk] += 1


@qd.func
def func_contact_orthogonals(
    i_ga: int,
    i_gb: int,
    i_b: int,
    normal: qd.types.vector(3),
    dyn_state: DynState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    EPS = rigid_info.EPS[None]

    axis_1 = qd.Vector.zero(gs.qd_float, 3)
    axis_2 = qd.Vector.zero(gs.qd_float, 3)

    # The reference geometry is the one that will have the largest impact on the position of
    # the contact point. Basically, the smallest one between the two, which can be approximated
    # by the volume of their respective bounding box.
    i_g = i_gb
    if dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE:
        size_a = rigid_info.geoms_init_AABB[i_ga, 7]
        volume_a = size_a[0] * size_a[1] * size_a[2]
        size_b = rigid_info.geoms_init_AABB[i_gb, 7]
        volume_b = size_b[0] * size_b[1] * size_b[2]
        i_g = i_ga if volume_a < volume_b else i_gb

    # Compute orthogonal basis mixing principal inertia axes of geometry with contact normal
    i_l = dyn_info.geoms.link_idx[i_g]
    rot = gu.qd_quat_to_R(dyn_state.links.inertial_quat[i_l, i_b], EPS)
    i_axis = gs.qd_int(0)
    axis_angle_max = gs.qd_float(0.0)
    for i in qd.static(range(3)):
        axis_angle = qd.abs(rot[:, i].dot(normal))
        if axis_angle > axis_angle_max:
            axis_angle_max = axis_angle
            i_axis = i
    i_axis = (i_axis + 1) % 3
    axis_1 = rot[:, i_axis]
    axis_1 = (axis_1 - normal.dot(axis_1) * normal).normalized()
    axis_2 = normal.cross(axis_1)

    return axis_1, axis_2


@qd.func
def func_compute_minkowski_point(
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    v_a_local: qd.types.vector(3),
    v_b_local: qd.types.vector(3),
):
    # Transform the points to the global frame
    v_a = gu.qd_transform_by_trans_quat(v_a_local, pos_a, quat_a)
    v_b = gu.qd_transform_by_trans_quat(v_b_local, pos_b, quat_b)
    return v_a - v_b


# ------------------------------ Differentiable functions ------------------------------------
# These functions have minimal number of branches to align backward pass with forward pass.
# --------------------------------------------------------------------------------------------
@qd.func
def func_differentiable_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    ref_penetration: float,
    dyn_state: DynState,
    diff_contact_input: DiffContactInput,
    collider_info: ColliderInfo,
):
    """
    Compute the contact normal, penetration, and point for contact [i_c] from the corresponding [diff_contact_input]
    in a differentiable way. The gradients flow through the position and quaternion stored in the [geoms_state].
    """
    eps_boundary = collider_info.diff_contact_eps_boundary[None]
    eps_distance = collider_info.diff_contact_eps_distance[None]

    # Result
    contact_pos = gs.qd_vec3(0.0, 0.0, 0.0)
    contact_normal = gs.qd_vec3(0.0, 0.0, 0.0)
    penetration = gs.qd_float(0.0)
    weight = gs.qd_float(0.0)

    # Transformations of the geometries
    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    # Local positions of the vertices that form the contact
    v1_a_local = diff_contact_input.local_pos_a1[i_c, i_b]
    v2_a_local = diff_contact_input.local_pos_a2[i_c, i_b]
    v3_a_local = diff_contact_input.local_pos_a3[i_c, i_b]
    v1_b_local = diff_contact_input.local_pos_b1[i_c, i_b]
    v2_b_local = diff_contact_input.local_pos_b2[i_c, i_b]
    v3_b_local = diff_contact_input.local_pos_b3[i_c, i_b]

    # Support points of the contact
    support_a_local = diff_contact_input.support_local_pos_a[i_c, i_b]
    support_b_local = diff_contact_input.support_local_pos_b[i_c, i_b]

    # Compute global positions of the vertices
    v1_a = gu.qd_transform_by_trans_quat(v1_a_local, pos_a, quat_a)
    v2_a = gu.qd_transform_by_trans_quat(v2_a_local, pos_a, quat_a)
    v3_a = gu.qd_transform_by_trans_quat(v3_a_local, pos_a, quat_a)
    v1_b = gu.qd_transform_by_trans_quat(v1_b_local, pos_b, quat_b)
    v2_b = gu.qd_transform_by_trans_quat(v2_b_local, pos_b, quat_b)
    v3_b = gu.qd_transform_by_trans_quat(v3_b_local, pos_b, quat_b)

    # Compute the vertices on the Minkowski difference
    minkowski_1 = v1_a - v1_b
    minkowski_2 = v2_a - v2_b
    minkowski_3 = v3_a - v3_b
    face_center = (minkowski_1 + minkowski_2 + minkowski_3) / 3.0

    # Compute the witness points on the two geometries.
    # Compute the normal of the face
    normal = func_plane_normal(minkowski_1, minkowski_2, minkowski_3)

    # Project the origin onto the affine plane of the face: This operation is guaranteed to be numerically stable, as
    # the normal length is guaranteed to be larger than the minimum normal norm in [gjk_info].
    proj_orig = func_project_origin_to_plane(minkowski_1, minkowski_2, minkowski_3, normal)

    # Compute the affine coordinates of the origin's projection on the face: This operation is also guaranteed to be
    # numerically stable, as the normal length is guaranteed to be larger than the minimum normal norm in
    # [gjk_info].
    lambda_ = func_triangle_affine_coords(minkowski_1, minkowski_2, minkowski_3, normal, proj_orig)

    # Point on geom a
    witness_a = v1_a * lambda_[0] + v2_a * lambda_[1] + v3_a * lambda_[2]
    # Point on geom b
    witness_b = v1_b * lambda_[0] + v2_b * lambda_[1] + v3_b * lambda_[2]

    # The normal and the depth come from the face plane: the difference of the witness points, which is the projection
    # of the origin onto the face, vanishes with the depth and cannot be normalized. The winding of the stored vertices
    # makes the normal point outward (see func_add_diff_contact_input).
    face_normal = normal.normalized()

    contact_pos = 0.5 * (witness_a + witness_b)
    contact_normal = -face_normal
    penetration = qd.max(face_normal.dot(face_center), 0.0)

    # Compute weight of the contact point.
    support_a = gu.qd_transform_by_trans_quat(support_a_local, pos_a, quat_a)
    support_b = gu.qd_transform_by_trans_quat(support_b_local, pos_b, quat_b)
    mink = support_a - support_b

    # Boundary weight
    boundary_dist = qd.max(mink.dot(face_normal) - face_center.dot(face_normal), 0.0)
    boundary_weight = 1.0 - qd.math.clamp(boundary_dist / eps_boundary, 0.0, 1.0)

    # Distance weight
    distance_weight = 1.0
    if ref_penetration >= 0.0:
        distance_weight = 1.0 - qd.math.clamp((penetration - ref_penetration) / eps_distance, 0.0, 1.0)

    # A face whose projection of the origin falls outside of it is rejected beforehand (see func_add_diff_contact_input)
    weight = distance_weight * boundary_weight

    return contact_pos, contact_normal, penetration, weight


@qd.func
def func_plane_contact_frame(i_b: int, i_ga: int, i_gb: int, dyn_state: DynState, dyn_info: DynInfo):
    """World contact normal and convex-side radius of a plane [i_ga] vs convex [i_gb] pair: normal =
    -normalize(R(quat_a) @ plane_local_dir), radius = data[0] for SPHERE / CAPSULE and 0 otherwise.

    Both the forward witness capture and the differentiable reconstruction share this frame (and the convention
    contact_pos = v - 0.5 * penetration * normal built on it)."""
    plane_dir = gs.qd_vec3(dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2])
    plane_dir = gu.qd_transform_by_quat(plane_dir, dyn_state.geoms.quat[i_ga, i_b])
    normal = -plane_dir.normalized()

    radius = gs.qd_float(0.0)
    geom_type = dyn_info.geoms.type[i_gb]
    if geom_type == gs.GEOM_TYPE.SPHERE or geom_type == gs.GEOM_TYPE.CAPSULE:
        radius = dyn_info.geoms.data[i_gb][0]
    return normal, radius


@qd.func
def func_differentiable_plane_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    dyn_state: DynState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
):
    """Differentiable plane-convex contact reconstruction.

    Mirrors the analytic plane branch of func_convex_convex_contact:
        normal      = -normalize(R(quat_a) @ plane_local_dir)
        v_world     = R(quat_b) @ core_local + pos_b + radius * normal
        penetration = normal . (v_world - pos_a)
        contact_pos = v_world - 0.5 * penetration * normal

    [i_ga] is the plane geom and [i_gb] the convex geom. [core_local] (box vertex / sphere center / capsule nearest
    endpoint, in the convex geom's local frame) is the pose-independent witness stored by
    func_fill_diff_contact_input_plane; [radius] and the plane direction come from the geoms info. Gradients flow to
    both geom poses through the geoms state pos / quat. For a sphere, [core_local] is the local origin, so the
    orientation gradient is zero, matching the rotation-invariant forward contact.

    A contact whose penetration the detection returned as zero keeps it, with zero derivative: the detection clamps the
    penetration of a grazing contact, and slides a contact of the multi-contact search past the edge of the patch to
    where its depth vanishes, so that its penetration stays zero as the poses move.
    """
    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    normal, radius = func_plane_contact_frame(i_b, i_ga, i_gb, dyn_state, dyn_info)

    core_local = diff_contact_input.core_local[i_c, i_b]
    core_world = gu.qd_transform_by_trans_quat(core_local, pos_b, quat_b)
    v_world = core_world + radius * normal

    penetration = normal.dot(v_world - pos_a)
    contact_pos = v_world - 0.5 * penetration * normal
    if diff_contact_input.has_zero_penetration[i_c, i_b]:
        penetration = gs.qd_float(0.0)
    weight = gs.qd_float(1.0)
    return contact_pos, normal, penetration, weight


@qd.func
def func_plane_normal(v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3)):
    """
    Compute the normal of the plane defined by three points. The length of the normal corresponds to the two times the
    area of the triangle.
    """
    edge_12 = v2 - v1
    edge_13 = v3 - v1
    normal = edge_12.cross(edge_13)
    return normal


@qd.func
def func_project_origin_to_plane(
    v1: qd.types.vector(3), v2: qd.types.vector(3), v3: qd.types.vector(3), normal: qd.types.vector(3)
):
    """
    Project the origin onto the plane defined by a point on the plane and its normal.

    @ normal: The face normal computed as (v2 - v1) x (v3 - v1). Its length should be guaranteed to be larger than the
    minimum normal norm in [gjk_info], but we do not check it here.
    """
    # Since the normal norm is guaranteed to be larger than sqrt(10 * EPS), [normal_sq] is larger than 10 * EPS.
    v = v1
    dot = normal.dot(v)
    normal_sq = normal.norm_sqr()
    return normal * (dot / normal_sq)


@qd.func
def func_triangle_affine_coords(
    v1: qd.types.vector(3),
    v2: qd.types.vector(3),
    v3: qd.types.vector(3),
    normal: qd.types.vector(3),
    point: qd.types.vector(3),
):
    """
    Compute the affine coordinates of the point with respect to the triangle.

    @ normal: The face normal computed as (v2 - v1) x (v3 - v1). Its length should be guaranteed to be larger than the
    minimum normal norm in [gjk_info], but we do not check it here.
    @ point: The point on the plane that we want to compute the affine coordinates of.
    """
    # Since the normal norm is guaranteed to be larger than sqrt(10 * EPS), [normal_sq] is larger than 10 * EPS.
    normal_sq = normal.norm_sqr()
    normal_sq_inv = 1.0 / normal_sq

    return gs.qd_vec3(
        (v2 - point).cross(v3 - point).dot(normal) * normal_sq_inv,
        (v3 - point).cross(v1 - point).dot(normal) * normal_sq_inv,
        (v1 - point).cross(v2 - point).dot(normal) * normal_sq_inv,
    )
