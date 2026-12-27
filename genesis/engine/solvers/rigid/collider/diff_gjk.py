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

    # 4 (small) + 4 (large) perturbated configurations
    N_PERTURBATIONS = qd.static(8)

    # Clear the cache to prepare for this GJK-EPA run.
    GJK.func_clear_cache(i_b, gjk_state)

    gjk_state.n_diff_contact_inputs[i_b] = 0

    # Thread-local copies for perturbation (stored in registers, not global state)
    pos_a_perturbed = pos_a
    quat_a_perturbed = quat_a
    pos_b_perturbed = pos_b
    quat_b_perturbed = quat_b

    # Axis to rotate the geometry for perturbation
    axis_1 = qd.Vector.zero(gs.qd_float, 3)
    axis_2 = qd.Vector.zero(gs.qd_float, 3)

    # Default contact point and penetration in the original configuration
    contact_pos_0 = gs.qd_vec3(0.0, 0.0, 0.0)
    penetration_0 = gs.qd_float(0.0)
    has_contact_0 = False

    # Detect multiple possible contact points and gather the non-differentiable contact data.
    for i_det in range(1 + N_PERTURBATIONS):
        # Detection 0: default configuration. 1 to 4: slightly perturbed configurations. 5 to 8: more perturbed ones.
        if i_det > 0:
            # Reset to the default configuration
            pos_a_perturbed = pos_a
            quat_a_perturbed = quat_a
            pos_b_perturbed = pos_b
            quat_b_perturbed = quat_b

            # Perturbation axis must not be aligned with the principal axes of inertia the geometry,
            # otherwise it would be more sensitive to ill-conditionning.
            axis = (2 * (i_det % 2) - 1) * axis_1 + (1 - 2 * ((i_det // 2) % 2)) * axis_2
            rotang = 1e-2 * (100 ** ((i_det - 1) // 4))
            quat_rot = gu.qd_rotvec_to_quat(rotang * axis)

            # Apply perturbation to local variables
            pos_a_perturbed, quat_a_perturbed = contact.func_rotate_frame(
                pos_a_perturbed, quat_a_perturbed, contact_pos_0, quat_rot
            )
            pos_b_perturbed, quat_b_perturbed = contact.func_rotate_frame(
                pos_b_perturbed, quat_b_perturbed, contact_pos_0, gu.qd_inv_quat(quat_rot)
            )

        gjk_status = GJK.func_safe_gjk(
            i_ga,
            i_gb,
            i_b,
            pos_a_perturbed,
            quat_a_perturbed,
            pos_b_perturbed,
            quat_b_perturbed,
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
            gjk_state.polytope.n_map_faces[i_b] = 0
            gjk_state.polytope.n_horizon_edges[i_b] = 0

            # Construct the initial polytope from the GJK simplex
            epa.func_safe_epa_init(i_b, gjk_state, gjk_info, rigid_config)

            if i_det == 0:
                # In default configuration, we use the extended EPA algorithm to find multiple contact points.
                n_epa_iters_left = gjk_info.max_iters_epa[None]
                while n_epa_iters_left > 0:
                    i_f, n_iters = func_extended_epa(
                        i_ga,
                        i_gb,
                        i_b,
                        pos_a_perturbed,
                        quat_a_perturbed,
                        pos_b_perturbed,
                        quat_b_perturbed,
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

                    witness_diff = witness_b - witness_a
                    penetration = witness_diff.norm()

                    # If the penetration depth is larger than the (default EPA depth + eps), we can ignore this contact
                    # because the weight of the contact point would be 0.
                    if has_contact_0 and (penetration > penetration_0 + collider_info.DIFF_CONTACT_EPS_DISTANCE[None]):
                        continue

                    # Add input data for differentiable contact detection
                    func_add_diff_contact_input(
                        i_ga,
                        i_gb,
                        i_b,
                        i_f,
                        pos_a_perturbed,
                        quat_a_perturbed,
                        pos_b_perturbed,
                        quat_b_perturbed,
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

                    if not has_contact_0:
                        contact_pos_0 = 0.5 * (witness_a + witness_b)
                        penetration_0 = penetration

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

                        has_contact_0 = True

                    # Break the loop if we found enough contact points for default configuration. As we can find at most
                    # 8 contact points for perturbed configurations, we can find at most max_contacts_per_pair - 8
                    # contact points for default configuration.
                    if gjk_state.n_diff_contact_inputs[i_b] >= (gjk_info.max_contacts_per_pair[None] - N_PERTURBATIONS):
                        break

                # If we failed to find the default contact point, we do not add any contact point.
                if not has_contact_0:
                    break
            else:
                i_f = epa.func_safe_epa(
                    i_ga,
                    i_gb,
                    i_b,
                    pos_a_perturbed,
                    quat_a_perturbed,
                    pos_b_perturbed,
                    quat_b_perturbed,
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
        penetration_ref = -1.0
        if i_c > 0:
            penetration_ref = penetration_0
        contact_pos, contact_normal, penetration, weight = func_differentiable_contact(
            i_ga, i_gb, i_b, i_c, penetration_ref, dyn_state, diff_contact_input, collider_info
        )
        if i_c == 0:
            penetration_0 = penetration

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
            contact_pos_j = gjk_state.contact_pos[j_c, i_b]
            contact_normal_j = gjk_state.normal[j_c, i_b]

            if (contact_pos - contact_pos_j).norm() > pos_tol:
                continue
            if contact_normal.dot(contact_normal_j) < (1.0 - normal_tol):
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
        gjk_state.diff_contact_input.v1_a_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v1_a_local[i_c, i_b]
        gjk_state.diff_contact_input.v2_a_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v2_a_local[i_c, i_b]
        gjk_state.diff_contact_input.v3_a_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v3_a_local[i_c, i_b]
        gjk_state.diff_contact_input.v1_b_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v1_b_local[i_c, i_b]
        gjk_state.diff_contact_input.v2_b_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v2_b_local[i_c, i_b]
        gjk_state.diff_contact_input.v3_b_local[j_c_insert, i_b] = gjk_state.diff_contact_input.v3_b_local[i_c, i_b]
        gjk_state.diff_contact_input.support_a_local[j_c_insert, i_b] = gjk_state.diff_contact_input.support_a_local[
            i_c, i_b
        ]
        gjk_state.diff_contact_input.support_b_local[j_c_insert, i_b] = gjk_state.diff_contact_input.support_b_local[
            i_c, i_b
        ]
        gjk_state.diff_contact_input.ref_idx[j_c_insert, i_b] = 0
        if j_c_insert == 0:
            gjk_state.diff_contact_input.penetration_ref[j_c_insert, i_b] = penetration

        if j_c_insert == n_contacts:
            n_contacts += 1

        if n_contacts >= gjk_info.max_contacts_per_pair[None]:
            break

    gjk_state.n_contacts[i_b] = n_contacts
    gjk_state.is_col[i_b] = n_contacts > 0
    gjk_state.has_manifold[i_b] = True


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
    tolerance = gjk_info.TOLERANCE[None]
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
        depth_lo_sq = gjk_info.FLOAT_MAX_SQ[None]
        i_f_nearest = -1

        for i_f_ in range(gjk_state.polytope.n_map_faces[i_wk]):
            i_f = gjk_state.polytope_map_faces_idx[i_f_, i_wk]
            if gjk_state.polytope_faces.is_visited[i_f, i_wk] == 1:
                continue

            face_dist_sq = gjk_state.polytope_faces.dist_sq[i_f, i_wk]
            if face_dist_sq < depth_lo_sq:
                depth_lo_sq = face_dist_sq
                i_f_nearest = i_f

        if i_f_nearest == -1:
            break

        # Add to the polytope the support point v_added along the nearest face's normal
        depth_lo = qd.sqrt(depth_lo_sq)
        dir = gjk_state.polytope_faces.normal[i_f_nearest, i_wk]
        i_v_added = epa.func_epa_support(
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
        v_added = gjk_state.polytope_verts.mink[i_v_added, i_wk]

        # The upper bound of depth at this iteration
        depth_hi = v_added.dot(dir)

        # If the upper bound and lower bound are close enough, we can stop the algorithm
        if (depth_hi - depth_lo) < tolerance:
            is_converged = True
            break

        if is_discrete:
            is_repeated = False
            for i_v in range(gjk_state.polytope.n_verts[i_wk]):
                if i_v == i_v_added:
                    continue
                elif (
                    gjk_state.polytope_verts.vert_a_idx[i_v, i_wk]
                    == gjk_state.polytope_verts.vert_a_idx[i_v_added, i_wk]
                    and gjk_state.polytope_verts.vert_b_idx[i_v, i_wk]
                    == gjk_state.polytope_verts.vert_b_idx[i_v_added, i_wk]
                ):
                    # The vertex v_added is already in the polytope, so we do not need to add it again.
                    is_repeated = True
                    break
            if is_repeated:
                i_f_nearest = -1
                break

        # Compute horizon
        horizon_status = epa.func_epa_horizon(
            i_wk, i_f_nearest, i_v_added, v_added, gjk_state, gjk_info, rounding_eps=rigid_info.EPS[None]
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

            horizon_entry = gjk_state.polytope_horizon_edges[i_edge_, i_wk]
            i_f_horizon = horizon_entry >> 2
            i_edge = horizon_entry & 3

            horizon_verts = gjk_state.polytope_faces.verts_idx[i_f_horizon, i_wk]
            i_v1 = (horizon_verts >> (i_edge << 3)) & 0xFF
            i_v2 = (horizon_verts >> (((i_edge + 1) % 3) << 3)) & 0xFF

            # Change the adjacent face index of the existing face
            adj_shift = i_edge * 10
            horizon_adj = gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk]
            gjk_state.polytope_faces.adj_idx[i_f_horizon, i_wk] = horizon_adj ^ (
                (((horizon_adj >> adj_shift) & 0x3FF) ^ i_f) << adj_shift
            )

            # Attach the new face.
            # If this if the first face, will be adjacent to the face that will be attached last.
            i_f_prev = i_f - 1 if (i_edge_ > 0) else n_faces + n_edges - 1

            attach_status, _ = epa.func_safe_attach_face_to_polytope(
                i_wk, i_v_added, i_v2, i_v1, i_f_next, i_f_horizon, i_f_prev, gjk_state, gjk_info, rigid_config
            )
            if attach_status != GJK.RETURN_CODE.SUCCESS:
                # Unrecoverable numerical issue
                break

            # Store face in the map
            i_f_ = gjk_state.polytope.n_map_faces[i_wk]
            gjk_state.polytope_map_faces_idx[i_f_, i_wk] = i_f
            gjk_state.polytope_faces.map_idx[i_f, i_wk] = i_f_
            gjk_state.polytope.n_map_faces[i_wk] += 1

        if attach_status != GJK.RETURN_CODE.SUCCESS:
            i_f_nearest = -1
            break

        # Clear the horizon data for the next iteration
        gjk_state.polytope.n_horizon_edges[i_wk] = 0

        if (gjk_state.polytope.n_map_faces[i_wk] == 0) or (i_f_nearest == -1):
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

    verts = gjk_state.polytope_faces.verts_idx[i_f, i_wk]
    i_v1, i_v2, i_v3 = verts & 0xFF, (verts >> 8) & 0xFF, (verts >> 16) & 0xFF

    # Define the face (possibly) on the boundary of the Minkowski difference in the default configuration
    mink_1 = gs.qd_vec3(0.0, 0.0, 0.0)
    mink_2 = gs.qd_vec3(0.0, 0.0, 0.0)
    mink_3 = gs.qd_vec3(0.0, 0.0, 0.0)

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
            mink_1 = mink
        elif i_v_ == 1:
            mink_2 = mink
        elif i_v_ == 2:
            mink_3 = mink

    # Check validity of this contact. The contact is valid if the contact information could be computed in numerically
    # stable way in both the forward and backward pass.
    # (a) Check if the face is degenerate.
    normal = func_plane_normal(mink_1, mink_2, mink_3)
    normal_sq = normal.norm_sqr()
    # The measure is the smallest sine of the corner angles, the normal norm over the product of the two longest edges,
    # so that small faces of fine meshes stay valid. It is compared squared, which spares the square roots.
    edge_12_sq = (mink_2 - mink_1).norm_sqr()
    edge_13_sq = (mink_3 - mink_1).norm_sqr()
    edge_23_sq = (mink_3 - mink_2).norm_sqr()
    edges_sq_prod = qd.max(edge_12_sq * edge_13_sq, edge_12_sq * edge_23_sq, edge_13_sq * edge_23_sq)
    is_face_degenerate = (
        normal_sq <= gjk_info.DIFF_CONTACT_MIN_FACE_SINE_SQ[None] * edges_sq_prod
        or normal_sq <= gjk_info.FLOAT_MIN_SQ[None]
    )

    # (b) Check if the projection of the origin falls within the face. Outside of it, its affine coordinates extrapolate
    # the witness points beyond both geometries.
    is_origin_outside_face = False
    unit_normal = gs.qd_vec3(0.0, 0.0, 0.0)
    if not is_face_degenerate:
        normal_norm = qd.sqrt(normal_sq)
        unit_normal = normal / normal_norm
        proj_origin = unit_normal * unit_normal.dot(mink_1)
        affine_coords = func_triangle_affine_coords(mink_1, mink_2, mink_3, unit_normal, normal_norm, proj_origin)
        is_origin_outside_face = affine_coords.min() < -collider_info.DIFF_CONTACT_EPS_AFFINE[None]

    is_valid = not (is_face_degenerate or is_origin_outside_face)
    if is_valid:
        # The face is wound so that its normal points outward, as EPA oriented it from the whole polytope, the face
        # plane holding the origin at zero penetration and leaving its center no side to tell. The differentiable
        # contact reads the orientation from the winding of the vertices stored below.
        if unit_normal.dot(gjk_state.polytope_faces.normal[i_f, i_wk]) < 0.0:
            i_v_swap = i_v2
            i_v2 = i_v3
            i_v3 = i_v_swap
            unit_normal = -unit_normal

        # Compute the support point along the face normal.
        vert = GJK.func_support(
            i_ga,
            i_gb,
            i_wk,
            unit_normal,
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

        gjk_state.diff_contact_input.v1_a_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v1, i_wk]
        gjk_state.diff_contact_input.v2_a_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v2, i_wk]
        gjk_state.diff_contact_input.v3_a_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_a[i_v3, i_wk]
        gjk_state.diff_contact_input.v1_b_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v1, i_wk]
        gjk_state.diff_contact_input.v2_b_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v2, i_wk]
        gjk_state.diff_contact_input.v3_b_local[i_c, i_wk] = gjk_state.polytope_verts.local_pos_b[i_v3, i_wk]
        gjk_state.diff_contact_input.support_a_local[i_c, i_wk] = vert.local_pos_a
        gjk_state.diff_contact_input.support_b_local[i_c, i_wk] = vert.local_pos_b
    gjk_state.diff_contact_input.is_valid[i_c, i_wk] = is_valid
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
        size_a = rigid_info.geoms_AABB0[i_ga, 7]
        volume_a = size_a[0] * size_a[1] * size_a[2]
        size_b = rigid_info.geoms_AABB0[i_gb, 7]
        volume_b = size_b[0] * size_b[1] * size_b[2]
        i_g = i_ga if volume_a < volume_b else i_gb

    # Compute orthogonal basis mixing principal inertia axes of geometry with contact normal
    i_l = dyn_info.geoms.link_idx[i_g]
    rot = gu.qd_quat_to_R(dyn_state.links.inertial_quat[i_l, i_b], EPS)
    i_axis = gs.qd_int(0)
    axis_cos_max = gs.qd_float(0.0)
    for i in qd.static(range(3)):
        axis_cos = qd.abs(rot[:, i].dot(normal))
        if axis_cos > axis_cos_max:
            axis_cos_max = axis_cos
            i_axis = i
    principal_axis = rot[:, (i_axis + 1) % 3]
    axis_1 = (principal_axis - normal.dot(principal_axis) * normal).normalized()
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
    penetration_ref: float,
    dyn_state: DynState,
    diff_contact_input: DiffContactInput,
    collider_info: ColliderInfo,
):
    """
    Compute the contact normal, penetration, and point for contact [i_c] from the corresponding [diff_contact_input]
    in a differentiable way. The gradients flow through the position and quaternion stored in the [dyn_state.geoms].
    """
    EPS_BOUNDARY = collider_info.DIFF_CONTACT_EPS_BOUNDARY[None]
    EPS_DISTANCE = collider_info.DIFF_CONTACT_EPS_DISTANCE[None]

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
    v1_a_local = diff_contact_input.v1_a_local[i_c, i_b]
    v2_a_local = diff_contact_input.v2_a_local[i_c, i_b]
    v3_a_local = diff_contact_input.v3_a_local[i_c, i_b]
    v1_b_local = diff_contact_input.v1_b_local[i_c, i_b]
    v2_b_local = diff_contact_input.v2_b_local[i_c, i_b]
    v3_b_local = diff_contact_input.v3_b_local[i_c, i_b]

    # Support points of the contact
    support_a_local = diff_contact_input.support_a_local[i_c, i_b]
    support_b_local = diff_contact_input.support_b_local[i_c, i_b]

    # Compute global positions of the vertices
    v1_a = gu.qd_transform_by_trans_quat(v1_a_local, pos_a, quat_a)
    v2_a = gu.qd_transform_by_trans_quat(v2_a_local, pos_a, quat_a)
    v3_a = gu.qd_transform_by_trans_quat(v3_a_local, pos_a, quat_a)
    v1_b = gu.qd_transform_by_trans_quat(v1_b_local, pos_b, quat_b)
    v2_b = gu.qd_transform_by_trans_quat(v2_b_local, pos_b, quat_b)
    v3_b = gu.qd_transform_by_trans_quat(v3_b_local, pos_b, quat_b)

    # Compute the vertices on the Minkowski difference
    mink_1 = v1_a - v1_b
    mink_2 = v2_a - v2_b
    mink_3 = v3_a - v3_b
    face_center = (mink_1 + mink_2 + mink_3) / 3.0

    # Compute the witness points on the two geometries. The winding of the stored vertices makes the normal point
    # outward (see func_add_diff_contact_input).
    normal = func_plane_normal(mink_1, mink_2, mink_3)
    normal_norm = normal.norm()
    face_normal = normal / normal_norm

    proj_origin = face_normal * face_normal.dot(mink_1)
    lambda_ = func_triangle_affine_coords(mink_1, mink_2, mink_3, face_normal, normal_norm, proj_origin)

    # Point on geom a
    witness_a = v1_a * lambda_[0] + v2_a * lambda_[1] + v3_a * lambda_[2]
    # Point on geom b
    witness_b = v1_b * lambda_[0] + v2_b * lambda_[1] + v3_b * lambda_[2]

    # The normal and the depth come from the face plane: the difference of the witness points, which is the projection
    # of the origin onto the face, vanishes with the depth and cannot be normalized.
    contact_pos = 0.5 * (witness_a + witness_b)
    contact_normal = -face_normal
    penetration = qd.max(face_normal.dot(face_center), 0.0)

    # Compute weight of the contact point.
    support_a = gu.qd_transform_by_trans_quat(support_a_local, pos_a, quat_a)
    support_b = gu.qd_transform_by_trans_quat(support_b_local, pos_b, quat_b)
    mink = support_a - support_b

    # Boundary weight
    boundary_dist = qd.max(mink.dot(face_normal) - face_center.dot(face_normal), 0.0)
    boundary_weight = 1.0 - qd.math.clamp(boundary_dist / EPS_BOUNDARY, 0.0, 1.0)

    # Distance weight
    distance_weight = 1.0
    if penetration_ref >= 0.0:
        distance_weight = 1.0 - qd.math.clamp((penetration - penetration_ref) / EPS_DISTANCE, 0.0, 1.0)

    # A face whose projection of the origin falls outside of it is rejected beforehand (see func_add_diff_contact_input)
    weight = distance_weight * boundary_weight

    return contact_pos, contact_normal, penetration, weight


@qd.func
def func_plane_contact_frame(i_b: int, i_ga: int, i_gb: int, dyn_state: DynState, dyn_info: DynInfo):
    """World contact normal and convex-side radius of a plane [i_ga] vs convex [i_gb] pair: normal =
    -normalize(R(quat_a) @ plane_dir_local), radius = data[0] for SPHERE / CAPSULE and 0 otherwise.

    Both the forward witness capture and the differentiable reconstruction share this frame (and the convention
    contact_pos = v - 0.5 * penetration * normal built on it)."""
    plane_dir_local = gs.qd_vec3(
        dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]
    )
    plane_dir = gu.qd_transform_by_quat(plane_dir_local, dyn_state.geoms.quat[i_ga, i_b])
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
        normal      = -normalize(R(quat_a) @ plane_dir_local)
        v_world     = R(quat_b) @ core_local + pos_b + radius * normal
        penetration = normal . (v_world - pos_a)
        contact_pos = v_world - 0.5 * penetration * normal

    [i_ga] is the plane geom and [i_gb] the convex geom. [core_local] (box vertex / sphere center / capsule nearest
    endpoint, in the convex geom's local frame) is the pose-independent witness stored by func_convex_convex_contact or
    func_plane_box_contact. [radius] and the plane direction come from the geoms info. Gradients flow to both geom poses
    through the geoms state pos / quat. For a sphere, [core_local] is the local origin, so the orientation gradient is
    zero, matching the rotation-invariant forward contact.

    A contact whose penetration the detection clamped to zero keeps it, with zero derivative. A contact that the
    multi-contact search moved past the edge of the patch to where its depth vanishes comes out at the point of geom B
    it moved from with the negative depth there, and kernel_narrowphase_diff_convex_vs_convex moves it again.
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
def func_triangle_affine_coords(
    v1: qd.types.vector(3),
    v2: qd.types.vector(3),
    v3: qd.types.vector(3),
    unit_normal: qd.types.vector(3),
    normal_norm: float,
    point: qd.types.vector(3),
):
    """
    Compute the affine coordinates of a point on the plane of a triangle.

    The caller checks that the face is nondegenerate. For n = (v2 - v1) x (v3 - v1), pass n / |n| as unit_normal
    and |n| (twice the triangle area) as normal_norm. Each coordinate is a signed subtriangle area divided by the
    triangle area, so uniform scaling cancels out.
    """
    # Dividing by normal_norm instead of normal_sq keeps the backward reciprocal quadratic rather than quartic in
    # normal_norm, avoiding fp32 overflow on sub-millimeter faces.
    normal_norm_inv = 1.0 / normal_norm

    return gs.qd_vec3(
        (v2 - point).cross(v3 - point).dot(unit_normal) * normal_norm_inv,
        (v3 - point).cross(v1 - point).dot(unit_normal) * normal_norm_inv,
        (v1 - point).cross(v2 - point).dot(unit_normal) * normal_norm_inv,
    )


@qd.func
def func_differentiable_contact_bw(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    penetration_ref: float,
    g_pos: qd.types.vector(3),
    g_norm: qd.types.vector(3),
    g_pen_weighted: float,
    g_pen_unweighted: float,
    dyn_state: DynState,
    diff_contact_input: DiffContactInput,
    collider_info: ColliderInfo,
):
    """Manual reverse of func_differentiable_contact.

    Propagates upstream adjoints (g_pos, g_norm, g_pen_weighted on penetration * weight, and g_pen_unweighted on
    unweighted penetration written to penetration_ref) back to (pos_a, quat_a, pos_b, quat_b, penetration_ref).
    """
    EPS_BOUNDARY = collider_info.DIFF_CONTACT_EPS_BOUNDARY[None]
    EPS_DISTANCE = collider_info.DIFF_CONTACT_EPS_DISTANCE[None]

    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    v1_a_local = diff_contact_input.v1_a_local[i_c, i_b]
    v2_a_local = diff_contact_input.v2_a_local[i_c, i_b]
    v3_a_local = diff_contact_input.v3_a_local[i_c, i_b]
    v1_b_local = diff_contact_input.v1_b_local[i_c, i_b]
    v2_b_local = diff_contact_input.v2_b_local[i_c, i_b]
    v3_b_local = diff_contact_input.v3_b_local[i_c, i_b]
    support_a_local = diff_contact_input.support_a_local[i_c, i_b]
    support_b_local = diff_contact_input.support_b_local[i_c, i_b]

    # Forward recomputation
    v1_a = gu.qd_transform_by_trans_quat(v1_a_local, pos_a, quat_a)
    v2_a = gu.qd_transform_by_trans_quat(v2_a_local, pos_a, quat_a)
    v3_a = gu.qd_transform_by_trans_quat(v3_a_local, pos_a, quat_a)
    v1_b = gu.qd_transform_by_trans_quat(v1_b_local, pos_b, quat_b)
    v2_b = gu.qd_transform_by_trans_quat(v2_b_local, pos_b, quat_b)
    v3_b = gu.qd_transform_by_trans_quat(v3_b_local, pos_b, quat_b)

    mink_1 = v1_a - v1_b
    mink_2 = v2_a - v2_b
    mink_3 = v3_a - v3_b
    face_center = (mink_1 + mink_2 + mink_3) / gs.qd_float(3.0)

    edge_12 = mink_2 - mink_1
    edge_13 = mink_3 - mink_1
    normal = edge_12.cross(edge_13)
    normal_norm = normal.norm()
    normal_norm_inv = gs.qd_float(1.0) / normal_norm
    face_normal = normal * normal_norm_inv

    dist_1 = face_normal.dot(mink_1)
    proj_origin = face_normal * dist_1
    d1 = mink_1 - proj_origin
    d2 = mink_2 - proj_origin
    d3 = mink_3 - proj_origin
    c0 = d2.cross(d3)
    c1 = d3.cross(d1)
    c2 = d1.cross(d2)
    lam0 = c0.dot(face_normal) * normal_norm_inv
    lam1 = c1.dot(face_normal) * normal_norm_inv
    lam2 = c2.dot(face_normal) * normal_norm_inv

    pen_raw = face_normal.dot(face_center)
    penetration = qd.max(pen_raw, gs.qd_float(0.0))

    support_a = gu.qd_transform_by_trans_quat(support_a_local, pos_a, quat_a)
    support_b = gu.qd_transform_by_trans_quat(support_b_local, pos_b, quat_b)
    mink = support_a - support_b

    bd_raw = mink.dot(face_normal) - face_center.dot(face_normal)
    boundary_dist = qd.max(bd_raw, gs.qd_float(0.0))
    b_ratio = boundary_dist / EPS_BOUNDARY
    boundary_weight = gs.qd_float(1.0) - qd.math.clamp(b_ratio, gs.qd_float(0.0), gs.qd_float(1.0))

    distance_weight = gs.qd_float(1.0)
    d_ratio = gs.qd_float(0.0)
    if penetration_ref >= gs.qd_float(0.0):
        d_ratio = (penetration - penetration_ref) / EPS_DISTANCE
        distance_weight = gs.qd_float(1.0) - qd.math.clamp(d_ratio, gs.qd_float(0.0), gs.qd_float(1.0))

    weight = distance_weight * boundary_weight

    # Reverse pass
    g_pen = g_pen_weighted * weight + g_pen_unweighted
    g_weight = g_pen_weighted * penetration
    g_distance_weight = g_weight * boundary_weight
    g_boundary_weight = g_weight * distance_weight

    g_penetration_ref = gs.qd_float(0.0)
    if penetration_ref >= gs.qd_float(0.0):
        if d_ratio > gs.qd_float(0.0) and d_ratio < gs.qd_float(1.0):
            g_d_pen = -g_distance_weight / EPS_DISTANCE
            g_pen = g_pen + g_d_pen
            g_penetration_ref = -g_d_pen

    g_face_normal = -g_norm
    g_face_center = gs.qd_vec3(0.0, 0.0, 0.0)
    g_mink = gs.qd_vec3(0.0, 0.0, 0.0)
    if bd_raw > gs.qd_float(0.0) and b_ratio < gs.qd_float(1.0):
        g_bd = -g_boundary_weight / EPS_BOUNDARY
        g_mink = g_bd * face_normal
        g_face_center = g_face_center - g_bd * face_normal
        g_face_normal = g_face_normal + g_bd * (mink - face_center)

    g_support_a = g_mink
    g_support_b = -g_mink

    if pen_raw > gs.qd_float(0.0):
        g_face_normal = g_face_normal + g_pen * face_center
        g_face_center = g_face_center + g_pen * face_normal

    g_witness = gs.qd_float(0.5) * g_pos
    g_v1_a = g_witness * lam0
    g_v2_a = g_witness * lam1
    g_v3_a = g_witness * lam2
    g_v1_b = g_witness * lam0
    g_v2_b = g_witness * lam1
    g_v3_b = g_witness * lam2

    g_lam0 = g_witness.dot(v1_a + v1_b)
    g_lam1 = g_witness.dot(v2_a + v2_b)
    g_lam2 = g_witness.dot(v3_a + v3_b)

    # Reverse func_triangle_affine_coords
    g_normal_norm = -(g_lam0 * lam0 + g_lam1 * lam1 + g_lam2 * lam2) * normal_norm_inv
    s0 = g_lam0 * normal_norm_inv
    s1 = g_lam1 * normal_norm_inv
    s2 = g_lam2 * normal_norm_inv

    g_face_normal = g_face_normal + s0 * c0 + s1 * c1 + s2 * c2
    g_d1 = s1 * face_normal.cross(d3) + s2 * d2.cross(face_normal)
    g_d2 = s0 * d3.cross(face_normal) + s2 * face_normal.cross(d1)
    g_d3 = s0 * face_normal.cross(d2) + s1 * d1.cross(face_normal)

    g_mink_1 = g_d1
    g_mink_2 = g_d2
    g_mink_3 = g_d3
    g_proj_origin = -(g_d1 + g_d2 + g_d3)

    # Reverse proj_origin = face_normal * face_normal.dot(mink_1)
    g_dist_1 = g_proj_origin.dot(face_normal)
    g_face_normal = g_face_normal + g_proj_origin * dist_1 + g_dist_1 * mink_1
    g_mink_1 = g_mink_1 + g_dist_1 * face_normal

    # Reverse face_normal = normal / normal_norm
    g_normal_norm = g_normal_norm - g_face_normal.dot(face_normal) * normal_norm_inv
    g_normal = g_face_normal * normal_norm_inv + g_normal_norm * face_normal

    # Reverse normal = (mink_2 - mink_1) x (mink_3 - mink_1)
    g_edge_12 = edge_13.cross(g_normal)
    g_edge_13 = g_normal.cross(edge_12)
    g_mink_1 = g_mink_1 - (g_edge_12 + g_edge_13)
    g_mink_2 = g_mink_2 + g_edge_12
    g_mink_3 = g_mink_3 + g_edge_13

    # Reverse face_center = (mink_1 + mink_2 + mink_3) / 3
    g_fc_third = g_face_center / gs.qd_float(3.0)
    g_mink_1 = g_mink_1 + g_fc_third
    g_mink_2 = g_mink_2 + g_fc_third
    g_mink_3 = g_mink_3 + g_fc_third

    # Reverse mink_i = v_i_a - v_i_b
    g_v1_a = g_v1_a + g_mink_1
    g_v2_a = g_v2_a + g_mink_2
    g_v3_a = g_v3_a + g_mink_3
    g_v1_b = g_v1_b - g_mink_1
    g_v2_b = g_v2_b - g_mink_2
    g_v3_b = g_v3_b - g_mink_3

    # Reverse world transforms of vertices and support points
    g_pos_a = g_v1_a + g_v2_a + g_v3_a + g_support_a
    g_quat_a = (
        gu.qd_transform_by_quat_grad_quat(v1_a_local, quat_a, g_v1_a)
        + gu.qd_transform_by_quat_grad_quat(v2_a_local, quat_a, g_v2_a)
        + gu.qd_transform_by_quat_grad_quat(v3_a_local, quat_a, g_v3_a)
        + gu.qd_transform_by_quat_grad_quat(support_a_local, quat_a, g_support_a)
    )
    g_pos_b = g_v1_b + g_v2_b + g_v3_b + g_support_b
    g_quat_b = (
        gu.qd_transform_by_quat_grad_quat(v1_b_local, quat_b, g_v1_b)
        + gu.qd_transform_by_quat_grad_quat(v2_b_local, quat_b, g_v2_b)
        + gu.qd_transform_by_quat_grad_quat(v3_b_local, quat_b, g_v3_b)
        + gu.qd_transform_by_quat_grad_quat(support_b_local, quat_b, g_support_b)
    )

    return g_pos_a, g_quat_a, g_pos_b, g_quat_b, g_penetration_ref


@qd.func
def func_differentiable_plane_contact_bw(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    g_pos: qd.types.vector(3),
    g_norm: qd.types.vector(3),
    g_pen: float,
    dyn_state: DynState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Manual reverse of func_differentiable_plane_contact.

    Propagates upstream adjoints (g_pos, g_norm, g_pen) back to (pos_a, quat_a, pos_b, quat_b).
    """
    EPS = rigid_info.EPS[None]
    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]

    plane_dir_local = gs.qd_vec3(
        dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]
    )
    plane_dir = gu.qd_transform_by_quat(plane_dir_local, quat_a)
    plane_dir_norm = qd.max(plane_dir.norm(), EPS)
    normal = -plane_dir / plane_dir_norm

    radius = gs.qd_float(0.0)
    geom_type_b = dyn_info.geoms.type[i_gb]
    if geom_type_b == gs.GEOM_TYPE.SPHERE or geom_type_b == gs.GEOM_TYPE.CAPSULE:
        radius = dyn_info.geoms.data[i_gb][0]

    core_local = diff_contact_input.core_local[i_c, i_b]
    core_world = gu.qd_transform_by_trans_quat(core_local, pos_b, quat_b)
    v_world = core_world + radius * normal
    diff_va = v_world - pos_a
    pen_raw = normal.dot(diff_va)

    g_pen_raw = gs.qd_float(0.0) if diff_contact_input.has_zero_penetration[i_c, i_b] else g_pen
    g_pen_raw = g_pen_raw - gs.qd_float(0.5) * g_pos.dot(normal)
    g_normal = g_norm - gs.qd_float(0.5) * pen_raw * g_pos + g_pen_raw * diff_va
    g_v_world = g_pos + g_pen_raw * normal
    g_pos_a = -g_pen_raw * normal
    g_normal = g_normal + radius * g_v_world

    g_pos_b = g_v_world
    g_quat_b = gu.qd_transform_by_quat_grad_quat(core_local, quat_b, g_v_world)

    g_plane_dir = (normal * normal.dot(g_normal) - g_normal) / plane_dir_norm
    g_quat_a = gu.qd_transform_by_quat_grad_quat(plane_dir_local, quat_a, g_plane_dir)

    return g_pos_a, g_quat_a, g_pos_b, g_quat_b
