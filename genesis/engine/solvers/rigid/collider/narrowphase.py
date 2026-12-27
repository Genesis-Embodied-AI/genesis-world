"""
Narrow-phase collision detection functions.

This module contains SDF-based contact detection, convex-convex contact,
terrain detection, box-box contact, and multi-contact search algorithms.
"""

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
import genesis.utils.simt as su
from genesis.engine.solvers.rigid.data import RIGID_ERROR_CODE, DynInfo, DynState, RigidInfo
from genesis.utils.data import eoa

from . import capsule_contact, diff_gjk, gjk, mpr
from .box_contact import func_box_box_contact, func_plane_box_contact, func_sphere_box_contact
from .constants import CCD_ALGORITHM_CODE, MULTICONTACT_ENTRY, MULTICONTACT_SLOT, PORTAL_STATUS
from .contact import (
    func_add_contact,
    func_add_diff_contact_input,
    func_apply_smooth_refinement,
    func_compute_geom_pair_scale,
    func_compute_mc_tolerance,
    func_contact_orthogonals,
    func_perturb_geom_pair,
    func_reduce_contacts_by_wrench,
    func_reserve_contacts,
    func_set_contact,
    func_smooth_surface_point,
)
from .data import ColliderInfo, ColliderState, DiffContactInput, GJKInfo, GJKState
from .mpr import MPRInfo, MPRState
from .support_field import SupportFieldInfo
from .utils import func_closest_points_on_segments, func_is_discrete_geoms, func_is_point_in_geom_aabb


@qd.func
def func_terrain_triangle(i_hf_x: int, i_hf_y: int, i_sub: int, collider_info: ColliderInfo):
    """Return the corners of a triangle of the height field, then the upward normal and the offset of its plane.

    Cell (i_hf_x, i_hf_y) is cut along the diagonal of the visual mesh (see genesis/utils/terrain.py): triangle 0 has
    the corners (i_hf_x, i_hf_y), (i_hf_x + 1, i_hf_y), (i_hf_x, i_hf_y + 1) and triangle 1 the corners
    (i_hf_x + 1, i_hf_y), (i_hf_x, i_hf_y + 1), (i_hf_x + 1, i_hf_y + 1).
    """
    xy_scale = collider_info.terrain_scale[0]
    corners = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i_corner in qd.static(range(3)):
        i_v_x = i_hf_x + (i_sub + i_corner) % 2
        i_v_y = i_hf_y + (i_sub + i_corner) // 2
        corners[i_corner, 0] = xy_scale * i_v_x + collider_info.terrain_aabb_min[None][0]
        corners[i_corner, 1] = xy_scale * i_v_y + collider_info.terrain_aabb_min[None][1]
        corners[i_corner, 2] = collider_info.terrain_hf[i_v_x, i_v_y]
    # The normal comes from the differences of the heights along both axes rather than from the edges of the triangle,
    # whose corners the compiler may round differently, which would tilt it off an axis the heights do not change along
    slope_x = collider_info.terrain_hf[i_hf_x + 1, i_hf_y + i_sub] - collider_info.terrain_hf[i_hf_x, i_hf_y + i_sub]
    slope_y = collider_info.terrain_hf[i_hf_x + i_sub, i_hf_y + 1] - collider_info.terrain_hf[i_hf_x + i_sub, i_hf_y]
    normal = qd.Vector([-slope_x, -slope_y, xy_scale]).normalized()
    return corners, normal, normal.dot(corners[0, :])


@qd.func
def func_terrain_height(point: qd.types.vector(3), collider_info: ColliderInfo) -> float:
    """Return the height of the terrain under a point, on the triangle of the height field it lies over.

    A point past the samples takes the height of the plane of the nearest triangle.
    """
    xy_scale = collider_info.terrain_scale[0]
    hf_x = (point[0] - collider_info.terrain_aabb_min[None][0]) / xy_scale
    hf_y = (point[1] - collider_info.terrain_aabb_min[None][1]) / xy_scale
    i_hf_x = qd.max(qd.min(gs.qd_int(qd.floor(hf_x)), collider_info.terrain_shape[0] - 2), 0)
    i_hf_y = qd.max(qd.min(gs.qd_int(qd.floor(hf_y)), collider_info.terrain_shape[1] - 2), 0)
    # The triangles of a cell part along the diagonal from corner (i_hf_x + 1, i_hf_y) to corner (i_hf_x, i_hf_y + 1)
    i_sub = 1 if hf_x - i_hf_x + hf_y - i_hf_y > 1.0 else 0
    _, normal, offset = func_terrain_triangle(i_hf_x, i_hf_y, i_sub, collider_info)
    return (offset - normal[0] * point[0] - normal[1] * point[1]) / normal[2]


@qd.func
def func_convex_hull_insert(
    tid: int,
    n_verts_hull: int,
    point: qd.types.vector(4),
    origin: qd.types.vector(3),
    axis_0: qd.types.vector(3),
    axis_1: qd.types.vector(3),
    hull: qd.template(),
    length_tol: float,
    block_dim: qd.template(),
    max_verts_per_hull: qd.template(),
):
    """Add a point to a convex polygon of a plane in place, returning its number of vertices.

    The polygon runs counterclockwise about 'axis_0 x axis_1' through the first 'n_verts_hull' slots of 'hull', a
    buffer spread over the lanes of a block (see su.qd_lane_vector_get), points in space measured by their coordinates
    along the two axes from 'origin', each row holding the position of a point then a value it carries along. A point
    within 'length_tol' of the polygon leaves it as it is. A polygon of fewer than three vertices is a point or a
    segment, which keeps its farthest points. A polygon of 'max_verts_per_hull' vertices drops the vertex spanning the
    least area with its neighbors to make room, which keeps the vertices of a round outline evenly spread. Every lane of
    the block calls it with the same arguments but 'tid', the lanes sharing the edges and vertices of the polygon.
    """
    N_ROWS = qd.static(hull.n)
    n_verts_result = n_verts_hull
    point_offset = point[:3] - origin
    point_2d = qd.Vector([axis_0.dot(point_offset), axis_1.dot(point_offset)])
    row_a = su.qd_lane_slot_read(hull, 0, block_dim)
    row_b = su.qd_lane_slot_read(hull, 1, block_dim)
    a = row_a[:3] - origin
    b = row_b[:3] - origin
    a_2d = qd.Vector([axis_0.dot(a), axis_1.dot(a)])
    b_2d = qd.Vector([axis_0.dot(b), axis_1.dot(b)])
    if n_verts_hull == 0:
        su.qd_lane_slot_write(hull, 0, point, tid, block_dim)
        n_verts_result = 1
    elif n_verts_hull == 1:
        if (point_2d - a_2d).norm() > length_tol:
            su.qd_lane_slot_write(hull, 1, point, tid, block_dim)
            n_verts_result = 2
    elif n_verts_hull == 2:
        edge = b_2d - a_2d
        offset = point_2d - a_2d
        cross = edge.cross(offset)
        edge_length_sq = edge.norm_sqr()
        area_tol = length_tol * qd.sqrt(edge_length_sq)
        if qd.abs(cross) <= area_tol:
            # Along the segment, the point replaces the end it lies past
            dist_along_edge = offset.dot(edge)
            if dist_along_edge < -area_tol:
                su.qd_lane_slot_write(hull, 0, point, tid, block_dim)
            elif dist_along_edge > edge_length_sq + area_tol:
                su.qd_lane_slot_write(hull, 1, point, tid, block_dim)
        else:
            if cross < 0.0:
                su.qd_lane_slot_write(hull, 2, row_b, tid, block_dim)
                su.qd_lane_slot_write(hull, 1, point, tid, block_dim)
            else:
                su.qd_lane_slot_write(hull, 2, point, tid, block_dim)
            n_verts_result = 3
    else:
        # A point lying past no edge by more than the tolerance is within the polygon. Otherwise, the point replaces
        # every edge it lies past or along within the tolerance, so that no vertex is left on an edge of the polygon.
        # These edges run consecutively around the edge the point lies farthest past, the first of them on a tie, and
        # the run is taken from it, since the rounding of the edges the point lies along could otherwise split them
        # into several runs. Each lane measures the edges starting at the vertices it holds, each edge seeing the point
        # taking a bit of a mask.
        edges_seen = qd.u32(0)
        i_edge_farthest = max_verts_per_hull
        dist_farthest = -length_tol
        for i_row in range(N_ROWS):
            i_edge = i_row * block_dim + tid
            row_v = su.qd_lane_local_get(hull, i_row, block_dim)
            row_v_next = su.qd_lane_slot_gather(hull, (i_edge + 1) % n_verts_hull, block_dim)
            is_seen = False
            if i_edge < n_verts_hull:
                v = row_v[:3] - origin
                v_next = row_v_next[:3] - origin
                v_2d = qd.Vector([axis_0.dot(v), axis_1.dot(v)])
                edge = qd.Vector([axis_0.dot(v_next), axis_1.dot(v_next)]) - v_2d
                dist = edge.cross(point_2d - v_2d) / edge.norm()
                is_seen = dist < length_tol
                if dist < dist_farthest:
                    dist_farthest = dist
                    i_edge_farthest = i_edge
            if qd.static(block_dim > 1):
                edges_seen = edges_seen | (su.qd_block_ballot(is_seen) << qd.u32(i_row * block_dim))
            elif is_seen:
                edges_seen = edges_seen | (qd.u32(1) << qd.u32(i_edge))
        if qd.static(block_dim > 1):
            dist_min = su.qd_block_min(dist_farthest)
            i_edge_farthest = su.qd_block_min(qd.select(dist_farthest <= dist_min, i_edge_farthest, max_verts_per_hull))
        if i_edge_farthest < max_verts_per_hull:
            # The run leaves two vertices of the polygon at least, between which the point goes. It extends forward
            # then backward from the farthest edge over the bits of the seen edges rotated to start at that edge.
            mask = (qd.u32(1) << qd.u32(n_verts_hull)) - qd.u32(1)
            edges_rotated = (edges_seen >> qd.u32(i_edge_farthest)) | (
                edges_seen << qd.u32(n_verts_hull - i_edge_farthest)
            )
            edges_rotated = edges_rotated & mask
            n_forward = qd.cast(qd.math.ffs(~(edges_rotated >> qd.u32(1))), gs.qd_int) - 1
            n_forward = qd.min(n_forward, n_verts_hull - 2)
            edges_unseen = ~edges_rotated & mask
            n_backward = n_verts_hull - 1
            if edges_unseen != 0:
                n_backward = n_verts_hull - 1 - (31 - qd.math.clz(edges_unseen))
            n_backward = qd.min(n_backward, n_verts_hull - 2 - n_forward)
            i_edge_last = (i_edge_farthest + n_forward) % n_verts_hull
            i_edge_first = (i_edge_farthest - n_backward + n_verts_hull) % n_verts_hull
            # The vertices from the end of the last edge seeing the point round to the start of the first one stay,
            # followed by the point
            n_kept = (i_edge_first - i_edge_last - 1 + 2 * n_verts_hull) % n_verts_hull + 1
            vertices = hull
            for i_row in range(N_ROWS):
                i_v = i_row * block_dim + tid
                row = su.qd_lane_slot_gather(vertices, (i_edge_last + 1 + i_v) % n_verts_hull, block_dim)
                if i_v < n_kept:
                    su.qd_lane_local_set(hull, i_row, row, block_dim)
            if n_kept + 1 > max_verts_per_hull:
                # Each kept vertex spans an area with the vertices before and after it, the point following the last
                # kept vertex and preceding the first one
                i_v_dropped = max_verts_per_hull
                area_min = gs.qd_float(1e30)
                for i_row in range(N_ROWS):
                    i_v = i_row * block_dim + tid
                    row_prev = su.qd_lane_slot_gather(hull, qd.max(i_v - 1, 0), block_dim)
                    row_next = su.qd_lane_slot_gather(hull, qd.min(i_v + 1, max_verts_per_hull - 1), block_dim)
                    row = su.qd_lane_local_get(hull, i_row, block_dim)
                    v_prev = point_offset
                    if i_v > 0:
                        v_prev = row_prev[:3] - origin
                    v_next = point_offset
                    if i_v + 1 < n_kept:
                        v_next = row_next[:3] - origin
                    v = row[:3] - origin
                    area = qd.abs((v - v_prev).cross(v_next - v_prev).dot(axis_0.cross(axis_1)))
                    if i_v < n_kept and area < area_min:
                        area_min = area
                        i_v_dropped = i_v
                if qd.static(block_dim > 1):
                    area_least = su.qd_block_min(area_min)
                    i_v_dropped = su.qd_block_min(qd.select(area_min <= area_least, i_v_dropped, max_verts_per_hull))
                vertices = hull
                for i_row in range(N_ROWS):
                    i_v = i_row * block_dim + tid
                    row = su.qd_lane_slot_gather(vertices, qd.min(i_v + 1, max_verts_per_hull - 1), block_dim)
                    if i_v >= i_v_dropped and i_v < n_kept - 1:
                        su.qd_lane_local_set(hull, i_row, row, block_dim)
                n_kept = n_kept - 1
            su.qd_lane_slot_write(hull, n_kept, point, tid, block_dim)
            n_verts_result = n_kept + 1
    return n_verts_result


@qd.func
def func_convex_polygon_select(
    tid: int, n_points: int, center: qd.types.vector(2), points: qd.template(), block_dim: qd.template()
) -> qd.types.vector(4, dtype=qd.i32):
    """Select the four vertices of a convex polygon of a plane that hold a point inside the farthest from their edges.

    The polygon runs counterclockwise through the first 'n_points' slots of 'points', a buffer spread over the lanes of
    a block (see su.qd_lane_vector_get) whose rows hold the two coordinates of a vertex, and holds 'center'. The
    selection keeps 'center' the farthest from the edges of the polygon its vertices span, of the selections doing so
    nearly as well the one whose vertices lie the most spread around 'center' along its least spread direction. It
    comes as their slots. Every lane of the block calls it with the same arguments but 'tid', the lanes sharing the
    selections to try, and the selection is the same for any number of lanes.
    """
    # Margins within this fraction of the largest one tie, so that symmetric selections keep the one spreading the
    # vertices the most, whatever the rounding
    TIE_BAND = qd.static(0.01)
    # A selection joins a chord between two vertices to a vertex on each side, the center lying inside their polygon as
    # far from its edges as from the nearer of the edges on either side, so that the vertex on each side is the one
    # keeping its two edges the farthest. The chords fold their pairs of slots into a rectangle of 'n_points' columns.
    n_chords = n_points * (n_points - 1) // 2
    # The first stage finds the largest margin and the second the most spread selection within its band, the lowest
    # chord breaking an exact tie
    margin_max = gs.qd_float(-1e30)
    selection = qd.Vector([-1, -1, -1, -1], dt=qd.i32)
    for i_stage in range(2):
        margin_lane = gs.qd_float(-1e30)
        spread_lane = gs.qd_float(-1.0)
        i_chord_lane = n_chords
        selection_lane = qd.Vector([-1, -1, -1, -1], dt=qd.i32)
        for i_chord_ in range((n_chords + block_dim - 1) // block_dim):
            i_chord = i_chord_ * block_dim + tid
            i_ = i_chord // n_points
            j_ = i_chord % n_points
            i = n_points - 2 - i_ if j_ <= i_ else i_
            j = n_points - 1 - j_ if j_ <= i_ else j_
            is_chord = i_chord < n_chords
            if not is_chord:
                i = 0
                j = 0
            point_i = su.qd_lane_slot_gather(points, i, block_dim)
            point_j = su.qd_lane_slot_gather(points, j, block_dim)
            # For each side, the vertex keeping the center farthest inside its two edges, the farthest from the center
            # on a tie, the vertices running from i to j on the left of the chord
            margins = qd.Vector([-1e30, -1e30], dt=gs.qd_float)
            distances = qd.Vector([-1.0, -1.0], dt=gs.qd_float)
            vertices = qd.Vector([-1, -1], dt=qd.i32)
            for k in range(n_points):
                point_k = su.qd_lane_slot_read(points, k, block_dim)
                if is_chord and k != i and k != j:
                    is_left = i < k and k < j
                    # The triangle runs counterclockwise from the end of the chord before the vertex
                    corner_0 = point_i if is_left else point_j
                    corner_2 = point_j if is_left else point_i
                    edge_0 = point_k - corner_0
                    edge_1 = corner_2 - point_k
                    offset_0 = center - corner_0
                    offset_1 = center - point_k
                    margin = qd.min(
                        (edge_0[0] * offset_0[1] - edge_0[1] * offset_0[0]) / edge_0.norm(),
                        (edge_1[0] * offset_1[1] - edge_1[1] * offset_1[0]) / edge_1.norm(),
                    )
                    distance = offset_1.norm_sqr()
                    i_side = 0 if is_left else 1
                    band = TIE_BAND * qd.abs(margins[i_side])
                    is_better = margin > margins[i_side] + band
                    is_tied = margin >= margins[i_side] - band and distance > distances[i_side]
                    if is_better or is_tied:
                        margins[i_side] = margin
                        distances[i_side] = distance
                        vertices[i_side] = k
            margin = qd.min(margins[0], margins[1])
            is_valid = vertices[0] >= 0 and vertices[1] >= 0
            if i_stage == 0:
                if is_valid:
                    margin_lane = qd.max(margin_lane, margin)
            else:
                # The spread of the vertices around the center along its least spread direction, the smallest
                # eigenvalue of their second moment about it
                candidate = qd.Vector([i, j, vertices[0], vertices[1]], dt=qd.i32)
                moment = qd.Matrix.zero(gs.qd_float, 2, 2)
                for i_v in qd.static(range(4)):
                    arm = su.qd_lane_slot_gather(points, qd.max(candidate[i_v], 0), block_dim) - center
                    moment = moment + arm.outer_product(arm)
                trace = moment[0, 0] + moment[1, 1]
                determinant = moment[0, 0] * moment[1, 1] - moment[0, 1] * moment[1, 0]
                spread = 0.5 * (trace - qd.sqrt(qd.max(trace**2 - 4.0 * determinant, 0.0)))
                is_tied = margin >= margin_max - TIE_BAND * qd.abs(margin_max)
                if is_valid and is_tied and spread > spread_lane:
                    spread_lane = spread
                    i_chord_lane = i_chord
                    selection_lane = candidate
        if i_stage == 0:
            margin_max = margin_lane
            if qd.static(block_dim > 1):
                margin_max = su.qd_block_max(margin_lane)
        else:
            selection = selection_lane
            if qd.static(block_dim > 1):
                spread_max = su.qd_block_max(spread_lane)
                i_chord_best = su.qd_block_min(qd.select(spread_lane >= spread_max, i_chord_lane, n_chords))
                i_lane = i_chord_best % block_dim
                selection = qd.Vector([su.qd_block_shuffle(selection_lane[k], i_lane) for k in qd.static(range(4))])
    return selection


@qd.func
def func_is_terrain_contact_redundant(
    n_contacts_tested: int,
    n_contacts: int,
    contact_pos: qd.types.vector(3),
    top_plane: qd.types.vector(4),
    face_plane: qd.types.vector(4),
    contacts_pos: qd.template(),
    contacts_plane: qd.template(),
    collider_info: ColliderInfo,
    tol: float,
    normal_cos_tol: float,
    pruning_tol: float,
    depth_rounding: float,
    face_cos_min: float,
    block_dim: qd.template(),
    is_edge: bool,
):
    """Return whether a contact of a terrain pair is redundant with the contacts the pair keeps.

    Every lane of the block calls it with the same slots.
    """
    # The patch of a face spans the prism tops in its plane that geom A presses as one region, and its border, where the
    # prisms around it find edge contacts and contacts on faces a few degrees off, as deep as the patch. These contacts
    # would flicker in and out from one step to the next as the geom moves over the cells, so a contact lying in the
    # plane of a kept face and in its region is redundant unless it presses on a face far from it, such as a wall.
    top_normal = top_plane[:3]
    face_normal = face_plane[:3]
    is_redundant = False
    for i_c_ in range(n_contacts_tested, n_contacts):
        plane = su.qd_lane_slot_read(contacts_plane, i_c_, block_dim)
        contact_pos_kept = su.qd_lane_slot_read(contacts_pos, i_c_, block_dim)
        normal_kept = plane[:3]
        # The contact lies in the region of contact of the kept one when geom A pressed as deep as the kept contact
        # still presses the terrain halfway between them, rather than clearing a dip between two separate bumps. The
        # kept contact lies half its depth under the plane of its face.
        midpoint = 0.5 * (contact_pos + contact_pos_kept)
        terrain_mid = qd.Vector([midpoint[0], midpoint[1], func_terrain_height(midpoint, collider_info)])
        depth_kept = 2.0 * (plane[3] - normal_kept.dot(contact_pos_kept))
        is_connected = normal_kept.dot(terrain_mid) - plane[3] > -depth_kept
        # The prism top lies in the plane of the kept face as the pruning tells contacts of one patch apart, its
        # normal along the kept one and its offset from the kept plane within the pruning tolerance of their distance
        # along it (see pruning_tol in func_contact_mpr_terrain)
        gap = contact_pos - contact_pos_kept
        gap_along = (gap - gap.dot(normal_kept) * normal_kept).norm()
        gap_planes = qd.abs(plane[3] - normal_kept.dot(contact_pos) - top_plane[3] + top_normal.dot(contact_pos))
        is_coplanar = (
            top_normal.dot(normal_kept) > normal_cos_tol and gap_planes <= pruning_tol * gap_along + depth_rounding
        )
        # A contact on a face a few degrees off lies on the border of the kept patch when it lies as close to the plane
        # of the kept face as the kept contact lies deep, the face curving away from it more past the border
        is_crease = is_edge or face_normal.dot(normal_kept) > face_cos_min
        is_in_plane = normal_kept.norm_sqr() > 0.25 and qd.abs(normal_kept.dot(contact_pos) - plane[3]) < depth_kept
        if is_connected and (is_coplanar or (is_crease and is_in_plane)):
            is_redundant = True
        # Contacts at one place along different normals act differently, a corner of geom A pressing both a floor and
        # a wall say, so that the place alone makes a contact redundant only with one on the same face, or on an edge
        is_same_face = face_normal.dot(normal_kept) > face_cos_min or (is_edge and normal_kept.norm_sqr() < 0.25)
        if is_same_face and (contact_pos - contact_pos_kept).norm() < tol:
            is_redundant = True
    return is_redundant


@qd.func
def func_contact_mpr_terrain(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    i_b: int,
    tid: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    block_dim: qd.template(),
    errno: qd.Tensor,
):
    """Detect the contacts of a convex geom against the terrain, the lanes of a block sharing the work.

    A geom resting on faces of the terrain gets the contacts that best carry the wrenches its contact patches with them
    can withstand, among the corners of each patch and the deepest point of the geom over each face, up to the number
    of contacts of a terrain pair. The contacts are the same for any number of lanes.
    """
    pos_a, quat_a = dyn_state.geoms.pos[i_ga, i_b], dyn_state.geoms.quat[i_ga, i_b]
    pos_b, quat_b = dyn_state.geoms.pos[i_gb, i_b], dyn_state.geoms.quat[i_gb, i_b]
    MAX_CONTACTS_PER_PAIR = qd.static(collider_config.max_contacts_per_terrain_pair)
    # Directions along which the patch is sampled and its corners are taken, which catch every corner of a polygon whose
    # angles are 135 deg or less. The extremes of both outlines along them take a bit each of a 32-bit mask, and so do
    # the vertices of a patch (see func_convex_hull_insert).
    N_DIRECTIONS = qd.static(16)
    # Vertices a patch holds, as many as the directions resolve along its outline
    MAX_VERTS_PER_HULL = qd.static(N_DIRECTIONS)
    # Contacts a patch keeps at most, which span a polygon as well as more of them would to the soft contact
    MAX_CONTACTS_PER_PATCH = qd.static(4)
    # Contacts the search keeps at most, each spanning a patch, which leaves the reduction more patches to choose from
    # than the contacts the pair keeps
    N_PASSES = qd.static(2 * MAX_CONTACTS_PER_PAIR)
    # Angle of the first of these directions from the first axis of the geom, a fraction of a turn that no symmetry of a
    # face shares: a direction along a symmetry axis of a face leaves its support tied between two corners, the edges of
    # a box along its axes as well as the sides of a regular polygon, and rounding then switches the corner of the patch
    # from one step to the next, which turns the geom
    DIRECTION_OFFSET = qd.static(0.1)
    # Tilt of the widest samples of the patch from the normal of the face, short of the side of a geom resting on it
    TILT_WIDE = qd.static(1.4)
    # Bisections of the tilt of a sample of the patch, to 1/256 of the ratio of the tangents of the widest tilt and the
    # narrow one
    N_BISECTIONS = qd.static(8)
    # Cosine of the angle under which a contact normal snaps to the face of the terrain close to it: wide enough for the
    # bias MPR picks up at the edges of a cell, narrow enough for a cliff edge to keep the normal MPR finds
    FACE_COS_MIN = qd.static(0.95)

    is_multi_contact = (
        qd.static(rigid_config.enable_multi_contact)
        and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.SPHERE
        and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.ELLIPSOID
    )

    is_return = False
    geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
    tol = collider_info.MC_TOLERANCE[None] * geom_pair_scale
    i_pair = collider_info.geom_pair_idx[i_ga, i_gb]

    # Transform to terrain's frame (using local variables, not modifying global state)
    pos_a_terrain_frame, quat_a_terrain_frame = gu.qd_transform_pos_quat_by_trans_quat(
        pos_a - pos_b, quat_a, qd.Vector.zero(gs.qd_float, 3), gu.qd_inv_quat(quat_b)
    )
    pos_b_terrain_frame = qd.Vector.zero(gs.qd_float, 3)
    quat_b_terrain_frame = gu.qd_identity_quat()

    # Bounds of the geom in the frame of the terrain, max corner then min corner, one support query per lane
    xyz_max_min = qd.Vector.zero(gs.qd_float, 6)
    for i_chunk_ in range((6 + block_dim - 1) // block_dim):
        i_dir = i_chunk_ * block_dim + tid
        extent = gs.qd_float(0.0)
        if i_dir < 6:
            i_axis = i_dir % 3
            direction = qd.Vector.zero(gs.qd_float, 3)
            direction[i_axis] = 1.0 if i_dir < 3 else -1.0
            v = mpr.func_support_driver(
                i_ga,
                i_wk,
                direction,
                pos_a_terrain_frame,
                quat_a_terrain_frame,
                collider_state,
                dyn_info,
                support_field_info,
                rigid_config,
                collider_config,
            )
            extent = v[i_axis]
        if qd.static(block_dim > 1):
            for i in qd.static(range(6)):
                xyz_max_min[i] = su.qd_block_shuffle(extent, i)
        else:
            xyz_max_min[i_dir] = extent

    for i in qd.static(range(3)):
        if (
            collider_info.terrain_aabb_max[None][i] < xyz_max_min[i + 3]
            or collider_info.terrain_aabb_min[None][i] > xyz_max_min[i]
        ):
            is_return = True

    if not is_return:
        # The samples under the bounds span height-field indices i_hf_x_start..i_hf_x_last along X and
        # i_hf_y_start..i_hf_y_last along Y, both included, leaving no cell when the bounds lie past the last sample
        xy_scale = collider_info.terrain_scale[0]
        i_hf_x_start = gs.qd_int(qd.floor((xyz_max_min[3] - collider_info.terrain_aabb_min[None][0]) / xy_scale))
        i_hf_x_last = gs.qd_int(qd.ceil((xyz_max_min[0] - collider_info.terrain_aabb_min[None][0]) / xy_scale))
        i_hf_y_start = gs.qd_int(qd.floor((xyz_max_min[4] - collider_info.terrain_aabb_min[None][1]) / xy_scale))
        i_hf_y_last = gs.qd_int(qd.ceil((xyz_max_min[1] - collider_info.terrain_aabb_min[None][1]) / xy_scale))
        # The bounds of the terrain reach one cell past its last sample
        i_hf_x_last = qd.min(collider_info.terrain_shape[0] - 1, i_hf_x_last)
        i_hf_y_last = qd.min(collider_info.terrain_shape[1] - 1, i_hf_y_last)
        i_hf_x_start = qd.min(qd.max(0, i_hf_x_start), i_hf_x_last)
        i_hf_y_start = qd.min(qd.max(0, i_hf_y_start), i_hf_y_last)
        n_cells_x = qd.max(i_hf_x_last - i_hf_x_start, 0)
        n_cells_y = qd.max(i_hf_y_last - i_hf_y_start, 0)
        n_cells = n_cells_x * n_cells_y

        # The samples under the bounds are scanned for a height of their own once their corners share one
        EPS = rigid_info.EPS[None]
        height_corner = collider_info.terrain_hf[i_hf_x_start, i_hf_y_start]
        is_flat = (
            n_cells > 0
            and qd.abs(collider_info.terrain_hf[i_hf_x_last, i_hf_y_start] - height_corner) <= EPS
            and qd.abs(collider_info.terrain_hf[i_hf_x_start, i_hf_y_last] - height_corner) <= EPS
            and qd.abs(collider_info.terrain_hf[i_hf_x_last, i_hf_y_last] - height_corner) <= EPS
        )
        n_hf_samples = (n_cells_x + 1) * (n_cells_y + 1)
        n_scanned = n_hf_samples if is_flat else 0
        for i_chunk_ in range((n_scanned + block_dim - 1) // block_dim):
            i_hf_sample = i_chunk_ * block_dim + tid
            is_uneven = False
            if i_hf_sample < n_hf_samples:
                height = collider_info.terrain_hf[
                    i_hf_x_start + i_hf_sample // (n_cells_y + 1), i_hf_y_start + i_hf_sample % (n_cells_y + 1)
                ]
                is_uneven = qd.abs(height - height_corner) > EPS
            if qd.static(block_dim > 1):
                is_uneven = su.qd_block_any(is_uneven)
            if is_uneven:
                is_flat = False

        # Under bounds over samples of one height, the half-space under that height stands for every prism, its contact
        # being the lowest point of the geom along the normal. Bounds reaching past the last height-field sample along
        # X or Y by more than the tolerance are left to the prisms, whose walls MPR sees.
        x_origin = collider_info.terrain_aabb_min[None][0]
        y_origin = collider_info.terrain_aabb_min[None][1]
        z_bottom = collider_info.terrain_aabb_min[None][2]
        extent_x = xy_scale * (collider_info.terrain_shape[0] - 1) + tol
        extent_y = xy_scale * (collider_info.terrain_shape[1] - 1) + tol
        is_half_space = (
            is_flat
            and xyz_max_min[3] >= x_origin - tol
            and xyz_max_min[4] >= y_origin - tol
            and xyz_max_min[0] <= x_origin + extent_x
            and xyz_max_min[1] <= y_origin + extent_y
        )
        n_prisms = 2 * n_cells
        if is_half_space:
            n_prisms = 1

        # The terrain stands as an obliquely truncated prism under every triangle of the height field (see prism in
        # collider/data.py), tested with the Minkowski Portal Refinement (MPR). The contacts are picked deepest first,
        # one search over the prisms per contact, so that they never depend on the order of the prisms. A prism whose
        # top face lies in the plane of the face of a kept contact is skipped, since the patch of that face spans it.
        # Faces rank before edges, whose contacts along the border of a patch are as deep as the patch: an edge picked
        # first would take the slots of the patch, while after the patch it is redundant. The offset of their rank
        # exceeds any depth, so that one search orders both without scanning the prisms again.
        edge_rank_offset = 4.0 * geom_pair_scale
        # A point lies in the plane of a face when it stands off it by at most the pruning tolerance times its distance
        # along the plane from the contact of the face, as the pruning groups contacts into one patch (see
        # func_clamp_prune_contacts), and never less than the rounding of a depth
        pruning_tol = qd.max(collider_info.contact_pruning_tolerance[None], qd.sqrt(EPS))
        normal_cos_tol = 1.0 - 0.5 * pruning_tol**2
        # The rounding of the positions and depths of the pair, as the pruning estimates it
        depth_rounding = EPS * (2.0 * pos_a_terrain_frame.norm() + 2.0 * geom_pair_scale)
        n_contacts = 0
        # Contacts of the pair, spread over the lanes (see su.qd_lane_vector_get), which a new contact merges against
        # since the other pairs of the env append theirs to the buffer concurrently: their positions, and the planes of
        # their faces in the frame of the terrain, with a zero normal for a contact on an edge or a wall of a prism
        N_SLOT_ROWS = qd.static((N_PASSES + block_dim - 1) // block_dim)
        contacts_pos = qd.Matrix.zero(gs.qd_float, N_SLOT_ROWS, 3)
        contacts_plane = qd.Matrix.zero(gs.qd_float, N_SLOT_ROWS, 4)
        # The raw contacts of the pair, spread over the lanes like the contacts of the search, each row holding
        # the position, the normal and the depth of a contact. Each face adds the vertices of its patch it selects and
        # its deepest point in turn, which the reduction brings back to the contacts of the pair (see
        # func_reduce_contacts_by_wrench). They fill one row per lane of a 32-lane block, the size of a warp, which
        # keeps them in registers on GPU, and hold a patch more than the contacts of the pair whatever their number.
        # The capacity is the same on every backend, so that every backend reduces them at the same passes.
        MAX_RAW_CONTACTS_PER_PAIR = qd.static(max(32, MAX_CONTACTS_PER_PAIR + MAX_CONTACTS_PER_PATCH + 1))
        raw_contacts = qd.Matrix.zero(gs.qd_float, (MAX_RAW_CONTACTS_PER_PAIR + block_dim - 1) // block_dim, 7)
        n_raw_contacts = 0
        # A search finds the same contact with every prism, the kept contacts only filtering some out, so running MPR on
        # every prism at every search would repeat the same detections. Each lane holds instead the deepest contacts of
        # its prisms and scans them again only once every contact it holds is filtered and it dropped some, which keeps
        # the contacts of a full scan per search. A lane meets one or two prisms on GPU, where held contacts cost
        # registers, and every prism on CPU.
        N_HELD = qd.static(2 if block_dim > 1 else 8)
        held_rank = qd.Vector([-qd.math.inf] * N_HELD)
        held_prism = qd.Vector([n_prisms] * N_HELD)
        held_normal = qd.Matrix.zero(gs.qd_float, N_HELD, 3)
        held_pos = qd.Matrix.zero(gs.qd_float, N_HELD, 3)
        held_plane = qd.Matrix.zero(gs.qd_float, N_HELD, 4)
        # The plane of the top face of the prism of each held contact
        held_top_plane = qd.Matrix.zero(gs.qd_float, N_HELD, 4)
        # The held contacts are tested against the contacts kept since the last test alone
        n_contacts_tested = 0
        has_dropped = True
        is_searching = True
        # The depth of a point far below the terrain, out of reach of any contact and of the plane of any face, the
        # normal of every face pointing up, under a prism tested by its top face alone before MPR runs, its place over
        # the terrain telling the region of contact of the prism. A point at infinity would leave the arithmetic
        # undefined under the fast math the kernels compile with.
        DEPTH_FAR = qd.static(1e10)
        for i_pass in range(N_PASSES):
            rank_lane = gs.qd_float(-qd.math.inf)
            i_prism_lane = n_prisms
            normal_lane = qd.Vector.zero(gs.qd_float, 3)
            contact_pos_lane = qd.Vector.zero(gs.qd_float, 3)
            plane_lane = qd.Vector.zero(gs.qd_float, 4)
            for i_try in range(2):
                # Every held contact is tested in turn by every lane, which reads its rows by a static unroll that keeps
                # them in registers on GPU (see su.qd_lane_local_get)
                is_found = False
                for i_c_ in range(N_HELD):
                    held_pos_c = su.qd_lane_local_get(held_pos, i_c_, block_dim)
                    held_top_plane_c = su.qd_lane_local_get(held_top_plane, i_c_, block_dim)
                    held_plane_c = su.qd_lane_local_get(held_plane, i_c_, block_dim)
                    is_redundant = func_is_terrain_contact_redundant(
                        n_contacts_tested,
                        n_contacts,
                        held_pos_c,
                        held_top_plane_c,
                        held_plane_c,
                        contacts_pos,
                        contacts_plane,
                        collider_info,
                        tol,
                        normal_cos_tol,
                        pruning_tol,
                        depth_rounding,
                        FACE_COS_MIN,
                        block_dim,
                        is_edge=held_plane_c.norm_sqr() < 0.25,
                    )
                    for i in qd.static(range(N_HELD)):
                        if i == i_c_:
                            if is_redundant:
                                held_prism[i] = n_prisms
                            if not is_found and held_prism[i] < n_prisms:
                                is_found = True
                                rank_lane = held_rank[i]
                                i_prism_lane = held_prism[i]
                                normal_lane = held_normal[i, :]
                                contact_pos_lane = held_pos[i, :]
                                plane_lane = held_plane[i, :]
                n_contacts_tested = n_contacts
                is_scanning = i_try == 0 and not is_found and has_dropped
                is_any_scanning = is_scanning
                if qd.static(block_dim > 1):
                    is_any_scanning = su.qd_block_any(is_scanning)
                n_prisms_scanned = n_prisms if is_any_scanning else 0
                n_prisms_found = 0
                if is_scanning:
                    for i in qd.static(range(N_HELD)):
                        held_rank[i] = -qd.math.inf
                        held_prism[i] = n_prisms
                for i_chunk_ in range((n_prisms_scanned + block_dim - 1) // block_dim):
                    i_prism = i_chunk_ * block_dim + tid
                    i_cell_ = i_prism // 2
                    i_hf_x = i_hf_x_start + i_cell_ // n_cells_y
                    i_hf_y = i_hf_y_start + i_cell_ % n_cells_y
                    i_sub = i_prism % 2
                    is_reachable = False
                    top_normal = qd.Vector.zero(gs.qd_float, 3)
                    top_offset = gs.qd_float(0.0)
                    point_far = qd.Vector([0.0, 0.0, -DEPTH_FAR])
                    if i_prism < n_prisms_scanned and is_scanning:
                        if is_half_space:
                            top_normal = qd.Vector([0.0, 0.0, 1.0])
                            top_offset = height_corner
                            is_reachable = True
                        else:
                            # A prism all of whose top corners lie below the geom cannot touch it
                            triangle, top_normal, top_offset = func_terrain_triangle(
                                i_hf_x, i_hf_y, i_sub, collider_info
                            )
                            for i_corner in qd.static(range(3)):
                                collider_state.prism[i_corner, i_wk] = qd.Vector(
                                    [triangle[i_corner, 0], triangle[i_corner, 1], z_bottom]
                                )
                                collider_state.prism[i_corner + 3, i_wk] = triangle[i_corner, :]
                                if triangle[i_corner, 2] >= xyz_max_min[5]:
                                    is_reachable = True
                            point_far[0] = (triangle[0, 0] + triangle[1, 0] + triangle[2, 0]) / 3.0
                            point_far[1] = (triangle[0, 1] + triangle[1, 1] + triangle[2, 1]) / 3.0
                    top_plane = qd.Vector([top_normal[0], top_normal[1], top_normal[2], top_offset])
                    is_skipped = func_is_terrain_contact_redundant(
                        0,
                        n_contacts,
                        point_far,
                        top_plane,
                        top_plane,
                        contacts_pos,
                        contacts_plane,
                        collider_info,
                        tol,
                        normal_cos_tol,
                        pruning_tol,
                        depth_rounding,
                        FACE_COS_MIN,
                        block_dim,
                        is_edge=False,
                    )

                    point_lowest = qd.Vector.zero(gs.qd_float, 3)
                    if is_reachable and not is_skipped:
                        direction_lowest = -top_normal
                        point_lowest = mpr.func_support_driver(
                            i_ga,
                            i_wk,
                            direction_lowest,
                            pos_a_terrain_frame,
                            quat_a_terrain_frame,
                            collider_state,
                            dyn_info,
                            support_field_info,
                            rigid_config,
                            collider_config,
                        )
                        # Every corner of the prism lies on or under the plane of its top face, so a geom whose lowest
                        # point along the face normal stands above that plane cannot touch it. The half-space takes a
                        # grazing geom within rounding instead (see func_half_space_contact).
                        if not is_half_space:
                            is_reachable = top_normal.dot(point_lowest) <= top_offset

                    is_col = False
                    normal = qd.Vector.zero(gs.qd_float, 3)
                    contact_pos = qd.Vector.zero(gs.qd_float, 3)
                    penetration = gs.qd_float(0.0)
                    face_plane = qd.Vector.zero(gs.qd_float, 4)
                    if is_reachable and not is_skipped and is_half_space:
                        normal = top_normal
                        normal_half_space = -top_normal
                        plane_pos = top_offset * top_normal
                        is_col, penetration, contact_pos = func_half_space_contact(
                            point_lowest, normal_half_space, plane_pos, geom_pair_scale, rigid_info, rigid_config
                        )
                    elif is_reachable and not is_skipped:
                        center_b = qd.Vector.zero(gs.qd_float, 3)
                        for i_corner in qd.static(range(6)):
                            center_b = center_b + collider_state.prism[i_corner, i_wk]
                        center_b = center_b / 6.0
                        center_a = gu.qd_transform_by_trans_quat(
                            dyn_info.geoms.center[i_ga], pos_a_terrain_frame, quat_a_terrain_frame
                        )
                        is_col, normal, penetration, contact_pos = mpr.func_mpr_contact_from_centers(
                            i_ga,
                            i_gb,
                            i_wk,
                            center_a,
                            center_b,
                            pos_a_terrain_frame,
                            quat_a_terrain_frame,
                            pos_b_terrain_frame,
                            quat_b_terrain_frame,
                            collider_state,
                            mpr_state,
                            dyn_info,
                            rigid_info,
                            mpr_info,
                            support_field_info,
                            rigid_config,
                            collider_config,
                        )
                    if is_col:
                        # MPR's normal at a cell edge picks up a bias from the prism edges. Snapping to a face close to
                        # MPR's normal removes that bias, while a contact on a cliff edge keeps MPR's normal. A neighbor
                        # face qualifies only when the terrain witness point lies on its triangle and within tolerance
                        # of its plane, with the contact midpoint under that plane. This keeps a contact from snapping
                        # to a non-incident face such as an adjacent curved facet or the foot of a step.
                        terrain_pos = contact_pos + 0.5 * penetration * normal
                        cell_tol = qd.min(tol / xy_scale, pruning_tol)
                        hf_x = (terrain_pos[0] - x_origin) / xy_scale
                        hf_y = (terrain_pos[1] - y_origin) / xy_scale
                        face_normal = top_normal
                        face_offset = top_offset
                        is_face_near = qd.abs(top_normal.dot(terrain_pos) - top_offset) <= tol
                        # The faces sharing a corner with the top face of the prism are triangles of the cells around
                        # its cell (see func_terrain_triangle)
                        n_neighbors = 0 if is_half_space else 18
                        for i_neighbor in range(n_neighbors):
                            j_hf_x = i_hf_x + i_neighbor // 6 - 1
                            j_hf_y = i_hf_y + (i_neighbor // 2) % 3 - 1
                            j_sub = i_neighbor % 2
                            is_sharing = False
                            for j_corner in qd.static(range(3)):
                                j_v_x = j_hf_x + (j_sub + j_corner) % 2
                                j_v_y = j_hf_y + (j_sub + j_corner) // 2
                                for i_corner in qd.static(range(3)):
                                    if (
                                        j_v_x == i_hf_x + (i_sub + i_corner) % 2
                                        and j_v_y == i_hf_y + (i_sub + i_corner) // 2
                                    ):
                                        is_sharing = True
                            if j_hf_x == i_hf_x and j_hf_y == i_hf_y and j_sub == i_sub:
                                is_sharing = False
                            if (
                                is_sharing
                                and j_hf_x >= 0
                                and j_hf_x <= collider_info.terrain_shape[0] - 2
                                and j_hf_y >= 0
                                and j_hf_y <= collider_info.terrain_shape[1] - 2
                            ):
                                frac_x = hf_x - j_hf_x
                                frac_y = hf_y - j_hf_y
                                is_in_triangle = (
                                    (frac_x >= -cell_tol and frac_y >= -cell_tol and frac_x + frac_y <= 1.0 + cell_tol)
                                    if j_sub == 0
                                    else (
                                        frac_x <= 1.0 + cell_tol
                                        and frac_y <= 1.0 + cell_tol
                                        and frac_x + frac_y >= 1.0 - cell_tol
                                    )
                                )
                                if is_in_triangle:
                                    _, neighbor_normal, neighbor_offset = func_terrain_triangle(
                                        j_hf_x, j_hf_y, j_sub, collider_info
                                    )
                                    is_neighbor_near = (
                                        qd.abs(neighbor_normal.dot(terrain_pos) - neighbor_offset) <= tol
                                        and neighbor_normal.dot(contact_pos) <= neighbor_offset + depth_rounding
                                    )
                                    if is_neighbor_near and (
                                        not is_face_near or neighbor_normal.dot(normal) > face_normal.dot(normal)
                                    ):
                                        face_normal, face_offset, is_face_near = neighbor_normal, neighbor_offset, True
                        if face_normal.dot(normal) > FACE_COS_MIN:
                            normal = face_normal
                            face_plane = qd.Vector([face_normal[0], face_normal[1], face_normal[2], face_offset])

                    is_edge = face_plane.norm_sqr() < 0.25
                    is_redundant = func_is_terrain_contact_redundant(
                        0,
                        n_contacts,
                        contact_pos,
                        top_plane,
                        face_plane,
                        contacts_pos,
                        contacts_plane,
                        collider_info,
                        tol,
                        normal_cos_tol,
                        pruning_tol,
                        depth_rounding,
                        FACE_COS_MIN,
                        block_dim,
                        is_edge=is_edge,
                    )

                    # The prisms of a lane come in increasing order, so that a tie keeps the first of them
                    rank = penetration
                    if is_edge:
                        rank = penetration - edge_rank_offset
                    if is_col and not is_redundant and is_scanning:
                        n_prisms_found = n_prisms_found + 1
                        for i in qd.static(range(N_HELD)):
                            if rank > held_rank[i]:
                                rank_evicted, i_prism_evicted = held_rank[i], held_prism[i]
                                normal_evicted, contact_pos_evicted = held_normal[i, :], held_pos[i, :]
                                plane_evicted, top_evicted = held_plane[i, :], held_top_plane[i, :]
                                held_rank[i], held_prism[i] = rank, i_prism
                                held_normal[i, :], held_pos[i, :] = normal, contact_pos
                                held_plane[i, :], held_top_plane[i, :] = face_plane, top_plane
                                rank, i_prism = rank_evicted, i_prism_evicted
                                normal, contact_pos = normal_evicted, contact_pos_evicted
                                face_plane, top_plane = plane_evicted, top_evicted
                if is_scanning:
                    has_dropped = n_prisms_found > N_HELD

            # The deepest contact of the block, a tie going to the lowest prism whatever the number of lanes
            i_prism_best = i_prism_lane
            if qd.static(block_dim > 1):
                rank_max = su.qd_block_max(rank_lane)
                i_prism_best = su.qd_block_min(qd.select(rank_lane >= rank_max, i_prism_lane, n_prisms))
            is_searching = i_prism_best < n_prisms
            if is_searching:
                i_lane = i_prism_best % block_dim
                normal_best = normal_lane
                contact_pos_best = contact_pos_lane
                plane_best = plane_lane
                rank_best = rank_lane
                if qd.static(block_dim > 1):
                    rank_best = su.qd_block_shuffle(rank_lane, i_lane)
                    normal_best = qd.Vector([su.qd_block_shuffle(normal_lane[i], i_lane) for i in qd.static(range(3))])
                    contact_pos_best = qd.Vector(
                        [su.qd_block_shuffle(contact_pos_lane[i], i_lane) for i in qd.static(range(3))]
                    )
                    plane_best = qd.Vector([su.qd_block_shuffle(plane_lane[i], i_lane) for i in qd.static(range(4))])
                normal_0 = plane_best[:3]
                normal_0_sq = normal_0.norm_sqr()
                penetration_best = rank_best
                if normal_0_sq < 0.25:
                    penetration_best = rank_best + edge_rank_offset

                # The first contact on a face spans the patch of that face, the part of geom A under its plane over the
                # prism tops in that plane, its corners standing for it. The samples follow directions fixed to geom A.
                n_dirs = 0
                axis_1 = qd.Vector.zero(gs.qd_float, 3)
                axis_2 = qd.Vector.zero(gs.qd_float, 3)
                if is_multi_contact and normal_0_sq > 0.25:
                    n_dirs = N_DIRECTIONS
                    normal_0_world = gu.qd_transform_by_quat(normal_0, quat_b)
                    axis_1_world, axis_2_world = func_contact_orthogonals(
                        i_ga, i_gb, i_b, normal_0_world, dyn_state, dyn_info, rigid_info, rigid_config
                    )
                    axis_1 = gu.qd_inv_transform_by_quat(axis_1_world, quat_b)
                    axis_2 = gu.qd_inv_transform_by_quat(axis_2_world, quat_b)

                # The samples are supports of geom A along the normal of the face tilted toward each direction, at a
                # narrow tilt and at the widest tilt that keeps them under the plane. A narrow tilt misses the far end
                # of a face of geom A once the soft contact pitches it by more than the tilt, so the tilt is wide, and
                # bisected down to the narrow one for the farthest support under the plane, a corner of a polyhedron. On
                # a curved surface, that support lies where the surface crosses the plane, at a depth of zero that
                # carries no load at rest, so the narrow samples stand for the load around the deepest point. A surface
                # flatter than the narrow tilt, pressed less deep than it sags, has its supports at the narrow tilt
                # already past the part under the plane, so the tilt is bisected down from the narrow one instead, which
                # keeps that part spanned however shallow it is. A capsule takes the lowest point of its sphere over the
                # support of its segment, which a tilt would lift off the line it rests on. The depth is measured
                # against the plane of the face rather than against the face under each sample, so that the part of geom
                # A over an edge of the face stays in the outline, to be clipped at the edge. The support points are
                # carried on as they are: a corner rebuilt from coordinates of the face would sit a few units of
                # rounding off the axis of a geom resting symmetrically, which then rolls or yaws.
                capsule_radius = gs.qd_float(0.0)
                if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE:
                    capsule_radius = dyn_info.geoms.data[i_ga][0]
                # The tilts are bisected through their tangents, from which a sample direction takes one square root
                slope_narrow = qd.tan(collider_info.MC_PERTURBATION[None])
                slope_wide = qd.tan(TILT_WIDE)
                # The samples, one per direction with whether it has one, the last one being the support along the
                # normal of the face itself, the deepest point of geom A under its plane, which belongs to both
                # outlines. Each lane of a GPU block keeps its own, which the other lanes read by a shuffle, while the
                # single lane of a CPU block stores them all.
                samples = qd.Matrix.zero(gs.qd_float, N_DIRECTIONS + 1, 3)
                samples_is_valid = qd.Vector.zero(gs.qd_int, N_DIRECTIONS + 1)
                samples_narrow = qd.Matrix.zero(gs.qd_float, N_DIRECTIONS + 1, 3)
                samples_narrow_is_valid = qd.Vector.zero(gs.qd_int, N_DIRECTIONS + 1)
                sample = qd.Vector.zero(gs.qd_float, 3)
                has_sample = 0
                sample_narrow = qd.Vector.zero(gs.qd_float, 3)
                has_sample_narrow = 0
                n_samples = n_dirs + qd.min(n_dirs, 1)
                for i_chunk_ in range((n_samples + block_dim - 1) // block_dim):
                    i_dir = i_chunk_ * block_dim + tid
                    sample = qd.Vector.zero(gs.qd_float, 3)
                    has_sample = 0
                    sample_narrow = qd.Vector.zero(gs.qd_float, 3)
                    has_sample_narrow = 0
                    if i_dir < n_samples:
                        is_deepest = i_dir == N_DIRECTIONS
                        angle = (i_dir % N_DIRECTIONS) * (2.0 * qd.math.pi / N_DIRECTIONS) + DIRECTION_OFFSET
                        direction_tangent = qd.cos(angle) * axis_1 + qd.sin(angle) * axis_2
                        slope_lo, slope_hi = gs.qd_float(0.0), slope_wide
                        for i_iter in range(2 + N_BISECTIONS):
                            # The support of a curved surface moves by its radius of curvature times the tilt, so that
                            # the tilt is bisected to a fraction of itself, down to the narrow one, and evenly below it
                            slope = 0.5 * (slope_lo + slope_hi)
                            if slope_lo > 0.0:
                                slope = qd.sqrt(slope_lo * slope_hi)
                            if i_iter == 0:
                                slope = 0.0 if is_deepest else slope_narrow
                            elif i_iter == 1 and has_sample_narrow == 1:
                                slope = slope_wide
                            direction = (slope * direction_tangent - normal_0) / qd.sqrt(1.0 + slope**2)
                            v = mpr.func_support_driver(
                                i_ga,
                                i_wk,
                                direction,
                                pos_a_terrain_frame,
                                quat_a_terrain_frame,
                                collider_state,
                                dyn_info,
                                support_field_info,
                                rigid_config,
                                collider_config,
                            )
                            point = v - capsule_radius * (direction + normal_0)
                            is_under = plane_best[3] - normal_0.dot(point) >= -depth_rounding
                            if is_under:
                                slope_lo = slope
                                has_sample = 1
                                sample = point
                                if i_iter == 0:
                                    has_sample_narrow = 1
                                    sample_narrow = point
                            else:
                                slope_hi = slope
                            if (i_iter == 0 and is_deepest) or (i_iter == 1 and has_sample_narrow == 1 and is_under):
                                break
                        # The farthest support under the plane at a tilt below the narrow one belongs to both outlines
                        if has_sample == 1 and has_sample_narrow == 0:
                            has_sample_narrow = 1
                            sample_narrow = sample
                    if qd.static(block_dim == 1):
                        samples[i_dir, :] = sample
                        samples_is_valid[i_dir] = has_sample
                        samples_narrow[i_dir, :] = sample_narrow
                        samples_narrow_is_valid[i_dir] = has_sample_narrow
                point_deepest = samples[N_DIRECTIONS, :]
                has_deepest = samples_is_valid[N_DIRECTIONS]
                if qd.static(block_dim > 1):
                    point_deepest = qd.Vector(
                        [su.qd_block_shuffle(sample[i], N_DIRECTIONS) for i in qd.static(range(3))]
                    )
                    has_deepest = su.qd_block_shuffle(has_sample, N_DIRECTIONS)

                # The patch has two outlines, of the samples at the narrow tilt and of those at the wide one, each the
                # sample farthest along each direction in turn, which runs counterclockwise about the normal of the face
                # along the convex hull of the samples. The wide outline spans the whole part of geom A under the
                # plane, while the narrow one keeps to the part pressed into it, whose corners keep the depth of geom A
                # once clipped, where a curved surface leaves the wide outline at zero depth. Each lane takes the
                # extreme along one direction of one outline, the narrow one first. The extremes, the outlines and
                # their clipped pieces are spread over the lanes (see su.qd_lane_vector_get), which keeps them in
                # registers on GPU where a copy held by every lane would spill to local memory.
                N_EXTREME_ROWS = qd.static((2 * N_DIRECTIONS + block_dim - 1) // block_dim)
                extremes = qd.Matrix.zero(gs.qd_float, N_EXTREME_ROWS, 3)
                extremes_is_valid = qd.Vector.zero(gs.qd_int, N_EXTREME_ROWS)
                n_extremes = 2 * n_dirs
                for i_chunk_ in range((n_extremes + block_dim - 1) // block_dim):
                    i_extreme = i_chunk_ * block_dim + tid
                    angle = (i_extreme % N_DIRECTIONS) * (2.0 * qd.math.pi / N_DIRECTIONS) + DIRECTION_OFFSET
                    direction_plane = qd.cos(angle) * axis_1 + qd.sin(angle) * axis_2
                    extreme = qd.Vector.zero(gs.qd_float, 3)
                    has_extreme = 0
                    dot_best = gs.qd_float(-1e30)
                    for i_dir in range(N_DIRECTIONS + 1):
                        sample_dir = qd.Vector.zero(gs.qd_float, 3)
                        has_sample_dir = 0
                        sample_narrow_dir = qd.Vector.zero(gs.qd_float, 3)
                        has_sample_narrow_dir = 0
                        if qd.static(block_dim > 1):
                            sample_dir = qd.Vector([su.qd_block_shuffle(sample[i], i_dir) for i in qd.static(range(3))])
                            has_sample_dir = su.qd_block_shuffle(has_sample, i_dir)
                            sample_narrow_dir = qd.Vector(
                                [su.qd_block_shuffle(sample_narrow[i], i_dir) for i in qd.static(range(3))]
                            )
                            has_sample_narrow_dir = su.qd_block_shuffle(has_sample_narrow, i_dir)
                        else:
                            sample_dir = samples[i_dir, :]
                            has_sample_dir = samples_is_valid[i_dir]
                            sample_narrow_dir = samples_narrow[i_dir, :]
                            has_sample_narrow_dir = samples_narrow_is_valid[i_dir]
                        if i_extreme < N_DIRECTIONS:
                            sample_dir = sample_narrow_dir
                            has_sample_dir = has_sample_narrow_dir
                        dot = direction_plane.dot(sample_dir - contact_pos_best)
                        if has_sample_dir == 1 and dot > dot_best:
                            dot_best = dot
                            extreme = sample_dir
                            has_extreme = 1
                    su.qd_lane_slot_write(extremes, i_extreme, extreme, tid, block_dim)
                    su.qd_lane_slot_write(extremes_is_valid, i_extreme, has_extreme, tid, block_dim)
                MAX_VERTS_PER_PIECE = qd.static(N_DIRECTIONS + 3)
                # Whether the deepest point of geom A lies over a prism top in the plane of the face
                is_deepest_on_face = is_half_space and has_deepest == 1
                n_points_face = 0
                # Both outlines lie in the plane of the face, so that their clipped pieces join one convex hull, the
                # patch. Its vertices hold each their depth under the face of the terrain they lie over, which the faces
                # joining the patch share within the tolerance alone.
                N_HULL_ROWS = qd.static((MAX_VERTS_PER_HULL + block_dim - 1) // block_dim)
                hull = qd.Matrix.zero(gs.qd_float, N_HULL_ROWS, 4)
                n_verts_hull = 0
                # The narrow outline in the first slots, the wide one in the next ones. The extremes along consecutive
                # directions repeat the samples farthest along several of them, whose runs each outline keeps the first
                # extreme of, in turn around the directions, or its first extreme alone when they are all the same.
                # The runs start where an extreme differs from the one before it, which each lane tells for its own,
                # and the bit of each extreme in a mask of the starts places it in its outline.
                extremes_is_start = qd.Vector.zero(gs.qd_int, N_EXTREME_ROWS)
                for i_chunk_ in range(N_EXTREME_ROWS):
                    i_extreme = i_chunk_ * block_dim + tid
                    i_extreme_start = i_extreme // N_DIRECTIONS * N_DIRECTIONS
                    i_extreme_prev = i_extreme_start + (i_extreme - i_extreme_start + N_DIRECTIONS - 1) % N_DIRECTIONS
                    extreme_prev = su.qd_lane_slot_gather(extremes, i_extreme_prev, block_dim)
                    gap = su.qd_lane_local_get(extremes, i_chunk_, block_dim) - extreme_prev
                    is_start = su.qd_lane_local_get(extremes_is_valid, i_chunk_, block_dim) == 1
                    is_start = is_start and gap.norm() > EPS * geom_pair_scale
                    su.qd_lane_local_set(extremes_is_start, i_chunk_, qd.cast(is_start, gs.qd_int), block_dim)
                starts_mask = qd.u32(0)
                if qd.static(block_dim > 1):
                    starts_mask = su.qd_block_ballot(extremes_is_start[0] == 1)
                else:
                    for i_extreme in range(2 * N_DIRECTIONS):
                        if extremes_is_start[i_extreme] == 1:
                            starts_mask = starts_mask | (qd.u32(1) << qd.u32(i_extreme))
                outlines_starts_mask = qd.Vector.zero(qd.u32, 2)
                outlines_n_verts = qd.Vector.zero(gs.qd_int, 2)
                for i_outline in qd.static(range(2)):
                    outline_starts_mask = (starts_mask >> qd.u32(i_outline * N_DIRECTIONS)) & qd.u32(
                        (1 << N_DIRECTIONS) - 1
                    )
                    has_outline = su.qd_lane_slot_read(extremes_is_valid, i_outline * N_DIRECTIONS, block_dim) == 1
                    if outline_starts_mask == 0 and has_outline:
                        outline_starts_mask = qd.u32(1)
                    outlines_starts_mask[i_outline] = outline_starts_mask
                    outlines_n_verts[i_outline] = qd.cast(qd.math.popcnt(outline_starts_mask), gs.qd_int)
                N_PIECE_ROWS = qd.static((2 * MAX_VERTS_PER_PIECE + block_dim - 1) // block_dim)
                outlines = qd.Matrix.zero(gs.qd_float, N_PIECE_ROWS, 3)
                if qd.static(block_dim > 1):
                    for i_chunk_ in range(N_PIECE_ROWS):
                        # The extreme of a slot is that of the bit of its rank in the mask of its outline
                        i_v = i_chunk_ * block_dim + tid
                        i_outline = qd.min(i_v // MAX_VERTS_PER_PIECE, 1)
                        i_v_ = i_v - i_outline * MAX_VERTS_PER_PIECE
                        is_slot = i_v_ < outlines_n_verts[i_outline]
                        i_bit = qd.cast(qd.math.fns(outlines_starts_mask[i_outline], qd.u32(0), i_v_ + 1), gs.qd_int)
                        i_extreme = i_outline * N_DIRECTIONS + qd.select(is_slot, i_bit, 0)
                        extreme = su.qd_lane_slot_gather(extremes, i_extreme, block_dim)
                        if is_slot:
                            su.qd_lane_local_set(outlines, i_chunk_, extreme, block_dim)
                else:
                    # The single lane writes each extreme starting a run at the slot of its rank among the starts
                    for i_extreme in range(2 * N_DIRECTIONS):
                        i_outline = i_extreme // N_DIRECTIONS
                        i_bit = i_extreme - i_outline * N_DIRECTIONS
                        outline_starts_mask = outlines_starts_mask[i_outline]
                        if (outline_starts_mask >> qd.u32(i_bit)) & qd.u32(1) == qd.u32(1):
                            starts_before_mask = outline_starts_mask & ((qd.u32(1) << qd.u32(i_bit)) - qd.u32(1))
                            i_v_ = qd.cast(qd.math.popcnt(starts_before_mask), gs.qd_int)
                            outlines[i_outline * MAX_VERTS_PER_PIECE + i_v_, :] = extremes[i_extreme, :]

                # Each prism top in the plane of the face clips both outlines (Sutherland-Hodgman), which handles a
                # region of any shape, the rails of a base say, and the convex hull of the clipped pieces is the
                # patch. The force at a point of the patch, which shares its normal, is a combination of forces at
                # its vertices of the same wrench, so that its vertices stand for the whole patch. Every lane clips
                # every piece, which keeps the patch the same for any number of lanes. The half-space holds the
                # whole outline, which is the patch then. The clips project the outlines along the normal of the face
                # onto its plane, which the prism tops joining the patch lie in within the tolerance, so that the prisms
                # clipping a piece out of them are those of the cells under their projection.
                pieces = qd.Matrix.zero(gs.qd_float, N_PIECE_ROWS, 3)
                n_patch_prisms = 0
                i_hf_x_lo, i_hf_y_lo, n_patch_cells_y = i_hf_x_start, i_hf_y_start, 1
                if outlines_n_verts[1] > 0:
                    x_min, y_min = gs.qd_float(1e30), gs.qd_float(1e30)
                    x_max, y_max = gs.qd_float(-1e30), gs.qd_float(-1e30)
                    footprint_radius = gs.qd_float(0.0)
                    for i_chunk_ in range(N_PIECE_ROWS):
                        i_v = i_chunk_ * block_dim + tid
                        n_verts_outline = outlines_n_verts[0] if i_v < MAX_VERTS_PER_PIECE else outlines_n_verts[1]
                        if i_v < 2 * MAX_VERTS_PER_PIECE and i_v % MAX_VERTS_PER_PIECE < n_verts_outline:
                            v = su.qd_lane_local_get(outlines, i_chunk_, block_dim)
                            point = v + (plane_best[3] - normal_0.dot(v)) * normal_0
                            x_min = qd.min(x_min, point[0])
                            x_max = qd.max(x_max, point[0])
                            y_min = qd.min(y_min, point[1])
                            y_max = qd.max(y_max, point[1])
                            footprint_radius = qd.max(footprint_radius, (point - contact_pos_best).norm())
                    if qd.static(block_dim > 1):
                        x_min = su.qd_block_min(x_min)
                        x_max = su.qd_block_max(x_max)
                        y_min = su.qd_block_min(y_min)
                        y_max = su.qd_block_max(y_max)
                        footprint_radius = su.qd_block_max(footprint_radius)
                    # The prism tops joining the patch lie off its plane by the pruning tolerance of their distance from
                    # the contact of the face, which their projection along the normal moves them by at most
                    footprint_tol = pruning_tol * (footprint_radius + 2.0 * xy_scale) + depth_rounding
                    i_hf_x_lo = qd.max(gs.qd_int(qd.floor((x_min - footprint_tol - x_origin) / xy_scale)), i_hf_x_start)
                    i_hf_x_hi = qd.min(
                        gs.qd_int(qd.floor((x_max + footprint_tol - x_origin) / xy_scale)) + 1, i_hf_x_last
                    )
                    i_hf_y_lo = qd.max(gs.qd_int(qd.floor((y_min - footprint_tol - y_origin) / xy_scale)), i_hf_y_start)
                    i_hf_y_hi = qd.min(
                        gs.qd_int(qd.floor((y_max + footprint_tol - y_origin) / xy_scale)) + 1, i_hf_y_last
                    )
                    n_patch_cells_y = qd.max(i_hf_y_hi - i_hf_y_lo, 0)
                    n_patch_prisms = 1 if is_half_space else 2 * qd.max(i_hf_x_hi - i_hf_x_lo, 0) * n_patch_cells_y
                for i_prism in range(n_patch_prisms):
                    n_edges_clip = 0
                    triangle_face = qd.Matrix.zero(gs.qd_float, 3, 2)
                    # The face of the terrain the points of the pieces lie over, which their depth is measured to
                    face_normal = normal_0
                    face_offset = plane_best[3]
                    is_joined = True
                    if not is_half_space:
                        i_cell_ = i_prism // 2
                        triangle, top_normal, top_offset = func_terrain_triangle(
                            i_hf_x_lo + i_cell_ // n_patch_cells_y,
                            i_hf_y_lo + i_cell_ % n_patch_cells_y,
                            i_prism % 2,
                            collider_info,
                        )
                        face_normal = top_normal
                        face_offset = top_offset
                        n_edges_clip = 3
                        # A prism top joins the patch when it lies in the plane of the face as the pruning tells
                        # contacts of one patch apart (see is_coplanar in func_is_terrain_contact_redundant), and geom A
                        # pressed as deep as the patch also presses the terrain halfway to it, a top in the plane past a
                        # dip being a region of its own
                        triangle_center = (triangle[0, :] + triangle[1, :] + triangle[2, :]) / 3.0
                        center_offset = triangle_center - contact_pos_best
                        center_along = (center_offset - center_offset.dot(normal_0) * normal_0).norm()
                        center_gap = qd.abs(plane_best[3] - normal_0.dot(triangle_center))
                        is_joined = (
                            top_normal.dot(normal_0) > normal_cos_tol
                            and center_gap <= pruning_tol * center_along + depth_rounding
                        )
                        if is_joined:
                            midpoint = 0.5 * (triangle_center + contact_pos_best)
                            height_mid = func_terrain_height(midpoint, collider_info)
                            terrain_mid = qd.Vector([midpoint[0], midpoint[1], height_mid])
                            is_joined = normal_0.dot(terrain_mid) - plane_best[3] > -penetration_best
                        for i_corner in qd.static(range(3)):
                            corner_offset = triangle[i_corner, :] - contact_pos_best
                            triangle_face[i_corner, 0] = corner_offset.dot(axis_1)
                            triangle_face[i_corner, 1] = corner_offset.dot(axis_2)
                    if is_joined:
                        edge_1 = triangle_face[1, :] - triangle_face[0, :]
                        edge_2 = triangle_face[2, :] - triangle_face[0, :]
                        orientation = 1.0 if edge_1[0] * edge_2[1] - edge_1[1] * edge_2[0] >= 0.0 else -1.0
                        for i_outline in range(2):
                            # The piece starts as the outline and each clip writes it into the other half of the
                            # buffer, which spares clearing and copying it at every clip
                            n_verts_piece = outlines_n_verts[i_outline]
                            for i_chunk_ in range(N_PIECE_ROWS):
                                i_v_ = i_chunk_ * block_dim + tid
                                # Every lane gathers a slot, the rows past the outline included, so the slot stays in
                                # the half of the outline for the buffer to hold it
                                i_v = i_outline * MAX_VERTS_PER_PIECE + qd.min(i_v_, MAX_VERTS_PER_PIECE - 1)
                                v = su.qd_lane_slot_gather(outlines, i_v, block_dim)
                                if i_v_ < n_verts_piece:
                                    su.qd_lane_local_set(pieces, i_chunk_, v, block_dim)
                            i_v_src_start = 0
                            is_deepest_in = i_outline == 1 and n_verts_piece > 0 and has_deepest == 1
                            for i_edge in range(n_edges_clip + 1):
                                # Each clip keeps the side where 'offset + inward_normal . (p - contact_pos_best)'
                                # is non-negative: the inner side of each edge of the face, then the part touching the
                                # face, the rest of the outline standing clear of the terrain. Each clip lets in the
                                # points within the rounding of the pair, so that a point on an edge between two prism
                                # tops stays in at least one of them.
                                corner = triangle_face[i_edge % 3, :]
                                edge = triangle_face[(i_edge + 1) % 3, :] - corner
                                inward_normal = orientation * qd.Vector([-edge[1], edge[0]])
                                inward_normal_3d = inward_normal[0] * axis_1 + inward_normal[1] * axis_2
                                offset = depth_rounding * edge.norm() - inward_normal.dot(corner)
                                if i_edge == n_edges_clip:
                                    inward_normal_3d = -face_normal
                                    offset = face_offset + depth_rounding - face_normal.dot(contact_pos_best)
                                if offset + inward_normal_3d.dot(point_deepest - contact_pos_best) < 0.0:
                                    is_deepest_in = False
                                i_v_dst_start = MAX_VERTS_PER_PIECE - i_v_src_start
                                n_verts_out = 0
                                # Each edge starts where the previous one ends
                                point_1 = su.qd_lane_slot_read(pieces, i_v_src_start, block_dim)
                                for i_v_ in range(n_verts_piece):
                                    point_2 = su.qd_lane_slot_read(
                                        pieces, i_v_src_start + (i_v_ + 1) % n_verts_piece, block_dim
                                    )
                                    side_1 = offset + inward_normal_3d.dot(point_1 - contact_pos_best)
                                    side_2 = offset + inward_normal_3d.dot(point_2 - contact_pos_best)
                                    if side_1 >= 0.0 and n_verts_out < MAX_VERTS_PER_PIECE:
                                        su.qd_lane_slot_write(
                                            pieces, i_v_dst_start + n_verts_out, point_1, tid, block_dim
                                        )
                                        n_verts_out = n_verts_out + 1
                                    if side_1 * side_2 < 0.0 and n_verts_out < MAX_VERTS_PER_PIECE:
                                        crossing = point_1 + side_1 / (side_1 - side_2) * (point_2 - point_1)
                                        su.qd_lane_slot_write(
                                            pieces, i_v_dst_start + n_verts_out, crossing, tid, block_dim
                                        )
                                        n_verts_out = n_verts_out + 1
                                    point_1 = point_2
                                i_v_src_start = i_v_dst_start
                                n_verts_piece = n_verts_out
                            is_deepest_on_face = is_deepest_on_face or is_deepest_in
                            for i_v_ in range(n_verts_piece):
                                piece_point = su.qd_lane_slot_read(pieces, i_v_src_start + i_v_, block_dim)
                                piece_depth = face_offset - face_normal.dot(piece_point)
                                hull_row = qd.Vector([piece_point[0], piece_point[1], piece_point[2], piece_depth])
                                n_verts_hull = func_convex_hull_insert(
                                    tid,
                                    n_verts_hull,
                                    hull_row,
                                    contact_pos_best,
                                    axis_1,
                                    axis_2,
                                    hull,
                                    length_tol=0.01 * tol,
                                    block_dim=block_dim,
                                    max_verts_per_hull=MAX_VERTS_PER_HULL,
                                )

                # The vertices of the patch join the raw contacts of the pair. The deepest point of geom A over the face
                # joins them unless they lie in a single plane perpendicular to the face normal with it, as the pruning
                # of the contacts groups them (see func_clamp_prune_contacts), as on a flat base of geom A. A corner of
                # geom A pressed into the face lies in a parallel plane further down, which its own contact holds. The
                # contact of a point sits half its depth under it, so that the contacts lie along the normal at half
                # the depths of their points.
                deepest_offset = point_deepest - contact_pos_best
                deepest_depth = plane_best[3] - normal_0.dot(point_deepest)
                deepest_x = deepest_offset.dot(axis_1)
                deepest_y = deepest_offset.dot(axis_2)
                # The vertices of the patch in the plane of the face, and their depths, spread over the lanes like it
                hull_plane = qd.Matrix.zero(gs.qd_float, N_HULL_ROWS, 2)
                hull_depths = qd.Vector.zero(gs.qd_float, N_HULL_ROWS)
                is_deepest_coplanar = False
                if n_verts_hull >= 3:
                    depth_sum = gs.qd_float(0.0)
                    x_sum = gs.qd_float(0.0)
                    y_sum = gs.qd_float(0.0)
                    for i_chunk_ in range(N_HULL_ROWS):
                        i_v = i_chunk_ * block_dim + tid
                        hull_row = su.qd_lane_local_get(hull, i_chunk_, block_dim)
                        hull_offset = hull_row[:3] - contact_pos_best
                        hull_2d = qd.Vector([hull_offset.dot(axis_1), hull_offset.dot(axis_2)])
                        su.qd_lane_local_set(hull_plane, i_chunk_, hull_2d, block_dim)
                        su.qd_lane_local_set(hull_depths, i_chunk_, hull_row[3], block_dim)
                        if i_v < n_verts_hull:
                            depth_sum = depth_sum + hull_row[3]
                            x_sum = x_sum + hull_2d[0]
                            y_sum = y_sum + hull_2d[1]
                    if qd.static(block_dim > 1):
                        depth_sum = su.qd_block_sum(depth_sum)
                        x_sum = su.qd_block_sum(x_sum)
                        y_sum = su.qd_block_sum(y_sum)
                    depth_mean = (deepest_depth + depth_sum) / (n_verts_hull + 1)
                    x_mean = (deepest_x + x_sum) / (n_verts_hull + 1)
                    y_mean = (deepest_y + y_sum) / (n_verts_hull + 1)
                    patch_offset_max = 0.5 * qd.abs(deepest_depth - depth_mean)
                    patch_radius_sq_max = (deepest_x - x_mean) ** 2 + (deepest_y - y_mean) ** 2
                    for i_chunk_ in range(N_HULL_ROWS):
                        i_v = i_chunk_ * block_dim + tid
                        hull_2d = su.qd_lane_local_get(hull_plane, i_chunk_, block_dim)
                        if i_v < n_verts_hull:
                            hull_depth = su.qd_lane_local_get(hull_depths, i_chunk_, block_dim)
                            patch_offset_max = qd.max(patch_offset_max, 0.5 * qd.abs(hull_depth - depth_mean))
                            hull_radius_sq = (hull_2d[0] - x_mean) ** 2 + (hull_2d[1] - y_mean) ** 2
                            patch_radius_sq_max = qd.max(patch_radius_sq_max, hull_radius_sq)
                    if qd.static(block_dim > 1):
                        patch_offset_max = su.qd_block_max(patch_offset_max)
                        patch_radius_sq_max = su.qd_block_max(patch_radius_sq_max)
                    is_deepest_coplanar = patch_offset_max <= pruning_tol * qd.sqrt(patch_radius_sq_max)

                # A patch of more vertices than it keeps offers the reduction those holding its center of pressure the
                # farthest inside their polygon (see func_convex_polygon_select), the moment the patch withstands
                # before a contact lifts
                is_selecting = n_verts_hull > MAX_CONTACTS_PER_PATCH
                selection = qd.Vector([-1, -1, -1, -1], dt=qd.i32)
                if is_selecting:
                    # The center of pressure of the patch is that of its polygon pressed to the depth of its vertices,
                    # linear between them, from the triangles it fans into from its first vertex
                    load = gs.qd_float(0.0)
                    load_moment = qd.Vector.zero(gs.qd_float, 2)
                    area = gs.qd_float(0.0)
                    area_moment = qd.Vector.zero(gs.qd_float, 2)
                    corner_1 = su.qd_lane_slot_read(hull_plane, 0, block_dim)
                    depth_1 = qd.max(su.qd_lane_slot_read(hull_depths, 0, block_dim), 0.0)
                    for i_chunk_ in range(N_HULL_ROWS):
                        i_v = i_chunk_ * block_dim + tid
                        corner_2 = su.qd_lane_local_get(hull_plane, i_chunk_, block_dim)
                        corner_3 = su.qd_lane_slot_gather(hull_plane, (i_v + 1) % MAX_VERTS_PER_HULL, block_dim)
                        depth_3 = su.qd_lane_slot_gather(hull_depths, (i_v + 1) % MAX_VERTS_PER_HULL, block_dim)
                        if i_v >= 1 and i_v < n_verts_hull - 1:
                            edge_1 = corner_2 - corner_1
                            edge_2 = corner_3 - corner_1
                            triangle_area = 0.5 * edge_1.cross(edge_2)
                            depth_2 = qd.max(su.qd_lane_local_get(hull_depths, i_chunk_, block_dim), 0.0)
                            depth_3 = qd.max(depth_3, 0.0)
                            depths_sum = depth_1 + depth_2 + depth_3
                            depths_moment = depth_1 * corner_1 + depth_2 * corner_2 + depth_3 * corner_3
                            load = load + triangle_area * depths_sum / 3.0
                            load_moment = load_moment + triangle_area / 12.0 * (
                                depths_moment + depths_sum * (corner_1 + corner_2 + corner_3)
                            )
                            area = area + triangle_area
                            area_moment = area_moment + triangle_area / 3.0 * (corner_1 + corner_2 + corner_3)
                    if qd.static(block_dim > 1):
                        load = su.qd_block_sum(load)
                        load_moment = qd.Vector([su.qd_block_sum(load_moment[i]) for i in qd.static(range(2))])
                        area = su.qd_block_sum(area)
                        area_moment = qd.Vector([su.qd_block_sum(area_moment[i]) for i in qd.static(range(2))])
                    # A patch touching the face without pressing it bears on its area alike
                    pressure_center = area_moment / qd.max(area, rigid_info.EPS[None])
                    if load > depth_rounding * area:
                        pressure_center = load_moment / load
                    selection = func_convex_polygon_select(tid, n_verts_hull, pressure_center, hull_plane, block_dim)
                for i_v in range(n_verts_hull + 1):
                    hull_row = su.qd_lane_slot_read(hull, qd.min(i_v, MAX_VERTS_PER_HULL - 1), block_dim)
                    point = hull_row[:3]
                    normal = normal_0
                    depth = hull_row[3]
                    is_selected = (
                        i_v == selection[0] or i_v == selection[1] or i_v == selection[2] or i_v == selection[3]
                    )
                    is_added = i_v < n_verts_hull and (is_selected or not is_selecting)
                    if i_v == n_verts_hull:
                        point = point_deepest
                        depth = deepest_depth
                        is_added = is_deepest_on_face and (n_verts_hull < 3 or not is_deepest_coplanar)
                        # The contact of the search stands for a face that geom A presses without lying over it, such
                        # as a wall, as long as it presses it at all: a contact of no depth touching a prism along a
                        # wall between two cells carries no load, along a normal no face has
                        if not is_deepest_on_face and n_points_face == 0:
                            normal = normal_best
                            depth = penetration_best
                            point = contact_pos_best - 0.5 * depth * normal_best
                            is_added = penetration_best > depth_rounding
                    if is_added:
                        contact_pos = point + 0.5 * depth * normal
                        raw_contact = qd.Vector(
                            [contact_pos[i] for i in qd.static(range(3))]
                            + [normal[i] for i in qd.static(range(3))]
                            + [qd.max(depth, 0.0)]
                        )
                        su.qd_lane_slot_write(raw_contacts, n_raw_contacts, raw_contact, tid, block_dim)
                        n_raw_contacts = n_raw_contacts + 1
                        n_points_face = n_points_face + 1
                su.qd_lane_slot_write(contacts_pos, n_contacts, contact_pos_best, tid, block_dim)
                su.qd_lane_slot_write(contacts_plane, n_contacts, plane_best, tid, block_dim)
                n_contacts = n_contacts + 1
                if n_contacts >= N_PASSES:
                    is_searching = False

            # The reduction picks the contacts of the pair among the raw contacts of every patch it presses at once,
            # which a choice made patch after patch could not balance against each other. It runs once the search ends,
            # and before the raw contacts of another patch would overflow their buffer, its contacts then competing with
            # those of the patches that follow.
            is_full = n_raw_contacts > MAX_RAW_CONTACTS_PER_PAIR - (MAX_CONTACTS_PER_PATCH + 1)
            if n_raw_contacts > MAX_CONTACTS_PER_PAIR and (is_full or not is_searching):
                n_raw_contacts = func_reduce_contacts_by_wrench(
                    tid, n_raw_contacts, MAX_CONTACTS_PER_PAIR, raw_contacts, tol, block_dim
                )
            if not is_searching:
                break
        # The contacts of the pair take consecutive slots of the buffer, reserved at once, in the order of the raw
        # contacts, which each lane fills with those it holds
        i_c_start = 0
        if n_raw_contacts > 0:
            if tid == 0:
                i_c_start = func_reserve_contacts(
                    i_b, n_raw_contacts, collider_state, collider_info, use_atomic=True, errno=errno
                )
            if qd.static(block_dim > 1):
                i_c_start = su.qd_block_shuffle(i_c_start, 0)
        for i_chunk_ in range(raw_contacts.n):
            i_c_ = i_chunk_ * block_dim + tid
            i_c = i_c_start + i_c_
            if i_c_ < n_raw_contacts and i_c < collider_info.max_raw_contacts[None]:
                # The raw contacts stand in the frame of the terrain
                raw_contact = su.qd_lane_local_get(raw_contacts, i_chunk_, block_dim)
                normal_world = gu.qd_transform_by_quat(raw_contact[3:6], quat_b)
                contact_pos_world = gu.qd_transform_by_quat(raw_contact[:3], quat_b) + pos_b
                contact_pos_world, penetration_world = func_apply_smooth_refinement(
                    i_ga,
                    i_gb,
                    normal_world,
                    raw_contact[6],
                    contact_pos_world,
                    dyn_state.geoms.pos[i_ga, i_b],
                    dyn_state.geoms.quat[i_ga, i_b],
                    dyn_state.geoms.pos[i_gb, i_b],
                    dyn_state.geoms.quat[i_gb, i_b],
                    dyn_info,
                    rigid_config,
                    refine_b=False,
                )
                func_set_contact(
                    i_ga,
                    i_gb,
                    i_b,
                    i_c,
                    i_pair,
                    normal_world,
                    contact_pos_world,
                    penetration_world,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    errno,
                )


@qd.func
def func_recompute_perturbed_contact(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    normal_perturbed: qd.types.vector(3),
    penetration_perturbed: float,
    contact_pos_perturbed: qd.types.vector(3),
    normal_0: qd.types.vector(3),
    contact_pos_0: qd.types.vector(3),
    penetration_0: float,
    quat_rot: qd.types.vector(4),
    pos_a_unperturbed: qd.types.vector(3),
    quat_a_unperturbed: qd.types.vector(4),
    pos_b_unperturbed: qd.types.vector(3),
    quat_b_unperturbed: qd.types.vector(4),
    mpr_state: MPRState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    rigid_config: qd.template(),
    geom_pair_scale: float,
    allow_mpr: qd.template(),
    allow_gjk: qd.template(),
    is_gjk_used: bool,
    is_gjk_used_0: bool,
):
    """
    Bring a contact found on the perturbed geoms back to the unperturbed geoms, on the patch of contact 0 or its own.

    The witnesses of the perturbed detection, un-rotated by the perturbation 'quat_rot' of their own geom, are exact
    material points of the unperturbed geoms. A contact whose depth along the normal of contact 0 'normal_0' can be
    estimated at its witnesses lies on the patch of contact 0 and takes that normal, and one of negative depth, past the
    edge of the patch, moves towards contact 0 ('contact_pos_0', 'penetration_0') to where its depth vanishes. Any
    other contact keeps the normal of the face of the Minkowski difference that the detection found, on its own patch.
    'is_gjk_used_0' says whether Gilbert-Johnson-Keerthi (GJK) rather than Minkowski portal refinement (MPR) detected
    contact 0, which sets the accuracy of its depth.

    Returns the normal, the non-negative depth and the position, then whether the contact moved towards contact 0 and
    the point of the surface of geom B where its depth was measured, before any move.
    """
    EPS = rigid_info.EPS[None]

    # quat_rot is applied to geom A and its inverse to geom B
    R = gu.qd_quat_to_R(quat_rot, EPS)
    R_inv = R.transpose()
    witness_a_perturbed = contact_pos_perturbed - 0.5 * penetration_perturbed * normal_perturbed
    witness_b_perturbed = contact_pos_perturbed + 0.5 * penetration_perturbed * normal_perturbed
    if qd.static(allow_gjk):
        if is_gjk_used:
            # The polytope face normal can differ from the witness separation, so recover each material point directly
            witness_a_perturbed = gjk_state.witness.point_a[0, i_wk]
            witness_b_perturbed = gjk_state.witness.point_b[0, i_wk]
    witness_a = R_inv @ (witness_a_perturbed - contact_pos_0) + contact_pos_0
    witness_b = R @ (witness_b_perturbed - contact_pos_0) + contact_pos_0

    # Geom A lies on the positive side of the normal, so that the depth at the witness of geom A is the height of the
    # surface of geom B above it, and the depth at the witness of geom B its height above the surface of geom A
    depth = normal_0.dot(witness_b - witness_a)
    # The point steps back from the witness of geom B by half the depth: averaging both witnesses would slide it off the
    # feature by an amount quadratic in the perturbation angle
    contact_pos = witness_b - 0.5 * depth * normal_0
    has_depth_estimate = False
    # Support points of the detection on the unperturbed geoms, one per row, of geom A and of geom B
    supports_a = qd.Matrix.zero(gs.qd_float, 3, 3)
    supports_b = qd.Matrix.zero(gs.qd_float, 3, 3)
    has_supports = False
    has_no_portal = (
        dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE
    )
    if qd.static(allow_gjk):
        if is_gjk_used and gjk_state.nearest_face_idx[i_wk] < 0:
            has_no_portal = True
    if qd.static(allow_mpr):
        if not is_gjk_used and mpr_state.portal_status[i_wk] == PORTAL_STATUS.NONE:
            has_no_portal = True
    if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
        # The plane of geom A passes through its witness of contact 0, with the normal of contact 0
        depth = normal_0.dot(witness_b - contact_pos_0) + 0.5 * penetration_0
        contact_pos = witness_b - 0.5 * depth * normal_0
        has_depth_estimate = True
    elif not has_no_portal:
        # Support points of the detection: the Minkowski portal refinement (MPR) portal (indices 0-2), or the face of
        # the expanding polytope algorithm (EPA) of Gilbert-Johnson-Keerthi (GJK) nearest to the origin. The analytic
        # capsule-capsule detection runs neither, a shallow GJK contact builds no polytope, and the degenerate paths of
        # MPR leave the portal unwritten.
        has_supports = True
        for i_v_ in qd.static(range(3)):
            support_a = qd.Vector.zero(gs.qd_float, 3)
            support_b = qd.Vector.zero(gs.qd_float, 3)
            if qd.static(allow_gjk):
                if is_gjk_used:
                    i_f = gjk_state.nearest_face_idx[i_wk]
                    i_v = (gjk_state.polytope_faces.verts_idx[i_f, i_wk] >> (i_v_ << 3)) & 0xFF
                    # Boxes, meshes and spheres provide native local supports. Other supports are stored in world space.
                    geom_type_a = dyn_info.geoms.type[i_ga]
                    geom_type_b = dyn_info.geoms.type[i_gb]
                    if (
                        geom_type_a == gs.GEOM_TYPE.BOX
                        or geom_type_a == gs.GEOM_TYPE.MESH
                        or geom_type_a == gs.GEOM_TYPE.SPHERE
                    ):
                        support_a = gu.qd_transform_by_trans_quat(
                            gjk_state.polytope_verts.local_pos_a[i_v, i_wk], pos_a_unperturbed, quat_a_unperturbed
                        )
                    else:
                        support_a = R_inv @ (gjk_state.polytope_verts.pos_a[i_v, i_wk] - contact_pos_0) + contact_pos_0
                    if (
                        geom_type_b == gs.GEOM_TYPE.BOX
                        or geom_type_b == gs.GEOM_TYPE.MESH
                        or geom_type_b == gs.GEOM_TYPE.SPHERE
                    ):
                        support_b = gu.qd_transform_by_trans_quat(
                            gjk_state.polytope_verts.local_pos_b[i_v, i_wk], pos_b_unperturbed, quat_b_unperturbed
                        )
                    else:
                        support_b = R @ (gjk_state.polytope_verts.pos_b[i_v, i_wk] - contact_pos_0) + contact_pos_0
            if qd.static(allow_mpr):
                if not is_gjk_used:
                    support_a = R_inv @ (mpr_state.simplex_support.v_a[i_v_, i_wk] - contact_pos_0) + contact_pos_0
                    support_b = R @ (mpr_state.simplex_support.v_b[i_v_, i_wk] - contact_pos_0) + contact_pos_0
            supports_a[i_v_, :] = support_a
            supports_b[i_v_, :] = support_b

        # The support points of a geom that line up along the normal of contact 0 span a vertex or an edge of it, whose
        # two farthest points are the ends of the edge, rows 2 * i_side of 'ends' for the geom of side i_side
        supports_is_degenerate = qd.Vector([0, 0], dt=gs.qd_int)
        supports_is_edge = qd.Vector([0, 0], dt=gs.qd_int)
        ends = qd.Matrix.zero(gs.qd_float, 4, 3)
        for i_side in qd.static(range(2)):
            supports_side = supports_a if qd.static(i_side == 0) else supports_b
            v1, v2, v3 = supports_side[0, :], supports_side[1, :], supports_side[2, :]
            edge_1, edge_2 = v2 - v1, v3 - v1
            # The triangle spans no area when its height is within the rounding of the coordinates of its points, which
            # the un-rotation about contact 0 makes relative to their distance from the origin. Rounding alone can also
            # split one support vertex into two of its points, so the height is measured against its longest edge. Both
            # sides are compared squared, (a + b)^2 <= 2 (a^2 + b^2) widening the rounding bound by at most root two.
            edge_sq_max = qd.max(edge_1.norm_sqr(), edge_2.norm_sqr(), (v3 - v2).norm_sqr())
            area_normal = edge_1.cross(edge_2).dot(normal_0)
            if area_normal**2 <= 2.0 * EPS**2 * edge_sq_max * (edge_sq_max + 4.0 * contact_pos_0.norm_sqr()):
                supports_is_degenerate[i_side] = 1
                # The ends of the edge are the two points farthest apart along the contact plane, where it lies
                span_12 = edge_1 - edge_1.dot(normal_0) * normal_0
                span_13 = edge_2 - edge_2.dot(normal_0) * normal_0
                span_23 = (v3 - v2) - (v3 - v2).dot(normal_0) * normal_0
                end_1, end_2, span = v1, v2, span_12
                if span_13.norm_sqr() > span.norm_sqr():
                    end_2, span = v3, span_13
                if span_23.norm_sqr() > span.norm_sqr():
                    end_1, end_2, span = v2, v3, span_23
                if span.norm_sqr() > EPS * geom_pair_scale**2:
                    supports_is_edge[i_side] = 1
                    ends[2 * i_side, :] = end_1
                    ends[2 * i_side + 1, :] = end_2

        if supports_is_edge[0] == 1 and supports_is_edge[1] == 1:
            # Two edges touch where they cross seen along the normal of contact 0, both closest points being material
            # points on one line along it, which makes the depth exact
            end_1_a, end_2_a, end_1_b, end_2_b = ends[0, :], ends[1, :], ends[2, :], ends[3, :]
            proj_1_a = end_1_a - end_1_a.dot(normal_0) * normal_0
            proj_2_a = end_2_a - end_2_a.dot(normal_0) * normal_0
            proj_1_b = end_1_b - end_1_b.dot(normal_0) * normal_0
            proj_2_b = end_2_b - end_2_b.dot(normal_0) * normal_0
            length_sq_a = (proj_2_a - proj_1_a).norm_sqr()
            length_sq_b = (proj_2_b - proj_1_b).norm_sqr()
            if length_sq_a > EPS * geom_pair_scale**2 and length_sq_b > EPS * geom_pair_scale**2:
                closest_a, closest_b = func_closest_points_on_segments(proj_1_a, proj_2_a, proj_1_b, proj_2_b, EPS)
                if (closest_b - closest_a).norm_sqr() <= EPS * geom_pair_scale**2:
                    ratio_a = (closest_a - proj_1_a).dot(proj_2_a - proj_1_a) / length_sq_a
                    ratio_b = (closest_b - proj_1_b).dot(proj_2_b - proj_1_b) / length_sq_b
                    witness_a = end_1_a + ratio_a * (end_2_a - end_1_a)
                    witness_b = end_1_b + ratio_b * (end_2_b - end_1_b)
                    depth = normal_0.dot(witness_b - witness_a)
                    contact_pos = 0.5 * (witness_a + witness_b)
                    has_depth_estimate = True
        else:
            # Along an edge lying on the face of the other geom, the depth varies linearly, so that the point the
            # detection lands on along it is arbitrary up to rounding when the tilt hardly deepens one end more than
            # the other. The perturbation looks for the end of the patch that its tilt deepens, which is one end of the
            # edge, an exact material point. Each geom turns about contact 0, geom A by 'quat_rot' towards the negative
            # side of the normal and geom B by its inverse towards the positive one.
            ends_deepened = qd.Matrix.zero(gs.qd_float, 2, 3)
            ends_is_deepened = qd.Vector.zero(gs.qd_int, 2)
            for i_side in qd.static(range(2)):
                if supports_is_edge[i_side] == 1:
                    end_1, end_2 = ends[2 * i_side, :], ends[2 * i_side + 1, :]
                    R_side = R if qd.static(i_side == 0) else R_inv
                    lift_1 = normal_0.dot(R_side @ (end_1 - contact_pos_0) - (end_1 - contact_pos_0))
                    lift_2 = normal_0.dot(R_side @ (end_2 - contact_pos_0) - (end_2 - contact_pos_0))
                    if qd.static(i_side == 0):
                        lift_1, lift_2 = -lift_1, -lift_2
                    if qd.abs(lift_2 - lift_1) > EPS * (qd.abs(lift_1) + qd.abs(lift_2)):
                        end = end_2 if lift_2 > lift_1 else end_1
                        ends_is_deepened[i_side] = 1
                        ends_deepened[i_side, :] = end

            # The support triangle of each geom, where it covers the witness of the other geom along the normal of
            # contact 0, bounds its surface there, which gives a lower bound of the depth. The deepened end of an edge
            # replaces the witness of its geom only where covered, since the edge may run past the other geom.
            for i_side in qd.static(range(2)):
                supports_other = supports_b if qd.static(i_side == 0) else supports_a
                v1, v2, v3 = supports_other[0, :], supports_other[1, :], supports_other[2, :]
                edge_1, edge_2 = v2 - v1, v3 - v1
                area = edge_1.cross(edge_2).dot(normal_0)
                is_covered = False
                for i_witness in qd.static(range(2)):
                    # The deepened end first, then the witness of the detection
                    witness = witness_a if qd.static(i_side == 0) else witness_b
                    is_candidate = not is_covered
                    if qd.static(i_witness == 0):
                        witness = ends_deepened[i_side, :]
                        is_candidate = ends_is_deepened[i_side] == 1
                    if is_candidate:
                        if supports_is_degenerate[1 - i_side] == 0:
                            offset = witness - v1
                            lambda_2 = offset.cross(edge_2).dot(normal_0) / area
                            lambda_3 = edge_1.cross(offset).dot(normal_0) / area
                            if lambda_2 >= 0.0 and lambda_3 >= 0.0 and lambda_2 + lambda_3 <= 1.0:
                                is_covered = True
                                if qd.static(i_side == 0):
                                    witness_a = witness
                                else:
                                    witness_b = witness
                                height = normal_0.dot(v1 + lambda_2 * edge_1 + lambda_3 * edge_2)
                                bound = height - normal_0.dot(witness_a)
                                if qd.static(i_side == 1):
                                    bound = normal_0.dot(witness_b) - height
                                if not has_depth_estimate or bound > depth:
                                    depth = bound
                                    contact_pos = witness + (0.5 if qd.static(i_side == 0) else -0.5) * bound * normal_0
                                    has_depth_estimate = True

    # Available support triangles define the unperturbed normal below. Un-rotating the detection normal instead mixes
    # lateral witness separation into depth when the detection combines different support features.
    if not has_depth_estimate and not has_supports:
        # The un-rotated perturbed normal is the normal of the tangent plane of the other geom at its witness, against
        # which the anchor witness measures its depth. Without support triangles, the side whose un-rotated normal stays
        # closer to normal_0 is the tangent plane and the opposite witness is the anchor, keeping the result invariant
        # under swapping A and B. A plane tilted beyond the relative rotation of both geoms belongs to another face,
        # along which this depth is ill-conditioned, so that the separation of both witnesses stays.
        tangent_normal_b = R @ normal_perturbed
        tangent_normal_a = R_inv @ normal_perturbed
        slope_b = tangent_normal_b.dot(normal_0)
        slope_a = tangent_normal_a.dot(normal_0)
        is_witness_b_anchor = slope_a > slope_b
        tangent_normal = tangent_normal_a if is_witness_b_anchor else tangent_normal_b
        tangent_slope = slope_a if is_witness_b_anchor else slope_b
        if tangent_slope >= qd.cos(2.0 * collider_info.MC_PERTURBATION[None]):
            depth = tangent_normal.dot(witness_b - witness_a) / tangent_slope
            contact_pos = witness_a + 0.5 * depth * normal_0
            if is_witness_b_anchor:
                contact_pos = witness_b - 0.5 * depth * normal_0
            has_depth_estimate = True

    # When the projected support triangles miss the witnesses, their Minkowski normal measures the separation on the
    # unperturbed geoms. The detection normal stands in for a support triangle too thin to be oriented.
    contact_normal = normal_0
    if not has_depth_estimate:
        contact_normal = normal_perturbed
        if has_supports:
            minkowski = supports_a - supports_b
            minkowski_1, minkowski_2, minkowski_3 = minkowski[0, :], minkowski[1, :], minkowski[2, :]
            edge_1, edge_2 = minkowski_2 - minkowski_1, minkowski_3 - minkowski_1
            face_normal = edge_1.cross(edge_2)
            # See the support triangles above for the degeneracy bound
            edge_sq_max = qd.max(edge_1.norm_sqr(), edge_2.norm_sqr(), (minkowski_3 - minkowski_2).norm_sqr())
            if face_normal.norm_sqr() > 2.0 * EPS**2 * edge_sq_max * (edge_sq_max + 4.0 * contact_pos_0.norm_sqr()):
                contact_normal = face_normal.normalized()
                if contact_normal.dot(normal_perturbed) < 0.0:
                    contact_normal = -contact_normal
        depth = contact_normal.dot(witness_b - witness_a)
        contact_pos = 0.5 * (witness_a + witness_b)

    # The smooth refinement runs on the unperturbed pose, the canonical state the solver stores, before the contact
    # moves onto the patch below: the edge of the patch then lies where the refined depth vanishes.
    contact_pos, depth = func_apply_smooth_refinement(
        i_ga,
        i_gb,
        contact_normal,
        depth,
        contact_pos,
        pos_a_unperturbed,
        quat_a_unperturbed,
        pos_b_unperturbed,
        quat_b_unperturbed,
        dyn_info,
        rigid_config,
    )

    # A contact of negative depth lies past the edge of the patch, and moves towards contact 0 to where the depth
    # interpolated between both vanishes, a point of the patch since the depth across the contact plane is concave. The
    # interpolation divides by their difference of depth, which must exceed its own error: the rounding of both depths
    # and the stopping tolerance of the detection of contact 0.
    depth_noise = EPS * geom_pair_scale
    if is_gjk_used_0:
        if not func_is_discrete_geoms(i_ga, i_gb, dyn_info):
            depth_noise = qd.max(depth_noise, gjk_info.TOLERANCE[None])
    else:
        depth_noise = qd.max(depth_noise, mpr_info.CCD_TOLERANCE[None] * geom_pair_scale)
    surface_b = contact_pos + 0.5 * depth * contact_normal
    is_moved = has_depth_estimate and depth < 0.0 and penetration_0 - depth > depth_noise
    if is_moved:
        contact_pos += depth / (depth - penetration_0) * (contact_pos_0 - contact_pos)
    depth = qd.max(depth, 0.0)
    return contact_normal, depth, contact_pos, is_moved, surface_b


@qd.func
def func_prefer_gjk_refinement(
    i_ga: int,
    i_gb: int,
    i_pair: int,
    i_b: int,
    i_wk: int,
    portal_status: int,
    normal: qd.types.vector(3),
    penetration: float,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    geom_pair_scale: float,
    collider_state: ColliderState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
):
    """Whether Gilbert-Johnson-Keerthi (GJK) should refine the contact Minkowski portal refinement (MPR) resolved.

    A depth MPR could not converge on always refines. Otherwise, the contact is checked against the overlap of both
    geoms along the frame axes of either whenever it is cold or its depth outgrew the certified lateral overlap bound
    cached at the last check: a depth exceeding the overlap along any frame axis proves the portal non-minimal and
    refines. When the check passes, it certifies a new lower bound on the overlap along every non-aligned frame axis so
    steady warm contacts skip support queries.
    """
    depth_bound = gs.qd_float(0.0)
    is_gjk_preferred = portal_status == PORTAL_STATUS.UNCONVERGED
    if not is_gjk_preferred and 0.0 < penetration:
        depth_bound = collider_state.contact_cache.depth_bound[i_pair, i_b]
        # The MPR convergence tolerance absorbs the depth error of a portal that is the minimal one
        depth_max = penetration - mpr_info.CCD_TOLERANCE[None] * geom_pair_scale
        # Support queries are too costly on every warm step, so only re-check when cold or when the depth outgrew the
        # certified lateral bound
        if depth_bound <= 0.0 or depth_max > depth_bound:
            EPS = rigid_info.EPS[None]
            R_a = gu.qd_quat_to_R(quat_a, EPS)
            R_b = gu.qd_quat_to_R(quat_b, EPS)
            # Both senses of the frame axes of either geom, one per row
            directions = qd.Matrix.zero(gs.qd_float, 12, 3)
            for i_dir in qd.static(range(12)):
                for i in qd.static(range(3)):
                    if qd.static(i_dir < 6):
                        directions[i_dir, i] = R_a[i, i_dir // 2]
                    else:
                        directions[i_dir, i] = R_b[i, i_dir // 2 - 3]
                    if qd.static(i_dir % 2 == 1):
                        directions[i_dir, i] = -directions[i_dir, i]
            # Any known point of the Minkowski difference bounds from below its depth along every direction, so a
            # direction is only queried while no known point rules it out. The center difference and portal vertices
            # come first when MPR built a portal, its degenerate paths leaving the vertices unwritten, then every
            # support found.
            depths_lower = qd.Vector([-1e20] * 12, dt=gs.qd_float)
            is_portal_non_minimal = False
            for i_point in range(16):
                has_point = False
                point = qd.Vector.zero(gs.qd_float, 3)
                if i_point == 0:
                    point = (pos_a + R_a @ dyn_info.geoms.center[i_ga]) - (pos_b + R_b @ dyn_info.geoms.center[i_gb])
                    has_point = True
                elif i_point < 4:
                    if portal_status != PORTAL_STATUS.NONE:
                        point = mpr_state.simplex_support.v[i_point - 1, i_wk]
                        has_point = True
                elif not is_portal_non_minimal:
                    i_dir = i_point - 4
                    direction = directions[i_dir, :]
                    if depths_lower[i_dir] < depth_max:
                        point, _, _ = mpr.func_compute_support(
                            i_ga,
                            i_gb,
                            i_b,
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
                        is_portal_non_minimal = direction.dot(point) < depth_max
                        has_point = True
                if has_point:
                    depths_lower = qd.max(depths_lower, directions @ point)
            is_gjk_preferred = is_portal_non_minimal
            if not is_portal_non_minimal:
                # Certify the smallest lower bound along any frame axis not aligned with the outward portal direction
                # (-normal): while future depth stays within this bound, none of those axes can become shallower.
                depth_bound_new = gs.qd_float(1e20)
                for i_dir in qd.static(range(12)):
                    direction = directions[i_dir, :]
                    if direction.dot(-normal) < 0.95:
                        depth_bound_new = qd.min(depth_bound_new, depths_lower[i_dir])
                depth_bound = depth_bound_new
    return is_gjk_preferred and 0.0 < penetration, depth_bound


@qd.func
def func_max_area_corners(
    i_v_anchor: int, n_corners: int, corners: qd.types.matrix(17, 2), orientation: float, tol: float
):
    """Select the four corners of a convex polygon that span the largest area, with an optional anchor corner.

    The corners come in convex order, turning in the sense of the sign 'orientation'. A non-negative 'i_v_anchor' names
    a corner kept on top of the four selected ones, which then span the largest pentagon with it. A polygon of four
    corners or fewer keeps them all, as the indices 0 to 3.

    Candidates whose areas differ by less than moving their corners by 'tol' are tied, as the squares inscribed in
    a regular octagon or the quadrilaterals inscribed in a regular hexagon. A tie goes to the candidate whose corners
    are centered on the polygon, then to the first one in the order of the corners.

    Returns the indices of the selected corners.
    """
    # Ties are many on regular faces, and rounding alone would decide them: an off-center candidate tilts a geom resting
    # on such a face, and a candidate changing from one step to the next makes it chatter
    targets = qd.Vector([0, 1, 2, 3], dt=gs.qd_int)
    if n_corners > 4:
        # Twice the area of a candidate moves by at most four times the extent of the polygon times the displacement of
        # one of its corners. Equal forces on the corners carry a geom resting on the polygon without tilting it when
        # the mean of the corners lies at the centroid of the polygon, which stands for the center of mass of the geom.
        extent_sqr = gs.qd_float(0.0)
        area_polygon = gs.qd_float(0.0)
        centroid = qd.Vector.zero(gs.qd_float, 2)
        for i_v in range(n_corners):
            corner = corners[i_v, :]
            corner_next = corners[(i_v + 1) % n_corners, :]
            cross = corner.cross(corner_next)
            extent_sqr = qd.max(extent_sqr, corner.norm_sqr())
            area_polygon = area_polygon + cross
            centroid = centroid + cross * (corner + corner_next)
        area_tol = 4.0 * qd.sqrt(extent_sqr) * tol
        if qd.abs(area_polygon) > area_tol:
            centroid = centroid / (3.0 * area_polygon)
        else:
            centroid = qd.Vector.zero(gs.qd_float, 2)
            for i_v in range(n_corners):
                centroid = centroid + corners[i_v, :] / n_corners
        # A diagonal splits a convex quadrilateral into independently maximal triangles. With the anchor fixed,
        # rotate the corner order past it and split the pentagon into three triangles, two independently maximal.
        # The first pass finds the largest area, the second picks the tied candidate.
        n_corners_search = n_corners - (1 if i_v_anchor >= 0 else 0)
        i_v_start = i_v_anchor + 1 if i_v_anchor >= 0 else 0
        area_max = gs.qd_float(-1.0)
        offset_best = gs.qd_float(-1.0)
        for i_pass in range(2):
            for i_v0_ in range(n_corners_search - 3):
                i_v0 = (i_v_start + i_v0_) % n_corners
                corner_0 = corners[i_v0, :]
                corner_anchor = corner_0
                if i_v_anchor >= 0:
                    corner_anchor = corners[i_v_anchor, :]
                # Convexity makes each maximizing endpoint advance as the diagonal rotates. Each endpoint traverses
                # its corner interval once for a fixed first corner, bounding the total search quadratically.
                i_v1_best_ = i_v0_ + 1
                i_v3_best_ = i_v0_ + 3
                for i_v2_ in range(i_v0_ + 2, n_corners_search - 1):
                    i_v2 = (i_v_start + i_v2_) % n_corners
                    corner_2 = corners[i_v2, :]
                    area_origin = gs.qd_float(0.0)
                    if i_v_anchor >= 0:
                        edge_0, edge_2 = corner_0 - corner_anchor, corner_2 - corner_anchor
                        area_origin = orientation * edge_0.cross(edge_2)
                    i_v3_best_ = qd.max(i_v3_best_, i_v2_ + 1)
                    area_mid_best = gs.qd_float(0.0)
                    area_last_best = gs.qd_float(0.0)
                    for i_side in range(2):
                        i_v_best_ = i_v1_best_
                        i_v_end = i_v2_
                        if i_side == 1:
                            i_v_best_ = i_v3_best_
                            i_v_end = n_corners_search
                        area_triangle_best = gs.qd_float(-1.0)
                        for i_v_ in range(i_v_best_, i_v_end):
                            i_v = (i_v_start + i_v_) % n_corners
                            corner = corners[i_v, :]
                            edge_1, edge_2 = corner - corner_0, corner_2 - corner_0
                            if i_side == 1:
                                edge_1, edge_2 = corner_2 - corner_anchor, corner - corner_anchor
                            area = orientation * edge_1.cross(edge_2)
                            if area <= area_triangle_best + area_tol:
                                break
                            area_triangle_best = area
                            i_v_best_ = i_v_
                        if i_side == 0:
                            i_v1_best_ = i_v_best_
                            area_mid_best = area_triangle_best
                        else:
                            i_v3_best_ = i_v_best_
                            area_last_best = area_triangle_best
                    area = area_origin + area_mid_best + area_last_best
                    if i_pass == 0:
                        area_max = qd.max(area_max, area)
                    elif area >= area_max - area_tol:
                        i_v1_best = (i_v_start + i_v1_best_) % n_corners
                        i_v3_best = (i_v_start + i_v3_best_) % n_corners
                        corner_1 = corners[i_v1_best, :]
                        corner_3 = corners[i_v3_best, :]
                        corners_mean = 0.25 * (corner_0 + corner_1 + corner_2 + corner_3)
                        if i_v_anchor >= 0:
                            corners_mean = 0.2 * (corner_0 + corner_1 + corner_2 + corner_3 + corner_anchor)
                        offset = (corners_mean - centroid).norm()
                        if offset_best < 0.0 or offset < offset_best - tol:
                            offset_best = offset
                            targets = qd.Vector([i_v0, i_v1_best, i_v2, i_v3_best], dt=gs.qd_int)
    return targets


@qd.func
def func_contact_overlap_axes(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    normal: qd.types.vector(3),
    contact_pos: qd.types.vector(3),
    axis_1: qd.types.vector(3),
    axis_2: qd.types.vector(3),
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    axes: qd.types.matrix(4, 3),
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    geom_pair_scale: float,
):
    """Aim the four perturbed detections of a contact at the corners of the overlap of both geoms around it.

    The face of each geom touching the other one is sampled along the contact normal 'normal' tilted toward directions
    in the plane spanned by 'axis_1' and 'axis_2', with a fixed limit on support queries. The overlap intersects the
    convex hulls of these samples where the depth between their fitted planes is non-negative, in the plane coordinates
    around contact 0 'contact_pos'.

    A perturbed detection returns the point of the overlap that its tilt deepens the most, which is the corner whose
    normal cone (the in-plane directions along which it lies farthest out) contains the deepening direction. Each
    detection deepens its corner along the direction of the normal cone that leaves the depth gradient farthest inside
    the cone, so that it can neither tie with nor return a neighbouring corner. An overlap of more than four corners
    targets the four that carry the most area together with the corner of contact 0, which needs no detection, so that
    the contacts of the pair are as many corners of the patch.

    Returns the unit rotation axes and the merge distance. Targets within that distance of contact 0 or an earlier
    target receive a zero axis. Degenerate overlaps retain the default axes and the geom-scale merge distance.
    """
    EPS = rigid_info.EPS[None]
    # Support points that coincide up to the rounding of their world coordinates and of contact 0 they are taken from,
    # which grows with their distance to the origin, are one point. Distinct points lie a fraction of the geometry
    # apart, far beyond the square root of the machine precision.
    coincidence_tol = qd.sqrt(EPS) * geom_pair_scale + 2.0 * EPS * contact_pos.norm()

    # Two opposite supports seed a convex outline. Each query adds its support to the hull, retaining at most eight
    # vertices in contact-plane coordinates plus height along the normal. Geom A lies on the positive side of the
    # normal, so its face looks backwards. Sorted geom types put a plane at A and a terrain at B.
    # TODO: Ten vertices per face and 40 support queries raise the area spanned by the contacts on a 32-sided face from
    # at worst 67% to at least 75% of the largest five-corner patch, for 0.1-0.4% more step time on average. The worst
    # case grows faster, the search of the target corners being quadratic in the 2n+1 overlap corners of n vertices.
    polygons = qd.Matrix.zero(gs.qd_float, 16, 3)
    polygons_n_verts = qd.Vector.zero(gs.qd_int, 2)
    # A sphere, an ellipsoid or a capsule has no planar face of positive area, so their overlap with any face is empty.
    # Against a plane, the overlap is the whole face of the other geom, a corner of which every tilt of the default
    # perturbations reaches, so the pair keeps them.
    is_outlined = dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.TERRAIN
    for i_side in qd.static(range(2)):
        geom_type = dyn_info.geoms.type[i_ga if i_side == 0 else i_gb]
        if geom_type == gs.GEOM_TYPE.SPHERE or geom_type == gs.GEOM_TYPE.ELLIPSOID or geom_type == gs.GEOM_TYPE.CAPSULE:
            is_outlined = False
    if is_outlined:
        # Prioritize the edges longest relative to their distance to contact 0 (squared length over squared distance),
        # so the vertex budget resolves the portion around the contact first without spending itself on short edges
        # next to it while a long edge farther away hides a corner of the overlap past it. Surviving edges retain their
        # settled bits when an insertion removes the visible chain.
        settled_edges_mask = qd.Vector.zero(gs.qd_int, 2)
        i_side_refine = 0
        i_edge_refine = 0
        for i_query in range(4 + 2 * (6 + 8)):
            i_side = i_query // 2
            i_edge = 0
            direction_x = 1.0 if i_query % 2 == 0 else -1.0
            direction_y = gs.qd_float(0.0)
            is_query = i_query < 4
            if not is_query:
                for _ in range(2):
                    if i_side_refine < 2:
                        n_verts = polygons_n_verts[i_side_refine]
                        if n_verts < 2 or n_verts >= 8 or settled_edges_mask[i_side_refine] == (1 << n_verts) - 1:
                            i_side_refine += 1
                            i_edge_refine = 0
                if i_side_refine < 2:
                    i_edge_refine = 0
                    span_max = gs.qd_float(-1.0)
                    for j_edge in range(polygons_n_verts[i_side_refine]):
                        if settled_edges_mask[i_side_refine] & (1 << j_edge) == 0:
                            j_v1 = 8 * i_side_refine + j_edge
                            j_v2 = 8 * i_side_refine + (j_edge + 1) % polygons_n_verts[i_side_refine]
                            start = polygons[j_v1, :2]
                            edge = polygons[j_v2, :2] - start
                            edge_length_sq = edge.norm_sqr()
                            edge_fraction = qd.math.clamp(-start.dot(edge) / qd.max(edge_length_sq, EPS**2), 0.0, 1.0)
                            distance_sq = (start + edge_fraction * edge).norm_sqr()
                            span = edge_length_sq / qd.max(distance_sq, EPS**2)
                            if span > span_max:
                                span_max = span
                                i_edge_refine = j_edge
                    # Both directed seed edges span the same segment. Contact 0 selects the side to refine first
                    if polygons_n_verts[i_side_refine] == 2 and settled_edges_mask[i_side_refine] == 0:
                        i_v1 = 8 * i_side_refine
                        start = polygons[i_v1, :2]
                        side = start.cross(polygons[i_v1 + 1, :2] - start)
                        i_edge_refine = 0 if side <= 0.0 else 1
                    i_side, i_edge = i_side_refine, i_edge_refine
                    n_verts = polygons_n_verts[i_side]
                    i_v1 = 8 * i_side + i_edge
                    i_v2 = 8 * i_side + (i_edge + 1) % n_verts
                    edge = polygons[i_v2, :2] - polygons[i_v1, :2]
                    edge_norm = edge.norm()
                    direction_x, direction_y = edge[1] / edge_norm, -edge[0] / edge_norm
                    is_query = True
            if is_query:
                is_b = i_side == 1
                # The relative perturbation sets the sampling angle so curved surfaces are sampled near the contact.
                direction = 2.0 * collider_info.MC_PERTURBATION[None] * (
                    direction_x * axis_1 + direction_y * axis_2
                ) + (normal if is_b else -normal)
                support_offset = (
                    mpr.func_support_driver(
                        i_gb if is_b else i_ga,
                        i_wk,
                        direction.normalized(EPS),
                        pos_b if is_b else pos_a,
                        quat_b if is_b else quat_a,
                        collider_state,
                        dyn_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                    - contact_pos
                )
                corner = qd.Vector([support_offset.dot(axis_1), support_offset.dot(axis_2), support_offset.dot(normal)])
                n_verts = polygons_n_verts[i_side]
                if i_query < 4:
                    # Coincident opposite supports leave a single projected point.
                    is_distinct = n_verts == 0
                    if n_verts > 0:
                        i_v_last = 8 * i_side + n_verts - 1
                        gap = corner[:2] - polygons[i_v_last, :2]
                        is_distinct = gap.norm_sqr() > coincidence_tol**2
                        if i_query % 2 == 1 and n_verts > 1:
                            gap = corner[:2] - polygons[8 * i_side, :2]
                            is_distinct = is_distinct and gap.norm_sqr() > coincidence_tol**2
                    if is_distinct:
                        polygons[8 * i_side + n_verts, :] = corner
                        polygons_n_verts[i_side] = n_verts + 1
                else:
                    i_v1 = 8 * i_side + i_edge
                    i_v2 = 8 * i_side + (i_edge + 1) % n_verts
                    start = polygons[i_v1, :2]
                    edge = polygons[i_v2, :2] - start
                    if edge.cross(corner[:2] - start) < -coincidence_tol * edge.norm():
                        is_local = True
                        for j_edge_ in range(2):
                            j_edge = (i_edge + n_verts - 1 + 2 * j_edge_) % n_verts
                            j_v1 = 8 * i_side + j_edge
                            j_v2 = 8 * i_side + (j_edge + 1) % n_verts
                            start_j = polygons[j_v1, :2]
                            edge_j = polygons[j_v2, :2] - start_j
                            if edge_j.cross(corner[:2] - start_j) < 0.0:
                                is_local = False
                        if is_local:
                            for i_v_ in range(n_verts - i_edge - 1):
                                i_v = 8 * i_side + n_verts - i_v_
                                polygons[i_v, :] = polygons[i_v - 1, :]
                            polygons[8 * i_side + i_edge + 1, :] = corner
                            polygons_n_verts[i_side] = n_verts + 1
                            settled_edges_mask_lower = settled_edges_mask[i_side] & ((1 << i_edge) - 1)
                            settled_edges_mask_upper = (settled_edges_mask[i_side] >> (i_edge + 1)) << (i_edge + 2)
                            settled_edges_mask[i_side] = settled_edges_mask_lower | settled_edges_mask_upper
                        else:
                            visible_edges_mask = gs.qd_int(0)
                            for j_edge in range(n_verts):
                                j_v1 = 8 * i_side + j_edge
                                j_v2 = 8 * i_side + (j_edge + 1) % n_verts
                                start_j = polygons[j_v1, :2]
                                edge_j = polygons[j_v2, :2] - start_j
                                if edge_j.cross(corner[:2] - start_j) < 0.0:
                                    visible_edges_mask |= 1 << j_edge
                            i_v_kept_start = 0
                            i_v_kept_last = 0
                            n_visible_runs = 0
                            for j_edge in range(n_verts):
                                is_visible = visible_edges_mask & (1 << j_edge) != 0
                                is_prev_visible = visible_edges_mask & (1 << ((j_edge + n_verts - 1) % n_verts)) != 0
                                if is_prev_visible and not is_visible:
                                    i_v_kept_start = j_edge
                                if is_visible and not is_prev_visible:
                                    i_v_kept_last = j_edge
                                    n_visible_runs += 1
                            if n_visible_runs == 1:
                                n_verts_kept = (i_v_kept_last + n_verts - i_v_kept_start) % n_verts + 1
                                settled_edges_mask_next = (settled_edges_mask[i_side] >> i_v_kept_start) | (
                                    settled_edges_mask[i_side] << (n_verts - i_v_kept_start)
                                )
                                settled_edges_mask_next &= (1 << (n_verts_kept - 1)) - 1
                                if i_v_kept_start > 0:
                                    # The kept chain starts at vertex 0 after a rotation by i_v_kept_start, made of as
                                    # many cycles as the greatest common divisor of both counts. Euclid's algorithm
                                    # takes at most 5 steps for counts up to 8.
                                    n_cycles = n_verts
                                    n_remainder = i_v_kept_start
                                    for _ in range(5):
                                        if n_remainder > 0:
                                            n_next = n_cycles % n_remainder
                                            n_cycles = n_remainder
                                            n_remainder = n_next
                                    for i_v_cycle_ in range(n_cycles):
                                        i_v_cycle = 8 * i_side + i_v_cycle_
                                        corner_cycle = polygons[i_v_cycle, :]
                                        i_v_ = i_v_cycle_
                                        for _ in range(n_verts // n_cycles - 1):
                                            i_v_next_ = (i_v_ + i_v_kept_start) % n_verts
                                            for i in qd.static(range(3)):
                                                polygons[8 * i_side + i_v_, i] = polygons[8 * i_side + i_v_next_, i]
                                            i_v_ = i_v_next_
                                        for i in qd.static(range(3)):
                                            polygons[8 * i_side + i_v_, i] = corner_cycle[i]
                                for i in qd.static(range(3)):
                                    polygons[8 * i_side + n_verts_kept, i] = corner[i]
                                polygons_n_verts[i_side] = n_verts_kept + 1
                                settled_edges_mask[i_side] = settled_edges_mask_next
                            else:
                                # Roundoff can split nearly collinear visible edges into several chains. Rebuild the
                                # hull to restore convex vertex order before clipping.
                                for i in qd.static(range(3)):
                                    polygons[8 * i_side + n_verts, i] = corner[i]
                                n_verts += 1
                                i_v_min_ = 0
                                for j_v_ in range(1, n_verts):
                                    i_v = 8 * i_side + i_v_min_
                                    j_v = 8 * i_side + j_v_
                                    is_before = polygons[j_v, 0] < polygons[i_v, 0]
                                    is_before = is_before or (
                                        polygons[j_v, 0] <= polygons[i_v, 0] and polygons[j_v, 1] < polygons[i_v, 1]
                                    )
                                    if is_before:
                                        i_v_min_ = j_v_
                                for i in qd.static(range(3)):
                                    coordinate = polygons[8 * i_side, i]
                                    polygons[8 * i_side, i] = polygons[8 * i_side + i_v_min_, i]
                                    polygons[8 * i_side + i_v_min_, i] = coordinate
                                n_verts_hull = 0
                                is_closed = False
                                for i_v_ in range(n_verts):
                                    if not is_closed:
                                        n_verts_hull = i_v_ + 1
                                        i_v = 8 * i_side + i_v_
                                        i_v_next_ = 1 if i_v_ == 0 and n_verts > 1 else 0
                                        for j_v_ in range(i_v_ + 1, n_verts):
                                            i_v_next = 8 * i_side + i_v_next_
                                            j_v = 8 * i_side + j_v_
                                            edge_next_x = polygons[i_v_next, 0] - polygons[i_v, 0]
                                            edge_next_y = polygons[i_v_next, 1] - polygons[i_v, 1]
                                            delta_x = polygons[j_v, 0] - polygons[i_v, 0]
                                            delta_y = polygons[j_v, 1] - polygons[i_v, 1]
                                            side_j = edge_next_x * delta_y - edge_next_y * delta_x
                                            distance_sq = delta_x**2 + delta_y**2
                                            edge_length_sq = edge_next_x**2 + edge_next_y**2
                                            side_tol = EPS * qd.sqrt(edge_length_sq * distance_sq)
                                            is_farther = qd.abs(side_j) <= side_tol and distance_sq > edge_length_sq
                                            if side_j < -side_tol or is_farther:
                                                i_v_next_ = j_v_
                                        is_closed = i_v_next_ == 0
                                        if not is_closed:
                                            for i in qd.static(range(3)):
                                                coordinate = polygons[8 * i_side + n_verts_hull, i]
                                                polygons[8 * i_side + n_verts_hull, i] = polygons[
                                                    8 * i_side + i_v_next_, i
                                                ]
                                                polygons[8 * i_side + i_v_next_, i] = coordinate
                                polygons_n_verts[i_side] = n_verts_hull
                                settled_edges_mask[i_side] = 0
                    else:
                        settled_edges_mask[i_side] |= 1 << i_edge

    # Two eight-vertex hulls and the depth half-plane bound at most seventeen overlap vertices
    overlap = qd.Matrix.zero(gs.qd_float, 17, 2)
    n_verts_overlap = 0
    slope = qd.Vector.zero(gs.qd_float, 2)
    if is_outlined:
        # Depth in the contact plane, the height of the face of geom B minus that of geom A, from the plane of each
        # polygon: the normal of its points (Newell's method) through their centroid. Contact 0 lies on both planes of
        # flat faces, while the outline of a rounded geom samples it far above the contact, where its depth leaves no
        # part of the overlap pressed.
        depth_origin = gs.qd_float(0.0)
        for i_side in qd.static(range(2)):
            plane_normal = qd.Vector.zero(gs.qd_float, 3)
            centroid = qd.Vector.zero(gs.qd_float, 3)
            n_verts = polygons_n_verts[i_side]
            for i_v_ in range(n_verts):
                i_v1 = 8 * i_side + i_v_
                i_v2 = 8 * i_side + (i_v_ + 1) % n_verts
                plane_normal[0] += (polygons[i_v1, 1] - polygons[i_v2, 1]) * (polygons[i_v1, 2] + polygons[i_v2, 2])
                plane_normal[1] += (polygons[i_v1, 2] - polygons[i_v2, 2]) * (polygons[i_v1, 0] + polygons[i_v2, 0])
                plane_normal[2] += (polygons[i_v1, 0] - polygons[i_v2, 0]) * (polygons[i_v1, 1] + polygons[i_v2, 1])
                centroid = centroid + polygons[i_v1, :] / n_verts
            height_grad = qd.Vector.zero(gs.qd_float, 2)
            if qd.abs(plane_normal[2]) > EPS * plane_normal.norm():
                height_grad = -plane_normal[:2] / plane_normal[2]
            height_origin = centroid[2] - height_grad[0] * centroid[0] - height_grad[1] * centroid[1]
            if qd.static(i_side == 1):
                slope += height_grad
                depth_origin += height_origin
            else:
                slope -= height_grad
                depth_origin -= height_origin

        # Clip the polygon of geom A by that of geom B (Sutherland-Hodgman), which keeps the orientation of the former,
        # then by the half-plane where the faces interpenetrate, the patch being the part of their overlap that the
        # depth bounds. A polygon of fewer than three points bounds no patch.
        n_verts_overlap = polygons_n_verts[0]
        for i_v in range(n_verts_overlap):
            overlap[i_v, :] = polygons[i_v, :2]
        n_verts_clip = polygons_n_verts[1]
        if n_verts_clip < 3:
            n_verts_overlap = 0
        # The overlap lies within the subject polygon, which clipping only cuts, and within the convex hull of the clip
        # polygon, which holds the intersection of the half-planes of its edges. It is thus empty when the depth, affine
        # in the plane, is negative at every corner of either polygon, which spares the clipping of the faces apart from
        # each other.
        is_pressed_subject = False
        for i_v in range(n_verts_overlap):
            if depth_origin + slope[0] * overlap[i_v, 0] + slope[1] * overlap[i_v, 1] >= 0.0:
                is_pressed_subject = True
        is_pressed_clip = False
        for i_v_ in range(n_verts_clip):
            if depth_origin + slope[0] * polygons[8 + i_v_, 0] + slope[1] * polygons[8 + i_v_, 1] >= 0.0:
                is_pressed_clip = True
        if not (is_pressed_subject and is_pressed_clip):
            n_verts_overlap = 0
            n_verts_clip = 0
        clip_area = gs.qd_float(0.0)
        for i_edge in range(n_verts_clip):
            i_edge_next = (i_edge + 1) % n_verts_clip
            clip_area += polygons[8 + i_edge, :2].cross(polygons[8 + i_edge_next, :2])
        orientation = 1.0 if clip_area >= 0.0 else -1.0
        overlap_out = qd.Matrix.zero(gs.qd_float, 17, 2)
        for i_edge in range(n_verts_clip + 1):
            # Each clip keeps the side where the affine function 'offset + inward_normal . p' is non-negative
            inward_normal = slope
            offset = depth_origin
            if i_edge < n_verts_clip:
                corner_x, corner_y = polygons[8 + i_edge, 0], polygons[8 + i_edge, 1]
                edge_x = polygons[8 + (i_edge + 1) % n_verts_clip, 0] - corner_x
                edge_y = polygons[8 + (i_edge + 1) % n_verts_clip, 1] - corner_y
                inward_normal = orientation * qd.Vector([-edge_y, edge_x])
                offset = -(inward_normal[0] * corner_x + inward_normal[1] * corner_y)
            n_verts_out = 0
            for i_v in range(n_verts_overlap):
                x1, y1 = overlap[i_v, 0], overlap[i_v, 1]
                x2, y2 = overlap[(i_v + 1) % n_verts_overlap, 0], overlap[(i_v + 1) % n_verts_overlap, 1]
                side_1 = offset + inward_normal[0] * x1 + inward_normal[1] * y1
                side_2 = offset + inward_normal[0] * x2 + inward_normal[1] * y2
                if side_1 >= 0.0 and n_verts_out < 17:
                    overlap_out[n_verts_out, 0], overlap_out[n_verts_out, 1] = x1, y1
                    n_verts_out += 1
                if side_1 * side_2 < 0.0 and n_verts_out < 17:
                    crossing_fraction = side_1 / (side_1 - side_2)
                    overlap_out[n_verts_out, 0] = x1 + crossing_fraction * (x2 - x1)
                    overlap_out[n_verts_out, 1] = y1 + crossing_fraction * (y2 - y1)
                    n_verts_out += 1
            for i_v in range(n_verts_out):
                overlap[i_v, :] = overlap_out[i_v, :]
            n_verts_overlap = n_verts_out

        # Where an edge of one polygon crosses a corner of the other, clipping places a point of each polygon at that
        # corner, and both points are merged into one corner in place
        n_verts_distinct = 0
        for i_v in range(n_verts_overlap):
            is_distinct = n_verts_distinct == 0
            if n_verts_distinct > 0:
                gap = overlap[i_v, :] - overlap[n_verts_distinct - 1, :]
                is_distinct = gap.norm_sqr() > coincidence_tol**2
            if is_distinct:
                if n_verts_distinct != i_v:
                    overlap[n_verts_distinct, :] = overlap[i_v, :]
                n_verts_distinct += 1
        if n_verts_distinct > 1:
            gap = overlap[n_verts_distinct - 1, :] - overlap[0, :]
            if gap.norm_sqr() <= coincidence_tol**2:
                n_verts_distinct -= 1
        n_verts_overlap = n_verts_distinct

    # An overlap spanning no area beyond the rounding of its corners, as that of an edge lying on a face, has no corner
    # to aim at, and its clipping keeps a number of corners that rounding decides
    overlap_area = gs.qd_float(0.0)
    overlap_perimeter = gs.qd_float(0.0)
    for i_v in range(n_verts_overlap):
        i_v_next = (i_v + 1) % n_verts_overlap
        vertex = overlap[i_v, :]
        vertex_next = overlap[i_v_next, :]
        overlap_area += 0.5 * vertex.cross(vertex_next)
        overlap_perimeter += (vertex_next - vertex).norm()
    is_overlap_degenerate = qd.abs(overlap_area) <= EPS * geom_pair_scale * overlap_perimeter

    orientation = 1.0 if overlap_area >= 0.0 else -1.0

    # Contact 0 lies at the origin of the overlap, which keeps it on top of the target corners
    i_v_origin = -1
    for i_v in range(n_verts_overlap):
        if overlap[i_v, :].norm_sqr() <= coincidence_tol**2:
            i_v_origin = i_v
    targets = func_max_area_corners(i_v_origin, n_verts_overlap, overlap, orientation, coincidence_tol)

    # Area divided by perimeter scales with the narrow width of a patch, protecting thin overlaps from merging
    overlap_merge_tol = collider_info.MC_TOLERANCE[None] * geom_pair_scale
    if not is_overlap_degenerate:
        overlap_merge_tol = qd.min(overlap_merge_tol, 0.005 * qd.abs(overlap_area) / overlap_perimeter)
    target_tol = qd.max(EPS * geom_pair_scale, overlap_merge_tol)
    # Unit axes keep the perturbation angle independent of the selected target corner
    for i_axis in qd.static(range(4)):
        axis = axes[i_axis, :]
        if not is_overlap_degenerate:
            axis = qd.Vector.zero(gs.qd_float, 3)
            i_v = targets[i_axis]
            if i_axis < n_verts_overlap:
                is_target_distinct = overlap[i_v, :].norm_sqr() > target_tol**2
                for j_axis in range(i_axis):
                    j_v = targets[j_axis]
                    axis_j = axes[j_axis, :]
                    gap = overlap[i_v, :] - overlap[j_v, :]
                    if axis_j.norm_sqr() > 0.0 and gap.norm_sqr() <= target_tol**2:
                        is_target_distinct = False
                if is_target_distinct:
                    i_v_prev = (i_v + n_verts_overlap - 1) % n_verts_overlap
                    i_v_next = (i_v + 1) % n_verts_overlap
                    x_v, y_v = overlap[i_v, 0], overlap[i_v, 1]
                    normal_prev = (
                        orientation * qd.Vector([y_v - overlap[i_v_prev, 1], overlap[i_v_prev, 0] - x_v])
                    ).normalized(EPS)
                    normal_next = (
                        orientation * qd.Vector([overlap[i_v_next, 1] - y_v, x_v - overlap[i_v_next, 0]])
                    ).normalized(EPS)
                    # Inward normals of both sides of the normal cone of the corner, which the outward normals of its
                    # two edges bound. The cone holds the gradient of the tilted depth 'slope + gain *
                    # deepening_direction' as long as the corner is the deepest point of the overlap. The smallest
                    # margin of the gradient is maximized: the corner that the depth leaves farthest behind gets the
                    # whole tilt, while flat faces deepen along the middle of the cone.
                    side_prev = (normal_next - normal_next.dot(normal_prev) * normal_prev).normalized(EPS)
                    side_next = (normal_prev - normal_prev.dot(normal_next) * normal_next).normalized(EPS)
                    gain = 2.0 * collider_info.MC_PERTURBATION[None]
                    margin_prev, margin_next = side_prev.dot(slope), side_next.dot(slope)
                    deepening_direction = side_prev
                    if margin_next + gain <= margin_prev + gain * side_prev.dot(side_next):
                        deepening_direction = side_next
                    elif margin_prev + gain > margin_next + gain * side_next.dot(side_prev):
                        # Both margins are equal along the deepening direction that maximizes them
                        side_delta = side_prev - side_next
                        side_delta_norm = side_delta.norm()
                        direction_along = side_delta / side_delta_norm
                        direction_across = qd.Vector([-direction_along[1], direction_along[0]])
                        if direction_across.dot(side_prev) < 0.0:
                            direction_across = -direction_across
                        ratio = (margin_next - margin_prev) / (gain * side_delta_norm)
                        deepening_direction = ratio * direction_along + qd.sqrt(qd.max(1.0 - ratio**2, 0.0)) * (
                            direction_across
                        )
                    axis = gu.qd_normalize(
                        normal.cross(deepening_direction[0] * axis_1 + deepening_direction[1] * axis_2), EPS
                    )
        for i in qd.static(range(3)):
            axes[i_axis, i] = axis[i]
    return axes, overlap_merge_tol


@qd.func
def func_half_space_contact(
    point_deepest: qd.types.vector(3),
    normal: qd.types.vector(3),
    plane_pos: qd.types.vector(3),
    geom_pair_scale: float,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
):
    """Detect the contact of a convex geom with a half-space from its deepest point along the half-space normal."""
    penetration = normal.dot(point_deepest - plane_pos)
    contact_pos = point_deepest - 0.5 * penetration * normal
    is_col = False
    if qd.static(rigid_config.enable_mujoco_compatibility):
        is_col = penetration > 0.0
    else:
        # A grazing pair's depth sits within rounding of zero, so a bare sign test accepts or rejects on rounding alone:
        # accept within a band of rounding width and clamp, so the contact carries zero force until pressed.
        is_col = penetration > -rigid_info.EPS[None] * geom_pair_scale
        penetration = qd.max(penetration, 0.0)
    return is_col, penetration, contact_pos


@qd.func
def func_analytic_contact(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Detect the contact of a pair of geoms in closed form, if the pair has a closed-form detection.

    The pairs of geoms 'i_ga' and 'i_gb', ordered by type, with a closed-form detection are capsule-capsule,
    sphere-sphere, sphere-capsule and sphere-box. The geom poses are passed in rather than read from the geom state, so
    that the multi-contact search can perturb them. Returns whether the pair has a closed-form detection, whether the
    geoms collide, and the normal, position and penetration of their contact.
    """
    # The callers branch on the returned flag rather than on a predicate evaluated ahead of this chain: a separate
    # predicate branch makes the GPU narrowphase kernels markedly slower.
    is_analytic = True
    is_col = False
    normal = qd.Vector.zero(gs.qd_float, 3)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    penetration = gs.qd_float(0.0)
    if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE:
        is_col, normal, contact_pos, penetration = capsule_contact.func_capsule_capsule_contact(
            i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, dyn_info, rigid_info
        )
    elif dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.SPHERE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.SPHERE:
        is_col, normal, contact_pos, penetration = capsule_contact.func_sphere_sphere_contact(
            i_ga, i_gb, pos_a, pos_b, dyn_info, rigid_info
        )
    elif dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.SPHERE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE:
        is_col, normal, contact_pos, penetration = capsule_contact.func_sphere_capsule_contact(
            i_ga, i_gb, pos_a, pos_b, quat_b, dyn_info, rigid_info
        )
    elif dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.SPHERE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX:
        is_col, normal, contact_pos, penetration = func_sphere_box_contact(
            i_ga, i_gb, pos_a, pos_b, quat_b, dyn_info, rigid_info
        )
    else:
        is_analytic = False
    return is_analytic, is_col, normal, contact_pos, penetration


@qd.func
def func_convex_convex_contact(
    i_ga: int,
    i_gb: int,
    i_b: int,
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    errno: qd.Tensor,
):
    if not (dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX):
        EPS = rigid_info.EPS[None]

        # Disabling multi-contact for pairs of decomposed geoms would speed up simulation but may cause physical
        # instabilities in the few cases where multiple contact points are actually needed. Increasing the tolerance
        # criteria to get rid of redundant contact points seems to be a better option.
        is_multi_contact = (
            rigid_config.enable_multi_contact
            and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.SPHERE
            and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.ELLIPSOID
            and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.SPHERE
            and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.ELLIPSOID
        )
        if qd.static(rigid_config.enable_mujoco_compatibility):
            # The reference engine resolves capsule-capsule pairs analytically with a single contact, outside the
            # generic convex pipeline that carries its perturbation-based multi-contact.
            is_multi_contact = is_multi_contact and not (
                dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE
            )

        geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
        mc_tol = func_compute_mc_tolerance(i_ga, i_gb, dyn_info, rigid_info, collider_info, rigid_config)
        normal_cos_tol = qd.cos(2.0 * collider_info.MC_PERTURBATION[None])
        diff_pos_tol = collider_info.DIFF_POS_TOLERANCE[None] * geom_pair_scale
        DIFF_NORMAL_TOLERANCE = collider_info.DIFF_NORMAL_TOLERANCE[None]

        # The unperturbed poses, from which each perturbation starts independently
        pos_a_unperturbed = dyn_state.geoms.pos[i_ga, i_b]
        quat_a_unperturbed = dyn_state.geoms.quat[i_ga, i_b]
        pos_b_unperturbed = dyn_state.geoms.pos[i_gb, i_b]
        quat_b_unperturbed = dyn_state.geoms.quat[i_gb, i_b]

        # The poses the detection runs on, perturbed after contact 0
        pos_a = pos_a_unperturbed
        quat_a = quat_a_unperturbed
        pos_b = pos_b_unperturbed
        quat_b = quat_b_unperturbed

        # Pre-allocate some buffers Note that the variables post-fixed with _0 are the values of these variables for
        # contact 0 (used for multi-contact).
        is_col_0 = False
        penetration_0 = gs.qd_float(0.0)
        normal_0 = qd.Vector.zero(gs.qd_float, 3)
        contact_pos_0 = qd.Vector.zero(gs.qd_float, 3)
        is_gjk_used_0 = False
        i_c0 = -1

        # Whether narrowphase detected a contact.
        is_col = False
        penetration = gs.qd_float(0.0)
        normal = qd.Vector.zero(gs.qd_float, 3)
        contact_pos = qd.Vector.zero(gs.qd_float, 3)

        n_contacts_kept = gs.qd_int(0)
        axis_1 = qd.Vector.zero(gs.qd_float, 3)
        axis_2 = qd.Vector.zero(gs.qd_float, 3)
        quat_rot = qd.Vector.zero(gs.qd_float, 4)
        overlap_axes = qd.Matrix.zero(gs.qd_float, 4, 3)
        # A zero axis skips the detection: see func_contact_overlap_axes
        has_target_corner = True

        i_pair = collider_info.geom_pair_idx[i_ga, i_gb]
        is_manifold_done = False
        for i_det in range(5):
            is_gjk_preferred = (
                collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.GJK
                or collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MJ_GJK
            )
            # Whether GJK ran, which the analytic detections and the plane bypass whatever the algorithm prefers
            is_gjk_used = False
            depth_bound = gs.qd_float(0.0)

            # Apply perturbations to thread-local state, starting from the unperturbed state
            if is_multi_contact and is_col_0:
                quat_rot, has_target_corner, pos_a, quat_a, pos_b, quat_b = func_perturb_geom_pair(
                    i_det,
                    axis_1,
                    axis_2,
                    overlap_axes,
                    contact_pos_0,
                    pos_a_unperturbed,
                    quat_a_unperturbed,
                    pos_b_unperturbed,
                    quat_b_unperturbed,
                    collider_info,
                    rigid_config,
                )

            # A detection left without corner to target runs nothing, and must not pass on the outcome of the last one
            is_col = False
            # Slot of the contact added by this detection, -1 if none
            i_c_added = -1
            # Whether the contact of a perturbed detection moved towards contact 0, and its pre-move point on geom B
            # (see func_recompute_perturbed_contact)
            is_moved = False
            surface_b = qd.Vector.zero(gs.qd_float, 3)
            penetration_added = gs.qd_float(0.0)
            is_detection_run = (is_multi_contact and is_col_0 and has_target_corner) or (i_det == 0)
            is_analytic = False
            if is_detection_run:
                is_analytic, is_col, normal, contact_pos, penetration = func_analytic_contact(
                    i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, dyn_info, rigid_info
                )
            if is_detection_run and not is_analytic:
                if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
                    plane_dir_local = qd.Vector(
                        [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]],
                        dt=gs.qd_float,
                    )
                    plane_dir = gu.qd_transform_by_quat(plane_dir_local, quat_a)
                    normal = -plane_dir.normalized()
                    v = mpr.func_support_driver(
                        i_gb,
                        i_b,
                        normal,
                        pos_b,
                        quat_b,
                        collider_state,
                        dyn_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                    is_col, penetration, contact_pos = func_half_space_contact(
                        v, normal, pos_a, geom_pair_scale, rigid_info, rigid_config
                    )
                else:
                    ### MPR, MJ_MPR
                    if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.MJ_MPR)):
                        # Try using MPR before anything else
                        is_mpr_updated = False
                        normal_ws = collider_state.contact_cache.normal[i_pair, i_b]
                        is_mpr_guess_direction_available = (qd.abs(normal_ws) > EPS).any()
                        for i_mpr in range(2):
                            if i_mpr == 1:
                                # Try without warm-start if no contact was detected using it. When penetration depth is
                                # very shallow, MPR may wrongly classify two geometries as not in contact while they
                                # actually are. This helps to improve contact persistence without increasing much the
                                # overall computational cost since the fallback should not be triggered very often.
                                if qd.static(not rigid_config.enable_mujoco_compatibility):
                                    if (i_det == 0) and not is_col and is_mpr_guess_direction_available:
                                        normal_ws = qd.Vector.zero(gs.qd_float, 3)
                                        is_mpr_guess_direction_available = False
                                        is_mpr_updated = False

                            if not is_mpr_updated:
                                is_col, normal, penetration, contact_pos = mpr.func_mpr_contact(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    normal_ws,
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
                                is_mpr_updated = True

                        if qd.static(collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR):
                            if is_col:
                                if i_det == 0:
                                    is_gjk_preferred, depth_bound = func_prefer_gjk_refinement(
                                        i_ga,
                                        i_gb,
                                        i_pair,
                                        i_b,
                                        i_b,
                                        mpr_state.portal_status[i_b],
                                        normal,
                                        penetration,
                                        pos_a,
                                        quat_a,
                                        pos_b,
                                        quat_b,
                                        geom_pair_scale,
                                        collider_state,
                                        mpr_state,
                                        dyn_info,
                                        rigid_info,
                                        mpr_info,
                                        support_field_info,
                                        rigid_config,
                                        collider_config,
                                    )
                                else:
                                    is_gjk_preferred = (
                                        mpr_state.portal_status[i_b] == PORTAL_STATUS.UNCONVERGED and 0.0 < penetration
                                    )

                    ### GJK, MJ_GJK
                    # TODO: Add support of smooth refinement to differentiable contact.
                    if qd.static(collider_config.ccd_algorithm != CCD_ALGORITHM_CODE.MJ_MPR):
                        if is_gjk_preferred:
                            if qd.static(rigid_config.requires_grad):
                                diff_gjk.func_gjk_contact(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    pos_a,
                                    quat_a,
                                    pos_b,
                                    quat_b,
                                    diff_pos_tol,
                                    DIFF_NORMAL_TOLERANCE,
                                    dyn_state,
                                    collider_state,
                                    gjk_state,
                                    diff_contact_input,
                                    dyn_info,
                                    rigid_info,
                                    collider_info,
                                    gjk_info,
                                    support_field_info,
                                    rigid_config,
                                    collider_config,
                                )
                            else:
                                gjk.func_gjk_contact(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    pos_a,
                                    quat_a,
                                    pos_b,
                                    quat_b,
                                    dyn_state,
                                    collider_state,
                                    gjk_state,
                                    dyn_info,
                                    rigid_info,
                                    gjk_info,
                                    support_field_info,
                                    rigid_config,
                                    collider_config,
                                    gjk_config,
                                )

                            is_gjk_used = True
                            is_col = gjk_state.is_col[i_b] == 1
                            penetration = gjk_state.penetration[i_b]
                            n_contacts = gjk_state.n_contacts[i_b]

                            if is_col:
                                if qd.static(rigid_config.requires_grad):
                                    for i_c in range(n_contacts):
                                        func_add_diff_contact_input(
                                            i_ga, i_gb, i_b, i_c, collider_state, gjk_state, collider_info
                                        )
                                        func_add_contact(
                                            i_ga,
                                            i_gb,
                                            i_b,
                                            i_pair,
                                            gjk_state.normal[i_c, i_b],
                                            gjk_state.contact_pos[i_c, i_b],
                                            gjk_state.diff_penetration[i_c, i_b],
                                            dyn_state,
                                            collider_state,
                                            dyn_info,
                                            rigid_info,
                                            collider_info,
                                            use_atomic=False,
                                            errno=errno,
                                        )
                                    break
                                else:
                                    contact_pos = gjk_state.contact_pos[0, i_b]
                                    normal = gjk_state.normal[0, i_b]
                                    if gjk_state.has_manifold[i_b] and i_det == 0:
                                        # The manifold of the contact patch replaces the perturbations, as on the split
                                        # path, which accepts it on the initial detection alone
                                        for i_c in range(n_contacts):
                                            # Ignore contact points if the number of contacts exceeds the limit.
                                            if i_c < collider_config.max_contacts_per_convex_pair:
                                                manifold_normal = gjk_state.normal[i_c, i_b]
                                                manifold_pos, manifold_penetration = func_apply_smooth_refinement(
                                                    i_ga,
                                                    i_gb,
                                                    manifold_normal,
                                                    penetration,
                                                    gjk_state.contact_pos[i_c, i_b],
                                                    pos_a,
                                                    quat_a,
                                                    pos_b,
                                                    quat_b,
                                                    dyn_info,
                                                    rigid_config,
                                                )
                                                func_add_contact(
                                                    i_ga,
                                                    i_gb,
                                                    i_b,
                                                    i_pair,
                                                    manifold_normal,
                                                    manifold_pos,
                                                    manifold_penetration,
                                                    dyn_state,
                                                    collider_state,
                                                    dyn_info,
                                                    rigid_info,
                                                    collider_info,
                                                    use_atomic=False,
                                                    errno=errno,
                                                )

                                        is_manifold_done = True

            # Refine the unperturbed (i_det == 0) contact here; perturbed contacts are refined inside
            # func_recompute_perturbed_contact after the perturbation is reverted, on the canonical (unperturbed) pose.
            if is_col and i_det == 0:
                contact_pos, penetration = func_apply_smooth_refinement(
                    i_ga,
                    i_gb,
                    normal,
                    penetration,
                    contact_pos,
                    pos_a,
                    quat_a,
                    pos_b,
                    quat_b,
                    dyn_info,
                    rigid_config,
                )

            if i_det == 0:
                is_col_0, normal_0, penetration_0, contact_pos_0 = is_col, normal, penetration, contact_pos
                is_gjk_used_0 = is_gjk_used
                if is_col_0:
                    # A manifold holds every contact of the pair, which contact 0 and the perturbations would repeat
                    if not is_manifold_done:
                        i_c_added = func_add_contact(
                            i_ga,
                            i_gb,
                            i_b,
                            i_pair,
                            normal_0,
                            contact_pos_0,
                            penetration_0,
                            dyn_state,
                            collider_state,
                            dyn_info,
                            rigid_info,
                            collider_info,
                            use_atomic=False,
                            errno=errno,
                        )
                        i_c0 = i_c_added
                        penetration_added = penetration_0
                        surface_b = contact_pos_0 + 0.5 * penetration_0 * normal_0
                        if is_multi_contact:
                            # Perturb both geoms about contact 0 around two orthogonal axes to find multiple contacts
                            axis_1, axis_2 = func_contact_orthogonals(
                                i_ga, i_gb, i_b, normal, dyn_state, dyn_info, rigid_info, rigid_config
                            )
                            if qd.static(not rigid_config.enable_mujoco_compatibility):
                                overlap_axes = qd.Matrix.rows([axis_1, -axis_1, axis_2, -axis_2])
                                if dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE:
                                    overlap_axes, overlap_merge_tol = func_contact_overlap_axes(
                                        i_ga,
                                        i_gb,
                                        i_b,
                                        normal,
                                        contact_pos,
                                        axis_1,
                                        axis_2,
                                        pos_a_unperturbed,
                                        quat_a_unperturbed,
                                        pos_b_unperturbed,
                                        quat_b_unperturbed,
                                        overlap_axes,
                                        collider_state,
                                        dyn_info,
                                        rigid_info,
                                        collider_info,
                                        support_field_info,
                                        rigid_config,
                                        collider_config,
                                        geom_pair_scale,
                                    )
                                    mc_tol = qd.min(mc_tol, overlap_merge_tol)
                            n_contacts_kept = 1

                    if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.GJK)):
                        collider_state.contact_cache.normal[i_pair, i_b] = normal
                        collider_state.contact_cache.depth_bound[i_pair, i_b] = (
                            depth_bound if (not is_gjk_used and penetration > 0.0) else penetration
                        )
                else:
                    # Clear the cached normal AND depth bound when not in contact, so a later re-contact is treated as
                    # cold (warm-start bound 0) instead of reading a stale bound across the gap.
                    collider_state.contact_cache.normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
                    collider_state.contact_cache.depth_bound[i_pair, i_b] = 0.0
            elif is_multi_contact and is_col:
                # For perturbed iterations (i_det > 0), recompute the contact from the deepest contact points
                # discovered by the perturbed detection, evaluated on the unperturbed geometries. This applies to all
                # collision methods when multi-contact is enabled, except mujoco compatible.
                normal_added, penetration_added, contact_pos_added = normal, penetration, contact_pos
                if qd.static(
                    collider_config.ccd_algorithm not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                ):
                    normal_added, penetration_added, contact_pos_added, is_moved, surface_b = (
                        func_recompute_perturbed_contact(
                            i_ga,
                            i_gb,
                            i_b,
                            normal,
                            penetration,
                            contact_pos,
                            normal_0,
                            contact_pos_0,
                            penetration_0,
                            quat_rot,
                            pos_a_unperturbed,
                            quat_a_unperturbed,
                            pos_b_unperturbed,
                            quat_b_unperturbed,
                            mpr_state,
                            gjk_state,
                            dyn_info,
                            rigid_info,
                            collider_info,
                            mpr_info,
                            gjk_info,
                            rigid_config,
                            geom_pair_scale,
                            collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR,
                            True,
                            is_gjk_used,
                            is_gjk_used_0,
                        )
                    )

                # For MuJoCo-compatible GJK, set penetration of perturbed contacts to equal the initial contact's
                # penetration, matching MuJoCo's behavior (engine_collision_convex.c:1010).
                if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)):
                    penetration_added = penetration_0
                    surface_b = contact_pos_added + 0.5 * penetration_added * normal_added

                # Discard repeated contact points, a contact at the same point on another patch being kept: see
                # _func_multicontact_accept
                is_contact_duplicate = False
                for i_c_ in range(n_contacts_kept):
                    if not is_contact_duplicate:
                        i_c = collider_state.n_contacts[i_b] - 1 - i_c_
                        contact_pos_kept = collider_state.contact_data.pos[i_c, i_b]
                        # See the merge distance and precision floor in _func_multicontact_accept
                        merge_tol = mc_tol
                        if qd.static(
                            collider_config.ccd_algorithm not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                        ):
                            merge_tol = qd.sqrt(EPS) * geom_pair_scale
                            merge_tol += EPS * (contact_pos_added.norm() + contact_pos_kept.norm())
                            merge_tol = qd.max(merge_tol, mc_tol)
                        if (contact_pos_added - contact_pos_kept).norm() < merge_tol:
                            is_contact_duplicate = True
                            if qd.static(
                                collider_config.ccd_algorithm
                                not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                            ):
                                normal_kept = collider_state.contact_data.normal[i_c, i_b]
                                is_contact_duplicate = normal_added.dot(normal_kept) >= normal_cos_tol

                if not is_contact_duplicate:
                    i_c_added = func_add_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        i_pair,
                        normal_added,
                        contact_pos_added,
                        penetration_added,
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        use_atomic=False,
                        errno=errno,
                    )
                    n_contacts_kept = n_contacts_kept + 1

            if qd.static(rigid_config.requires_grad):
                # The differentiable narrowphase replays the detection from the geom poses, and a perturbed one from
                # contact 0 of the pair, which needs the discrete choices of the forward pass (see
                # kernel_narrowphase_diff_convex_vs_convex)
                if is_analytic and i_c_added >= 0:
                    collider_state.diff_contact_input.geom_a_idx[i_c_added, i_b] = i_ga
                    collider_state.diff_contact_input.geom_b_idx[i_c_added, i_b] = i_gb
                    collider_state.diff_contact_input.ref_idx[i_c_added, i_b] = i_c0
                    collider_state.diff_contact_input.detection_idx[i_c_added, i_b] = i_det
                    collider_state.diff_contact_input.is_valid[i_c_added, i_b] = 1
                # A plane contact stores the pose-independent support core of geom B (sphere center, capsule endpoint or
                # mesh vertex) in its local frame. A contact moved towards contact 0 keeps the core of the point of
                # geom B it moved from and contact 0 as its reference so the reverse moves it again.
                if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE and i_c_added >= 0:
                    normal_plane, radius = diff_gjk.func_plane_contact_frame(i_b, i_ga, i_gb, dyn_state, dyn_info)
                    core_world = surface_b - radius * normal_plane
                    collider_state.diff_contact_input.geom_a_idx[i_c_added, i_b] = i_ga
                    collider_state.diff_contact_input.geom_b_idx[i_c_added, i_b] = i_gb
                    collider_state.diff_contact_input.core_local[i_c_added, i_b] = gu.qd_inv_transform_by_trans_quat(
                        core_world, pos_b_unperturbed, quat_b_unperturbed
                    )
                    # A moved contact reaches zero depth by interpolation, so the reverse needs its negative depth first
                    collider_state.diff_contact_input.has_zero_penetration[i_c_added, i_b] = (
                        penetration_added <= 0.0 and not is_moved
                    )
                    collider_state.diff_contact_input.ref_idx[i_c_added, i_b] = i_c0 if is_moved else i_c_added
                    collider_state.diff_contact_input.is_valid[i_c_added, i_b] = 1
            if is_manifold_done:
                break


@qd.func
def _func_multicontact_run_detection(
    i_ga: int,
    i_gb: int,
    i_wk: int,
    i_b: int,
    i_pair: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    geom_pair_scale: float,
    use_gjk: bool,
    is_initial_detection: bool,
):
    """Run one detection (capsule/plane/MPR/GJK) and return (is_col, normal, contact_pos, penetration, is_gjk_used).

    use_gjk selects GJK over MPR where both are compiled, is_initial_detection lets MPR retry without the cached
    normal. Both are runtime flags so the kernel inlines this pipeline once whatever the mix of its detections.
    """
    EPS = rigid_info.EPS[None]
    is_col = False
    penetration = gs.qd_float(0.0)
    normal = qd.Vector.zero(gs.qd_float, 3)
    contact_pos = qd.Vector.zero(gs.qd_float, 3)
    is_gjk_used = False

    is_analytic, is_col, normal, contact_pos, penetration = func_analytic_contact(
        i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, dyn_info, rigid_info
    )
    if not is_analytic:
        if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
            plane_dir_local = qd.Vector(
                [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]],
                dt=gs.qd_float,
            )
            plane_dir = gu.qd_transform_by_quat(plane_dir_local, quat_a)
            normal = -plane_dir.normalized()
            v = mpr.func_support_driver(
                i_gb,
                i_b,
                normal,
                pos_b,
                quat_b,
                collider_state,
                dyn_info,
                support_field_info,
                rigid_config,
                collider_config,
            )
            is_col, penetration, contact_pos = func_half_space_contact(
                v, normal, pos_a, geom_pair_scale, rigid_info, rigid_config
            )
        else:
            if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.MJ_MPR)):
                if not use_gjk:
                    is_mpr_updated = False
                    normal_ws = collider_state.contact_cache.normal[i_pair, i_b]
                    is_mpr_guess_direction_available = (qd.abs(normal_ws) > EPS).any()
                    for i_try in range(2):
                        if i_try == 1:
                            if qd.static(not rigid_config.enable_mujoco_compatibility):
                                if is_initial_detection and not is_col and is_mpr_guess_direction_available:
                                    normal_ws = qd.Vector.zero(gs.qd_float, 3)
                                    is_mpr_guess_direction_available = False
                                    is_mpr_updated = False

                        if not is_mpr_updated:
                            is_col, normal, penetration, contact_pos = mpr.func_mpr_contact(
                                i_ga,
                                i_gb,
                                i_wk,
                                normal_ws,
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
                            is_mpr_updated = True

            if qd.static(collider_config.ccd_algorithm != CCD_ALGORITHM_CODE.MJ_MPR and not rigid_config.requires_grad):
                if use_gjk:
                    gjk.func_gjk_contact(
                        i_ga,
                        i_gb,
                        i_wk,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        dyn_state,
                        collider_state,
                        gjk_state,
                        dyn_info,
                        rigid_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                        gjk_config,
                    )
                    is_col = gjk_state.is_col[i_wk] == 1
                    penetration = gjk_state.penetration[i_wk]
                    if is_col:
                        contact_pos = gjk_state.contact_pos[0, i_wk]
                        normal = gjk_state.normal[0, i_wk]
                    is_gjk_used = True

    return is_col, normal, contact_pos, penetration, is_gjk_used


@qd.func
def _func_multicontact_detect(
    i_wk: int,
    i_work: int,
    i_det_start: int,
    i_det_end: int,
    overlap_axes: qd.types.matrix(4, 3),
    overlap_merge_tol: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    errno: qd.Tensor,
):
    """Run a range of the detections of a queued pair and store each contact it finds.

    The call runs the detections [i_det_start, i_det_end) of the pair of multicontact queue entry i_work, with the
    Gilbert-Johnson-Keerthi (GJK) and Minkowski portal refinement (MPR) scratch of slot i_wk. Detection 0 takes
    contact 0 from slot 0 of the entry, or detects it with GJK when the contact 0 pass left it to GJK (see
    MULTICONTACT_ENTRY in constants.py). Detections 1 to 4 are the perturbed contacts, each tried again with GJK when
    its own gate fires, except under the pure GJK algorithm where every contact is detected with GJK. A range starting
    past 0 requires contact 0 in slot 0.

    Without the contact patch, detection i stores its contact in slot i of the entry (see NarrowphaseWorkQueue in
    collider/data.py) for _func_multicontact_gather. With the contact patch, the call takes the manifold GJK returns for
    contact 0 when there is one, which skips perturbation, accepts each contact as it comes and writes those of the
    pair itself once its last detection ran.
    """
    EPS = rigid_info.EPS[None]

    i_b = collider_state.work_queue.env_idx[i_work]
    i_ga = collider_state.work_queue.geom_a_idx[i_work]
    i_gb = collider_state.work_queue.geom_b_idx[i_work]
    i_pair = collider_state.work_queue.pair_idx[i_work]
    contact_0_status = collider_state.work_queue.contact_0_status[i_work]
    is_gjk_preferred_0 = contact_0_status == MULTICONTACT_ENTRY.GJK
    # Whether GJK detected contact 0, in an earlier stage (see MULTICONTACT_ENTRY) or in this one below
    is_gjk_used_0 = contact_0_status == MULTICONTACT_ENTRY.DETECTED

    pos_a_unperturbed = dyn_state.geoms.pos[i_ga, i_b]
    quat_a_unperturbed = dyn_state.geoms.quat[i_ga, i_b]
    pos_b_unperturbed = dyn_state.geoms.pos[i_gb, i_b]
    quat_b_unperturbed = dyn_state.geoms.quat[i_gb, i_b]

    is_multi_contact = (
        rigid_config.enable_multi_contact
        and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.SPHERE
        and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.ELLIPSOID
        and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.SPHERE
        and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.ELLIPSOID
    )
    if qd.static(rigid_config.enable_mujoco_compatibility):
        # Capsule-capsule exclusion under compatibility: see func_convex_convex_contact.
        is_multi_contact = is_multi_contact and not (
            dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE
        )

    geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
    tol = func_compute_mc_tolerance(i_ga, i_gb, dyn_info, rigid_info, collider_info, rigid_config)
    if overlap_merge_tol > 0.0:
        tol = qd.min(tol, overlap_merge_tol)
    normal_cos_tol = qd.cos(2.0 * collider_info.MC_PERTURBATION[None])

    normal_0 = collider_state.work_queue.contact_normal[i_work, 0]
    contact_pos_0 = collider_state.work_queue.contact_pos[i_work, 0]
    penetration_0 = collider_state.work_queue.contact_penetration[i_work, 0]
    has_contact_0 = contact_0_status == MULTICONTACT_ENTRY.SEED or contact_0_status == MULTICONTACT_ENTRY.DETECTED
    is_gjk_multi_done = False
    n_contacts_kept = gs.qd_int(0)
    N_LOCAL_CONTACTS = qd.static(collider_config.max_contacts_per_convex_pair if gjk_config.enable_contact_patch else 1)
    contacts_pos = qd.Matrix.zero(gs.qd_float, N_LOCAL_CONTACTS, 3)
    contacts_normal = qd.Matrix.zero(gs.qd_float, N_LOCAL_CONTACTS, 3)
    contacts_penetration = qd.Matrix.zero(gs.qd_float, N_LOCAL_CONTACTS, 1)

    # One runtime loop drives every detection of the call, so the detection pipeline is inlined once in the kernel
    axis_1 = qd.Vector.zero(gs.qd_float, 3)
    axis_2 = qd.Vector.zero(gs.qd_float, 3)
    is_axes_computed = False
    for i_det in range(i_det_start, i_det_end):
        # A zero axis skips the detection: see func_contact_overlap_axes
        has_target_corner = True
        is_initial_detection = i_det == 0
        is_active = is_gjk_preferred_0
        if not is_initial_detection:
            is_active = is_multi_contact and has_contact_0 and not is_gjk_multi_done
        slot_status = MULTICONTACT_SLOT.EMPTY
        slot_normal = qd.Vector.zero(gs.qd_float, 3)
        slot_pos = qd.Vector.zero(gs.qd_float, 3)
        slot_penetration = gs.qd_float(0.0)
        is_slot_written = False
        if is_initial_detection and not is_gjk_preferred_0:
            # Slot 0 holds contact 0, detected, refined and cached by the contact 0 pass or by GJK in the first stage
            if qd.static(gjk_config.enable_contact_patch):
                slot_status = MULTICONTACT_SLOT.BASE
                slot_normal = normal_0
                slot_pos = contact_pos_0
                slot_penetration = collider_state.work_queue.contact_penetration[i_work, 0]
            else:
                collider_state.work_queue.contact_status[i_work, 0] = MULTICONTACT_SLOT.BASE
                is_slot_written = True
        if is_active:
            if not is_initial_detection and not is_axes_computed:
                if qd.static(rigid_config.enable_mujoco_compatibility):
                    axis_1, axis_2 = func_contact_orthogonals(
                        i_ga, i_gb, i_b, normal_0, dyn_state, dyn_info, rigid_info, rigid_config
                    )
                is_axes_computed = True
            # Declared ahead of the branches that assign them, as quadrants scoping requires.
            quat_rot = qd.Vector.zero(gs.qd_float, 4)
            pos_a = pos_a_unperturbed
            quat_a = quat_a_unperturbed
            pos_b = pos_b_unperturbed
            quat_b = quat_b_unperturbed
            if not is_initial_detection:
                quat_rot, has_target_corner, pos_a, quat_a, pos_b, quat_b = func_perturb_geom_pair(
                    i_det,
                    axis_1,
                    axis_2,
                    overlap_axes,
                    contact_pos_0,
                    pos_a_unperturbed,
                    quat_a_unperturbed,
                    pos_b_unperturbed,
                    quat_b_unperturbed,
                    collider_info,
                    rigid_config,
                )

            # Perturbed contacts try MPR first under the MPR algorithm and fall back to GJK per contact. The pure GJK
            # algorithms detect every contact with GJK directly.
            is_gjk_requested = is_initial_detection
            if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.GJK, CCD_ALGORITHM_CODE.MJ_GJK)):
                is_gjk_requested = True
            is_col = False
            normal = qd.Vector.zero(gs.qd_float, 3)
            contact_pos = qd.Vector.zero(gs.qd_float, 3)
            penetration = gs.qd_float(0.0)
            is_gjk_used = False
            is_detected = not has_target_corner
            for i_try in range(2 if qd.static(collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR) else 1):
                if not is_detected:
                    is_col, normal, contact_pos, penetration, is_gjk_used = _func_multicontact_run_detection(
                        i_ga,
                        i_gb,
                        i_wk,
                        i_b,
                        i_pair,
                        pos_a,
                        quat_a,
                        pos_b,
                        quat_b,
                        dyn_state,
                        collider_state,
                        mpr_state,
                        gjk_state,
                        dyn_info,
                        rigid_info,
                        mpr_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                        gjk_config,
                        geom_pair_scale,
                        is_gjk_requested,
                        is_initial_detection,
                    )
                    is_detected = True
                    if qd.static(collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR):
                        # When the refinement is called for it applies to this perturbed contact only, rather than
                        # upgrading the whole pair, which keeps the MPR-first model.
                        if not is_initial_detection and is_col and not is_gjk_requested:
                            if mpr_state.portal_status[i_wk] == PORTAL_STATUS.UNCONVERGED and 0.0 < penetration:
                                is_gjk_requested = True
                                is_detected = False

            if is_initial_detection:
                if is_col:
                    # Only the contact patch returns a manifold, whose points are all accepted as they are and replace
                    # perturbation. GJK otherwise returns the single contact it found, and an analytic detection returns
                    # its contact directly.
                    if qd.static(
                        collider_config.ccd_algorithm != CCD_ALGORITHM_CODE.MJ_MPR and gjk_config.enable_contact_patch
                    ):
                        n_contacts_manifold = 0
                        if is_gjk_used and gjk_state.has_manifold[i_wk] == 1:
                            n_contacts_manifold = qd.min(
                                gjk_state.n_contacts[i_wk], collider_config.max_contacts_per_convex_pair
                            )
                            is_gjk_multi_done = True
                        for i_c in range(n_contacts_manifold):
                            manifold_normal = gjk_state.normal[i_c, i_wk]
                            manifold_pos, manifold_penetration = func_apply_smooth_refinement(
                                i_ga,
                                i_gb,
                                manifold_normal,
                                penetration,
                                gjk_state.contact_pos[i_c, i_wk],
                                pos_a_unperturbed,
                                quat_a_unperturbed,
                                pos_b_unperturbed,
                                quat_b_unperturbed,
                                dyn_info,
                                rigid_config,
                            )
                            for i in qd.static(range(3)):
                                contacts_pos[n_contacts_kept, i] = manifold_pos[i]
                                contacts_normal[n_contacts_kept, i] = manifold_normal[i]
                            contacts_penetration[n_contacts_kept, 0] = manifold_penetration
                            n_contacts_kept = n_contacts_kept + 1
                    contact_pos, penetration = func_apply_smooth_refinement(
                        i_ga,
                        i_gb,
                        normal,
                        penetration,
                        contact_pos,
                        pos_a_unperturbed,
                        quat_a_unperturbed,
                        pos_b_unperturbed,
                        quat_b_unperturbed,
                        dyn_info,
                        rigid_config,
                    )
                    if not is_gjk_multi_done:
                        normal_0 = normal
                        contact_pos_0 = contact_pos
                        penetration_0 = penetration
                        is_gjk_used_0 = is_gjk_used
                        slot_status = MULTICONTACT_SLOT.BASE
                        slot_normal = normal
                        slot_pos = contact_pos
                        slot_penetration = penetration
                    # The cache holds the refined depth, as on the monolithic path
                    collider_state.contact_cache.normal[i_pair, i_b] = normal
                    collider_state.contact_cache.depth_bound[i_pair, i_b] = penetration
                    has_contact_0 = True
                else:
                    collider_state.contact_cache.normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
                    collider_state.contact_cache.depth_bound[i_pair, i_b] = 0.0
            elif is_col:
                # The perturbed contact is refined inside func_recompute_perturbed_contact (after the perturbation is
                # reverted, on the canonical pose); no pre-reversal refinement is needed here.
                if qd.static(
                    collider_config.ccd_algorithm not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                ):
                    slot_normal, slot_penetration, slot_pos, _is_moved, _surface_b = func_recompute_perturbed_contact(
                        i_ga,
                        i_gb,
                        i_wk,
                        normal,
                        penetration,
                        contact_pos,
                        normal_0,
                        contact_pos_0,
                        penetration_0,
                        quat_rot,
                        pos_a_unperturbed,
                        quat_a_unperturbed,
                        pos_b_unperturbed,
                        quat_b_unperturbed,
                        mpr_state,
                        gjk_state,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        mpr_info,
                        gjk_info,
                        rigid_config,
                        geom_pair_scale,
                        collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR,
                        collider_config.ccd_algorithm != CCD_ALGORITHM_CODE.MJ_MPR,
                        is_gjk_used,
                        is_gjk_used_0,
                    )
                else:
                    slot_normal = normal
                    slot_pos = contact_pos
                    slot_penetration = penetration
                slot_status = MULTICONTACT_SLOT.PERTURBED

        if qd.static(gjk_config.enable_contact_patch):
            if slot_status != MULTICONTACT_SLOT.EMPTY:
                is_contact_kept, slot_penetration = _func_multicontact_accept(
                    n_contacts_kept,
                    slot_status,
                    slot_pos,
                    slot_normal,
                    slot_penetration,
                    tol,
                    normal_cos_tol,
                    contacts_pos,
                    contacts_normal,
                    contacts_penetration,
                    collider_config,
                    geom_pair_scale,
                    EPS,
                )
                if is_contact_kept:
                    for i in qd.static(range(3)):
                        contacts_pos[n_contacts_kept, i] = slot_pos[i]
                        contacts_normal[n_contacts_kept, i] = slot_normal[i]
                    contacts_penetration[n_contacts_kept, 0] = slot_penetration
                    n_contacts_kept = n_contacts_kept + 1
        elif not is_slot_written:
            # The MPR seed marks its slot above, and every other detection stores its outcome here, empty when it did
            # not run or found no contact
            collider_state.work_queue.contact_pos[i_work, i_det] = slot_pos
            collider_state.work_queue.contact_normal[i_work, i_det] = slot_normal
            collider_state.work_queue.contact_penetration[i_work, i_det] = slot_penetration
            collider_state.work_queue.contact_status[i_work, i_det] = slot_status

    # A contact 0 found with Gilbert-Johnson-Keerthi (GJK) is stored in slot 0 as the contact 0 pass stores the MPR
    # seed, for the stages that aim and perturb around it, unless nothing is left to detect for the pair
    is_detected_for_later = False
    if is_gjk_preferred_0:
        contact_0_status = MULTICONTACT_ENTRY.DONE
        if has_contact_0 and is_multi_contact and not is_gjk_multi_done:
            contact_0_status = MULTICONTACT_ENTRY.DETECTED if is_gjk_used_0 else MULTICONTACT_ENTRY.SEED
            is_detected_for_later = True
            # Without the contact patch, detection 0 stored its contact in slot 0 already
            if qd.static(gjk_config.enable_contact_patch):
                collider_state.work_queue.contact_pos[i_work, 0] = contact_pos_0
                collider_state.work_queue.contact_normal[i_work, 0] = normal_0
                collider_state.work_queue.contact_penetration[i_work, 0] = penetration_0
        collider_state.work_queue.contact_0_status[i_work] = contact_0_status

    if qd.static(gjk_config.enable_contact_patch):
        if not is_detected_for_later:
            _func_multicontact_write(
                i_b,
                i_ga,
                i_gb,
                i_pair,
                n_contacts_kept,
                contacts_pos,
                contacts_normal,
                contacts_penetration,
                dyn_state,
                collider_state,
                dyn_info,
                rigid_info,
                collider_info,
                errno,
            )


@qd.func
def _func_multicontact_accept(
    n_contacts_kept: int,
    status: int,
    contact_pos: qd.types.vector(3),
    normal: qd.types.vector(3),
    penetration: float,
    tol: float,
    normal_cos_tol: float,
    contacts_pos,
    contacts_normal,
    contacts_penetration,
    collider_config: qd.template(),
    geom_pair_scale: float,
    EPS: float,
):
    """Decide whether a contact found for a pair is kept, given the contacts of the pair kept so far.

    The first n_contacts_kept rows of contacts_pos, contacts_normal and contacts_penetration hold the contacts kept so
    far. A contact of status BASE (see MULTICONTACT_SLOT in constants.py) is kept as it is. A perturbed contact is kept
    unless it lies within the tolerance of a contact already kept whose normal agrees with its own, the cosine of their
    angle being at least normal_cos_tol. Returns whether the contact is kept and its penetration.

    A contact projected onto the patch of the initial contact carries the normal of the initial contact, and a contact
    left on its own patch carries the normal of a face of the Minkowski difference, or the normal of its detection
    when that face is degenerate, which the perturbation tilts by twice its angle at most. Contacts of one patch thus
    agree within twice the perturbation angle, while two patches meeting at one point keep a contact each. The
    MuJoCo-compatible algorithms compare positions alone, as MuJoCo does.
    """
    is_contact_duplicate = False
    if status != MULTICONTACT_SLOT.BASE:
        # Perturbed contacts carry the initial contact's penetration under compatibility: see the twin acceptance in
        # func_convex_convex_contact.
        if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)):
            penetration = contacts_penetration[0, 0]

        for i_c_ in range(n_contacts_kept):
            if not is_contact_duplicate:
                contact_pos_kept = qd.Vector(
                    [contacts_pos[i_c_, 0], contacts_pos[i_c_, 1], contacts_pos[i_c_, 2]], dt=gs.qd_float
                )
                merge_tol = tol
                if qd.static(
                    collider_config.ccd_algorithm not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                ):
                    # Surface reconstruction collapses edges below EPS * geom_pair_scale**2 in squared length.
                    # Keep that feature resolution and world-position rounding as a floor on the patch merge distance
                    merge_tol = qd.sqrt(EPS) * geom_pair_scale
                    merge_tol += EPS * (contact_pos.norm() + contact_pos_kept.norm())
                    merge_tol = qd.max(merge_tol, tol)
                if (contact_pos - contact_pos_kept).norm() < merge_tol:
                    is_contact_duplicate = True
                    if qd.static(
                        collider_config.ccd_algorithm not in (CCD_ALGORITHM_CODE.MJ_MPR, CCD_ALGORITHM_CODE.MJ_GJK)
                    ):
                        normal_kept = qd.Vector(
                            [contacts_normal[i_c_, 0], contacts_normal[i_c_, 1], contacts_normal[i_c_, 2]],
                            dt=gs.qd_float,
                        )
                        is_contact_duplicate = normal.dot(normal_kept) >= normal_cos_tol
    return not is_contact_duplicate, penetration


@qd.func
def _func_multicontact_write(
    i_b: int,
    i_ga: int,
    i_gb: int,
    i_pair: int,
    n_contacts_kept: int,
    contacts_pos,
    contacts_normal,
    contacts_penetration,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    errno: qd.Tensor,
):
    """Write the contacts kept for a pair contiguously via a single atomic reservation.

    The first n_contacts_kept rows of the local arrays hold the contacts, and the single reservation gives deterministic
    per-pair contact ordering. The contacts that no longer fit in the contact buffer are dropped and flag the overflow
    in errno.
    """
    if n_contacts_kept > 0:
        # Non-atomic pre-check to avoid reserving slots we cannot fill. A rare race between the read and the
        # atomic_add below may still overshoot; in that case we write only the contacts that fit and set errno.
        max_raw_contacts = collider_info.max_raw_contacts[None]
        if collider_state.n_contacts[i_b] + n_contacts_kept > max_raw_contacts:
            errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_RAW_CONTACTS
        else:
            i_c_start = qd.atomic_add(collider_state.n_contacts[i_b], n_contacts_kept)
            n_contacts_written = qd.math.clamp(max_raw_contacts - i_c_start, 0, n_contacts_kept)
            if n_contacts_written == 0:
                errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.OVERFLOW_RAW_CONTACTS
            for i_c_ in range(n_contacts_written):
                i_c = i_c_start + i_c_
                contact_pos = qd.Vector(
                    [contacts_pos[i_c_, 0], contacts_pos[i_c_, 1], contacts_pos[i_c_, 2]], dt=gs.qd_float
                )
                normal = qd.Vector(
                    [contacts_normal[i_c_, 0], contacts_normal[i_c_, 1], contacts_normal[i_c_, 2]], dt=gs.qd_float
                )
                func_set_contact(
                    i_ga,
                    i_gb,
                    i_b,
                    i_c,
                    i_pair,
                    normal,
                    contact_pos,
                    contacts_penetration[i_c_, 0],
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    errno,
                )


@qd.func
def _func_multicontact_gather(
    i_work: int,
    overlap_merge_tol: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    errno: qd.Tensor,
):
    """Accept the contacts found for a queued pair in slot order and write those it keeps.

    The slots of multicontact queue entry i_work (see NarrowphaseWorkQueue in collider/data.py) go through
    _func_multicontact_accept in order, and the contacts kept are written by _func_multicontact_write.
    """
    i_b = collider_state.work_queue.env_idx[i_work]
    i_ga = collider_state.work_queue.geom_a_idx[i_work]
    i_gb = collider_state.work_queue.geom_b_idx[i_work]
    i_pair = collider_state.work_queue.pair_idx[i_work]

    tol = func_compute_mc_tolerance(i_ga, i_gb, dyn_info, rigid_info, collider_info, rigid_config)
    if overlap_merge_tol > 0.0:
        tol = qd.min(tol, overlap_merge_tol)
    EPS = rigid_info.EPS[None]
    geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
    normal_cos_tol = qd.cos(2.0 * collider_info.MC_PERTURBATION[None])

    n_contacts_kept = gs.qd_int(0)
    contacts_pos = qd.Matrix.zero(gs.qd_float, collider_config.max_contacts_per_convex_pair, 3)
    contacts_normal = qd.Matrix.zero(gs.qd_float, collider_config.max_contacts_per_convex_pair, 3)
    contacts_penetration = qd.Matrix.zero(gs.qd_float, collider_config.max_contacts_per_convex_pair, 1)
    for i_det in range(collider_state.work_queue.contact_status.shape[1]):
        status = collider_state.work_queue.contact_status[i_work, i_det]
        if status != MULTICONTACT_SLOT.EMPTY:
            contact_pos = collider_state.work_queue.contact_pos[i_work, i_det]
            normal = collider_state.work_queue.contact_normal[i_work, i_det]
            is_contact_kept, penetration = _func_multicontact_accept(
                n_contacts_kept,
                status,
                contact_pos,
                normal,
                collider_state.work_queue.contact_penetration[i_work, i_det],
                tol,
                normal_cos_tol,
                contacts_pos,
                contacts_normal,
                contacts_penetration,
                collider_config,
                geom_pair_scale,
                EPS,
            )
            if is_contact_kept:
                for i in qd.static(range(3)):
                    contacts_pos[n_contacts_kept, i] = contact_pos[i]
                    contacts_normal[n_contacts_kept, i] = normal[i]
                contacts_penetration[n_contacts_kept, 0] = penetration
                n_contacts_kept = n_contacts_kept + 1

    _func_multicontact_write(
        i_b,
        i_ga,
        i_gb,
        i_pair,
        n_contacts_kept,
        contacts_pos,
        contacts_normal,
        contacts_penetration,
        dyn_state,
        collider_state,
        dyn_info,
        rigid_info,
        collider_info,
        errno,
    )


@qd.func
def func_narrowphase_multicontact(
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    errno: qd.Tensor,
):
    """Detect the perturbed contacts of every pair queued for the multi-contact pass.

    The pass runs each queued pair in three stages, the stages of a pair sharing a block whose barrier separates them,
    so that each stage reads every slot the previous one wrote: the first unit of the pair stores contact 0, detecting
    it with Gilbert-Johnson-Keerthi (GJK) when the contact 0 pass left it so, then aims the perturbed detections at
    the corners of the contact patch around it (see func_contact_overlap_axes), then every unit runs its share of the
    perturbed detections. While the workers outnumber the work units, a pair splits into one unit per perturbed
    detection, which read contact 0 and nothing of one another. A queue long enough to saturate the workers keeps one
    unit per pair, since the split then adds work without adding lanes, and so does the contact patch, which gathers
    the contacts of a pair in its unit. A block claims as many pairs at once as it has units, which keeps the units of
    a pair in the same block. Its first unit accepts the contacts after all detections finish. Axes and merge distances
    stay in shared memory until acceptance. Every stage has one call site so the detection and outline compile once.
    """
    N_PERTURBATIONS = qd.static(4)
    BLOCK_DIM = qd.static(32)
    n_workers = 0
    if qd.static(collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MJ_MPR):
        n_workers = mpr_state.portal_status.shape[0]
    else:
        n_workers = gjk_state.distance.shape[0]
    qd.loop_config(name="narrowphase_multicontact", block_dim=BLOCK_DIM)
    for i_wk in range(n_workers):
        tid = i_wk % BLOCK_DIM
        sh_work_start = qd.simt.block.SharedArray((1,), gs.qd_int)
        sh_aim_axes = qd.simt.block.SharedArray((BLOCK_DIM, 4, 3), gs.qd_float)
        sh_n_aims = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_int)
        sh_merge_tol = qd.simt.block.SharedArray((BLOCK_DIM,), gs.qd_float)
        n_works_batch = collider_state.work_queue.n_pairs_batch[0]
        n_units = 1
        if qd.static(not gjk_config.enable_contact_patch):
            if N_PERTURBATIONS * n_works_batch <= n_workers:
                n_units = N_PERTURBATIONS
        n_works_per_claim = BLOCK_DIM // n_units
        for i_claim in range(n_works_batch + 1):
            # A block takes its first works by its rank and the next ones from the shared counter, offset past the
            # works taken by rank, so that the blocks a short queue leaves idle exit without an atomic on the counter,
            # which every block of the launch would otherwise hit at once.
            i_work_start = (i_wk // BLOCK_DIM) * n_works_per_claim
            if i_claim > 0:
                if tid == 0:
                    n_claimed = qd.atomic_add(collider_state.work_queue.n_pairs_claimed_batch[0], n_works_per_claim)
                    n_blocks = (n_workers + BLOCK_DIM - 1) // BLOCK_DIM
                    sh_work_start[0] = n_blocks * n_works_per_claim + n_claimed
                qd.simt.block.sync()
                i_work_start = sh_work_start[0]
                qd.simt.block.sync()
            i_work = i_work_start + tid // n_units
            if i_work_start >= n_works_batch:
                break
            i_unit = tid % n_units
            if i_work < n_works_batch and i_unit == 0:
                sh_n_aims[tid // n_units] = N_PERTURBATIONS
                sh_merge_tol[tid // n_units] = 0.0
                if qd.static(not gjk_config.enable_contact_patch):
                    for i_det in range(1, N_PERTURBATIONS + 1):
                        collider_state.work_queue.contact_status[i_work, i_det] = MULTICONTACT_SLOT.EMPTY
            for i_stage in range(3):
                contact_0_status = MULTICONTACT_ENTRY.DONE
                if i_work < n_works_batch:
                    contact_0_status = collider_state.work_queue.contact_0_status[i_work]
                has_contact_0 = (
                    contact_0_status == MULTICONTACT_ENTRY.SEED or contact_0_status == MULTICONTACT_ENTRY.DETECTED
                )
                if i_stage == 1:
                    if qd.static(rigid_config.enable_multi_contact and not rigid_config.enable_mujoco_compatibility):
                        if i_unit == 0 and has_contact_0:
                            # Contact 0 is read from slot 0, where the contact 0 pass stores the Minkowski portal
                            # refinement (MPR) seed and the first stage stores a Gilbert-Johnson-Keerthi (GJK) contact
                            i_b = collider_state.work_queue.env_idx[i_work]
                            i_ga = collider_state.work_queue.geom_a_idx[i_work]
                            i_gb = collider_state.work_queue.geom_b_idx[i_work]
                            normal = collider_state.work_queue.contact_normal[i_work, 0]
                            contact_pos = collider_state.work_queue.contact_pos[i_work, 0]
                            geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
                            axis_1, axis_2 = func_contact_orthogonals(
                                i_ga, i_gb, i_b, normal, dyn_state, dyn_info, rigid_info, rigid_config
                            )
                            overlap_axes = qd.Matrix.rows([axis_1, -axis_1, axis_2, -axis_2])
                            if dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.PLANE:
                                overlap_axes, overlap_merge_tol = func_contact_overlap_axes(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    normal,
                                    contact_pos,
                                    axis_1,
                                    axis_2,
                                    dyn_state.geoms.pos[i_ga, i_b],
                                    dyn_state.geoms.quat[i_ga, i_b],
                                    dyn_state.geoms.pos[i_gb, i_b],
                                    dyn_state.geoms.quat[i_gb, i_b],
                                    overlap_axes,
                                    collider_state,
                                    dyn_info,
                                    rigid_info,
                                    collider_info,
                                    support_field_info,
                                    rigid_config,
                                    collider_config,
                                    geom_pair_scale,
                                )
                                sh_merge_tol[tid // n_units] = overlap_merge_tol
                            # Compact valid aims so inactive lanes can skip the detection call entirely
                            n_aims = 0
                            for i_aim in range(N_PERTURBATIONS):
                                axis = qd.Vector(
                                    [overlap_axes[i_aim, 0], overlap_axes[i_aim, 1], overlap_axes[i_aim, 2]]
                                )
                                if axis.norm_sqr() > 0.0:
                                    for i in qd.static(range(3)):
                                        sh_aim_axes[tid // n_units, n_aims, i] = axis[i]
                                    n_aims += 1
                            sh_n_aims[tid // n_units] = n_aims
                            for i_aim in range(n_aims, N_PERTURBATIONS):
                                for i in qd.static(range(3)):
                                    sh_aim_axes[tid // n_units, i_aim, i] = 0.0
                else:
                    # The first stage stores contact 0, which marks the slot of the MPR seed and detects the contact the
                    # GJK pairs left to it. The last one runs the perturbed detections of the unit, all of them on a
                    # single unit, and stores the empty slots of a pair left without any. The contact patch reads
                    # contact 0 back from slot 0 as its first contact, and gathers the contacts of a pair in its last
                    # stage unless the first one held them all.
                    i_det_start = 0
                    i_det_end = 0
                    if i_work < n_works_batch:
                        if i_stage == 0:
                            if i_unit == 0:
                                if qd.static(gjk_config.enable_contact_patch):
                                    if contact_0_status == MULTICONTACT_ENTRY.GJK:
                                        i_det_end = 1
                                else:
                                    i_det_end = 1
                        else:
                            if qd.static(gjk_config.enable_contact_patch):
                                if has_contact_0:
                                    i_det_end = N_PERTURBATIONS + 1
                            elif has_contact_0:
                                i_det_start = i_unit + 1
                                i_det_end = i_unit + 2 if n_units > 1 else N_PERTURBATIONS + 1
                    if i_stage == 2 and i_work < n_works_batch:
                        i_det_end = qd.min(i_det_end, sh_n_aims[tid // n_units] + 1)
                    if i_det_start < i_det_end:
                        overlap_merge_tol = gs.qd_float(0.0)
                        if i_stage == 2:
                            overlap_merge_tol = sh_merge_tol[tid // n_units]
                        overlap_axes = qd.Matrix.zero(gs.qd_float, 4, 3)
                        if qd.static(
                            rigid_config.enable_multi_contact and not rigid_config.enable_mujoco_compatibility
                        ):
                            if i_stage == 2 and has_contact_0:
                                for i_aim in qd.static(range(4)):
                                    for i in qd.static(range(3)):
                                        overlap_axes[i_aim, i] = sh_aim_axes[tid // n_units, i_aim, i]
                        _func_multicontact_detect(
                            i_wk,
                            i_work,
                            i_det_start,
                            i_det_end,
                            overlap_axes,
                            overlap_merge_tol,
                            dyn_state,
                            collider_state,
                            mpr_state,
                            gjk_state,
                            dyn_info,
                            rigid_info,
                            collider_info,
                            mpr_info,
                            gjk_info,
                            support_field_info,
                            rigid_config,
                            collider_config,
                            gjk_config,
                            errno,
                        )
                # The slots live in device memory, which the block barrier of the Standard Portable Intermediate
                # Representation (SPIR-V) backends leaves unordered. Skip when each thread owns its pair exclusively.
                if n_units > 1:
                    qd.simt.grid.mem_fence()
                    qd.simt.block.sync()

            if qd.static(not gjk_config.enable_contact_patch):
                if i_work < n_works_batch and i_unit == 0:
                    _func_multicontact_gather(
                        i_work,
                        sh_merge_tol[tid // n_units],
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        rigid_config,
                        collider_config,
                        errno,
                    )


@qd.func
def _func_enqueue_for_multicontact(
    i_b: int,
    i_ga: int,
    i_gb: int,
    i_pair: int,
    contact_pos_0: qd.types.vector(3),
    normal_0: qd.types.vector(3),
    penetration_0: float,
    collider_state: ColliderState,
    prefer_gjk: bool,
):
    i_work = qd.atomic_add(collider_state.work_queue.n_pairs_batch[0], 1)
    collider_state.work_queue.env_idx[i_work] = i_b
    collider_state.work_queue.geom_a_idx[i_work] = i_ga
    collider_state.work_queue.geom_b_idx[i_work] = i_gb
    collider_state.work_queue.pair_idx[i_work] = i_pair
    collider_state.work_queue.contact_pos[i_work, 0] = contact_pos_0
    collider_state.work_queue.contact_normal[i_work, 0] = normal_0
    collider_state.work_queue.contact_penetration[i_work, 0] = penetration_0
    collider_state.work_queue.contact_0_status[i_work] = (
        MULTICONTACT_ENTRY.GJK if prefer_gjk else MULTICONTACT_ENTRY.SEED
    )


@qd.func
def func_narrowphase_contact_0(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    n_envs = collider_state.n_broad_pairs.shape[0]
    n_splits = (collider_config.n_gpu_cores + n_envs - 1) // n_envs
    max_broad_pairs = collider_state.broad_pairs_idx.shape[0]

    # The queue the loop below fills is emptied first. The top-level loops of a kernel run in order, so the reset
    # costs no launch of its own
    for _ in range(1):
        collider_state.work_queue.n_pairs_batch[0] = 0
        collider_state.work_queue.n_pairs_claimed_batch[0] = 0

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_split, i_b in qd.ndrange(n_splits, n_envs, axes=qd.static(eoa(collider_state.broad_pairs_idx))):
        i_wk = i_split * n_envs + i_b
        n_pairs = qd.min(collider_state.n_broad_pairs[i_b], max_broad_pairs)
        if qd.static(is_masked):
            if not envs_mask[i_b]:
                n_pairs = 0
        i_pair_start = i_split * n_pairs // n_splits
        i_pair_end = (i_split + 1) * n_pairs // n_splits

        for j_pair_ in range(max_broad_pairs):
            i_pair_ = i_pair_start + j_pair_
            if i_pair_ >= i_pair_end:
                break

            i_ga = collider_state.broad_pairs_idx[i_pair_, i_b][0]
            i_gb = collider_state.broad_pairs_idx[i_pair_, i_b][1]

            if not (
                dyn_info.geoms.is_convex[i_ga]
                and dyn_info.geoms.is_convex[i_gb]
                and not dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.TERRAIN
                and not (
                    qd.static(rigid_config.box_box_detection)
                    and dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.BOX
                    and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX
                )
            ):
                continue

            if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX:
                continue

            EPS = rigid_info.EPS[None]

            is_multi_contact = (
                rigid_config.enable_multi_contact
                and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.SPHERE
                and dyn_info.geoms.type[i_ga] != gs.GEOM_TYPE.ELLIPSOID
                and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.SPHERE
                and dyn_info.geoms.type[i_gb] != gs.GEOM_TYPE.ELLIPSOID
            )

            geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)

            pos_a = dyn_state.geoms.pos[i_ga, i_b]
            quat_a = dyn_state.geoms.quat[i_ga, i_b]
            pos_b = dyn_state.geoms.pos[i_gb, i_b]
            quat_b = dyn_state.geoms.quat[i_gb, i_b]

            is_col = False
            penetration = gs.qd_float(0.0)
            depth_bound = gs.qd_float(0.0)
            normal = qd.Vector.zero(gs.qd_float, 3)
            contact_pos = qd.Vector.zero(gs.qd_float, 3)
            is_gjk_preferred = (
                collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.GJK
                or collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MJ_GJK
            )

            i_pair = collider_info.geom_pair_idx[i_ga, i_gb]

            is_analytic, is_col, normal, contact_pos, penetration = func_analytic_contact(
                i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, dyn_info, rigid_info
            )
            if not is_analytic:
                if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
                    plane_dir_local = qd.Vector(
                        [dyn_info.geoms.data[i_ga][0], dyn_info.geoms.data[i_ga][1], dyn_info.geoms.data[i_ga][2]],
                        dt=gs.qd_float,
                    )
                    plane_dir = gu.qd_transform_by_quat(plane_dir_local, quat_a)
                    normal = -plane_dir.normalized()
                    v = mpr.func_support_driver(
                        i_gb,
                        i_b,
                        normal,
                        pos_b,
                        quat_b,
                        collider_state,
                        dyn_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                    )
                    is_col, penetration, contact_pos = func_half_space_contact(
                        v, normal, pos_a, geom_pair_scale, rigid_info, rigid_config
                    )
                else:
                    if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.GJK, CCD_ALGORITHM_CODE.MJ_GJK)):
                        gjk.func_clear_cache(i_wk, gjk_state)
                        distance = gjk.func_gjk(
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
                            shrink_sphere=False,
                        )
                        is_col = distance < gjk_info.COLLISION_EPS[None]
                        if distance >= 0.5 * gjk_info.FLOAT_MAX[None]:
                            # func_gjk (fp32 on GPU) can spuriously separate a pair that was genuinely in contact
                            # last step. Trust temporal coherence: if the multicontact pass cached a contact normal for
                            # this pair, re-enqueue so the robust pass re-decides, instead of dropping it on a marginal
                            # frame.
                            normal_ws = collider_state.contact_cache.normal[i_pair, i_b]
                            is_col = normal_ws.dot(normal_ws) > 0.0

                    if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.MJ_MPR)):
                        is_mpr_updated = False
                        normal_ws = collider_state.contact_cache.normal[i_pair, i_b]
                        is_mpr_guess_direction_available = (qd.abs(normal_ws) > EPS).any()
                        for i_try in range(2):
                            if i_try == 1:
                                if qd.static(not rigid_config.enable_mujoco_compatibility):
                                    if not is_col and is_mpr_guess_direction_available:
                                        normal_ws = qd.Vector.zero(gs.qd_float, 3)
                                        is_mpr_guess_direction_available = False
                                        is_mpr_updated = False

                            if not is_mpr_updated:
                                is_col, normal, penetration, contact_pos = mpr.func_mpr_contact(
                                    i_ga,
                                    i_gb,
                                    i_wk,
                                    normal_ws,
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
                                is_mpr_updated = True

                        if qd.static(collider_config.ccd_algorithm == CCD_ALGORITHM_CODE.MPR):
                            if is_col:
                                is_gjk_preferred, depth_bound = func_prefer_gjk_refinement(
                                    i_ga,
                                    i_gb,
                                    i_pair,
                                    i_b,
                                    i_wk,
                                    mpr_state.portal_status[i_wk],
                                    normal,
                                    penetration,
                                    pos_a,
                                    quat_a,
                                    pos_b,
                                    quat_b,
                                    geom_pair_scale,
                                    collider_state,
                                    mpr_state,
                                    dyn_info,
                                    rigid_info,
                                    mpr_info,
                                    support_field_info,
                                    rigid_config,
                                    collider_config,
                                )

            if is_col:
                # Refine the contact position before enqueueing or storing it. The downstream multicontact functions
                # store this as the initial contact (index 0 of contacts_pos) without re-refining, so refinement
                # must happen here to stay consistent with the monolithic path's consolidated refinement at the start
                # of each i_det iteration.
                contact_pos, penetration = func_apply_smooth_refinement(
                    i_ga,
                    i_gb,
                    normal,
                    penetration,
                    contact_pos,
                    dyn_state.geoms.pos[i_ga, i_b],
                    dyn_state.geoms.quat[i_ga, i_b],
                    dyn_state.geoms.pos[i_gb, i_b],
                    dyn_state.geoms.quat[i_gb, i_b],
                    dyn_info,
                    rigid_config,
                )
                # The cache holds the certified lateral bound for MPR, or the refined depth otherwise
                if qd.static(collider_config.ccd_algorithm in (CCD_ALGORITHM_CODE.MPR, CCD_ALGORITHM_CODE.GJK)):
                    collider_state.contact_cache.normal[i_pair, i_b] = normal
                    collider_state.contact_cache.depth_bound[i_pair, i_b] = (
                        depth_bound if (not is_gjk_preferred and penetration > 0.0) else penetration
                    )
                if is_multi_contact or is_gjk_preferred:
                    # Enqueue for the multicontact pass, which writes all contacts (including contact 0) contiguously
                    # via a single atomic reservation. The flag is_gjk_preferred selects GJK for contact 0. Under the
                    # MPR algorithm, perturbed contacts try MPR first and fall back to GJK per contact. It is never set
                    # for the MJ_MPR algorithm (no GJK), so an MJ_MPR pair without multi-contact always takes the fast
                    # path below.
                    _func_enqueue_for_multicontact(
                        i_b, i_ga, i_gb, i_pair, contact_pos, normal, penetration, collider_state, is_gjk_preferred
                    )
                else:
                    func_add_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        i_pair,
                        normal,
                        contact_pos,
                        penetration,
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        use_atomic=True,
                        errno=errno,
                    )
            elif not is_col:
                collider_state.contact_cache.normal[i_pair, i_b] = qd.Vector.zero(gs.qd_float, 3)
                collider_state.contact_cache.depth_bound[i_pair, i_b] = 0.0


@qd.func
def func_narrowphase_convex_vs_convex(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    gjk_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    B = collider_state.active_links_idx.shape[1]

    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        n_pairs = qd.min(collider_state.n_broad_pairs[i_b], collider_state.broad_pairs_idx.shape[0])
        if qd.static(is_masked):
            if not envs_mask[i_b]:
                n_pairs = 0
        for i_pair_ in range(n_pairs):
            i_ga = collider_state.broad_pairs_idx[i_pair_, i_b][0]
            i_gb = collider_state.broad_pairs_idx[i_pair_, i_b][1]

            if (
                dyn_info.geoms.is_convex[i_ga]
                and dyn_info.geoms.is_convex[i_gb]
                and not dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.TERRAIN
                and not (
                    rigid_config.box_box_detection
                    and dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.BOX
                    and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX
                )
            ):
                if not (
                    dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX
                ):
                    func_convex_convex_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        dyn_state,
                        collider_state,
                        mpr_state,
                        gjk_state,
                        diff_contact_input,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        mpr_info,
                        gjk_info,
                        support_field_info,
                        rigid_config,
                        collider_config,
                        gjk_config,
                        errno,
                    )


@qd.kernel(fastcache=True)
def kernel_narrowphase_diff_convex_vs_convex(
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    gjk_state: GJKState,
    diff_contact_input: DiffContactInput,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    gjk_info: GJKInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    errno: qd.Tensor,
):
    # The reverse is the only launch of this kernel, and it costs a thread of the grid whether it holds a contact or
    # not, so the lanes of an env stride over its contacts rather than over the capacity of the contact buffer
    N_LANES = qd.static(32)

    # Compute reference contacts
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b, i_lane in qd.ndrange(collider_state.active_links_idx.shape[1], N_LANES):
        for i_chunk_ in range((collider_state.n_contacts[i_b] + N_LANES - 1) // N_LANES):
            i_c = i_chunk_ * N_LANES + i_lane
            if i_c < collider_state.n_contacts[i_b]:
                i_c0 = collider_state.diff_contact_input.ref_idx[i_c, i_b]
                is_ref = i_c == i_c0
                i_ga = collider_state.diff_contact_input.geom_a_idx[i_c, i_b]
                i_gb = collider_state.diff_contact_input.geom_b_idx[i_c, i_b]

                if is_ref:
                    penetration_ref = -1.0
                    contact_pos = gs.qd_vec3(0.0, 0.0, 0.0)
                    contact_normal = gs.qd_vec3(0.0, 0.0, 0.0)
                    penetration = gs.qd_float(0.0)
                    weight = gs.qd_float(0.0)
                    # The analytic pairs rerun the detection of the forward pass on the current geom poses, so that the
                    # gradient differentiates the very contact it produced. The smooth refinement the forward pass
                    # applies next leaves it unchanged (see func_apply_smooth_refinement).
                    if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
                        contact_pos, contact_normal, penetration, weight = diff_gjk.func_differentiable_plane_contact(
                            i_ga, i_gb, i_b, i_c, dyn_state, diff_contact_input, dyn_info
                        )
                    else:
                        is_analytic, _, contact_normal, contact_pos, penetration = func_analytic_contact(
                            i_ga,
                            i_gb,
                            dyn_state.geoms.pos[i_ga, i_b],
                            dyn_state.geoms.quat[i_ga, i_b],
                            dyn_state.geoms.pos[i_gb, i_b],
                            dyn_state.geoms.quat[i_gb, i_b],
                            dyn_info,
                            rigid_info,
                        )
                        weight = 1.0
                        if not is_analytic:
                            contact_pos, contact_normal, penetration, weight = diff_gjk.func_differentiable_contact(
                                i_ga, i_gb, i_b, i_c, penetration_ref, dyn_state, diff_contact_input, collider_info
                            )
                    collider_state.diff_contact_input.penetration_ref[i_c, i_b] = penetration

                    func_set_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        i_c,
                        collider_state.contact_data.pair_idx[i_c, i_b],
                        contact_normal,
                        contact_pos,
                        penetration * weight,
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        errno,
                    )

    # The reverse of a perturbed contact runs before the reference it depends on. Skip a leading reference in
    # each lane so that a lane with only that contact needs no autodiff stack for the perturbed detection.
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b, i_lane in qd.ndrange(collider_state.active_links_idx.shape[1], N_LANES):
        n_contacts = collider_state.n_contacts[i_b]
        n_chunks = (n_contacts + N_LANES - 1) // N_LANES
        i_chunk_start = n_chunks
        if i_lane < n_contacts:
            i_chunk_start = 1 if collider_state.diff_contact_input.ref_idx[i_lane, i_b] == i_lane else 0
        for i_chunk_ in range(i_chunk_start, n_chunks):
            i_c = i_chunk_ * N_LANES + i_lane
            if i_c < n_contacts:
                i_c0 = collider_state.diff_contact_input.ref_idx[i_c, i_b]
                is_ref = i_c == i_c0
                i_ga = collider_state.diff_contact_input.geom_a_idx[i_c, i_b]
                i_gb = collider_state.diff_contact_input.geom_b_idx[i_c, i_b]

                if not is_ref:
                    contact_pos = gs.qd_vec3(0.0, 0.0, 0.0)
                    contact_normal = gs.qd_vec3(0.0, 0.0, 0.0)
                    penetration = gs.qd_float(0.0)
                    weight = gs.qd_float(0.0)
                    if (
                        dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.CAPSULE
                        and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.CAPSULE
                    ):
                        # The perturbed detection of func_convex_convex_contact that found the contact runs again on
                        # the current geom poses. Contact 0 of the pair is read back from the contact data that the
                        # reference loop above writes, so that the gradient also reaches the poses through it. The
                        # overlap axes of a capsule are the default ones (see func_contact_overlap_axes), and MuJoCo
                        # compatibility disables multi-contact between capsules (see func_convex_convex_contact).
                        pos_a = dyn_state.geoms.pos[i_ga, i_b]
                        quat_a = dyn_state.geoms.quat[i_ga, i_b]
                        pos_b = dyn_state.geoms.pos[i_gb, i_b]
                        quat_b = dyn_state.geoms.quat[i_gb, i_b]
                        normal_0 = collider_state.contact_data.normal[i_c0, i_b]
                        contact_pos_0 = collider_state.contact_data.pos[i_c0, i_b]
                        penetration_0 = collider_state.contact_data.penetration[i_c0, i_b]
                        i_det = collider_state.diff_contact_input.detection_idx[i_c, i_b]

                        axis_1, axis_2 = func_contact_orthogonals(
                            i_ga, i_gb, i_b, normal_0, dyn_state, dyn_info, rigid_info, rigid_config
                        )
                        overlap_axes = qd.Matrix.rows([axis_1, -axis_1, axis_2, -axis_2])
                        quat_rot, _, pos_a_perturbed, quat_a_perturbed, pos_b_perturbed, quat_b_perturbed = (
                            func_perturb_geom_pair(
                                i_det,
                                axis_1,
                                axis_2,
                                overlap_axes,
                                contact_pos_0,
                                pos_a,
                                quat_a,
                                pos_b,
                                quat_b,
                                collider_info,
                                rigid_config,
                            )
                        )
                        _, normal_perturbed, contact_pos_perturbed, penetration_perturbed = (
                            capsule_contact.func_capsule_capsule_contact(
                                i_ga,
                                i_gb,
                                pos_a_perturbed,
                                quat_a_perturbed,
                                pos_b_perturbed,
                                quat_b_perturbed,
                                dyn_info,
                                rigid_info,
                            )
                        )
                        geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
                        contact_normal, penetration, contact_pos, _is_moved, _surface_b = (
                            func_recompute_perturbed_contact(
                                i_ga,
                                i_gb,
                                i_b,
                                normal_perturbed,
                                penetration_perturbed,
                                contact_pos_perturbed,
                                normal_0,
                                contact_pos_0,
                                penetration_0,
                                quat_rot,
                                pos_a,
                                quat_a,
                                pos_b,
                                quat_b,
                                mpr_state,
                                gjk_state,
                                dyn_info,
                                rigid_info,
                                collider_info,
                                mpr_info,
                                gjk_info,
                                rigid_config,
                                geom_pair_scale,
                                allow_mpr=True,
                                allow_gjk=False,
                                is_gjk_used=False,
                                is_gjk_used_0=False,
                            )
                        )
                        weight = 1.0
                    elif dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
                        # Only a plane contact moved towards contact 0 has ref_idx != i_c (unmoved plane contacts are
                        # handled in the reference loop above). It moves from the point of geom B where its depth is
                        # measured towards contact 0, to where the interpolated depth vanishes, as
                        # func_recompute_perturbed_contact does. Contact 0 is read back from contact_data written above.
                        contact_pos, contact_normal, penetration, weight = diff_gjk.func_differentiable_plane_contact(
                            i_ga, i_gb, i_b, i_c, dyn_state, diff_contact_input, dyn_info
                        )
                        contact_pos_0 = collider_state.contact_data.pos[i_c0, i_b]
                        penetration_0 = collider_state.contact_data.penetration[i_c0, i_b]
                        contact_pos += penetration / (penetration - penetration_0) * (contact_pos_0 - contact_pos)
                        penetration = 0.0
                    else:
                        penetration_ref = collider_state.diff_contact_input.penetration_ref[i_c0, i_b]
                        contact_pos, contact_normal, penetration, weight = diff_gjk.func_differentiable_contact(
                            i_ga, i_gb, i_b, i_c, penetration_ref, dyn_state, diff_contact_input, collider_info
                        )

                    func_set_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        i_c,
                        collider_state.contact_data.pair_idx[i_c, i_b],
                        contact_normal,
                        contact_pos,
                        penetration * weight,
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        errno,
                    )


@qd.func
def _func_transform_by_quat_fast_grad_quat(
    v: qd.types.vector(3),
    quat: qd.types.vector(4),
    g_out: qd.types.vector(3),
) -> qd.types.vector(4):
    """Adjoint of gu.qd_transform_by_quat_fast(v, quat) with respect to quat (no |q|^2 normalization)."""
    q_w, q_x, q_y, q_z = quat
    u = gs.qd_vec3(q_x, q_y, q_z)
    t = gs.qd_float(2.0) * u.cross(v)
    g_t = q_w * g_out + g_out.cross(u)
    g_qw = t.dot(g_out)
    g_u = t.cross(g_out) + gs.qd_float(2.0) * v.cross(g_t)
    return qd.Vector([g_qw, g_u[0], g_u[1], g_u[2]], dt=gs.qd_float)


@qd.func
def _func_quat_to_R_grad_quat(
    quat: qd.types.vector(4),
    eps: float,
    g_R: qd.types.matrix(3, 3),
) -> qd.types.vector(4):
    """Adjoint of gu.qd_quat_to_R(quat, eps) with respect to quat."""
    g_quat = qd.Vector.zero(gs.qd_float, 4)
    d = quat.norm_sqr()
    if d > eps:
        s = gs.qd_float(2.0) / d
        w, x, y, z = quat
        xs, ys, zs = x * s, y * s, z * s

        g_xx = -(g_R[1, 1] + g_R[2, 2])
        g_yy = -(g_R[0, 0] + g_R[2, 2])
        g_zz = -(g_R[0, 0] + g_R[1, 1])
        g_xy = g_R[0, 1] + g_R[1, 0]
        g_xz = g_R[0, 2] + g_R[2, 0]
        g_yz = g_R[1, 2] + g_R[2, 1]
        g_wx = g_R[2, 1] - g_R[1, 2]
        g_wy = g_R[0, 2] - g_R[2, 0]
        g_wz = g_R[1, 0] - g_R[0, 1]

        g_w = g_wx * xs + g_wy * ys + g_wz * zs
        g_x = g_xx * xs + g_xy * ys + g_xz * zs
        g_y = g_yy * ys + g_yz * zs
        g_z = g_zz * zs

        g_xs = g_wx * w + g_xx * x
        g_ys = g_wy * w + g_xy * x + g_yy * y
        g_zs = g_wz * w + g_xz * x + g_yz * y + g_zz * z

        g_x = g_x + g_xs * s
        g_y = g_y + g_ys * s
        g_z = g_z + g_zs * s
        g_s = g_xs * x + g_ys * y + g_zs * z

        g_d = -g_s * (s / d)
        g_quat = qd.Vector([g_w, g_x, g_y, g_z], dt=gs.qd_float) + (gs.qd_float(2.0) * g_d) * quat
    return g_quat


@qd.func
def _func_orthogonals_grad(
    a: qd.types.vector(3),
    g_c: qd.types.vector(3),
    g_b: qd.types.vector(3),
) -> qd.types.vector(3):
    """Adjoint of gu.qd_orthogonals(a) returning (c, b) = (b x a, normalize(b_raw(a)))."""
    b_raw = gs.qd_vec3(0.0, 0.0, 0.0)
    is_y_small = qd.abs(a[1]) < gs.qd_float(0.5)
    if is_y_small:
        b_raw = gs.qd_vec3(-a[0] * a[1], gs.qd_float(1.0) - a[1] ** 2, -a[2] * a[1])
    else:
        b_raw = gs.qd_vec3(-a[0] * a[2], -a[1] * a[2], gs.qd_float(1.0) - a[2] ** 2)
    b_norm = b_raw.norm()
    b = b_raw / b_norm

    g_b_tot = g_b + a.cross(g_c)
    g_a = g_c.cross(b)
    g_b_raw = (g_b_tot - b * b.dot(g_b_tot)) / b_norm

    if is_y_small:
        g_a[0] = g_a[0] - g_b_raw[0] * a[1]
        g_a[1] = g_a[1] - g_b_raw[0] * a[0] - gs.qd_float(2.0) * g_b_raw[1] * a[1] - g_b_raw[2] * a[2]
        g_a[2] = g_a[2] - g_b_raw[2] * a[1]
    else:
        g_a[0] = g_a[0] - g_b_raw[0] * a[2]
        g_a[1] = g_a[1] - g_b_raw[1] * a[2]
        g_a[2] = g_a[2] - g_b_raw[0] * a[0] - g_b_raw[1] * a[1] - gs.qd_float(2.0) * g_b_raw[2] * a[2]
    return g_a


@qd.func
def _func_rotate_frame_bw(
    pos: qd.types.vector(3),
    quat: qd.types.vector(4),
    contact_pos: qd.types.vector(3),
    quat_rot: qd.types.vector(4),
    g_pos_out: qd.types.vector(3),
    g_quat_out: qd.types.vector(4),
):
    """Adjoint of contact.func_rotate_frame(pos, quat, contact_pos, quat_rot)."""
    arm = contact_pos - pos
    g_pos_inv = gu.qd_inv_transform_by_quat(g_pos_out, quat_rot)
    g_pos = g_pos_inv
    g_contact_pos = g_pos_out - g_pos_inv
    g_quat_rot = gu.qd_transform_by_quat_grad_quat(arm, quat_rot, -g_pos_out)

    vec_q = gu.qd_quat_mul(quat_rot, quat)
    vec_q_norm = vec_q.norm()
    quat_rotated = vec_q / vec_q_norm
    g_vec_q = (g_quat_out - quat_rotated * quat_rotated.dot(g_quat_out)) / vec_q_norm
    g_quat_rot = g_quat_rot + gu.qd_quat_mul_grad_lhs(quat_rot, quat, g_vec_q)
    g_quat = gu.qd_quat_mul_grad_rhs(quat_rot, quat, g_vec_q)

    return g_pos, g_quat, g_contact_pos, g_quat_rot


@qd.func
def _func_closest_points_on_segments_bw(
    seg_a_p1: qd.types.vector(3),
    seg_a_p2: qd.types.vector(3),
    seg_b_p1: qd.types.vector(3),
    seg_b_p2: qd.types.vector(3),
    eps: float,
    g_closest_a: qd.types.vector(3),
    g_closest_b: qd.types.vector(3),
):
    """Adjoint of utils.func_closest_points_on_segments with respect to all four endpoints."""
    d_a = seg_a_p2 - seg_a_p1
    d_b = seg_b_p2 - seg_b_p1
    r = seg_a_p1 - seg_b_p1

    a = d_a.dot(d_a)
    e = d_a.dot(d_b)
    b = d_b.dot(d_b)
    c = d_a.dot(r)
    f = d_b.dot(r)

    denom = a * b - e * e
    eps_sqr = eps * eps
    is_a_valid = a > eps_sqr * (a + b)
    is_b_valid = b > eps_sqr * (a + b)

    s = gs.qd_float(0.5)
    t = gs.qd_float(0.5)
    is_parallel = denom <= eps * a * b

    # Forward values needed for reverse
    s_b_1 = gs.qd_float(0.0)
    s_b_2 = gs.qd_float(0.0)
    s_min = gs.qd_float(0.0)
    s_max = gs.qd_float(0.0)
    s_mode = gs.qd_int(0)  # 0: midpoint, 1: s_low, 2: s_high
    s0_raw = gs.qd_float(0.0)
    s0 = gs.qd_float(0.0)
    t_raw = gs.qd_float(0.0)
    s_raw = gs.qd_float(0.0)

    if is_parallel:
        if is_a_valid:
            s_b_1 = -c / a
            s_b_2 = (e - c) / a
            s_min = qd.min(s_b_1, s_b_2)
            s_max = qd.max(s_b_1, s_b_2)
            s_low = qd.math.clamp(s_min, gs.qd_float(0.0), gs.qd_float(1.0))
            s_high = qd.math.clamp(s_max, gs.qd_float(0.0), gs.qd_float(1.0))
            s_ends = qd.Vector([s_low, s_high], dt=gs.qd_float)
            dist_sqr_ends = qd.Vector.zero(gs.qd_float, 2)
            for i_end in qd.static(range(2)):
                t_end = gs.qd_float(0.5)
                if is_b_valid:
                    t_end = qd.math.clamp((e * s_ends[i_end] + f) / b, gs.qd_float(0.0), gs.qd_float(1.0))
                dist_sqr_ends[i_end] = (r + s_ends[i_end] * d_a - t_end * d_b).norm_sqr()
            coords_max_sqr = qd.max(
                qd.max(seg_a_p1.norm_sqr(), seg_a_p2.norm_sqr()),
                qd.max(seg_b_p1.norm_sqr(), seg_b_p2.norm_sqr()),
            )
            dist_max_sqr = qd.max(dist_sqr_ends[0], dist_sqr_ends[1])
            dist_sqr_diff = dist_sqr_ends[0] - dist_sqr_ends[1]
            eps_coords_sqr = eps_sqr * coords_max_sqr
            dist_sqr_tol_sqr = gs.qd_float(64.0) * eps_coords_sqr * (dist_max_sqr + eps_coords_sqr)
            s = gs.qd_float(0.5) * (s_low + s_high)
            s_mode = 0
            if dist_sqr_diff * dist_sqr_diff > dist_sqr_tol_sqr:
                if dist_sqr_diff < gs.qd_float(0.0):
                    s = s_low
                    s_mode = 1
                else:
                    s = s_high
                    s_mode = 2
        if is_b_valid:
            t_raw = (e * s + f) / b
            t = qd.math.clamp(t_raw, gs.qd_float(0.0), gs.qd_float(1.0))
    else:
        s0_raw = (e * f - b * c) / denom
        s0 = qd.math.clamp(s0_raw, gs.qd_float(0.0), gs.qd_float(1.0))
        t_raw = (e * s0 + f) / b
        t = qd.math.clamp(t_raw, gs.qd_float(0.0), gs.qd_float(1.0))
        s_raw = (e * t - c) / a
        s = qd.math.clamp(s_raw, gs.qd_float(0.0), gs.qd_float(1.0))

    # Reverse of seg_a_closest = seg_a_p1 + s * d_a, seg_b_closest = seg_b_p1 + t * d_b
    g_p1_a = g_closest_a
    g_p1_b = g_closest_b
    g_d_a = s * g_closest_a
    g_d_b = t * g_closest_b
    g_s = g_closest_a.dot(d_a)
    g_t = g_closest_b.dot(d_b)

    g_a = gs.qd_float(0.0)
    g_b = gs.qd_float(0.0)
    g_e = gs.qd_float(0.0)
    g_c = gs.qd_float(0.0)
    g_f = gs.qd_float(0.0)

    if is_parallel:
        if is_b_valid and t_raw > gs.qd_float(0.0) and t_raw < gs.qd_float(1.0):
            inv_b = gs.qd_float(1.0) / b
            g_e = g_e + g_t * s * inv_b
            g_s = g_s + g_t * e * inv_b
            g_f = g_f + g_t * inv_b
            g_b = g_b - g_t * t_raw * inv_b
        if is_a_valid:
            g_s_low = gs.qd_float(0.0)
            g_s_high = gs.qd_float(0.0)
            if s_mode == 0:
                g_s_low = gs.qd_float(0.5) * g_s
                g_s_high = gs.qd_float(0.5) * g_s
            elif s_mode == 1:
                g_s_low = g_s
            else:
                g_s_high = g_s
            g_s_min = g_s_low if (s_min > gs.qd_float(0.0) and s_min < gs.qd_float(1.0)) else gs.qd_float(0.0)
            g_s_max = g_s_high if (s_max > gs.qd_float(0.0) and s_max < gs.qd_float(1.0)) else gs.qd_float(0.0)
            g_sb1 = g_s_min if s_b_1 <= s_b_2 else g_s_max
            g_sb2 = g_s_max if s_b_1 <= s_b_2 else g_s_min
            inv_a = gs.qd_float(1.0) / a
            g_c = g_c - (g_sb1 + g_sb2) * inv_a
            g_e = g_e + g_sb2 * inv_a
            g_a = g_a - (g_sb1 * s_b_1 + g_sb2 * s_b_2) * inv_a
    else:
        if s_raw > gs.qd_float(0.0) and s_raw < gs.qd_float(1.0):
            inv_a = gs.qd_float(1.0) / a
            g_e = g_e + g_s * t * inv_a
            g_t = g_t + g_s * e * inv_a
            g_c = g_c - g_s * inv_a
            g_a = g_a - g_s * s_raw * inv_a
        g_s0 = gs.qd_float(0.0)
        if t_raw > gs.qd_float(0.0) and t_raw < gs.qd_float(1.0):
            inv_b = gs.qd_float(1.0) / b
            g_e = g_e + g_t * s0 * inv_b
            g_s0 = g_t * e * inv_b
            g_f = g_f + g_t * inv_b
            g_b = g_b - g_t * t_raw * inv_b
        if s0_raw > gs.qd_float(0.0) and s0_raw < gs.qd_float(1.0):
            inv_d = gs.qd_float(1.0) / denom
            g_num = g_s0 * inv_d
            g_denom = -g_s0 * s0_raw * inv_d
            g_e = g_e + g_num * f - gs.qd_float(2.0) * e * g_denom
            g_f = g_f + g_num * e
            g_b = g_b - g_num * c + a * g_denom
            g_c = g_c - g_num * b
            g_a = g_a + b * g_denom

    g_d_a = g_d_a + gs.qd_float(2.0) * g_a * d_a + g_e * d_b + g_c * r
    g_d_b = g_d_b + gs.qd_float(2.0) * g_b * d_b + g_e * d_a + g_f * r
    g_r = g_c * d_a + g_f * d_b

    g_p1_a = g_p1_a - g_d_a + g_r
    g_p2_a = g_d_a
    g_p1_b = g_p1_b - g_d_b - g_r
    g_p2_b = g_d_b

    return g_p1_a, g_p2_a, g_p1_b, g_p2_b


@qd.func
def _func_sphere_sphere_contact_bw(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    g_norm: qd.types.vector(3),
    g_pos: qd.types.vector(3),
    g_pen: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Adjoint of capsule_contact.func_sphere_sphere_contact."""
    EPS = rigid_info.EPS[None]
    radius_a = dyn_info.geoms.data[i_ga][0]
    radius_b = dyn_info.geoms.data[i_gb][0]

    diff = pos_a - pos_b
    dist_sq = diff.dot(diff)
    combined_radius = radius_a + radius_b

    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    if dist_sq < combined_radius * combined_radius:
        dist = qd.sqrt(dist_sq) if dist_sq > gs.qd_float(0.0) else gs.qd_float(0.0)
        normal_unit = gs.qd_vec3(1.0, 0.0, 0.0)
        if dist > EPS:
            normal_unit = diff / dist
        pen = combined_radius - dist

        g_pos_a = g_pos
        g_pen_tot = g_pen + gs.qd_float(0.5) * g_pos.dot(normal_unit)
        g_n = g_norm - (radius_a - gs.qd_float(0.5) * pen) * g_pos
        g_dist = -g_pen_tot

        g_diff = gs.qd_vec3(0.0, 0.0, 0.0)
        if dist > EPS:
            inv_dist = gs.qd_float(1.0) / dist
            g_diff = g_diff + g_n * inv_dist
            g_dist = g_dist - g_n.dot(normal_unit) * inv_dist
        if dist_sq > gs.qd_float(0.0):
            g_diff = g_diff + g_dist * (diff / dist)

        g_pos_a = g_pos_a + g_diff
        g_pos_b = -g_diff

    return g_pos_a, g_pos_b


@qd.func
def _func_sphere_capsule_contact_bw(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    g_norm: qd.types.vector(3),
    g_pos: qd.types.vector(3),
    g_pen: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Adjoint of capsule_contact.func_sphere_capsule_contact."""
    EPS = rigid_info.EPS[None]
    sphere_radius = dyn_info.geoms.data[i_ga][0]
    capsule_radius = dyn_info.geoms.data[i_gb][0]
    capsule_half_length = gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][1]

    local_z = gs.qd_vec3(0.0, 0.0, 1.0)
    capsule_axis = gu.qd_transform_by_quat_fast(local_z, quat_b)
    v1_b = pos_b - capsule_half_length * capsule_axis
    v2_b = pos_b + capsule_half_length * capsule_axis
    segment_vec = v2_b - v1_b
    segment_length_sq = segment_vec.dot(segment_vec)

    t_raw = gs.qd_float(0.5)
    t = gs.qd_float(0.5)
    if segment_length_sq > EPS:
        t_raw = (pos_a - v1_b).dot(segment_vec) / segment_length_sq
        t = qd.math.clamp(t_raw, gs.qd_float(0.0), gs.qd_float(1.0))

    closest_point = v1_b + t * segment_vec
    diff = pos_a - closest_point
    dist_sq = diff.dot(diff)
    combined_radius = sphere_radius + capsule_radius

    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_b = qd.Vector.zero(gs.qd_float, 4)

    if dist_sq < combined_radius * combined_radius:
        dist = qd.sqrt(dist_sq) if dist_sq > gs.qd_float(0.0) else gs.qd_float(0.0)
        normal_unit = gs.qd_vec3(1.0, 0.0, 0.0)
        if dist > EPS:
            normal_unit = diff / dist
        elif qd.abs(capsule_axis[0]) < gs.qd_float(0.9):
            normal_unit = gu.qd_i_cross_vec(capsule_axis)
        else:
            normal_unit = gu.qd_j_cross_vec(capsule_axis)
        pen = combined_radius - dist

        g_pos_a = g_pos
        g_pen_tot = g_pen + gs.qd_float(0.5) * g_pos.dot(normal_unit)
        g_n = g_norm - (sphere_radius - gs.qd_float(0.5) * pen) * g_pos
        g_dist = -g_pen_tot

        g_diff = gs.qd_vec3(0.0, 0.0, 0.0)
        g_capsule_axis = gs.qd_vec3(0.0, 0.0, 0.0)
        if dist > EPS:
            inv_dist = gs.qd_float(1.0) / dist
            g_diff = g_diff + g_n * inv_dist
            g_dist = g_dist - g_n.dot(normal_unit) * inv_dist
        elif qd.abs(capsule_axis[0]) < gs.qd_float(0.9):
            g_capsule_axis = g_capsule_axis + gs.qd_vec3(0.0, g_n[2], -g_n[1])
        else:
            g_capsule_axis = g_capsule_axis + gs.qd_vec3(-g_n[2], 0.0, g_n[0])

        if dist_sq > gs.qd_float(0.0):
            g_diff = g_diff + g_dist * (diff / dist)

        g_pos_a = g_pos_a + g_diff
        g_closest = -g_diff

        g_v1_b = g_closest
        g_seg = t * g_closest
        g_t = g_closest.dot(segment_vec)

        if segment_length_sq > EPS and t_raw > gs.qd_float(0.0) and t_raw < gs.qd_float(1.0):
            inv_len_sq = gs.qd_float(1.0) / segment_length_sq
            rel = pos_a - v1_b
            g_rel = (g_t * inv_len_sq) * segment_vec
            g_pos_a = g_pos_a + g_rel
            g_v1_b = g_v1_b - g_rel
            g_seg = g_seg + (g_t * inv_len_sq) * (rel - gs.qd_float(2.0) * t_raw * segment_vec)

        g_v2_b = g_seg
        g_v1_b = g_v1_b - g_seg

        g_pos_b = g_v1_b + g_v2_b
        g_capsule_axis = g_capsule_axis + capsule_half_length * (g_v2_b - g_v1_b)
        g_quat_b = _func_transform_by_quat_fast_grad_quat(local_z, quat_b, g_capsule_axis)

    return g_pos_a, g_pos_b, g_quat_b


@qd.func
def _func_sphere_box_contact_bw(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    g_norm: qd.types.vector(3),
    g_pos: qd.types.vector(3),
    g_pen: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Adjoint of box_contact.func_sphere_box_contact."""
    EPS = rigid_info.EPS[None]
    sphere_radius = dyn_info.geoms.data[i_ga][0]
    box_half_size = gs.qd_vec3(
        gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][0],
        gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][1],
        gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][2],
    )

    rel = pos_a - pos_b
    quat_b_inv = gu.qd_inv_quat(quat_b)
    center_local = gu.qd_transform_by_quat(rel, quat_b_inv)
    point_local = gs.qd_vec3(
        qd.math.clamp(center_local[0], -box_half_size[0], box_half_size[0]),
        qd.math.clamp(center_local[1], -box_half_size[1], box_half_size[1]),
        qd.math.clamp(center_local[2], -box_half_size[2], box_half_size[2]),
    )
    diff_local = center_local - point_local
    dist_sq = diff_local.dot(diff_local)

    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_b = qd.Vector.zero(gs.qd_float, 4)

    if dist_sq < sphere_radius * sphere_radius:
        normal_local = gs.qd_vec3(1.0, 0.0, 0.0)
        pen = gs.qd_float(0.0)
        dist = gs.qd_float(0.0)
        i_min = gs.qd_int(0)
        if dist_sq > EPS:
            dist = qd.sqrt(dist_sq)
            normal_local = diff_local / dist
            pen = sphere_radius - dist
        else:
            gaps = box_half_size - qd.abs(center_local)
            sign_x = gs.qd_float(1.0) if center_local[0] >= gs.qd_float(0.0) else gs.qd_float(-1.0)
            sign_y = gs.qd_float(1.0) if center_local[1] >= gs.qd_float(0.0) else gs.qd_float(-1.0)
            sign_z = gs.qd_float(1.0) if center_local[2] >= gs.qd_float(0.0) else gs.qd_float(-1.0)
            normal_local = gs.qd_vec3(sign_x, 0.0, 0.0)
            gap_min = gaps[0]
            i_min = 0
            if gaps[1] < gap_min:
                gap_min = gaps[1]
                normal_local = gs.qd_vec3(0.0, sign_y, 0.0)
                i_min = 1
            if gaps[2] < gap_min:
                gap_min = gaps[2]
                normal_local = gs.qd_vec3(0.0, 0.0, sign_z)
                i_min = 2
            pen = sphere_radius + gap_min

        normal_unit = gu.qd_transform_by_quat(normal_local, quat_b)

        g_pos_a = g_pos
        g_pen_tot = g_pen + gs.qd_float(0.5) * g_pos.dot(normal_unit)
        g_n_unit = g_norm - (sphere_radius - gs.qd_float(0.5) * pen) * g_pos

        g_n_local = gu.qd_inv_transform_by_quat(g_n_unit, quat_b)
        g_quat_b = gu.qd_transform_by_quat_grad_quat(normal_local, quat_b, g_n_unit)

        g_center_local = gs.qd_vec3(0.0, 0.0, 0.0)
        if dist_sq > EPS:
            inv_dist = gs.qd_float(1.0) / dist
            g_dist = -g_pen_tot - g_n_local.dot(normal_local) * inv_dist
            g_diff_local = g_n_local * inv_dist + g_dist * normal_local
            for k in qd.static(range(3)):
                if center_local[k] < -box_half_size[k] or center_local[k] > box_half_size[k]:
                    g_center_local[k] = g_diff_local[k]
        else:
            for k in qd.static(range(3)):
                if k == i_min:
                    if center_local[k] > gs.qd_float(0.0):
                        g_center_local[k] = -g_pen_tot
                    elif center_local[k] < gs.qd_float(0.0):
                        g_center_local[k] = g_pen_tot

        g_rel = gu.qd_transform_by_quat(g_center_local, quat_b)
        g_pos_a = g_pos_a + g_rel
        g_pos_b = -g_rel
        g_qb_inv = gu.qd_transform_by_quat_grad_quat(rel, quat_b_inv, g_center_local)
        g_quat_b = g_quat_b + qd.Vector([g_qb_inv[0], -g_qb_inv[1], -g_qb_inv[2], -g_qb_inv[3]], dt=gs.qd_float)

    return g_pos_a, g_pos_b, g_quat_b


@qd.func
def _func_capsule_capsule_contact_bw(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    g_norm: qd.types.vector(3),
    g_pos: qd.types.vector(3),
    g_pen: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Adjoint of capsule_contact.func_capsule_capsule_contact."""
    EPS = rigid_info.EPS[None]
    radius_a = dyn_info.geoms.data[i_ga][0]
    half_length_a = gs.qd_float(0.5) * dyn_info.geoms.data[i_ga][1]
    radius_b = dyn_info.geoms.data[i_gb][0]
    half_length_b = gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][1]

    local_z = gs.qd_vec3(0.0, 0.0, 1.0)
    axis_a_unit = gu.qd_transform_by_quat_fast(local_z, quat_a)
    axis_b_unit = gu.qd_transform_by_quat_fast(local_z, quat_b)

    v1_a = pos_a - half_length_a * axis_a_unit
    v2_a = pos_a + half_length_a * axis_a_unit
    v1_b = pos_b - half_length_b * axis_b_unit
    v2_b = pos_b + half_length_b * axis_b_unit

    closest_a, closest_b = func_closest_points_on_segments(v1_a, v2_a, v1_b, v2_b, EPS)
    diff = closest_a - closest_b
    dist_sq = diff.dot(diff)
    combined_radius = radius_a + radius_b

    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_a = qd.Vector.zero(gs.qd_float, 4)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_b = qd.Vector.zero(gs.qd_float, 4)

    if dist_sq < combined_radius * combined_radius:
        dist = qd.sqrt(dist_sq) if dist_sq > gs.qd_float(0.0) else gs.qd_float(0.0)
        normal_unit = gs.qd_vec3(1.0, 0.0, 0.0)
        normal_dir = axis_a_unit.cross(axis_b_unit)
        normal_dir_len_sq = normal_dir.norm_sqr()
        if dist > EPS:
            normal_unit = diff / dist
        elif normal_dir_len_sq > EPS:
            normal_unit = normal_dir / qd.sqrt(normal_dir_len_sq)
        elif qd.abs(axis_a_unit[0]) < gs.qd_float(0.9):
            normal_unit = gu.qd_i_cross_vec(axis_a_unit)
        else:
            normal_unit = gu.qd_j_cross_vec(axis_a_unit)
        pen = combined_radius - dist

        g_closest_a = g_pos
        g_closest_b = gs.qd_vec3(0.0, 0.0, 0.0)
        g_pen_tot = g_pen + gs.qd_float(0.5) * g_pos.dot(normal_unit)
        g_n = g_norm - (radius_a - gs.qd_float(0.5) * pen) * g_pos
        g_dist = -g_pen_tot

        g_diff = gs.qd_vec3(0.0, 0.0, 0.0)
        g_axis_a = gs.qd_vec3(0.0, 0.0, 0.0)
        g_axis_b = gs.qd_vec3(0.0, 0.0, 0.0)
        if dist > EPS:
            inv_dist = gs.qd_float(1.0) / dist
            g_diff = g_diff + g_n * inv_dist
            g_dist = g_dist - g_n.dot(normal_unit) * inv_dist
        elif normal_dir_len_sq > EPS:
            nd_norm = qd.sqrt(normal_dir_len_sq)
            g_nd = (g_n - normal_unit * g_n.dot(normal_unit)) / nd_norm
            g_axis_a = g_axis_a + axis_b_unit.cross(g_nd)
            g_axis_b = g_axis_b + g_nd.cross(axis_a_unit)
        elif qd.abs(axis_a_unit[0]) < gs.qd_float(0.9):
            g_axis_a = g_axis_a + gs.qd_vec3(0.0, g_n[2], -g_n[1])
        else:
            g_axis_a = g_axis_a + gs.qd_vec3(-g_n[2], 0.0, g_n[0])

        if dist_sq > gs.qd_float(0.0):
            g_diff = g_diff + g_dist * (diff / dist)

        g_closest_a = g_closest_a + g_diff
        g_closest_b = g_closest_b - g_diff

        g_v1_a, g_v2_a, g_v1_b, g_v2_b = _func_closest_points_on_segments_bw(
            v1_a, v2_a, v1_b, v2_b, EPS, g_closest_a, g_closest_b
        )

        g_pos_a = g_v1_a + g_v2_a
        g_axis_a = g_axis_a + half_length_a * (g_v2_a - g_v1_a)
        g_pos_b = g_v1_b + g_v2_b
        g_axis_b = g_axis_b + half_length_b * (g_v2_b - g_v1_b)

        g_quat_a = _func_transform_by_quat_fast_grad_quat(local_z, quat_a, g_axis_a)
        g_quat_b = _func_transform_by_quat_fast_grad_quat(local_z, quat_b, g_axis_b)

    return g_pos_a, g_quat_a, g_pos_b, g_quat_b


@qd.func
def func_analytic_contact_bw(
    i_ga: int,
    i_gb: int,
    pos_a: qd.types.vector(3),
    quat_a: qd.types.vector(4),
    pos_b: qd.types.vector(3),
    quat_b: qd.types.vector(4),
    g_norm: qd.types.vector(3),
    g_pos: qd.types.vector(3),
    g_pen: float,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
):
    """Manual reverse of func_analytic_contact for all four analytic primitive pairs."""
    is_analytic = True
    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_a = qd.Vector.zero(gs.qd_float, 4)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_b = qd.Vector.zero(gs.qd_float, 4)
    type_a = dyn_info.geoms.type[i_ga]
    type_b = dyn_info.geoms.type[i_gb]

    if type_a == gs.GEOM_TYPE.CAPSULE and type_b == gs.GEOM_TYPE.CAPSULE:
        g_pos_a, g_quat_a, g_pos_b, g_quat_b = _func_capsule_capsule_contact_bw(
            i_ga, i_gb, pos_a, quat_a, pos_b, quat_b, g_norm, g_pos, g_pen, dyn_info, rigid_info
        )
    elif type_a == gs.GEOM_TYPE.SPHERE and type_b == gs.GEOM_TYPE.SPHERE:
        g_pos_a, g_pos_b = _func_sphere_sphere_contact_bw(
            i_ga, i_gb, pos_a, pos_b, g_norm, g_pos, g_pen, dyn_info, rigid_info
        )
    elif type_a == gs.GEOM_TYPE.SPHERE and type_b == gs.GEOM_TYPE.CAPSULE:
        g_pos_a, g_pos_b, g_quat_b = _func_sphere_capsule_contact_bw(
            i_ga, i_gb, pos_a, pos_b, quat_b, g_norm, g_pos, g_pen, dyn_info, rigid_info
        )
    elif type_a == gs.GEOM_TYPE.SPHERE and type_b == gs.GEOM_TYPE.BOX:
        g_pos_a, g_pos_b, g_quat_b = _func_sphere_box_contact_bw(
            i_ga, i_gb, pos_a, pos_b, quat_b, g_norm, g_pos, g_pen, dyn_info, rigid_info
        )
    else:
        is_analytic = False

    return is_analytic, g_pos_a, g_quat_a, g_pos_b, g_quat_b


@qd.func
def _func_perturbed_capsule_capsule_bw(
    i_ga: int,
    i_gb: int,
    i_b: int,
    i_c: int,
    i_c0: int,
    g_pos_out: qd.types.vector(3),
    g_norm_out: qd.types.vector(3),
    g_pen_out: float,
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    rigid_config: qd.template(),
):
    """Manual reverse of the perturbed capsule-capsule branch in kernel_narrowphase_diff_convex_vs_convex."""
    EPS = rigid_info.EPS[None]
    MC_PERTURBATION = collider_info.MC_PERTURBATION[None]
    local_z = gs.qd_vec3(0.0, 0.0, 1.0)

    pos_a = dyn_state.geoms.pos[i_ga, i_b]
    quat_a = dyn_state.geoms.quat[i_ga, i_b]
    pos_b = dyn_state.geoms.pos[i_gb, i_b]
    quat_b = dyn_state.geoms.quat[i_gb, i_b]
    normal_0 = collider_state.contact_data.normal[i_c0, i_b]
    contact_pos_0 = collider_state.contact_data.pos[i_c0, i_b]
    penetration_0 = collider_state.contact_data.penetration[i_c0, i_b]
    i_det = collider_state.diff_contact_input.detection_idx[i_c, i_b]

    # --- Forward Stage 1: func_contact_orthogonals ---
    axis_1 = gs.qd_vec3(0.0, 0.0, 0.0)
    axis_2 = gs.qd_vec3(0.0, 0.0, 0.0)
    world_axis = gs.qd_vec3(0.0, 0.0, 0.0)
    proj = gs.qd_vec3(0.0, 0.0, 0.0)
    proj_norm = gs.qd_float(1.0)
    axis_1_init = gs.qd_vec3(0.0, 0.0, 0.0)
    is_a_ref = False
    quat_g2i = qd.Vector.zero(gs.qd_float, 4)
    quat_ref = qd.Vector.zero(gs.qd_float, 4)
    q_in_raw = qd.Vector.zero(gs.qd_float, 4)
    quat_inertial = qd.Vector.zero(gs.qd_float, 4)
    rot_ortho = qd.Matrix.identity(gs.qd_float, 3)
    n_local = gs.qd_vec3(0.0, 0.0, 0.0)
    a1_loc = gs.qd_vec3(0.0, 0.0, 0.0)
    a2_loc = gs.qd_vec3(0.0, 0.0, 0.0)
    inv_sqrt2 = qd.sqrt(gs.qd_float(0.5))

    if qd.static(rigid_config.enable_mujoco_compatibility):
        if qd.abs(normal_0[1]) < gs.qd_float(0.5):
            world_axis[1] = gs.qd_float(1.0)
        else:
            world_axis[2] = gs.qd_float(1.0)
        proj = world_axis - normal_0.dot(world_axis) * normal_0
        proj_norm = proj.norm()
        axis_1_init = proj / proj_norm
        axis_2 = normal_0.cross(axis_1_init)
        axis_1 = axis_2.cross(normal_0)
    else:
        size_a = rigid_info.geoms_AABB0[i_ga, 7]
        vol_a = size_a[0] * size_a[1] * size_a[2]
        size_b = rigid_info.geoms_AABB0[i_gb, 7]
        vol_b = size_b[0] * size_b[1] * size_b[2]
        is_a_ref = vol_a < vol_b
        i_g_ref = i_ga if is_a_ref else i_gb
        i_l = dyn_info.geoms.link_idx[i_g_ref]
        I_l = [i_l, i_b] if qd.static(rigid_config.batch_links_info) else i_l
        quat_g2i = gu.qd_transform_quat_by_quat(
            dyn_info.links.inertial_quat[I_l], gu.qd_inv_quat(dyn_info.geoms.quat[i_g_ref])
        )
        quat_ref = quat_a if is_a_ref else quat_b
        q_in_raw = gu.qd_quat_mul(quat_ref, quat_g2i)
        quat_inertial = q_in_raw.normalized()
        rot_ortho = gu.qd_quat_to_R(quat_inertial, EPS)
        n_local = rot_ortho.transpose() @ normal_0
        a1_loc, a2_loc = gu.qd_orthogonals(n_local)
        axis_1 = inv_sqrt2 * (rot_ortho @ (a1_loc + a2_loc))
        axis_2 = inv_sqrt2 * (rot_ortho @ (a2_loc - a1_loc))

    # --- Forward Stage 2: func_perturb_geom_pair ---
    rotvec = gs.qd_vec3(0.0, 0.0, 0.0)
    if qd.static(rigid_config.enable_mujoco_compatibility):
        i_axis = (i_det - 1) // 2
        angle_sign = gs.qd_float(2 * ((i_det - 1) % 2) - 1)
        axis_sel = axis_1 if i_axis == 0 else axis_2
        rotvec = (angle_sign * MC_PERTURBATION) * axis_sel
    else:
        axis_sel = gs.qd_vec3(0.0, 0.0, 0.0)
        if i_det == 1:
            axis_sel = axis_1
        elif i_det == 2:
            axis_sel = -axis_1
        elif i_det == 3:
            axis_sel = axis_2
        elif i_det == 4:
            axis_sel = -axis_2
        rotvec = MC_PERTURBATION * axis_sel

    quat_rot = gu.qd_rotvec_to_quat(rotvec)
    quat_rot_inv = gu.qd_inv_quat(quat_rot)
    arm_a = contact_pos_0 - pos_a
    pos_a_p = pos_a - (gu.qd_transform_by_quat(arm_a, quat_rot) - arm_a)
    quat_a_p = gu.qd_transform_quat_by_quat(quat_a, quat_rot)
    arm_b = contact_pos_0 - pos_b
    pos_b_p = pos_b - (gu.qd_transform_by_quat(arm_b, quat_rot_inv) - arm_b)
    quat_b_p = gu.qd_transform_quat_by_quat(quat_b, quat_rot_inv)

    # --- Forward Stage 3: func_capsule_capsule_contact on perturbed poses ---
    _, normal_p, contact_pos_p, pen_p = capsule_contact.func_capsule_capsule_contact(
        i_ga, i_gb, pos_a_p, quat_a_p, pos_b_p, quat_b_p, dyn_info, rigid_info
    )

    # --- Forward Stage 4: func_recompute_perturbed_contact (capsule-capsule, has_no_portal=True) ---
    R = gu.qd_quat_to_R(quat_rot, EPS)
    R_inv = R.transpose()
    wa_p = contact_pos_p - gs.qd_float(0.5) * pen_p * normal_p
    wb_p = contact_pos_p + gs.qd_float(0.5) * pen_p * normal_p
    da_p = wa_p - contact_pos_0
    db_p = wb_p - contact_pos_0
    wa = R_inv @ da_p + contact_pos_0
    wb = R @ db_p + contact_pos_0
    diff_w = wb - wa

    tan_nb = R @ normal_p
    tan_na = R_inv @ normal_p
    slope_b = tan_nb.dot(normal_0)
    slope_a = tan_na.dot(normal_0)
    is_wb_anchor = slope_a > slope_b
    tan_n = tan_na if is_wb_anchor else tan_nb
    tan_slope = slope_a if is_wb_anchor else slope_b
    has_depth_est = tan_slope >= qd.cos(gs.qd_float(2.0) * MC_PERTURBATION)

    contact_normal = normal_0
    depth_pre = gs.qd_float(0.0)
    cpos_pre = gs.qd_vec3(0.0, 0.0, 0.0)
    if has_depth_est:
        depth_pre = tan_n.dot(diff_w) / tan_slope
        cpos_pre = wa + gs.qd_float(0.5) * depth_pre * normal_0
        if is_wb_anchor:
            cpos_pre = wb - gs.qd_float(0.5) * depth_pre * normal_0
    else:
        contact_normal = normal_p
        depth_pre = contact_normal.dot(diff_w)
        cpos_pre = gs.qd_float(0.5) * (wa + wb)

    # --- Forward Stage 5: func_apply_smooth_refinement (capsule-capsule) ---
    r_a = dyn_info.geoms.data[i_ga][0]
    hl_a = gs.qd_float(0.5) * dyn_info.geoms.data[i_ga][1]
    r_b = dyn_info.geoms.data[i_gb][0]
    hl_b = gs.qd_float(0.5) * dyn_info.geoms.data[i_gb][1]
    sa_in = cpos_pre - gs.qd_float(0.5) * depth_pre * contact_normal
    sb_in = cpos_pre + gs.qd_float(0.5) * depth_pre * contact_normal
    ax_a = gu.qd_transform_by_quat_fast(local_z, quat_a)
    ax_b = gu.qd_transform_by_quat_fast(local_z, quat_b)
    ta_raw = (sa_in - pos_a).dot(ax_a)
    ta = qd.math.clamp(ta_raw, -hl_a, hl_a)
    sa = pos_a + ta * ax_a - r_a * contact_normal
    tb_raw = (sb_in - pos_b).dot(ax_b)
    tb = qd.math.clamp(tb_raw, -hl_b, hl_b)
    sb = pos_b + tb * ax_b + r_b * contact_normal
    depth_ref = contact_normal.dot(sb - sa)

    depth_mid = depth_pre
    cpos_mid = cpos_pre
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        depth_mid = qd.select(depth_pre < gs.qd_float(0.0), depth_ref, qd.max(depth_ref, gs.qd_float(0.0)))
        cpos_mid = gs.qd_float(0.5) * (sa + sb)

    # --- Forward Stage 6: move towards contact 0 & clamp depth >= 0 ---
    geom_pair_scale = func_compute_geom_pair_scale(i_ga, i_gb, dyn_info, rigid_info)
    depth_noise = qd.max(EPS * geom_pair_scale, mpr_info.CCD_TOLERANCE[None] * geom_pair_scale)
    is_moved = has_depth_est and depth_mid < gs.qd_float(0.0) and (penetration_0 - depth_mid) > depth_noise

    # ==================== Reverse Pass ====================
    g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_a = qd.Vector.zero(gs.qd_float, 4)
    g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
    g_quat_b = qd.Vector.zero(gs.qd_float, 4)
    g_norm_0 = gs.qd_vec3(0.0, 0.0, 0.0)
    g_cpos_0 = gs.qd_vec3(0.0, 0.0, 0.0)
    g_pen_0 = gs.qd_float(0.0)

    # Reverse Stage 6
    g_depth_mid = g_pen_out if depth_mid > gs.qd_float(0.0) else gs.qd_float(0.0)
    g_cpos_mid = g_pos_out
    if is_moved:
        denom = depth_mid - penetration_0
        alpha = depth_mid / denom
        g_cpos_mid = (gs.qd_float(1.0) - alpha) * g_pos_out
        g_cpos_0 = g_cpos_0 + alpha * g_pos_out
        g_alpha = g_pos_out.dot(contact_pos_0 - cpos_mid)
        inv_denom_sq = gs.qd_float(1.0) / (denom * denom)
        g_depth_mid = g_depth_mid - g_alpha * penetration_0 * inv_denom_sq
        g_pen_0 = g_pen_0 + g_alpha * depth_mid * inv_denom_sq
    g_cnorm = g_norm_out

    # Reverse Stage 5
    g_cpos_pre = g_cpos_mid
    g_depth_pre = g_depth_mid
    if qd.static(not rigid_config.enable_mujoco_compatibility):
        g_sa = gs.qd_float(0.5) * g_cpos_mid
        g_sb = gs.qd_float(0.5) * g_cpos_mid
        g_depth_ref = (
            g_depth_mid if (depth_pre < gs.qd_float(0.0) or depth_ref > gs.qd_float(0.0)) else gs.qd_float(0.0)
        )
        g_cnorm = g_cnorm + g_depth_ref * (sb - sa)
        g_sb = g_sb + g_depth_ref * contact_normal
        g_sa = g_sa - g_depth_ref * contact_normal

        g_pos_a = g_pos_a + g_sa
        g_ax_a = ta * g_sa
        g_ta = g_sa.dot(ax_a)
        g_cnorm = g_cnorm - r_a * g_sa

        g_pos_b = g_pos_b + g_sb
        g_ax_b = tb * g_sb
        g_tb = g_sb.dot(ax_b)
        g_cnorm = g_cnorm + r_b * g_sb

        g_sa_in = gs.qd_vec3(0.0, 0.0, 0.0)
        if ta_raw > -hl_a and ta_raw < hl_a:
            g_sa_in = g_ta * ax_a
            g_pos_a = g_pos_a - g_ta * ax_a
            g_ax_a = g_ax_a + g_ta * (sa_in - pos_a)

        g_sb_in = gs.qd_vec3(0.0, 0.0, 0.0)
        if tb_raw > -hl_b and tb_raw < hl_b:
            g_sb_in = g_tb * ax_b
            g_pos_b = g_pos_b - g_tb * ax_b
            g_ax_b = g_ax_b + g_tb * (sb_in - pos_b)

        g_quat_a = g_quat_a + _func_transform_by_quat_fast_grad_quat(local_z, quat_a, g_ax_a)
        g_quat_b = g_quat_b + _func_transform_by_quat_fast_grad_quat(local_z, quat_b, g_ax_b)

        g_cpos_pre = g_sa_in + g_sb_in
        g_depth_pre = gs.qd_float(0.5) * (g_sb_in - g_sa_in).dot(contact_normal)
        g_cnorm = g_cnorm + gs.qd_float(0.5) * depth_pre * (g_sb_in - g_sa_in)

    # Reverse Stage 4
    g_wa = gs.qd_vec3(0.0, 0.0, 0.0)
    g_wb = gs.qd_vec3(0.0, 0.0, 0.0)
    g_normal_p = gs.qd_vec3(0.0, 0.0, 0.0)
    g_R = qd.Matrix.zero(gs.qd_float, 3, 3)

    if has_depth_est:
        g_norm_0 = g_norm_0 + g_cnorm
        if is_wb_anchor:
            g_wb = g_wb + g_cpos_pre
            g_depth_pre = g_depth_pre - gs.qd_float(0.5) * g_cpos_pre.dot(normal_0)
            g_norm_0 = g_norm_0 - gs.qd_float(0.5) * depth_pre * g_cpos_pre
        else:
            g_wa = g_wa + g_cpos_pre
            g_depth_pre = g_depth_pre + gs.qd_float(0.5) * g_cpos_pre.dot(normal_0)
            g_norm_0 = g_norm_0 + gs.qd_float(0.5) * depth_pre * g_cpos_pre
        inv_slope = gs.qd_float(1.0) / tan_slope
        g_tan_n = (g_depth_pre * inv_slope) * diff_w
        g_diff_w = (g_depth_pre * inv_slope) * tan_n
        g_tan_slope = -g_depth_pre * depth_pre * inv_slope
        g_wb = g_wb + g_diff_w
        g_wa = g_wa - g_diff_w

        g_tan_n = g_tan_n + g_tan_slope * normal_0
        g_norm_0 = g_norm_0 + g_tan_slope * tan_n

        if is_wb_anchor:
            g_R = g_R + normal_p.outer_product(g_tan_n)
            g_normal_p = g_normal_p + R @ g_tan_n
        else:
            g_R = g_R + g_tan_n.outer_product(normal_p)
            g_normal_p = g_normal_p + R_inv @ g_tan_n
    else:
        g_wa = g_wa + gs.qd_float(0.5) * g_cpos_pre
        g_wb = g_wb + gs.qd_float(0.5) * g_cpos_pre
        g_cnorm = g_cnorm + g_depth_pre * diff_w
        g_wb = g_wb + g_depth_pre * contact_normal
        g_wa = g_wa - g_depth_pre * contact_normal
        g_normal_p = g_normal_p + g_cnorm

    g_R = g_R + da_p.outer_product(g_wa) + g_wb.outer_product(db_p)
    g_wa_p = R @ g_wa
    g_wb_p = R_inv @ g_wb
    g_cpos_0 = g_cpos_0 + (g_wa - g_wa_p) + (g_wb - g_wb_p)

    g_cpos_p = g_wa_p + g_wb_p
    g_pen_p = gs.qd_float(0.5) * (g_wb_p - g_wa_p).dot(normal_p)
    g_normal_p = g_normal_p + gs.qd_float(0.5) * pen_p * (g_wb_p - g_wa_p)

    g_quat_rot = _func_quat_to_R_grad_quat(quat_rot, EPS, g_R)

    # Reverse Stage 3
    g_pos_a_p, g_quat_a_p, g_pos_b_p, g_quat_b_p = _func_capsule_capsule_contact_bw(
        i_ga, i_gb, pos_a_p, quat_a_p, pos_b_p, quat_b_p, g_normal_p, g_cpos_p, g_pen_p, dyn_info, rigid_info
    )

    # Reverse Stage 2
    g_pa_rf, g_qa_rf, g_c0_a, g_qr_a = _func_rotate_frame_bw(
        pos_a, quat_a, contact_pos_0, quat_rot, g_pos_a_p, g_quat_a_p
    )
    g_pb_rf, g_qb_rf, g_c0_b, g_qri_b = _func_rotate_frame_bw(
        pos_b, quat_b, contact_pos_0, quat_rot_inv, g_pos_b_p, g_quat_b_p
    )
    g_pos_a = g_pos_a + g_pa_rf
    g_quat_a = g_quat_a + g_qa_rf
    g_pos_b = g_pos_b + g_pb_rf
    g_quat_b = g_quat_b + g_qb_rf
    g_cpos_0 = g_cpos_0 + g_c0_a + g_c0_b
    g_quat_rot = g_quat_rot + g_qr_a + qd.Vector([g_qri_b[0], -g_qri_b[1], -g_qri_b[2], -g_qri_b[3]], dt=gs.qd_float)

    g_rotvec = gu.qd_rotvec_to_quat_grad_rotvec(rotvec, g_quat_rot)
    g_axis_1 = gs.qd_vec3(0.0, 0.0, 0.0)
    g_axis_2 = gs.qd_vec3(0.0, 0.0, 0.0)
    if qd.static(rigid_config.enable_mujoco_compatibility):
        i_axis = (i_det - 1) // 2
        angle_sign = gs.qd_float(2 * ((i_det - 1) % 2) - 1)
        g_axis_sel = (angle_sign * MC_PERTURBATION) * g_rotvec
        if i_axis == 0:
            g_axis_1 = g_axis_sel
        else:
            g_axis_2 = g_axis_sel
    else:
        g_axis_sel = MC_PERTURBATION * g_rotvec
        if i_det == 1:
            g_axis_1 = g_axis_sel
        elif i_det == 2:
            g_axis_1 = -g_axis_sel
        elif i_det == 3:
            g_axis_2 = g_axis_sel
        elif i_det == 4:
            g_axis_2 = -g_axis_sel

    # Reverse Stage 1
    if qd.static(rigid_config.enable_mujoco_compatibility):
        g_axis_2 = g_axis_2 + normal_0.cross(g_axis_1)
        g_norm_0 = g_norm_0 + g_axis_1.cross(axis_2)
        g_norm_0 = g_norm_0 + axis_1_init.cross(g_axis_2)
        g_a1_init = g_axis_2.cross(normal_0)
        g_proj = (g_a1_init - axis_1_init * axis_1_init.dot(g_a1_init)) / proj_norm
        g_norm_0 = g_norm_0 - g_proj.dot(normal_0) * world_axis - normal_0.dot(world_axis) * g_proj
    else:
        g_s1 = inv_sqrt2 * g_axis_1
        g_s2 = inv_sqrt2 * g_axis_2
        v1_loc = a1_loc + a2_loc
        v2_loc = a2_loc - a1_loc
        g_rot_o = g_s1.outer_product(v1_loc) + g_s2.outer_product(v2_loc)
        g_v1_loc = rot_ortho.transpose() @ g_s1
        g_v2_loc = rot_ortho.transpose() @ g_s2
        g_a1_loc = g_v1_loc - g_v2_loc
        g_a2_loc = g_v1_loc + g_v2_loc
        g_n_local = _func_orthogonals_grad(n_local, g_a1_loc, g_a2_loc)
        g_rot_o = g_rot_o + normal_0.outer_product(g_n_local)
        g_norm_0 = g_norm_0 + rot_ortho @ g_n_local
        g_qi = _func_quat_to_R_grad_quat(quat_inertial, EPS, g_rot_o)
        g_q_in_raw = (g_qi - quat_inertial * quat_inertial.dot(g_qi)) / q_in_raw.norm()
        g_quat_ref = gu.qd_quat_mul_grad_lhs(quat_ref, quat_g2i, g_q_in_raw)
        if is_a_ref:
            g_quat_a = g_quat_a + g_quat_ref
        else:
            g_quat_b = g_quat_b + g_quat_ref

    return g_pos_a, g_quat_a, g_pos_b, g_quat_b, g_norm_0, g_cpos_0, g_pen_0


@qd.kernel(fastcache=True)
def kernel_manual_narrowphase_diff_bw(
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    rigid_config: qd.template(),
):
    """Two-phase manual reverse of kernel_narrowphase_diff_convex_vs_convex with zero extra struct fields.

    Phase A reverses non-reference (perturbed / moved) contacts i_c != ref_idx[i_c, i_b] and accumulates their
    dependencies into the reference contact's contact_data.*.grad or diff_contact_input.penetration_ref.grad.
    Phase B then reverses reference contacts i_c == ref_idx[i_c, i_b] and consumes all remaining contact adjoints.
    Both phases clear every consumed contact_data.{pos, normal, penetration}.grad and penetration_ref.grad entry.
    """
    N_LANES = qd.static(1 if rigid_config.backend == gs.cpu else 32)
    B = collider_state.active_links_idx.shape[1]

    # Phase A: non-reference contacts (i_c != i_c0)
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b, i_lane in qd.ndrange(B, N_LANES):
        n_contacts = collider_state.n_contacts[i_b]
        n_chunks = (n_contacts + N_LANES - 1) // N_LANES
        for i_chunk_ in range(n_chunks):
            i_c = i_chunk_ * N_LANES + i_lane
            if i_c < n_contacts:
                i_c0 = collider_state.diff_contact_input.ref_idx[i_c, i_b]
                if i_c != i_c0:
                    g_pos = collider_state.contact_data.pos.grad[i_c, i_b]
                    g_norm = collider_state.contact_data.normal.grad[i_c, i_b]
                    g_pen = collider_state.contact_data.penetration.grad[i_c, i_b]

                    collider_state.contact_data.pos.grad[i_c, i_b] = gs.qd_vec3(0.0, 0.0, 0.0)
                    collider_state.contact_data.normal.grad[i_c, i_b] = gs.qd_vec3(0.0, 0.0, 0.0)
                    collider_state.contact_data.penetration.grad[i_c, i_b] = gs.qd_float(0.0)
                    collider_state.diff_contact_input.penetration_ref.grad[i_c, i_b] = gs.qd_float(0.0)

                    if (
                        g_pos.norm_sqr() > gs.qd_float(0.0)
                        or g_norm.norm_sqr() > gs.qd_float(0.0)
                        or g_pen != gs.qd_float(0.0)
                    ):
                        i_ga = collider_state.diff_contact_input.geom_a_idx[i_c, i_b]
                        i_gb = collider_state.diff_contact_input.geom_b_idx[i_c, i_b]
                        type_a = dyn_info.geoms.type[i_ga]
                        type_b = dyn_info.geoms.type[i_gb]

                        g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
                        g_quat_a = qd.Vector.zero(gs.qd_float, 4)
                        g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
                        g_quat_b = qd.Vector.zero(gs.qd_float, 4)

                        if type_a == gs.GEOM_TYPE.CAPSULE and type_b == gs.GEOM_TYPE.CAPSULE:
                            g_pos_a, g_quat_a, g_pos_b, g_quat_b, g_norm_0, g_cpos_0, g_pen_0 = (
                                _func_perturbed_capsule_capsule_bw(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    i_c,
                                    i_c0,
                                    g_pos,
                                    g_norm,
                                    g_pen,
                                    dyn_state,
                                    collider_state,
                                    dyn_info,
                                    rigid_info,
                                    collider_info,
                                    mpr_info,
                                    rigid_config,
                                )
                            )
                            qd.atomic_add(collider_state.contact_data.normal.grad[i_c0, i_b], g_norm_0)
                            qd.atomic_add(collider_state.contact_data.pos.grad[i_c0, i_b], g_cpos_0)
                            qd.atomic_add(collider_state.contact_data.penetration.grad[i_c0, i_b], g_pen_0)
                        elif type_a == gs.GEOM_TYPE.PLANE:
                            cpos_raw, _, pen_raw, _ = diff_gjk.func_differentiable_plane_contact(
                                i_ga, i_gb, i_b, i_c, dyn_state, collider_state.diff_contact_input, dyn_info
                            )
                            cpos_0 = collider_state.contact_data.pos[i_c0, i_b]
                            pen_0 = collider_state.contact_data.penetration[i_c0, i_b]
                            denom = pen_raw - pen_0
                            alpha = pen_raw / denom
                            inv_denom_sq = gs.qd_float(1.0) / (denom * denom)
                            g_alpha = g_pos.dot(cpos_0 - cpos_raw)
                            g_cpos_raw = (gs.qd_float(1.0) - alpha) * g_pos
                            g_pen_raw = -g_alpha * pen_0 * inv_denom_sq
                            qd.atomic_add(collider_state.contact_data.pos.grad[i_c0, i_b], alpha * g_pos)
                            qd.atomic_add(
                                collider_state.contact_data.penetration.grad[i_c0, i_b],
                                g_alpha * pen_raw * inv_denom_sq,
                            )
                            g_pos_a, g_quat_a, g_pos_b, g_quat_b = diff_gjk.func_differentiable_plane_contact_bw(
                                i_ga,
                                i_gb,
                                i_b,
                                i_c,
                                g_cpos_raw,
                                g_norm,
                                g_pen_raw,
                                dyn_state,
                                collider_state.diff_contact_input,
                                dyn_info,
                                rigid_info,
                            )
                        else:
                            penetration_ref = collider_state.diff_contact_input.penetration_ref[i_c0, i_b]
                            g_pos_a, g_quat_a, g_pos_b, g_quat_b, g_pen_ref_out = (
                                diff_gjk.func_differentiable_contact_bw(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    i_c,
                                    penetration_ref,
                                    g_pos,
                                    g_norm,
                                    g_pen,
                                    gs.qd_float(0.0),
                                    dyn_state,
                                    collider_state.diff_contact_input,
                                    collider_info,
                                )
                            )
                            if g_pen_ref_out != gs.qd_float(0.0):
                                qd.atomic_add(
                                    collider_state.diff_contact_input.penetration_ref.grad[i_c0, i_b], g_pen_ref_out
                                )

                        qd.atomic_add(dyn_state.geoms.pos.grad[i_ga, i_b], g_pos_a)
                        qd.atomic_add(dyn_state.geoms.quat.grad[i_ga, i_b], g_quat_a)
                        qd.atomic_add(dyn_state.geoms.pos.grad[i_gb, i_b], g_pos_b)
                        qd.atomic_add(dyn_state.geoms.quat.grad[i_gb, i_b], g_quat_b)

    # Phase B: reference contacts (i_c == i_c0)
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
    for i_b, i_lane in qd.ndrange(B, N_LANES):
        n_contacts = collider_state.n_contacts[i_b]
        n_chunks = (n_contacts + N_LANES - 1) // N_LANES
        for i_chunk_ in range(n_chunks):
            i_c = i_chunk_ * N_LANES + i_lane
            if i_c < n_contacts:
                i_c0 = collider_state.diff_contact_input.ref_idx[i_c, i_b]
                if i_c == i_c0:
                    g_pos = collider_state.contact_data.pos.grad[i_c, i_b]
                    g_norm = collider_state.contact_data.normal.grad[i_c, i_b]
                    g_pen = collider_state.contact_data.penetration.grad[i_c, i_b]
                    g_pen_ref = collider_state.diff_contact_input.penetration_ref.grad[i_c, i_b]

                    collider_state.contact_data.pos.grad[i_c, i_b] = gs.qd_vec3(0.0, 0.0, 0.0)
                    collider_state.contact_data.normal.grad[i_c, i_b] = gs.qd_vec3(0.0, 0.0, 0.0)
                    collider_state.contact_data.penetration.grad[i_c, i_b] = gs.qd_float(0.0)
                    collider_state.diff_contact_input.penetration_ref.grad[i_c, i_b] = gs.qd_float(0.0)

                    if (
                        g_pos.norm_sqr() > gs.qd_float(0.0)
                        or g_norm.norm_sqr() > gs.qd_float(0.0)
                        or g_pen != gs.qd_float(0.0)
                        or g_pen_ref != gs.qd_float(0.0)
                    ):
                        i_ga = collider_state.diff_contact_input.geom_a_idx[i_c, i_b]
                        i_gb = collider_state.diff_contact_input.geom_b_idx[i_c, i_b]

                        g_pos_a = gs.qd_vec3(0.0, 0.0, 0.0)
                        g_quat_a = qd.Vector.zero(gs.qd_float, 4)
                        g_pos_b = gs.qd_vec3(0.0, 0.0, 0.0)
                        g_quat_b = qd.Vector.zero(gs.qd_float, 4)

                        if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE:
                            g_pos_a, g_quat_a, g_pos_b, g_quat_b = diff_gjk.func_differentiable_plane_contact_bw(
                                i_ga,
                                i_gb,
                                i_b,
                                i_c,
                                g_pos,
                                g_norm,
                                g_pen + g_pen_ref,
                                dyn_state,
                                collider_state.diff_contact_input,
                                dyn_info,
                                rigid_info,
                            )
                        else:
                            is_analytic, g_pos_a, g_quat_a, g_pos_b, g_quat_b = func_analytic_contact_bw(
                                i_ga,
                                i_gb,
                                dyn_state.geoms.pos[i_ga, i_b],
                                dyn_state.geoms.quat[i_ga, i_b],
                                dyn_state.geoms.pos[i_gb, i_b],
                                dyn_state.geoms.quat[i_gb, i_b],
                                g_norm,
                                g_pos,
                                g_pen + g_pen_ref,
                                dyn_info,
                                rigid_info,
                            )
                            if not is_analytic:
                                g_pos_a, g_quat_a, g_pos_b, g_quat_b, _ = diff_gjk.func_differentiable_contact_bw(
                                    i_ga,
                                    i_gb,
                                    i_b,
                                    i_c,
                                    gs.qd_float(-1.0),
                                    g_pos,
                                    g_norm,
                                    g_pen,
                                    g_pen_ref,
                                    dyn_state,
                                    collider_state.diff_contact_input,
                                    collider_info,
                                )

                        qd.atomic_add(dyn_state.geoms.pos.grad[i_ga, i_b], g_pos_a)
                        qd.atomic_add(dyn_state.geoms.quat.grad[i_ga, i_b], g_quat_a)
                        qd.atomic_add(dyn_state.geoms.pos.grad[i_gb, i_b], g_pos_b)
                        qd.atomic_add(dyn_state.geoms.quat.grad[i_gb, i_b], g_quat_b)


@qd.func
def func_narrowphase_convex_specializations(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    B = collider_state.active_links_idx.shape[1]
    qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.ALL)
    for i_b in range(B):
        n_pairs = qd.min(collider_state.n_broad_pairs[i_b], collider_state.broad_pairs_idx.shape[0])
        if qd.static(is_masked):
            if not envs_mask[i_b]:
                n_pairs = 0
        for i_pair_ in range(n_pairs):
            i_ga = collider_state.broad_pairs_idx[i_pair_, i_b][0]
            i_gb = collider_state.broad_pairs_idx[i_pair_, i_b][1]

            if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.PLANE and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX:
                func_plane_box_contact(
                    i_ga,
                    i_gb,
                    i_b,
                    i_pair_,
                    dyn_state,
                    collider_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    rigid_config,
                    collider_config,
                    errno,
                )

            if qd.static(rigid_config.box_box_detection):
                if dyn_info.geoms.type[i_ga] == gs.GEOM_TYPE.BOX and dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.BOX:
                    func_box_box_contact(
                        i_ga,
                        i_gb,
                        i_b,
                        i_pair_,
                        dyn_state,
                        collider_state,
                        dyn_info,
                        rigid_info,
                        collider_info,
                        collider_config,
                        errno,
                    )


@qd.func
def func_narrowphase_any_vs_terrain(
    envs_mask: qd.template(),
    dyn_state: DynState,
    collider_state: ColliderState,
    mpr_state: MPRState,
    dyn_info: DynInfo,
    rigid_info: RigidInfo,
    collider_info: ColliderInfo,
    mpr_info: MPRInfo,
    support_field_info: SupportFieldInfo,
    rigid_config: qd.template(),
    collider_config: qd.template(),
    is_masked: qd.template(),
    errno: qd.Tensor,
):
    """Detect the contacts of every convex geom against the terrain.

    The terrain pairs of every env are queued, then claimed one at a time by the blocks of a pool of threads, which
    balances the blocks whatever the cost of their pairs. A block detects its pair with its lanes (see
    func_contact_mpr_terrain), every thread on its own slot of mpr_state and of the prism scratch.
    """
    if qd.static(collider_config.has_terrain):
        is_coop = qd.static(rigid_config.backend != gs.cpu and rigid_config.para_level >= gs.PARA_LEVEL.PARTIAL)
        BLOCK_DIM = qd.static(32 if is_coop else 1)
        B = collider_state.active_links_idx.shape[1]
        max_broad_pairs = collider_state.broad_pairs_idx.shape[0]
        n_threads = collider_state.prism.shape[1]

        # The top-level loops of a kernel run in order, so the reset costs no launch of its own
        for _ in range(1):
            collider_state.work_queue.n_pairs_batch[0] = 0
            collider_state.work_queue.n_pairs_claimed_batch[0] = 0

        qd.loop_config(serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL)
        for i_b, i_pair_ in qd.ndrange(B, max_broad_pairs):
            is_active = i_pair_ < collider_state.n_broad_pairs[i_b]
            if qd.static(is_masked):
                if is_active:
                    is_active = qd.cast(envs_mask[i_b], qd.u1)
            if is_active:
                i_ga = collider_state.broad_pairs_idx[i_pair_, i_b][0]
                i_gb = collider_state.broad_pairs_idx[i_pair_, i_b][1]
                if dyn_info.geoms.type[i_gb] == gs.GEOM_TYPE.TERRAIN:
                    # The terrain is detected against the convex hull of the other geom, which would fill the cavities
                    # of a non-convex geom
                    if dyn_info.geoms.is_convex[i_ga]:
                        i_work = qd.atomic_add(collider_state.work_queue.n_pairs_batch[0], 1)
                        collider_state.work_queue.env_idx[i_work] = i_b
                        collider_state.work_queue.geom_a_idx[i_work] = i_ga
                        collider_state.work_queue.geom_b_idx[i_work] = i_gb
                    else:
                        errno[i_b] = errno[i_b] | RIGID_ERROR_CODE.UNSUPPORTED_COLLISION_PAIR

        qd.loop_config(
            name="narrowphase_terrain",
            serialize=rigid_config.para_level < gs.PARA_LEVEL.PARTIAL,
            block_dim=qd.static(BLOCK_DIM if is_coop else None),
        )
        for i_wk in range(n_threads):
            tid = i_wk % BLOCK_DIM
            n_works_batch = collider_state.work_queue.n_pairs_batch[0]
            # A block takes its first pair by its rank and the next ones from the counter, which spares an atomic to the
            # blocks a short queue leaves idle
            i_work = i_wk // BLOCK_DIM
            for i_claim in range(n_works_batch + 1):
                if i_claim > 0:
                    # One claim per block, issued by its first lane
                    n_claimed = 0
                    if tid == 0:
                        n_claimed = qd.atomic_add(collider_state.work_queue.n_pairs_claimed_batch[0], 1)
                    if qd.static(BLOCK_DIM > 1):
                        n_claimed = su.qd_block_shuffle(n_claimed, 0)
                    i_work = n_threads // BLOCK_DIM + n_claimed
                if i_work >= n_works_batch:
                    break
                func_contact_mpr_terrain(
                    collider_state.work_queue.geom_a_idx[i_work],
                    collider_state.work_queue.geom_b_idx[i_work],
                    i_wk,
                    collider_state.work_queue.env_idx[i_work],
                    tid,
                    dyn_state,
                    collider_state,
                    mpr_state,
                    dyn_info,
                    rigid_info,
                    collider_info,
                    mpr_info,
                    support_field_info,
                    rigid_config,
                    collider_config,
                    block_dim=BLOCK_DIM,
                    errno=errno,
                )
