import numpy as np
import trimesh


def build_random_convex_mesh(core, n_verts, bulge=1e-4, seed=0):
    """Build the mesh of a convex polyhedron with vertices at random places all over it, as a scanned object has.

    The corners and edges of the polyhedron are kept, and the other vertices lie at random on its faces, spread evenly
    enough that none crowd each other into slivers. Each face bulges outward in its middle, so that its vertices stay
    vertices of the convex hull, which drops those of a flat face.

    Parameters
    ----------
    core : trimesh.Trimesh
        The convex polyhedron.
    n_verts : int
        The number of vertices of the mesh, corners included.
    bulge : float, optional
        How far the middle of each face bulges outward, in meters. Defaults to 1e-4.
    seed : int, optional
        The seed of the random placement, the same seed giving the same mesh. Defaults to 0.

    Returns
    -------
    trimesh.Trimesh
        The convex mesh.
    """
    # A face is a facet of coplanar triangles, whose edges are the sides of its triangles that no other one shares
    faces = [*core.facets, *([i_f] for i_f in range(len(core.faces)) if not any(i_f in f for f in core.facets))]
    faces_edges = []
    for face in faces:
        sides = np.sort(core.faces[face][:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2)), axis=1)
        faces_edges.append(sides[trimesh.grouping.group_rows(sides, require_count=1)])
    corners = core.vertices[np.unique(np.concatenate(faces_edges))]
    points_faces, triangles_idx = trimesh.sample.sample_surface_even(core, n_verts - len(corners), seed=seed)
    # The bulge of a face is the geometric mean of the distances to the lines of its edges, relative to that of its
    # center, which is zero on them and strictly concave inside, so that the points of the face lie on a strictly
    # convex dome
    for face, edges in zip(faces, faces_edges):
        normal = core.face_normals[face[0]]
        center = core.vertices[np.unique(edges)].mean(axis=0)
        starts = core.vertices[edges[:, 0]]
        inwards = np.cross(normal, core.vertices[edges[:, 1]] - starts)
        inwards *= np.sign(((center - starts) * inwards).sum(axis=-1, keepdims=True))
        inwards /= np.linalg.norm(inwards, axis=-1, keepdims=True)
        is_in = np.isin(triangles_idx, face)
        points = np.vstack((center, points_faces[is_in]))
        distances = ((points[:, None] - starts) * inwards).sum(axis=-1)
        bulges = np.exp(np.log(distances).mean(axis=-1))
        points_faces[is_in] += bulge * (bulges[1:] / bulges[0])[:, None] * normal
    return trimesh.convex.convex_hull(np.vstack((corners, points_faces)))


def build_random_cylinder_mesh(radius, height, n_verts, bulge=1e-4, seed=0):
    """Build the mesh of a cylinder along z with vertices at random places over its surface, as a scanned object has.

    The side holds columns of vertices at random angles, each at random heights of its own between both rims, which the
    convex hull joins by triangles about as wide as the gap between neighboring columns: a side straight along its length
    joins scattered vertices by triangles running from end to end. Each end holds vertices at random over it. The ends
    and the side bulge outward in their middle by 'bulge' so that their vertices stay vertices of the convex hull. Both
    rims hold a vertex half a sector either side of the angles 0 and pi, past the radius so that the middle of the strip
    between them lies on it, on which the cylinder rests when lying with the first one down, or which it reaches along
    the x axis standing. The columns keep clear of these strips.

    Parameters
    ----------
    radius : float
        The radius of the cylinder, in meters.
    height : float
        The height of the cylinder, in meters.
    n_verts : int
        The number of vertices of the mesh, about which it ends up.
    bulge : float, optional
        How far the middle of each end and of the side bulges outward, in meters. Defaults to 1e-4.
    seed : int, optional
        The seed of the random placement, the same seed giving the same mesh. Defaults to 0.

    Returns
    -------
    trimesh.Trimesh
        The convex mesh.
    """
    rng = np.random.default_rng(seed)
    # The vertices lie about as far apart from each other over the ends as between the columns and along them. With
    # k = radius / spacing, the 2 * pi * k columns but the 4 the strips displace hold height / spacing + 1 vertices each,
    # the ends 2 * pi * k^2 and the strips 8: n_verts = 2 * pi * (1 + h / r) * k^2 + (2 * pi - 4 * h / r) * k + 4
    quad_a = 2.0 * np.pi * (1.0 + height / radius)
    quad_b = 2.0 * np.pi - 4.0 * height / radius
    radius_per_spacing = (-quad_b + np.sqrt(quad_b**2 - 4.0 * quad_a * (4.0 - n_verts))) / (2.0 * quad_a)
    spacing = radius / radius_per_spacing
    n_columns = round(2.0 * np.pi * radius_per_spacing)
    half_width = np.pi / n_columns
    # The angles of the columns and the heights along them are jittered within most of their share, which keeps
    # neighbors apart, the rims staying at the ends
    angles = (np.arange(n_columns) + 0.5 + rng.uniform(-0.4, 0.4, n_columns)) * (2.0 * half_width)
    angles = angles[np.abs(np.sin(angles)) > np.sin(2.0 * half_width)]
    n_rows = max(round(height / spacing), 1)
    rows_z = (np.arange(n_rows + 1) / n_rows - 0.5) * height
    columns_z = rows_z + rng.uniform(-0.4, 0.4, (len(angles), n_rows + 1)) * (height / n_rows)
    columns_z[:, (0, -1)] = rows_z[[0, -1]]
    columns_radii = radius + bulge * (1.0 - (2.0 * columns_z / height) ** 2)
    columns_angles = np.broadcast_to(angles[:, None], columns_z.shape)
    points = [np.stack((columns_radii * np.cos(columns_angles), columns_radii * np.sin(columns_angles), columns_z), -1)]
    strips_angles = np.array((-half_width, half_width, np.pi - half_width, np.pi + half_width))
    for z in (-0.5 * height, 0.5 * height):
        strips_radius = radius / np.cos(half_width)
        points.append(
            np.stack((strips_radius * np.cos(strips_angles), strips_radius * np.sin(strips_angles), np.full(4, z)), -1)
        )
    # The ends are sampled on a polygonal cylinder whose sides are short enough to leave no gap, keeping off the rims,
    # the bulge a paraboloid zero on them
    core = trimesh.creation.cylinder(radius=radius, height=height, sections=128)
    n_core = max(
        round(2.0 * np.pi * radius_per_spacing**2 * (radius + height) / (radius - 0.5 * spacing) ** 2 * radius), 1
    )
    points_core, faces_idx = trimesh.sample.sample_surface(core, n_core, seed=seed)
    normals_z = core.face_normals[faces_idx, 2]
    radii_core = np.linalg.norm(points_core[:, :2], axis=-1)
    is_end = (np.abs(normals_z) > 0.5) & (radii_core < radius - 0.5 * spacing)
    points_core[is_end, 2] += normals_z[is_end] * bulge * (1.0 - (radii_core[is_end] / radius) ** 2)
    points.append(points_core[is_end])
    return trimesh.convex.convex_hull(np.vstack([point.reshape(-1, 3) for point in points]))
