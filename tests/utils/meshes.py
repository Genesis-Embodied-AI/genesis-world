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

    Each end holds vertices at random over it, its rim among them at random angles of its own, and the side holds
    vertices at random over it between the rims. The ends and the side bulge outward in their middle by 'bulge' so that
    their vertices stay vertices of the convex hull. Both rims hold a vertex half a sector either side of the angles 0 and
    pi, past the radius so that the middle of the strip between them lies on it, on which the cylinder rests when lying
    with the first one down, or which it reaches along the x axis standing. The side keeps clear of these strips.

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
    # The vertices lie about as far apart from each other over the surface as along the rims, which shares them between
    # the area of the ends and of the side and the length of the rims:
    # n_verts = 2 * pi * (1 + height / radius) * (radius / spacing)^2 + 4 * pi * radius / spacing
    area_ratio = 1.0 + height / radius
    discriminant = 16.0 * np.pi**2 + 8.0 * np.pi * area_ratio * n_verts
    radius_per_spacing = (-4.0 * np.pi + np.sqrt(discriminant)) / (4.0 * np.pi * area_ratio)
    spacing = radius / radius_per_spacing
    n_rim = round(2.0 * np.pi * radius_per_spacing)
    half_width = np.pi / n_rim
    points = []
    for z in (-0.5 * height, 0.5 * height):
        # The angles along each rim are jittered within most of their share, which keeps neighbors apart, the strips at
        # the angles 0 and pi being kept clear for the vertices bounding them
        angles = (np.arange(n_rim) + 0.5 + rng.uniform(-0.45, 0.45, n_rim)) * (2.0 * np.pi / n_rim)
        angles = angles[np.abs(np.sin(angles)) > np.sin(2.0 * half_width)]
        radii = np.full(len(angles), radius)
        angles = np.concatenate((angles, (-half_width, half_width, np.pi - half_width, np.pi + half_width)))
        radii = np.concatenate((radii, np.full(4, radius / np.cos(half_width))))
        points.append(np.stack((radii * np.cos(angles), radii * np.sin(angles), np.full(len(angles), z)), axis=-1))
    # The surface is sampled on a polygonal cylinder whose sides are short enough to leave no gap, keeping off the rims,
    # the bulge a paraboloid zero on them. The samples of the side are moved out to the circle, and kept off the strips.
    core = trimesh.creation.cylinder(radius=radius, height=height, sections=128)
    # The share of the samples kept off the rims and the strips, by area of the ends and of the side
    kept_end = (1.0 - 0.5 * spacing / radius) ** 2
    kept_side = (1.0 - spacing / height) * (1.0 - 4.0 * half_width / np.pi)
    kept = (kept_end * radius + kept_side * height) / (radius + height)
    n_core = max(round(2.0 * np.pi * area_ratio * radius_per_spacing**2 / kept), 1)
    points_core, faces_idx = trimesh.sample.sample_surface(core, n_core, seed=seed)
    normals_z = core.face_normals[faces_idx, 2]
    radii_core = np.linalg.norm(points_core[:, :2], axis=-1)
    angles_core = np.arctan2(points_core[:, 1], points_core[:, 0])
    is_end = (np.abs(normals_z) > 0.5) & (radii_core < radius - 0.5 * spacing)
    is_side = (
        (np.abs(normals_z) < 0.5)
        & (np.abs(points_core[:, 2]) < 0.5 * height - 0.5 * spacing)
        & (np.abs(np.sin(angles_core)) > np.sin(2.0 * half_width))
    )
    points_core[is_end, 2] += normals_z[is_end] * bulge * (1.0 - (radii_core[is_end] / radius) ** 2)
    radii_side = radius + bulge * (1.0 - (2.0 * points_core[is_side, 2] / height) ** 2)
    points_core[is_side, :2] *= (radii_side / radii_core[is_side])[:, None]
    points.append(points_core[is_end | is_side])
    return trimesh.convex.convex_hull(np.vstack(points))
