#version 330 core
layout (triangles) in;
layout (triangle_strip, max_vertices=18) out;

#ifdef TRANSPARENT_SHADOW
#ifdef TEXCOORD_0_LOC
in vec2 v_uv_0[];
out vec2 uv_0;
#endif
#ifdef COLOR_0_LOC
in vec4 v_color_multiplier[];
out vec4 color_multiplier;
#endif
#endif

// See mesh_depth.vert
flat in vec3 v_tile[];

// From the frame of the environment, centered on the light, to that of the cube map (see 'set_light' in jit_render.py),
// then from there to the clip space of each face
uniform mat4 light_matrix[7];

void main() {
    // The center of the tile of the environment in each face, relative to the half-width of a tile
    vec2 center = 2.0 * v_tile[0].xy + 1.0 - v_tile[0].z;
    vec3 from_lights[3];
    for (int j = 0; j < 3; j++) {
        from_lights[j] = mat3(light_matrix[0]) * gl_in[j].gl_Position.xyz;
    }
    for (int i = 0; i < 6; i++) {
        // The axis that the face looks along, then those that it spans, in the order of 'point_visibility' in mesh.frag
        int axis = i / 2;
        int axis_u = axis == 0 ? 1 : 0;
        int axis_w = axis == 2 ? 1 : 2;
        // The distance of each vertex to the edges of the face, negative for a vertex beyond an edge
        vec4 edges_dist[3];
        for (int j = 0; j < 3; j++) {
            vec3 from_light = from_lights[j];
            float dist = i % 2 == 0 ? from_light[axis] : -from_light[axis];
            vec2 offset = vec2(from_light[axis_u], from_light[axis_w]);
            edges_dist[j] = vec4(dist - offset, dist + offset);
        }
        // Leave out the faces that the triangle misses, since emitting vertices costs most of the pass
        if (any(lessThan(max(edges_dist[0], max(edges_dist[1], edges_dist[2])), vec4(0.0)))) {
            continue;
        }
        gl_Layer = i;
        for (int j = 0; j < 3; j++) {
#ifdef TRANSPARENT_SHADOW
#ifdef TEXCOORD_0_LOC
            uv_0 = v_uv_0[j];
#endif
#ifdef COLOR_0_LOC
            color_multiplier = v_color_multiplier[j];
#endif
#endif
            vec3 from_light = from_lights[j];
            float dist = i % 2 == 0 ? from_light[axis] : -from_light[axis];
            from_light[axis_u] = (from_light[axis_u] + center.x * dist) / v_tile[0].z;
            from_light[axis_w] = (from_light[axis_w] + center.y * dist) / v_tile[0].z;
            gl_Position = light_matrix[i + 1] * vec4(from_light, 1.0);
            // The edges of the face become those of the tile, which clip the instances of the other environments
            gl_ClipDistance[0] = edges_dist[j].x;
            gl_ClipDistance[1] = edges_dist[j].y;
            gl_ClipDistance[2] = edges_dist[j].z;
            gl_ClipDistance[3] = edges_dist[j].w;
            EmitVertex();
        }
        EndPrimitive();
    }
}
