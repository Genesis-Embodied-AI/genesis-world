#version 330 core

layout(triangles) in;

#ifdef FACE_NORMALS
#ifdef VERTEX_NORMALS
layout(line_strip, max_vertices = 8) out;
#else
layout(line_strip, max_vertices = 2) out;
#endif
#else
layout(line_strip, max_vertices = 6) out;
#endif

in VertexData {
    vec3 local_pos;
    vec3 local_normal;
    mat4 clip_from_local;
    vec4 clip_env_offset;
} g_in[];

uniform float normal_magnitude;

void emit_segment(mat4 mvp, vec4 offset, vec3 origin, vec3 dir)
{
    gl_Position = mvp * vec4(origin, 1.0) + offset;
    EmitVertex();
    gl_Position = mvp * vec4(origin + normal_magnitude * dir, 1.0) + offset;
    EmitVertex();
    EndPrimitive();
}

void main()
{
#ifdef FACE_NORMALS
    vec3 a = g_in[0].local_pos;
    vec3 b = g_in[1].local_pos;
    vec3 c = g_in[2].local_pos;
    vec3 centroid = (a + b + c) / 3.0;
    vec3 face_dir = normalize(cross(b - a, c - a));
    emit_segment(g_in[0].clip_from_local, g_in[0].clip_env_offset, centroid, face_dir);
#endif

#ifdef VERTEX_NORMALS
    for (int i = 0; i < 3; ++i) {
        emit_segment(
            g_in[i].clip_from_local,
            g_in[i].clip_env_offset,
            g_in[i].local_pos,
            normalize(g_in[i].local_normal)
        );
    }
#endif
}
