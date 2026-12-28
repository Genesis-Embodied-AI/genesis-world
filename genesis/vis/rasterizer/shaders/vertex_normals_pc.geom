#version 330 core

layout(points) in;
layout(line_strip, max_vertices = 2) out;

in VertexData {
    vec3 local_pos;
    vec3 local_normal;
    mat4 clip_from_local;
    vec4 clip_env_offset;
} g_in[];

uniform float normal_magnitude;

void main()
{
    mat4 mvp = g_in[0].clip_from_local;
    vec4 offset = g_in[0].clip_env_offset;
    vec3 origin = g_in[0].local_pos;
    vec3 tip = origin + normal_magnitude * normalize(g_in[0].local_normal);

    gl_Position = mvp * vec4(origin, 1.0) + offset;
    EmitVertex();
    gl_Position = mvp * vec4(tip, 1.0) + offset;
    EmitVertex();
    EndPrimitive();
}
