#version 330 core

layout(location = 0) in vec3 position;
layout(location = NORMAL_LOC) in vec3 normal;
layout(location = INST_M_LOC) in mat4 inst_m;
layout(location = INST_ENV_OFFSET_LOC) in vec3 inst_env_offset;

uniform mat4 M;
uniform mat4 V;
uniform mat4 P;
uniform float env_offset_scale;

out VertexData {
    vec3 local_pos;
    vec3 local_normal;
    mat4 clip_from_local;
    vec4 clip_env_offset;
} v_out;

void main()
{
    mat4 vp = P * V;
    v_out.clip_from_local = vp * M * inst_m;
    v_out.clip_env_offset = vp * vec4(env_offset_scale * inst_env_offset, 0.0);
    v_out.local_pos = position;
    v_out.local_normal = normal;
    gl_Position = vec4(position, 1.0);
}
