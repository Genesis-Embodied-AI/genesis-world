#version 330 core

// Color, depth, segmentation, and normal passes share this exact clip-space calculation and mark gl_Position invariant
// so silhouette rasterization matches across passes on every OpenGL driver.
invariant gl_Position;

layout(location = 0) in vec3 position;
#ifdef NORMAL_LOC
layout(location = NORMAL_LOC) in vec3 normal;
#endif
#ifdef TEXCOORD_0_LOC
layout(location = TEXCOORD_0_LOC) in vec2 texcoord_0;
#endif
#ifdef COLOR_0_LOC
layout(location = COLOR_0_LOC) in vec4 color_0;
#endif
layout(location = INST_M_LOC) in mat4 inst_m;
// The offset of the environment of the instance, then its row plus one (see 'JITRenderer._add_primitive_to_context')
layout(location = INST_ENV_OFFSET_LOC) in vec4 inst_env_offset_row;
#ifdef INST_TINT_LOC
// The tint of the instance (see Primitive.inst_tints)
layout(location = INST_TINT_LOC) in vec4 inst_tint;
#endif

uniform mat4 M;
uniform mat4 V;
uniform mat4 P;
// 1 in a pass drawing the environments side by side, which moves each instance by its environment offset, 0 otherwise
uniform float env_offset_scale;

out vec3 frag_position;
#ifdef NORMAL_LOC
out vec3 frag_normal;
#endif
#ifdef TEXCOORD_0_LOC
out vec2 uv_0;
#endif
#ifdef COLOR_0_LOC
out vec4 color_multiplier;
#endif
#ifdef INST_TINT_LOC
flat out vec4 tint;
#endif
// The environment of the instance, whose lights shade it in a pass drawing the environments side by side
flat out int env_row;

void main()
{
    vec4 world_position = M * inst_m * vec4(position, 1);
    world_position.xyz += env_offset_scale * inst_env_offset_row.xyz;
    gl_Position = P * V * world_position;

    frag_position = world_position.xyz;
    env_row = int(inst_env_offset_row.w + 0.5) - 1;

#ifdef NORMAL_LOC
    mat3 normal_mat = transpose(inverse(mat3(M * inst_m)));
    frag_normal = normalize(normal_mat * normal);
#endif
#ifdef TEXCOORD_0_LOC
    uv_0 = texcoord_0;
#endif
#ifdef COLOR_0_LOC
    color_multiplier = color_0;
#endif
#ifdef INST_TINT_LOC
    tint = inst_tint;
#endif
}
