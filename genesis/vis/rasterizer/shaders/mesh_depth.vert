#version 330 core

// See the invariance of the position in mesh.vert
invariant gl_Position;

layout(location = 0) in vec3 position;
layout(location = INST_M_LOC) in mat4 inst_m;
// The offset of the environment of the instance, then its row plus one (see mesh.vert)
layout(location = INST_ENV_OFFSET_LOC) in vec4 inst_env_offset_row;

// The geometry shader takes the names of the inputs of the fragment shader for the outputs that it passes on
#ifdef POINT_SHADOW
#define uv_0 v_uv_0
#define color_multiplier v_color_multiplier
#endif
#ifdef TRANSPARENT_SHADOW
#ifdef TEXCOORD_0_LOC
layout(location = TEXCOORD_0_LOC) in vec2 texcoord_0;
out vec2 uv_0;
#endif
#ifdef COLOR_0_LOC
layout(location = COLOR_0_LOC) in vec4 color_0;
out vec4 color_multiplier;
#endif
#endif

#ifdef SHADOW
// The lights of the scene (see mesh.frag), then the index of the one casting the shadows, and the environment that a
// pass drawing one environment draws
uniform samplerBuffer lights;
uniform int light_idx;
uniform int lights_row;
// The place that the map of a directional light looks at (see 'set_light' in jit_render.py)
uniform vec3 light_center;
#ifdef POINT_SHADOW
// The tile of the environment of the instance in each face of the cube map, then the number of tiles along its sides
flat out vec3 v_tile;
#else
// From the frame of the light to the clip space of the map
uniform mat4 light_matrix;
#endif
#else
uniform mat4 P;
uniform mat4 V;
#endif
uniform mat4 M;
uniform float env_offset_scale;

void main()
{
    vec4 world_position = M * inst_m * vec4(position, 1.0);
    world_position.xyz += env_offset_scale * inst_env_offset_row.xyz;
#ifdef SHADOW
    // The layout of the texels is that of 'set_light' in jit_render.py, which mesh.frag reads too
    ivec4 header = ivec4(texelFetch(lights, 0));
    int n_lights = header.x;
    float n_tiles = env_offset_scale > 0.5 ? texelFetch(lights, 2 + 3 * light_idx).w : 1.0;
    int row = lights_row;
    vec2 tile = vec2(0.0);
    if (n_tiles > 1.5) {
        // A primitive standing in every environment is drawn once per environment (see 'shadow_mapping_pass')
        int n_envs = int(texelFetch(lights, header.y + 1).z);
        row = inst_env_offset_row.w > 0.5 ? int(inst_env_offset_row.w + 0.5) - 1 : gl_InstanceID % n_envs;
        tile = vec2(row % int(n_tiles), row / int(n_tiles));
    }
    int env_texel = 1 + 3 * n_lights + row * (1 + n_lights);
    int pose_texel = header.z + row * header.w + 2 * light_idx;
    vec3 grid_offset = env_offset_scale * texelFetch(lights, env_texel).xyz;
    vec4 position_x_axis = texelFetch(lights, pose_texel);
#ifdef POSITIONED_SHADOW
    vec3 light_position = position_x_axis.xyz + grid_offset;
#else
    vec3 light_position = n_tiles > 1.5 ? light_center + grid_offset : light_center;
#endif
    vec3 from_light = world_position.xyz - light_position;
#ifdef POINT_SHADOW
    // The faces of the cube map look along the axes of the environment, whatever the orientation of the light
    v_tile = vec3(tile, n_tiles);
    gl_Position = vec4(from_light, 1.0);
#else
    vec4 direction_x_axis = texelFetch(lights, pose_texel + 1);
    vec3 x_axis = vec3(position_x_axis.w, direction_x_axis.w, texelFetch(lights, env_texel + 1 + light_idx).w);
    vec3 z_axis = -direction_x_axis.xyz;
    gl_Position = light_matrix * vec4(transpose(mat3(x_axis, cross(z_axis, x_axis), z_axis)) * from_light, 1.0);
    // The edges of the map become those of the tile, which clip the instances of the other environments
    gl_ClipDistance[0] = gl_Position.w - gl_Position.x;
    gl_ClipDistance[1] = gl_Position.w + gl_Position.x;
    gl_ClipDistance[2] = gl_Position.w - gl_Position.y;
    gl_ClipDistance[3] = gl_Position.w + gl_Position.y;
    gl_Position.xy = (gl_Position.xy + (2.0 * tile + 1.0 - n_tiles) * gl_Position.w) / n_tiles;
#endif
#else
    gl_Position = P * V * world_position;
#endif
#ifdef TRANSPARENT_SHADOW
#ifdef TEXCOORD_0_LOC
    uv_0 = texcoord_0;
#endif
#ifdef COLOR_0_LOC
    color_multiplier = color_0;
#endif
#endif
}
