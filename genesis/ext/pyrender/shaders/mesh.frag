#version 330 core
///////////////////////////////////////////////////////////////////////////////
// Structs
///////////////////////////////////////////////////////////////////////////////

// The shadow map of a directional light
struct DirectionalShadow {
    sampler2DShadow shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the depth of the nearest one
    sampler2D transmittance_map;
    // The place that the map looks at, from which 'light_matrix' takes the frame of the light to the map
    vec3 center;
    mat4 light_matrix;
};

#ifdef SPOT_LIGHT_SHADOWS
// The shadow maps of a spot light, side by side in each texture
struct SpotShadow {
    sampler2D shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the encoded distance of the
    // nearest one (see mesh_depth.frag)
    sampler2D transmittance_map;
    // One per map, zero for the maps that the light lacks
    mat4 light_matrix[N_SPOT_WIDE_MAPS];
};
#endif

// The shadow maps of a point light
struct CubeShadow {
    samplerCube shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the encoded distance of the
    // nearest one (see mesh_depth.frag)
    samplerCube transmittance_map;
    // From the frame of the environment, centered on the light, to that of the maps (see 'set_light' in jit_render.py)
    mat4 light_matrix;
};

struct Material {
    vec3 emissive_factor;
    vec4 base_color_factor;
    float metallic_factor;
    float roughness_factor;
    float transmission_factor;
    float ior;

#ifdef HAS_NORMAL_TEX
    sampler2D normal_texture;
#endif
#ifdef HAS_OCCLUSION_TEX
    sampler2D occlusion_texture;
#endif
#ifdef HAS_EMISSIVE_TEX
#ifdef EMISSIVE_TEX_ARRAY
    sampler2DArray emissive_texture;
    float emissive_layer;
#else
    sampler2D emissive_texture;
#endif
#endif
#ifdef HAS_BASE_COLOR_TEX
#ifdef BASE_COLOR_TEX_ARRAY
    sampler2DArray base_color_texture;
    float base_color_layer;
#else
    sampler2D base_color_texture;
#endif
#endif
#ifdef HAS_METALLIC_ROUGHNESS_TEX
    sampler2D metallic_roughness_texture;
#endif
};

struct PBRInfo {
    float nl;
    float nv;
    float nh;
    float lh;
    float vh;
    float roughness;
    float metallic;
    vec3 f0;
    vec3 c_diff;
};

///////////////////////////////////////////////////////////////////////////////
// Uniforms
///////////////////////////////////////////////////////////////////////////////
uniform Material material;
// The shadow maps of the lights casting shadows, by their slot in the array of their kind (see 'JITRenderer.set_light')
#ifdef DIRECTIONAL_LIGHT_SHADOWS
uniform DirectionalShadow directional_lights[MAX_DIRECTIONAL_LIGHTS];
#endif
#ifdef POINT_LIGHT_SHADOWS
uniform CubeShadow point_lights[MAX_POINT_LIGHTS];
#endif
#ifdef SPOT_LIGHT_SHADOWS
uniform SpotShadow spot_lights[MAX_SPOT_LIGHTS];
#endif
// The lights of the scene, their radiance and pose in each environment, and the lattice of the environments (see the
// layout of the texels in 'JITRenderer.set_light')
uniform samplerBuffer lights;
// The environment whose lights a pass drawing one environment reads. A pass drawing the environments side by side reads
// the lights of the environment of each instance, and their shadows in the tile of that environment in each map.
uniform int lights_row;
// 1 in a pass drawing the environments side by side, which places the lights where each environment is drawn
uniform float env_offset_scale;
uniform vec3 cam_pos;
uniform vec3 ambient_light;
#ifdef REFLECTIVE_FLOOR
// The mirror image of the scene through the floor (see '_floor_pass' in renderer.py)
uniform sampler2D floor_tex;
uniform vec2 screen_size;
#endif

uniform mat4 reflection_mat;


///////////////////////////////////////////////////////////////////////////////
// Inputs
///////////////////////////////////////////////////////////////////////////////

in vec3 frag_position;
#ifdef NORMAL_LOC
in vec3 frag_normal;
#endif
#ifdef TEXCOORD_0_LOC
in vec2 uv_0;
#endif
#ifdef COLOR_0_LOC
in vec4 color_multiplier;
#endif
flat in int env_row;
#ifdef INST_TINT_LOC
flat in vec4 tint;
// Whether the pass draws a debug view, the only views showing the tint (see 'Primitive.inst_tints')
uniform bool debug_view;
#endif

///////////////////////////////////////////////////////////////////////////////
// OUTPUTS
///////////////////////////////////////////////////////////////////////////////

layout(location = 0, index = 0) out vec4 frag_color;
// The share of the background that shows through the fragment. Dual-source blending multiplies the background by it
// for a transmissive material.
layout(location = 0, index = 1) out vec4 frag_transmittance;

///////////////////////////////////////////////////////////////////////////////
// Constants
///////////////////////////////////////////////////////////////////////////////
const float PI = 3.141592653589793;
const float min_roughness = 0.04;

///////////////////////////////////////////////////////////////////////////////
// Utility Functions
///////////////////////////////////////////////////////////////////////////////
vec4 srgb_to_linear(vec4 srgb)
{
    vec3 b_less = step(vec3(0.04045), srgb.xyz);
    vec3 lin_out = mix(srgb.xyz / vec3(12.92), pow((srgb.xyz + vec3(0.055)) / vec3(1.055), vec3(2.4)), b_less);
    return vec4(lin_out, srgb.w);
}

// The sRGB encoding of IEC 61966-2-1, inverse of srgb_to_linear
vec4 linear_to_srgb(vec4 linear)
{
    vec3 b_less = step(vec3(0.0031308), linear.xyz);
    vec3 srgb_out = mix(linear.xyz * vec3(12.92), vec3(1.055) * pow(linear.xyz, vec3(1.0 / 2.4)) - vec3(0.055), b_less);
    return vec4(srgb_out, linear.w);
}

// Normal computation
vec3 get_normal()
{
#ifdef HAS_NORMAL_TEX
    // The tangent frame follows the derivatives of the position and of the uvs across the screen
    vec3 pos_dx = dFdx(frag_position);
    vec3 pos_dy = dFdy(frag_position);
    vec3 tex_dx = dFdx(vec3(uv_0, 0.0));
    vec3 tex_dy = dFdy(vec3(uv_0, 0.0));
    float uv_det = tex_dx.s * tex_dy.t - tex_dy.s * tex_dx.t;
    vec3 t = (tex_dy.t * pos_dx - tex_dx.t * pos_dy) / uv_det;
    vec3 b = (tex_dx.s * pos_dy - tex_dy.s * pos_dx) / uv_det;
#ifdef NORMAL_LOC
    vec3 ng = normalize(gl_FrontFacing ? frag_normal : -frag_normal);
#else
    vec3 ng = cross(pos_dx, pos_dy);
#endif
    // The bitangent keeps the side of the tangent that the direction of v gives, which mirrored uvs turn over
    t = normalize(t - ng * dot(ng, t));
    b = sign(dot(b, cross(ng, t))) * normalize(cross(ng, t));
    // The normal map holds the normal in tangent space, each component from -1 to 1 encoded from 0 to 1
    return normalize(mat3(t, b, ng) * (2.0 * texture(material.normal_texture, uv_0).rgb - 1.0));
#else

#ifdef NORMAL_LOC
    return gl_FrontFacing ? frag_normal : -frag_normal;
#else
    return normalize(cam_pos - frag_position);
#endif

#endif
}

// Fresnel
vec3 specular_reflection(PBRInfo info)
{
     vec3 res = info.f0 + (1.0 - info.f0) * pow(clamp(1.0 - info.vh, 0.0, 1.0), 5.0);
     return res;
}

// Smith
float geometric_occlusion(PBRInfo info)
{
    float r = info.roughness + 1.0;
    float k = r * r  / 8.0;
    float g1 = info.nv / (info.nv * (1.0 - k) + k);
    float g2 = info.nl / (info.nl * (1.0 - k) + k);
    //float k = info.roughness * sqrt(2.0 / PI);
    //float g1 = info.lh / (info.lh * (1.0 - k) + k);
    //float g2 = info.nh / (info.nh * (1.0 - k) + k);
    return g1 * g2;
}

float microfacet_distribution(PBRInfo info)
{
    float a = info.roughness * info.roughness;
    float a2 = a * a;
    float nh2 = info.nh * info.nh;

    float denom = (nh2 * (a2 - 1.0) + 1.0);
    return a2 / (PI * denom * denom);
}

vec3 compute_brdf(vec3 n, vec3 v, vec3 l,
                  float roughness, float metalness,
                  vec3 f0, vec3 c_diff, vec3 albedo,
                  vec3 radiance)
{
        vec3 h = normalize(l+v);
        float nl = clamp(dot(n, l), 0.001, 1.0);
        float nv = clamp(abs(dot(n, v)), 0.001, 1.0);
        float nh = clamp(dot(n, h), 0.0, 1.0);
        float lh = clamp(dot(l, h), 0.0, 1.0);
        float vh = clamp(dot(v, h), 0.0, 1.0);

        PBRInfo info = PBRInfo(nl, nv, nh, lh, vh, roughness, metalness, f0, c_diff);

        // Compute PBR terms
        vec3 F = specular_reflection(info);
        float G = geometric_occlusion(info);
        float D = microfacet_distribution(info);

        // Compute BRDF
        vec3 diffuse_contrib = (1.0 - F) * c_diff / PI;
        vec3 spec_contrib = F * G * D / (4.0 * nl * nv + 0.001);

        vec3 color = nl * radiance * (diffuse_contrib + spec_contrib);
        return color;
}

// The first and the last texels standing whole in the tile of an environment, as (min x, min y, max x, max y), for a
// map of the given size. The filters stop there, since the edge of a tile may cross a texel.
vec4 tile_texel_bounds(vec3 tile, float size)
{
    return vec4(ceil(tile.xy * size / tile.z), floor((tile.xy + 1.0) * size / tile.z) - 1.0);
}

// Percentage-closer filtering over a 3x3 texel neighborhood. Each tap is one fetch: the sampler compares the reference
// depth against the four texels around the tap and blends the outcomes bilinearly (see the depth textures in
// texture.py), the result a fetch of each texel followed by the comparison and the blend in the shader would give. The
// taps stay between the bounds of the tile of the environment.
float PCF(sampler2DShadow shadow_map, vec3 coords, vec2 coords_min, vec2 coords_max){
    vec2 texel_size = 1.0 / vec2(textureSize(shadow_map, 0));
    float result = 0.0;
    for(int x=-1; x<=1; x++){
        for(int y=-1; y<=1; y++){
            vec2 tap = clamp(coords.xy + vec2(x, y) * texel_size, coords_min, coords_max);
            result += texture(shadow_map, vec3(tap, coords.z));
        }
    }
    return result / 9.0;
}

// The share of each color of the light that reaches the fragment past the shadows and through the transparent surfaces.
// The fragment is given in the frame of the light, and the tile of its environment in the map as its column, its row
// and the number of tiles along the sides of the map.
vec3 directional_visibility(
    mat4 light_matrix, sampler2DShadow shadow_map, sampler2D transmittance_map, vec3 light_to_frag, float nl, vec3 tile
)
{
    vec3 light_coords = (light_matrix * vec4(light_to_frag, 1.0)).xyz * 0.5 + 0.5;
    // Every shadow lies within the map (see 'set_light' in jit_render.py)
    if (any(lessThan(light_coords.xy, vec2(0.0))) || any(greaterThan(light_coords.xy, vec2(1.0)))) {
        return vec3(1.0);
    }
    float size = float(textureSize(shadow_map, 0).x);
    float bias = max(0.001 * (1.0 - nl), 0.0001);
    if (tile.z > 1.5) {
        // The texels of a tile are wide enough for the surface to span more depth than that over the filter, which
        // reaches less than 3 texels away from the fragment
        float slope = sqrt(1.0 - nl * nl) / max(nl, 0.05);
        bias = max(bias, 3.0 * slope * tile.z / size * abs(light_matrix[2][2] / light_matrix[0][0]));
    }
    light_coords.z -= bias;
    light_coords.xy = (light_coords.xy + tile.xy) / tile.z;
    vec4 bounds = (tile_texel_bounds(tile, size) + 0.5) / size;
    float shadow = PCF(shadow_map, light_coords, bounds.xy, bounds.zw);
    vec3 transmitted = vec3(1.0);
#ifdef HAS_TRANSPARENT_CASTER
    size = float(textureSize(transmittance_map, 0).x);
    bounds = (tile_texel_bounds(tile, size) + 0.5) / size;
    vec4 transmittance = texture(transmittance_map, clamp(light_coords.xy, bounds.xy, bounds.zw));
    transmitted = light_coords.z > transmittance.a ? transmittance.rgb : vec3(1.0);
#endif
    return (1.0 - shadow) * transmitted;
}

#ifdef POSITIONED_LIGHT_SHADOWS
// The weights of 4 texels in a row, for a fragment at the given fraction of the way from the second to the third. The
// product of the weights along both axes filters the comparisons of 4x4 texels as 'PCF' does.
vec4 filter_weights(float fraction)
{
    return vec4(1.0 - fraction, 1.0, 1.0, fraction) / 3.0;
}

// The normal of the plane of the surface around the fragment, then the bias scaling the inverse of its distance to a
// positioned light. Each texel of the shadow map is compared with the distance of this plane along its own ray, so that
// a surface at a grazing angle needs no wider bias, which would part the shadow of an object from its foot.
vec4 shadow_plane(vec3 n, vec3 triangle_normal, vec3 light_to_frag)
{
    // The bias covers the rounding of the normal and of the depth that the rasterization interpolates
    float bias = 1.00005;
    vec3 l = -normalize(light_to_frag);
    if (dot(triangle_normal, l) * dot(triangle_normal, cam_pos - frag_position) > 0.0) {
        return vec4(triangle_normal, bias);
    }
    // A mesh with smooth normals shades some of the triangles facing away from the light as lit, near the edge of its
    // lit side. The mesh itself casts a shadow on them, which a bias growing as the light grazes the surface removes.
    float nl = clamp(dot(n, l), 0.01, 1.0);
    return vec4(n, bias + 0.003 * sqrt(1.0 - nl * nl) / nl);
}

// The factor covering the rounding of the half floats of a transmittance map
const float TRANSMITTANCE_BIAS = 1.0005;

// The depth that the shadow map of a positioned light holds for the inverse of a distance (see mesh_depth.frag)
float encoded_depth(float inv_dist)
{
    return inv_dist / (1.0 + inv_dist);
}

// The factor by which the inverse of the distance to an object has to exceed that of the surface around a fragment, for
// the object to shadow the fragment from a texel away from it. The offset of the texel is given over the tile, and the
// width of the tile as a share of the distance. Another surface meeting this one in a corner stands in front of its
// plane there, with nothing between the light and either of them, and by less than the offset unless the light grazes
// the surface.
float corner_bias(vec2 offset, float tile_width)
{
    return 1.0 + length(offset) * tile_width;
}
#endif

#ifdef SPOT_LIGHT_SHADOWS
// The share of a spot light that reaches the fragment, read from the first of its maps that sees the fragment. The
// plane is given in the frame of the light too.
vec3 spot_visibility(
    mat4 light_matrix[N_SPOT_WIDE_MAPS],
    sampler2D shadow_map,
    sampler2D transmittance_map,
    vec4 plane,
    vec3 light_to_frag,
    vec3 tile
)
{
    int size = textureSize(shadow_map, 0).y;
    float tile_size = float(size) / tile.z;
    for (int i = 0; i < N_SPOT_WIDE_MAPS; i++) {
        vec4 coords = light_matrix[i] * vec4(light_to_frag, 1.0);
        if (coords.w <= 0.0 || max(abs(coords.x), abs(coords.y)) > coords.w) {
            continue;
        }
        // The inverse of the distance along the axis of the map is linear over the map on a plane, and this is its
        // change over the tile
        mat4 rows = transpose(light_matrix[i]);
        vec2 gradient = vec2(
            dot(plane.xyz, cross(rows[1].xyz, rows[3].xyz)), dot(plane.xyz, cross(rows[3].xyz, rows[0].xyz))
        );
        float denom = dot(rows[0].xyz, cross(rows[1].xyz, rows[3].xyz)) * dot(plane.xyz, light_to_frag);
        gradient = abs(denom) > 1e-12 ? 2.0 * gradient / denom : vec2(0.0);
        vec2 uv = coords.xy / coords.w * 0.5 + 0.5;
        float tile_width = 2.0 / length(rows[0].xyz);
        vec4 bounds = tile_texel_bounds(tile, float(size));
        vec2 texel_coords = (tile.xy + uv) * tile_size - 0.5;
        vec2 texel_start = floor(texel_coords) - 1.0;
        vec2 fraction = fract(texel_coords);
        vec4 weights_x = filter_weights(fraction.x);
        vec4 weights_y = filter_weights(fraction.y);
        float shadow = 0.0;
        for (int x = 0; x < 4; x++) {
            for (int y = 0; y < 4; y++) {
                vec2 texel = clamp(texel_start + vec2(x, y), bounds.xy, bounds.zw);
                // Where the plane recedes from the light, the distance stays that of the fragment, since the objects
                // past the edge of a surface may stand in front of its plane
                vec2 offset = (texel - texel_coords) / tile_size;
                float inv_dist = 1.0 / coords.w + max(dot(gradient, offset), 0.0);
                float depth = encoded_depth(plane.w * corner_bias(offset, tile_width) * inv_dist);
                float texel_depth = texelFetch(shadow_map, ivec2(texel) + ivec2(i * size, 0), 0).r;
                shadow += depth < texel_depth ? weights_x[x] * weights_y[y] : 0.0;
            }
        }
        vec3 transmitted = vec3(1.0);
#ifdef HAS_TRANSPARENT_CASTER
        // Each texel is compared before the blend, since the edge of the shadow would otherwise follow the texels
        size = textureSize(transmittance_map, 0).y;
        tile_size = float(size) / tile.z;
        bounds = tile_texel_bounds(tile, float(size));
        texel_coords = (tile.xy + uv) * tile_size - 0.5;
        fraction = fract(texel_coords);
        transmitted = vec3(0.0);
        for (int x = 0; x < 2; x++) {
            for (int y = 0; y < 2; y++) {
                vec2 texel = clamp(floor(texel_coords) + vec2(x, y), bounds.xy, bounds.zw);
                vec2 offset = (texel - texel_coords) / tile_size;
                float inv_dist = 1.0 / coords.w + max(dot(gradient, offset), 0.0);
                float depth = -TRANSMITTANCE_BIAS * plane.w * corner_bias(offset, tile_width) * inv_dist;
                vec4 transmittance = texelFetch(transmittance_map, ivec2(texel) + ivec2(i * size, 0), 0);
                float weight = abs(1.0 - float(x) - fraction.x) * abs(1.0 - float(y) - fraction.y);
                transmitted += weight * (depth > transmittance.a ? transmittance.rgb : vec3(1.0));
            }
        }
#endif
        return (1.0 - shadow) * transmitted;
    }
    return vec3(1.0);
}
#endif

#ifdef POINT_LIGHT_SHADOWS
// The distance that a ray leaving a point light reaches along the axis of the face of the cube map that it meets, then
// the axis of the face, the axes that it spans, and where the ray meets it over [0, 1]^2
float cube_face(vec3 ray, out vec3 axis, out vec3 u, out vec3 w, out vec2 uv)
{
    vec3 axes = abs(ray);
    float dist = max(axes.x, max(axes.y, axes.z));
    u = axes.x >= dist ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    w = axes.x < dist && axes.y < dist ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    axis = sign(ray) * (1.0 - u - w);
    uv = vec2(dot(ray, u), dot(ray, w)) / max(dist, 1e-12) * 0.5 + 0.5;
    return dist;
}

// The share of a point light that reaches the fragment, read from the face of its cube maps that sees the fragment. The
// fragment and the plane are given in the frame of the maps, and the width of a face as a share of the distance.
vec3 point_visibility(
    samplerCube shadow_map,
    samplerCube transmittance_map,
    vec4 plane,
    vec3 light_to_frag,
    vec3 tile,
    float face_width
)
{
    vec3 axis, u, w;
    vec2 uv;
    float dist = cube_face(light_to_frag, axis, u, w, uv);
    float size = float(textureSize(shadow_map, 0).x);
    float tile_size = size / tile.z;
    // The filter stops at the edges of the face too, since the next one holds the distance along its own axis
    vec4 bounds = tile_texel_bounds(tile, size);
    vec2 texel_coords = (tile.xy + uv) * tile_size - 0.5;
    vec2 texel_start = floor(texel_coords) - 1.0;
    vec4 weights_x = filter_weights(fract(texel_coords.x));
    vec4 weights_y = filter_weights(fract(texel_coords.y));
    // The change of the inverse of the distance over the tile (see 'spot_visibility')
    float plane_dot = dot(plane.xyz, light_to_frag);
    vec2 gradient = abs(plane_dot) > 1e-12
        ? 2.0 * vec2(dot(plane.xyz, u), dot(plane.xyz, w)) / plane_dot
        : vec2(0.0);
    float shadow = 0.0;
    for (int x = 0; x < 4; x++) {
        for (int y = 0; y < 4; y++) {
            vec2 texel = clamp(texel_start + vec2(x, y), bounds.xy, bounds.zw);
            vec2 offset = (texel - texel_coords) / tile_size;
            float inv_dist = 1.0 / dist + max(dot(gradient, offset), 0.0);
            float depth = encoded_depth(plane.w * corner_bias(offset, face_width) * inv_dist);
            vec2 face_coords = (texel + 0.5) / size * 2.0 - 1.0;
            vec3 ray = axis + face_coords.x * u + face_coords.y * w;
            shadow += depth < texture(shadow_map, ray).r ? weights_x[x] * weights_y[y] : 0.0;
        }
    }
    vec3 transmitted = vec3(1.0);
#ifdef HAS_TRANSPARENT_CASTER
    // Each texel is compared before the blend (see 'spot_visibility')
    size = float(textureSize(transmittance_map, 0).x);
    tile_size = size / tile.z;
    bounds = tile_texel_bounds(tile, size);
    texel_coords = (tile.xy + uv) * tile_size - 0.5;
    vec2 fraction = fract(texel_coords);
    transmitted = vec3(0.0);
    for (int x = 0; x < 2; x++) {
        for (int y = 0; y < 2; y++) {
            vec2 texel = clamp(floor(texel_coords) + vec2(x, y), bounds.xy, bounds.zw);
            vec2 offset = (texel - texel_coords) / tile_size;
            float inv_dist = 1.0 / dist + max(dot(gradient, offset), 0.0);
            float depth = -TRANSMITTANCE_BIAS * plane.w * corner_bias(offset, face_width) * inv_dist;
            vec2 face_coords = (texel + 0.5) / size * 2.0 - 1.0;
            vec4 transmittance = texture(transmittance_map, axis + face_coords.x * u + face_coords.y * w);
            float weight = abs(1.0 - float(x) - fraction.x) * abs(1.0 - float(y) - fraction.y);
            transmitted += weight * (depth > transmittance.a ? transmittance.rgb : vec3(1.0));
        }
    }
#endif
    return (1.0 - shadow) * transmitted;
}

#ifdef AREA_LIGHT_SHADOWS
// The number of points of an area light that look for the objects shadowing a fragment, then that measure the share of
// the light that these hide
const int N_SEARCH_POINTS = 48;
const int N_FILTER_POINTS = 64;

// A sample over the unit disc (for a disc or a sphere) or the unit square (for a rectangle or a tube), followed by how
// far it stands from the center as a share of the way to the edge. Points 'pick' spread evenly over [0, 1]^2 spread
// evenly over the shape.
vec3 area_sample(bool is_round, vec2 pick)
{
    if (is_round) {
        float radius = sqrt(pick.x);
        return vec3(radius * vec2(cos(2.0 * PI * pick.y), sin(2.0 * PI * pick.y)), radius);
    }
    vec2 square = 2.0 * pick - 1.0;
    return vec3(square, max(abs(square.x), abs(square.y)));
}

// The distance that a ray leaving the light reaches along the axis of the face of a cube map, then the ray through the
// center of the texel that it meets, scaled to reach 1, and the coordinates of that texel in the map
float texel_ray(vec3 ray, vec3 tile, float size, out vec3 center_ray, out vec3 coords)
{
    vec3 axis, u, w;
    vec2 uv;
    float dist = cube_face(ray, axis, u, w, uv);
    vec4 bounds = tile_texel_bounds(tile, size);
    vec2 texel = clamp(floor((tile.xy + uv) * size / tile.z), bounds.xy, bounds.zw) + 0.5;
    vec2 face_coords = (texel * tile.z / size - tile.xy) * 2.0 - 1.0;
    center_ray = axis + face_coords.x * u + face_coords.y * w;
    face_coords = texel / size * 2.0 - 1.0;
    coords = axis + face_coords.x * u + face_coords.y * w;
    return dist;
}

// Where the opaque object that a ray leaving the light meets in front of the surface stands, as a share of the ray, 1
// for none. The normal of the plane is scaled to give 1 with a point of the surface.
float opaque_share(samplerCube shadow_map, vec4 plane, vec3 ray, vec3 tile)
{
    vec3 center_ray, coords;
    float dist = texel_ray(ray, tile, float(textureSize(shadow_map, 0).x), center_ray, coords);
    float depth = texture(shadow_map, coords).r;
    bool is_met = encoded_depth(plane.w * max(dot(plane.xyz, center_ray), 0.0)) < depth;
    return is_met ? min((1.0 - depth) / (depth * dist), 1.0) : 1.0;
}

// The same for the nearest transparent object, then the share of the light that the transparent objects let through
float transparent_share(samplerCube transmittance_map, vec4 plane, vec3 ray, vec3 tile, out vec3 transmitted)
{
    vec3 center_ray, coords;
    float dist = texel_ray(ray, tile, float(textureSize(transmittance_map, 0).x), center_ray, coords);
    vec4 transmittance = texture(transmittance_map, coords);
    transmitted = transmittance.rgb;
    bool is_met = -TRANSMITTANCE_BIAS * plane.w * max(dot(plane.xyz, center_ray), 0.0) > transmittance.a;
    return is_met ? min(-1.0 / (transmittance.a * dist), 1.0) : 1.0;
}

// The share of an area light that reaches the fragment. Its maps are those of a point light at its center. An object at
// a share r of the way from the center of the light to the fragment hides the point s of the light when the maps hold
// that object along the ray light_to_frag + q * s, where q = (1 - r) / r is the scale at which it sees the light. The
// first points look for the objects around the fragment to find their mean scale, and the others spread over the light
// at that scale. The opaque objects and the transparent ones have a scale each, since they may stand far apart.
// The rays and the plane are given in the frame of the maps, where 'light_rot' takes the points of the light. 'dir' is
// the ray to the fragment in the frame of the light.
vec3 area_visibility(
    samplerCube shadow_map,
    samplerCube transmittance_map,
    vec4 plane,
    vec3 light_to_frag,
    vec3 tile,
    float face_width,
    mat3 light_rot,
    vec3 dir,
    int shape,
    vec3 dims
)
{
    float plane_dot = dot(plane.xyz, light_to_frag);
    plane.xyz = abs(plane_dot) > 1e-12
        ? plane.xyz / plane_dot
        : light_to_frag / max(dot(light_to_frag, light_to_frag), 1e-12);
    // The axes spanning the outline of the area light as the fragment sees it, in the frame of the maps
    bool is_round = shape == 1 || shape == 2;
    vec3 basis_x, basis_y;
    if (shape <= 1) {
        basis_x = light_rot * vec3(dims.x, 0.0, 0.0);
        basis_y = light_rot * vec3(0.0, dims.y, 0.0);
    } else if (shape == 2) {
        // The outline of a round shape faces the fragment once the shape is scaled to a unit radius
        vec3 scaled_dir = dir / dims;
        float dir_len = length(scaled_dir);
        vec3 u_dir = dir_len > 1e-6 ? scaled_dir / dir_len : vec3(0.0, 0.0, 1.0);
        vec3 side = normalize(cross(u_dir, abs(u_dir.z) < 0.7 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
        basis_x = light_rot * (dims * side);
        basis_y = light_rot * (dims * cross(u_dir, side));
    } else {
        vec2 scaled_yz = dir.yz / dims.yz;
        float yz_len = length(scaled_yz);
        vec2 side = yz_len > 1e-6 ? vec2(-scaled_yz.y, scaled_yz.x) / yz_len : vec2(1.0, 0.0);
        basis_x = light_rot * vec3(dims.x, 0.0, 0.0);
        basis_y = light_rot * vec3(0.0, dims.yz * side);
    }
    // The width of a texel, which the filter spreads its rays over, as a share of the distance to the light
    float texel_width = 2.0 * tile.z / float(textureSize(shadow_map, 0).x);
    plane.w *= corner_bias(vec2(texel_width), 0.5 * face_width);
    // Each pixel shifts the points, since a pattern that all of them share would show as bands. The steps between the
    // points are those of low-discrepancy sequences, built on the powers of the inverse of a generalized golden ratio.
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    vec2 shift = vec2(noise, fract(61.803399 * noise));
    // The first component of each pair stands for the opaque objects, the second one for the transparent ones
    vec2 shares = vec2(1.0);
    vec3 transmitted = vec3(1.0);
    vec2 share_sums = vec2(0.0);
    vec2 weight_sums = vec2(0.0);
    for (int i = 0; i < N_SEARCH_POINTS; i++) {
        vec3 sample_2d = area_sample(is_round, fract(shift + (float(i) + 0.5) * vec2(0.7548777, 0.5698403)));
        // The scales go from that of an object close to the light to that of one close to the surface. An object even
        // closer to the light casts a shadow only where it hides the middle of the light.
        float scale = exp2(6.0 - 13.0 * fract(noise + (float(i) + 0.5) * 0.6180340));
        vec3 ray = light_to_frag + (sample_2d.x * basis_x + sample_2d.y * basis_y) * scale;
        shares.x = opaque_share(shadow_map, plane, ray, tile);
#ifdef HAS_TRANSPARENT_CASTER
        shares.y = transparent_share(transmittance_map, plane, ray, tile, transmitted);
#endif
        // An object seen past the edge of the light counts little, since only its surroundings may hide the light.
        // Without it, a fragment where few points meet an object would be lit at random.
        vec2 excess = scale * sample_2d.z * shares / max(1.0 - shares, 1e-6) - 1.0;
        vec2 weights = max(exp2(-8.0 * max(excess, 0.0)), 1e-3) * vec2(lessThan(shares, vec2(1.0)));
        share_sums += weights * shares;
        weight_sums += weights;
    }
    bvec2 is_found = greaterThan(weight_sums, vec2(0.0));
    if (!any(is_found)) {
        return vec3(1.0);
    }
    vec2 scales = (weight_sums - share_sums) / max(share_sums, 1e-6);
    // The points spread over the texels too, whose steps would show in a shadow sharper than the map
    float jitter_scale = texel_width * length(light_to_frag);
    float hidden = 0.0;
    vec3 absorbed = vec3(0.0);
    shares = vec2(1.0);
    weight_sums = vec2(0.0);
    for (int i = 0; i < N_FILTER_POINTS; i++) {
        vec3 sample_2d = area_sample(is_round, fract(shift + (float(i) + 0.5) * vec2(0.7548777, 0.5698403)));
        vec3 jitter = 2.0 * fract((float(i) + 0.5) * vec3(0.8191725, 0.6710436, 0.5497005)) - 1.0;
        vec3 center_ray = light_to_frag + jitter * jitter_scale;
        vec3 offset = sample_2d.x * basis_x + sample_2d.y * basis_y;
        if (is_found.x) {
            shares.x = opaque_share(shadow_map, plane, center_ray + offset * scales.x, tile);
        }
#ifdef HAS_TRANSPARENT_CASTER
        if (is_found.y) {
            shares.y = transparent_share(
                transmittance_map, plane, center_ray + offset * scales.y, tile, transmitted
            );
        }
#endif
        // An object sees the light at a scale of its own, so it hides the point when this one lies within the light at
        // that scale, and the points stand for a larger part of a light seen smaller. The sum of these weights divides
        // the result, which leaves no light where every ray meets an opaque object.
        vec2 is_met = vec2(lessThan(shares, vec2(1.0)));
        vec2 ratios = scales * shares / max(1.0 - shares, 1e-6);
        vec2 weights = is_met * step(sample_2d.z * ratios, vec2(1.0)) * max(ratios * ratios, 1.0);
        hidden += weights.x;
        absorbed += weights.y * (1.0 - transmitted);
        weight_sums += weights + 1.0 - is_met;
    }
    // Rays that all meet objects past the edge of the light at their scale leave no weight, and no light either
    float visible = weight_sums.x > 0.0 ? 1.0 - hidden / weight_sums.x : 0.0;
    // A small share counts as none, since the maps hold the faces of an object that the center of the light sees alone:
    // a few rays pass them where the other faces hide the light
    visible *= smoothstep(0.04, 0.06, visible);
    return visible * (1.0 - absorbed / max(weight_sums.y, 1e-6));
}
#endif
#endif

///////////////////////////////////////////////////////////////////////////////
// MAIN
///////////////////////////////////////////////////////////////////////////////
void main()
{
    vec3 reflected_position = (reflection_mat * vec4(frag_position, 1.0)).xyz;
    if (length(reflected_position - frag_position) > 1e-4
        && length(reflected_position - cam_pos) < length(frag_position - cam_pos)) {
        discard;
    }

    vec4 color = vec4(vec3(0.0), 1.0);

    // Compute metallic/roughness factors
    float roughness = material.roughness_factor;
    float metallic = material.metallic_factor;
#ifdef HAS_METALLIC_ROUGHNESS_TEX
    vec2 mr = texture(material.metallic_roughness_texture, uv_0).rg;
    roughness = roughness * mr.r;
    metallic = metallic * mr.g;
#endif
    roughness = clamp(roughness, min_roughness, 1.0);
    metallic = clamp(metallic, 0.0, 1.0);
    // In convention, material roughness is perceputal roughness ^ 2
    float alpha_roughness = roughness * roughness;

    // Compute albedo
    vec4 base_color = material.base_color_factor;
#ifdef HAS_BASE_COLOR_TEX
#ifdef BASE_COLOR_TEX_ARRAY
    vec4 base_color_texel = texture(material.base_color_texture, vec3(uv_0, material.base_color_layer));
#ifdef BASE_COLOR_TEX_LINEAR
    // A texture array holding linear values is encoded to sRGB, the encoding of every other base color
    base_color_texel = linear_to_srgb(base_color_texel);
#endif
    base_color = base_color * base_color_texel;
#else
    base_color = base_color * texture(material.base_color_texture, uv_0);
#endif
#endif

#ifdef COLOR_0_LOC
    base_color *= color_multiplier;
#endif

#ifdef INST_TINT_LOC
    // The tint sets the hue and the material keeps its brightness. This way the geoms and the textures of one instance
    // stay distinct. A color out of gamut moves toward the grey of the same luminance, so its hue stays the same.
    if (debug_view) {
        const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
        vec3 tinted = tint.rgb * (2.0 * dot(base_color.rgb, luma));
        float lum_tinted = dot(tinted, luma);
        float peak = max(max(tinted.r, tinted.g), tinted.b);
        if (peak > 1.0) {
            tinted = mix(vec3(lum_tinted), tinted, clamp((1.0 - lum_tinted) / max(peak - lum_tinted, 1e-6), 0.0, 1.0));
        }
        base_color.rgb = mix(base_color.rgb, tinted, tint.a);
    }
#endif

    base_color = srgb_to_linear(base_color);

    // Compute specular and diffuse colors
    vec3 dialectric_spec = vec3(min_roughness);
    vec3 c_diff = mix(vec3(0.0), base_color.rgb * (1 - min_roughness), 1.0 - metallic);
    vec3 f0 = mix(dialectric_spec, base_color.rgb, metallic);

    // A transmissive dielectric diffuses no light. It reflects the share of the light that its index of refraction
    // gives, and lets the rest through tinted by its base color.
    float transmission = material.transmission_factor;
    if (transmission > 0.0) {
        float ior_ratio = (material.ior - 1.0) / (material.ior + 1.0);
        f0 = mix(vec3(ior_ratio * ior_ratio), base_color.rgb, metallic);
        c_diff *= 1.0 - transmission;
    }

    // Compute normal. The far side of a transmissive surface shows through its near side, and is shaded as seen from
    // the viewer.
    vec3 n = normalize(get_normal());
#ifdef POSITIONED_LIGHT_SHADOWS
    // The normal of the triangle, which a normal map or the smooth normals of a mesh leave untouched. Only compiled
    // when positioned lights cast shadows: screen-space derivatives change how software renderers interpolate depth.
    vec3 triangle_normal = cross(dFdx(frag_position), dFdy(frag_position));
    triangle_normal = dot(triangle_normal, triangle_normal) > 0.0 ? normalize(triangle_normal) : n;
#endif
    vec3 v = normalize(cam_pos - frag_position); // Vector towards camera
    if (transmission > 0.0 && dot(n, v) < 0.0) {
        n = -n;
    }

    // The environment that a surface mirrors is a sky above the horizon, as bright as a surface of albedo 0.5 facing up
    // under the directional lights, and the ambient light below it
    vec3 sky = ambient_light;
    ivec4 header = ivec4(texelFetch(lights, 0));
    int n_lights = header.x;
    int row = env_offset_scale > 0.5 ? env_row : lights_row;
    // A primitive drawn as is in every environment, such as a floor that all of them share, takes the environment of
    // the cell of the lattice each fragment falls in, the first one for an empty cell.
    // See 'envs_lattice_texels' in jit_render.py.
    if (row < 0) {
        int lattice_texel = header.y;
        vec4 lattice_start_scale = texelFetch(lights, lattice_texel);
        ivec2 n_cells = ivec2(texelFetch(lights, lattice_texel + 1).xy);
        vec2 cell_coords = round((frag_position.xy - lattice_start_scale.xy) * lattice_start_scale.zw);
        ivec2 cell = clamp(ivec2(cell_coords), ivec2(0), n_cells - 1);
        row = max(int(texelFetch(lights, lattice_texel + 2 + cell.y * n_cells.x + cell.x).x), 0);
    }
    int env_texel = 1 + 3 * n_lights + row * (1 + n_lights);
    int poses_texel = header.z + row * header.w;
    vec3 grid_offset = env_offset_scale * texelFetch(lights, env_texel).xyz;
    for (int i = 0; i < n_lights; i++) {
        int texel = 1 + 3 * i;
        vec4 kind_inner_outer_range = texelFetch(lights, texel);
        vec4 slot_shape_area_tiles = texelFetch(lights, texel + 1);
        vec4 radiance_x_axis = texelFetch(lights, env_texel + 1 + i);
        vec4 position_x_axis = texelFetch(lights, poses_texel + 2 * i);
        vec4 direction_x_axis = texelFetch(lights, poses_texel + 2 * i + 1);
        vec3 direction = direction_x_axis.xyz;
        float range = kind_inner_outer_range.w;
        int shadow_slot = int(floor(slot_shape_area_tiles.x + 0.5));
        int kind = int(kind_inner_outer_range.x + 0.5);
        vec3 position = kind == 0 ? position_x_axis.xyz : position_x_axis.xyz + grid_offset;
        // The shadow maps of an area light are those of a point light at its center
        int shadow_kind = kind == 3 ? 1 : kind;
        // The tile of the environment in the shadow maps of the light
        float n_tiles = env_offset_scale > 0.5 ? slot_shape_area_tiles.w : 1.0;
        vec3 tile = vec3(0.0, 0.0, n_tiles);
        if (n_tiles > 1.5) {
            tile.xy = vec2(row % int(n_tiles), row / int(n_tiles));
        }
        vec3 radiance = radiance_x_axis.xyz;
        vec3 z_axis = -direction;
        vec3 x_axis = vec3(position_x_axis.w, direction_x_axis.w, radiance_x_axis.w);
        mat3 light_rot = mat3(x_axis, cross(z_axis, x_axis), z_axis);
        // The direction toward the light
        vec3 l = normalize(z_axis);
        float dist = 0.0;
        vec3 area_dir = vec3(0.0);
        int area_shape = 0;
        vec3 area_dims = vec3(0.0);
        if (kind == 0) {
            sky += 0.5 * radiance * max(-direction.z, 0.0) / PI;
        } else if (kind == 3) {
            // An area light lights the point as a point light standing at the point of its shape facing it, with the
            // intensity of the shape seen from the point: its luminance times its area projected along the direction
            // to the point. Dividing by sqrt((d^2 + a^2) * (d^2 + b^2)) rather than the squared distance d^2, a and b
            // being the semi-axes of an ellipse of that area, keeps the irradiance below pi times the luminance, its
            // value next to an infinite emitting plane, and makes it exact on the axis of a disc or an ellipse.
            area_dir = transpose(light_rot) * (frag_position - position);
            area_shape = int(slot_shape_area_tiles.y + 0.5);
            area_dims = texelFetch(lights, texel + 2).xyz;
            vec3 closest = vec3(0.0);
            if (area_shape == 0) {
                closest.xy = clamp(area_dir.xy, -area_dims.xy, area_dims.xy);
            } else if (area_shape == 1) {
                vec2 q = area_dir.xy / area_dims.xy;
                closest.xy = area_dims.xy * q / max(length(q), 1.0);
            } else if (area_shape == 2) {
                vec3 q = area_dir / area_dims;
                closest = area_dims * q / max(length(q), 1e-6);
            } else {
                vec2 q = area_dir.yz / area_dims.yz;
                closest = vec3(clamp(area_dir.x, -area_dims.x, area_dims.x), area_dims.yz * q / max(length(q), 1e-6));
            }
            // The direction from the shape to the point, zero for a point on the shape, which it then leaves unlit
            vec3 u = (area_dir - closest) / max(length(area_dir - closest), 1e-6);
            float area_seen;
            // The squared semi-axes of the ellipse of the area seen, which has the area and proportions of a rectangle
            vec2 axes_sq;
            if (area_shape <= 1) {
                float cos_u = max(-u.z, 0.0);
                area_seen = slot_shape_area_tiles.z * cos_u;
                axes_sq = (area_shape == 0 ? 4.0 / PI : 1.0) * area_dims.xy * area_dims.xy * cos_u;
            } else if (area_shape == 2) {
                area_seen = PI * area_dims.x * area_dims.y * area_dims.z * length(u / area_dims);
                axes_sq = vec2(area_seen / PI);
            } else {
                float half_width = length(vec2(area_dims.y * u.z, area_dims.z * u.y));
                area_seen = 4.0 * area_dims.x * half_width;
                axes_sq = 4.0 / PI * vec2(area_dims.x * area_dims.x, half_width * half_width);
            }
            vec3 to_light = light_rot * closest + position - frag_position;
            dist = length(to_light);
            l = to_light / max(dist, 1e-6);
            vec2 dist_sq = dist * dist + axes_sq;
            radiance *= area_seen / max(sqrt(dist_sq.x * dist_sq.y), 1e-12);
        } else {
            vec3 to_light = position - frag_position;
            dist = length(to_light);
            l = to_light / dist;
            radiance /= dist * dist;
        }
        if (kind != 0) {
            if (range > 0.0) {
                // The inverse square falloff, brought linearly to zero at the range of the light
                radiance *= clamp(1.0 - dist / range, 0.0, 1.0);
            }
            if (kind == 2) {
                // The falloff across the cone, as glTF defines it
                vec3 from_axis = l + direction;
                float angle_sq = dot(from_axis, from_axis);
                float inner = kind_inner_outer_range.y;
                float outer = kind_inner_outer_range.z;
                float falloff = angle_sq <= inner ? 1.0 : 0.0;
                if (angle_sq > inner && angle_sq < outer) {
                    falloff = (outer - angle_sq) / (outer - inner);
                }
                radiance *= falloff * falloff;
            }
        }
        vec3 res = compute_brdf(n, v, l, roughness, metallic, f0, c_diff, base_color.rgb, radiance);
        // The shadows of a light that leaves the fragment dark (out of its cone or of its range, or turned off) change
        // nothing, and reading them costs most of the shading
        if (max(res.r, max(res.g, res.b)) <= 0.0) {
            continue;
        }

        // GLSL 3.30 indexes an array of samplers with constants alone, unlike a slot read from a texture. Each loop
        // tests every slot instead, relying on the driver to unroll it.
        float nl = clamp(dot(n, l), 0.0, 1.0);
#ifdef DIRECTIONAL_LIGHT_SHADOWS
        for (int s = 0; s < MAX_DIRECTIONAL_LIGHTS; s++) {
            if (shadow_kind == 0 && s == shadow_slot) {
                vec3 center = directional_lights[s].center + (n_tiles > 1.5 ? grid_offset : vec3(0.0));
                res *= directional_visibility(
                    directional_lights[s].light_matrix,
                    directional_lights[s].shadow_map,
                    directional_lights[s].transmittance_map,
                    transpose(light_rot) * (frag_position - center),
                    nl,
                    tile
                );
            }
        }
#endif
#ifdef POINT_LIGHT_SHADOWS
        for (int s = 0; s < MAX_POINT_LIGHTS; s++) {
            if (shadow_kind == 1 && s == shadow_slot) {
                vec3 light_to_frag = frag_position - position;
                vec4 plane = shadow_plane(n, triangle_normal, light_to_frag);
                mat3 to_maps = mat3(point_lights[s].light_matrix);
                // 'to_maps' rotates and scales x and y by 1 / extent (see 'set_light' in jit_render.py)
                vec3 row0 = transpose(to_maps)[0];
                float extent_sq = 1.0 / dot(row0, row0);
                plane.xyz = vec3(extent_sq, extent_sq, 1.0) * (to_maps * plane.xyz);
                vec3 map_to_frag = to_maps * light_to_frag;
                // The face looking at the objects alone spans the narrow angle that they cover, which is stretched
                vec3 axes = abs(map_to_frag);
                float face_width = 2.0 * (axes.z >= max(axes.x, axes.y) ? sqrt(extent_sq) : 1.0);
#ifdef AREA_LIGHT_SHADOWS
                if (kind == 3) {
                    res *= area_visibility(
                        point_lights[s].shadow_map,
                        point_lights[s].transmittance_map,
                        plane,
                        map_to_frag,
                        tile,
                        face_width,
                        to_maps * light_rot,
                        area_dir,
                        area_shape,
                        area_dims
                    );
                }
#endif
                if (kind == 1) {
                    res *= point_visibility(
                        point_lights[s].shadow_map,
                        point_lights[s].transmittance_map,
                        plane,
                        map_to_frag,
                        tile,
                        face_width
                    );
                }
            }
        }
#endif
#ifdef SPOT_LIGHT_SHADOWS
        for (int s = 0; s < MAX_SPOT_LIGHTS; s++) {
            if (shadow_kind == 2 && s == shadow_slot) {
                vec4 plane = shadow_plane(n, triangle_normal, frag_position - position);
                plane.xyz = transpose(light_rot) * plane.xyz;
                res *= spot_visibility(
                    spot_lights[s].light_matrix,
                    spot_lights[s].shadow_map,
                    spot_lights[s].transmittance_map,
                    plane,
                    transpose(light_rot) * (frag_position - position),
                    tile
                );
            }
        }
#endif
        color.xyz += res;
    }
    // The occlusion map scales the light that reaches a point from all around it (the ambient light and the
    // environment), the shadows darkening the light of the lamps already
    float occlusion = 1.0;
#ifdef HAS_OCCLUSION_TEX
    occlusion = texture(material.occlusion_texture, uv_0).r;
#endif
    color.xyz += occlusion * (1.0 - transmission) * base_color.xyz * ambient_light;

    vec3 env = occlusion * mix(ambient_light, sky, smoothstep(-0.1, 0.1, reflect(-v, n).z));
    float nv_env = clamp(abs(dot(n, v)), 0.0, 1.0);

    // A metal diffuses no light, so away from the highlights of the lights it only shows the environment it mirrors. A
    // rough metal already spreads the light of the lamps over its whole surface, so the mirrored environment fades with
    // the roughness. The analytical fit of the environment BRDF integrates the specular lobe for the roughness and the
    // view angle.
    vec4 env_r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    float env_a = min(env_r.x * env_r.x, exp2(-9.28 * nv_env)) * env_r.x + env_r.y;
    vec2 env_ab = vec2(-1.04, 1.04) * env_a + env_r.zw;
    float smoothness = 1.0 - roughness;
    // A reflective floor mirrors the scene, rendered into 'floor_tex' through the floor, with the share of the light
    // that its surface reflects. A rough floor blurs the mirror image, sampled at a coarser level of detail. Away from
    // the mirrored geometry, which the alpha of the mirror image covers, the floor shows the environment as any
    // surface does. The program of the floor alone holds the lookup: a texture fetch in a program changes how some
    // software renderers compute its depth, which must match that of the other programs.
    float mirror_coverage = 0.0;
    vec3 mirror = vec3(0.0);
#ifdef REFLECTIVE_FLOOR
    vec4 mirror_texel = textureLod(floor_tex, gl_FragCoord.xy / screen_size, 4.0 * roughness * roughness);
    mirror_coverage = mirror_texel.a;
    mirror = srgb_to_linear(vec4(mirror_texel.rgb / max(mirror_coverage, 1e-4), 1.0)).rgb;
#endif
    vec3 env_reflected = (1.0 - mirror_coverage) * metallic * smoothness * smoothness * env + mirror_coverage * mirror;
    color.xyz += (f0 * env_ab.x + env_ab.y) * env_reflected;

    // A transmissive surface reflects more of the environment at grazing angles. The reflected share caps at the
    // smoothness of the surface, a rough surface scattering its reflection away.
    vec3 transmittance = vec3(0.0);
    if (transmission > 0.0) {
        vec3 fresnel = f0 + (max(vec3(smoothness), f0) - f0) * pow(1.0 - nv_env, 5.0);
        color.xyz += transmission * fresnel * env;
        transmittance = transmission * (1.0 - fresnel) * base_color.rgb;
    }

    // Apply emissive map. 'emissive' already folds in the factor, so add it directly rather than scaling by the
    // factor a second time.
    vec3 emissive = material.emissive_factor;
#ifdef HAS_EMISSIVE_TEX
#ifdef EMISSIVE_TEX_ARRAY
    // An emissive texture array holds linear values
    emissive *= texture(material.emissive_texture, vec3(uv_0, material.emissive_layer)).rgb;
#else
    emissive *= srgb_to_linear(texture(material.emissive_texture, uv_0)).rgb;
#endif
#endif
    color.xyz += emissive;

    frag_color = clamp(vec4(linear_to_srgb(color).rgb, color.a * base_color.a), 0.0, 1.0);
    // The blending runs on sRGB values, where scaling the background by the encoded transmittance approximates the
    // encoding of the attenuated background. The background shows unchanged through the share of the fragment that its
    // alpha leaves uncovered.
    float coverage = base_color.a;
    frag_transmittance = vec4(1.0 - coverage + coverage * linear_to_srgb(vec4(transmittance, 1.0)).rgb, 1.0);
    if (transmission > 0.0) {
        frag_color.rgb *= coverage;
    }
}
