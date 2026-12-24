#version 330 core
///////////////////////////////////////////////////////////////////////////////
// Structs
///////////////////////////////////////////////////////////////////////////////

// The shadow map of a directional light
struct PlanarShadow {
    sampler2DShadow shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the depth of the nearest one
    sampler2D transmittance_map;
    mat4 light_matrix;
};

#ifdef SPOT_LIGHT_SHADOWS
// The shadow maps of a spot light, side by side in each texture
struct SpotShadow {
    sampler2DShadow shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the distance of the nearest one
    sampler2D transmittance_map;
    // One per map, zero for the maps that the light lacks
    mat4 light_matrix[N_SPOT_WIDE_MAPS];
};
#endif

// The shadow maps of a point light
struct CubeShadow {
    samplerCube shadow_map;
    // The share of each color of the light that transparent surfaces let through, and the distance of the nearest one
    samplerCube transmittance_map;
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
uniform PlanarShadow directional_lights[MAX_DIRECTIONAL_LIGHTS];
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
// the lights of the environment of each instance, and draws the shadow maps from where the lights stand in this one.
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

// Percentage-closer filtering over a 3x3 texel neighborhood. Each tap is one fetch: the sampler compares the reference
// depth against the four texels around the tap and blends the outcomes bilinearly (see the depth textures in
// texture.py), the result a fetch of each texel followed by the comparison and the blend in the shader would give.
float PCF(sampler2DShadow shadow_map, vec3 coords){
    vec2 texel_size = 1.0 / vec2(textureSize(shadow_map, 0));
    float result = 0.0;
    for(int x=-1; x<=1; x++){
        for(int y=-1; y<=1; y++){
            result += texture(shadow_map, coords + vec3(vec2(x, y) * texel_size, 0.0));
        }
    }
    return result / 9.0;
}

// The coordinates of the fragment in the shadow map of a light, its depth moved toward the light by the bias
vec3 shadow_coords(mat4 light_matrix, float nl)
{
    vec4 proj_coords = light_matrix * vec4(frag_position, 1.0);
    vec3 light_coords = proj_coords.xyz / proj_coords.w * 0.5 + 0.5;
    light_coords.z -= max(0.001 * (1.0 - nl), 0.0001) / proj_coords.w;
    return light_coords;
}

// The share of each color of the light that reaches the fragment past the shadows and through the transparent surfaces
vec3 planar_visibility(mat4 light_matrix, sampler2DShadow shadow_map, sampler2D transmittance_map, float nl)
{
    vec3 light_coords = shadow_coords(light_matrix, nl);
    vec4 transmittance = texture(transmittance_map, light_coords.xy);
    vec3 transmitted = light_coords.z > transmittance.a ? transmittance.rgb : vec3(1.0);
    return (1.0 - PCF(shadow_map, light_coords)) * transmitted;
}

#ifdef SPOT_LIGHT_SHADOWS
// The same share for a spot light, read from the first of its maps that sees the fragment
vec3 spot_visibility(
    mat4 light_matrix[N_SPOT_WIDE_MAPS],
    sampler2DShadow shadow_map,
    sampler2D transmittance_map,
    vec3 n,
    vec3 light_to_frag
)
{
    vec2 size = vec2(textureSize(shadow_map, 0));
    // The filters of both textures stay within the map up to this share of its half-width
    float inside = 1.0 - 2.0 * size.x / (size.y * float(textureSize(transmittance_map, 0).x));
    for (int i = 0; i < N_SPOT_WIDE_MAPS; i++) {
        vec4 coords = light_matrix[i] * vec4(frag_position, 1.0);
        if (coords.w <= 0.0 || max(abs(coords.x), abs(coords.y)) > inside * coords.w) {
            continue;
        }
        // The inverse of the distance along the axis of the map is linear over the map on a flat surface, which gives
        // its change over the 2 texels that the filter reaches. The bias adds 0.2% of it.
        mat4 rows = transpose(light_matrix[i]);
        vec2 gradient = vec2(dot(n, cross(rows[1].xyz, rows[3].xyz)), dot(n, cross(rows[3].xyz, rows[0].xyz)));
        gradient /= dot(rows[0].xyz, cross(rows[1].xyz, rows[3].xyz)) * max(abs(dot(n, light_to_frag)), 1e-6);
        float inv_dist = 1.002 / coords.w + 4.0 / size.y * (abs(gradient.x) + abs(gradient.y));
        // The depth encoded as the shadow map holds it, less its rounding (see mesh_depth.frag)
        float depth = 1.0 / (1.0 + inv_dist) - 2.4e-7;
        vec2 uv = coords.xy / coords.w * 0.5 + 0.5;
        uv.x = (uv.x + float(i)) * size.y / size.x;
        vec4 transmittance = texture(transmittance_map, uv);
        vec3 transmitted = -inv_dist > transmittance.a ? transmittance.rgb : vec3(1.0);
        return (1.0 - PCF(shadow_map, vec3(uv, depth))) * transmitted;
    }
    return vec3(1.0);
}
#endif

// Percentage-closer filtering over the 4x4 texels around the fragment, along the axes of the face of the cube map it
// falls on, which softens the edges of the shadow as the filtering of the other shadow maps does
float point_PCF(samplerCube shadow_map, vec3 frag_to_light, float bias)
{
    // The distance encoded as the shadow map holds it (see mesh_depth.frag)
    float dist_biased = length(frag_to_light) - bias;
    float depth = dist_biased / (1.0 + dist_biased);
    vec3 axes = abs(frag_to_light);
    float major = max(axes.x, max(axes.y, axes.z));
    vec3 u = axes.x >= major ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 w = axes.z >= major ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    // A face spans twice the major coordinate of the direction over its width in texels
    float texel = 2.0 * major / float(textureSize(shadow_map, 0).x);
    float shadow = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            vec3 offset = ((float(i) - 1.5) * u + (float(j) - 1.5) * w) * texel;
            shadow += depth > texture(shadow_map, frag_to_light + offset).r ? 1.0 : 0.0;
        }
    }
    return shadow / 16.0;
}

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
    vec4 offset_shared_slots = texelFetch(lights, env_texel);
    vec3 grid_offset = env_offset_scale * offset_shared_slots.xyz;
    int shared_slots = int(offset_shared_slots.w + 0.5);
    for (int i = 0; i < n_lights; i++) {
        int texel = 1 + 3 * i;
        vec4 kind_inner_outer_range = texelFetch(lights, texel);
        vec4 slot_shape_area = texelFetch(lights, texel + 1);
        vec4 radiance_x_axis = texelFetch(lights, env_texel + 1 + i);
        vec4 position_x_axis = texelFetch(lights, poses_texel + 2 * i);
        vec4 direction_x_axis = texelFetch(lights, poses_texel + 2 * i + 1);
        vec3 direction = direction_x_axis.xyz;
        float range = kind_inner_outer_range.w;
        int shadow_slot = int(floor(slot_shape_area.x + 0.5));
        int kind = int(kind_inner_outer_range.x + 0.5);
        // The shadow maps are drawn from where the light stands in the environment of 'lights_row', and hold for the
        // environments sharing them alone
        if (row != lights_row && shadow_slot >= 0 && (kind != 0 || (shared_slots >> shadow_slot & 1) == 0)) {
            shadow_slot = -1;
        }
        vec3 position = kind == 0 ? position_x_axis.xyz : position_x_axis.xyz + grid_offset;
        // An area light casts the shadows of a point light at its center
        int shadow_kind = kind == 3 ? 1 : kind;
        vec3 radiance = radiance_x_axis.xyz;
        // The direction toward the light
        vec3 l = normalize(-1.0 * direction);
        float dist = 0.0;
        if (kind == 0) {
            sky += 0.5 * radiance * max(-direction.z, 0.0) / PI;
        } else if (kind == 3) {
            // An area light lights the point as a point light standing at the point of its shape facing it, with the
            // intensity of the shape seen from the point: its luminance times its area projected along the direction
            // to the point. Dividing by sqrt((d^2 + a^2) * (d^2 + b^2)) rather than the squared distance d^2, a and b
            // being the semi-axes of an ellipse of that area, keeps the irradiance below pi times the luminance, its
            // value next to an infinite emitting plane, and makes it exact on the axis of a disc or an ellipse.
            vec3 z_axis = -direction;
            vec3 x_axis = vec3(position_x_axis.w, direction_x_axis.w, radiance_x_axis.w);
            mat3 light_rot = mat3(x_axis, cross(z_axis, x_axis), z_axis);
            vec3 p = transpose(light_rot) * (frag_position - position);
            int shape = int(slot_shape_area.y + 0.5);
            vec3 dims = texelFetch(lights, texel + 2).xyz;
            vec3 closest = vec3(0.0);
            if (shape == 0) {
                closest.xy = clamp(p.xy, -dims.xy, dims.xy);
            } else if (shape == 1) {
                vec2 q = p.xy / dims.xy;
                closest.xy = dims.xy * q / max(length(q), 1.0);
            } else if (shape == 2) {
                vec3 q = p / dims;
                closest = dims * q / max(length(q), 1e-6);
            } else {
                vec2 q = p.yz / dims.yz;
                closest = vec3(clamp(p.x, -dims.x, dims.x), dims.yz * q / max(length(q), 1e-6));
            }
            // The direction from the shape to the point, zero for a point on the shape, which it then leaves unlit
            vec3 u = (p - closest) / max(length(p - closest), 1e-6);
            float area_seen;
            // The squared semi-axes of the ellipse of the area seen, which has the area and proportions of a rectangle
            vec2 axes_sq;
            if (shape <= 1) {
                float cos_u = max(-u.z, 0.0);
                area_seen = slot_shape_area.z * cos_u;
                axes_sq = (shape == 0 ? 4.0 / PI : 1.0) * dims.xy * dims.xy * cos_u;
            } else if (shape == 2) {
                area_seen = PI * dims.x * dims.y * dims.z * length(u / dims);
                axes_sq = vec2(area_seen / PI);
            } else {
                float half_width = length(vec2(dims.y * u.z, dims.z * u.y));
                area_seen = 4.0 * dims.x * half_width;
                axes_sq = 4.0 / PI * vec2(dims.x * dims.x, half_width * half_width);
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

        // GLSL 3.30 indexes an array of samplers with constants alone, unlike a slot read from a texture. Each loop
        // tests every slot instead, relying on the driver to unroll it.
        float nl = clamp(dot(n, l), 0.0, 1.0);
#ifdef DIRECTIONAL_LIGHT_SHADOWS
        for (int s = 0; s < MAX_DIRECTIONAL_LIGHTS; s++) {
            if (shadow_kind == 0 && s == shadow_slot) {
                res *= planar_visibility(
                    directional_lights[s].light_matrix,
                    directional_lights[s].shadow_map,
                    directional_lights[s].transmittance_map,
                    nl
                );
            }
        }
#endif
#ifdef POINT_LIGHT_SHADOWS
        for (int s = 0; s < MAX_POINT_LIGHTS; s++) {
            if (shadow_kind == 1 && s == shadow_slot) {
                vec3 light_to_frag = frag_position - position;
                // The depth compared is the distance to the center of an area light, which 'l' may point away from
                float light_dist = length(light_to_frag);
                float cos_light = clamp(-dot(n, light_to_frag) / light_dist, 0.01, 1.0);
                // The texels widen with the distance, and the filter reads the distance up to 3 texels away, which the
                // slope of the surface changes in proportion. The bias adds 0.2% of the distance to it.
                float texel = 2.0 * light_dist / float(textureSize(point_lights[s].shadow_map, 0).x);
                float slope = sqrt(1.0 - cos_light * cos_light) / cos_light;
                float bias = 0.002 * light_dist + 3.0 * texel * slope;
                // The encoding of the shadow map rounds the distance by a step growing with its square (see
                // mesh_depth.frag)
                bias += 2.4e-7 * (1.0 + light_dist) * (1.0 + light_dist);
                float shadow = point_PCF(point_lights[s].shadow_map, light_to_frag, bias);
                vec4 transmittance = texture(point_lights[s].transmittance_map, light_to_frag);
                // The transmittance map holds the distance to the center of the light (see mesh_depth.frag)
                bool is_behind = -1.0 / max(light_dist - bias, 1e-6) > transmittance.a;
                vec3 transmitted = is_behind ? transmittance.rgb : vec3(1.0);
                res *= (1.0 - shadow) * transmitted;
            }
        }
#endif
#ifdef SPOT_LIGHT_SHADOWS
        for (int s = 0; s < MAX_SPOT_LIGHTS; s++) {
            if (shadow_kind == 2 && s == shadow_slot) {
                res *= spot_visibility(
                    spot_lights[s].light_matrix,
                    spot_lights[s].shadow_map,
                    spot_lights[s].transmittance_map,
                    n,
                    frag_position - position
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
