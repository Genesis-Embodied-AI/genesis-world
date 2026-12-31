#version 330 core

layout(location = 0) in vec4 glyph_xyuv;

uniform mat4 projection;

out vec2 glyph_uv;

void main()
{
    glyph_uv = glyph_xyuv.zw;
    gl_Position = projection * vec4(glyph_xyuv.xy, 0.0, 1.0);
}
