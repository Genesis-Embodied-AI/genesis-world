#version 330 core

in vec2 glyph_uv;

uniform sampler2D text;
uniform vec4 text_color;

out vec4 out_color;

void main()
{
    float alpha = texture(text, glyph_uv).r;
    out_color = vec4(text_color.rgb, text_color.a * alpha);
}
