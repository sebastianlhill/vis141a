#version 330 core

in vec2 fragCoord;
out vec4 FragColor;

uniform sampler2D uScene;
uniform vec2 uSampleOrigin;   // margin / scene size
uniform vec2 uSampleScale;    // tile size / scene size
uniform vec2 uTexel;          // 1 / scene size
uniform float uChroma;        // chromatic offset in scene pixels
uniform int uInvert;

void main() {
    vec2 uv = uSampleOrigin + fragCoord * uSampleScale;
    vec2 ca = vec2(uChroma * uTexel.x, 0.0);

    vec3 col;
    col.r = texture(uScene, uv + ca).r;
    col.g = texture(uScene, uv).g;
    col.b = texture(uScene, uv - ca).b;

    if (uInvert != 0) col = 1.0 - col;

    FragColor = vec4(col, 1.0);
}
