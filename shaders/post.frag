#version 330 core

in vec2 fragCoord;
out vec4 FragColor;

uniform sampler2D uScene;
uniform vec2 uSampleOrigin;   // margin / scene size
uniform vec2 uSampleScale;    // tile size / scene size

void main() {
    // centre crop of the overscanned scene target
    vec2 uv = uSampleOrigin + fragCoord * uSampleScale;

    // luminance of the additive white-on-black layer becomes black ink on white
    vec3 col = texture(uScene, uv).rgb;
    float ink = dot(col, vec3(0.299, 0.587, 0.114));
    FragColor = vec4(vec3(1.0 - ink), 1.0);
}
