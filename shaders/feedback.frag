#version 330 core

in vec2 fragCoord;
out vec4 FragColor;

uniform sampler2D uScene;
uniform sampler2D uHistory;
uniform float uDecay;

void main() {
    vec3 scene   = texture(uScene,   fragCoord).rgb;
    vec3 history = texture(uHistory, fragCoord).rgb;

    // max() gives an afterimage without unbounded additive saturation
    vec3 col = max(scene, history * uDecay);

    FragColor = vec4(col, 1.0);
}
