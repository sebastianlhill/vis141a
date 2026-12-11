#version 330 core

in vec2 fragCoord;
out vec4 FragColor;

uniform vec2  uTileOffset;   // expanded tile top-left, global pixels
uniform vec2  uTileSize;     // expanded tile size, pixels
uniform vec2  uGlobalSize;   // full wall size, pixels
uniform float uTime;

void main() {
    vec2 local = vec2(fragCoord.x, 1.0 - fragCoord.y) * uTileSize;
    vec2 g     = uTileOffset + local;
    vec2 uv    = g / uGlobalSize;

    vec2 cell = floor(g / 64.0);
    float checker = mod(cell.x + cell.y, 2.0);

    vec3 col = mix(vec3(0.08, 0.12, 0.30),
                   vec3(0.55, 0.15, 0.20), checker);
    col *= 0.35 + 0.65 * uv.y;

    // Global grid lines: should line up across every tile.
    vec2 gp = mod(g, 100.0);
    float line = (gp.x < 2.0 || gp.y < 2.0) ? 1.0 : 0.0;
    col = mix(col, vec3(0.9), line * 0.6);

    // Moving diagonal wave: also continuous across tiles.
    float wave = 0.5 + 0.5 * sin((g.x + g.y) * 0.015 - uTime * 2.0);
    col += 0.25 * wave;

    FragColor = vec4(col, 1.0);
}
