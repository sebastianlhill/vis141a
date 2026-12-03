#version 330 core
in vec2 fragCoord;
out vec4 FragColor;

uniform vec2 uTileOffset;  // top-left of this tile in global pixels
uniform vec2 uTileSize;    // size of this tile in pixels
uniform vec2 uGlobalSize;  // total wall size in pixels
uniform vec2 uTileIndex;   // (col, row) of this tile
uniform vec2 uGridSize;    // (cols, rows)
uniform float u_time;

void main() {
    // Local pixels, top-left origin (flip fragCoord.y)
    vec2 localPx  = vec2(fragCoord.x, 1.0 - fragCoord.y) * uTileSize;
    vec2 globalPx = uTileOffset + localPx;
    vec2 uv       = globalPx / uGlobalSize;   // 0..1 across the entire wall

    vec3 col = vec3(0,0,0);

    FragColor = vec4(col, 1.0);
}
