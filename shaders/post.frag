#version 330 core

in vec2 fragCoord;
out vec4 FragColor;

uniform sampler2D uScene;
uniform vec2 uSampleOrigin;   // margin / scene size
uniform vec2 uSampleScale;    // tile size / scene size
uniform vec2 uTexel;          // 1 / scene size
uniform vec2 uGlobalSize;     // wall size in pixels
uniform vec2 uTileOffset;     // tile top-left in wall pixels
uniform vec2 uTileSize;       // tile size in pixels
uniform float uBlurRadius;    // in scene pixels
uniform float uChroma;        // chromatic offset scale in scene pixels

vec3 blurAt(vec2 uv) {
    vec2 r = uTexel * uBlurRadius;
    vec3 c = texture(uScene, uv).rgb * 0.40;
    c += texture(uScene, uv + vec2( r.x, 0.0)).rgb * 0.15;
    c += texture(uScene, uv + vec2(-r.x, 0.0)).rgb * 0.15;
    c += texture(uScene, uv + vec2(0.0,  r.y)).rgb * 0.15;
    c += texture(uScene, uv + vec2(0.0, -r.y)).rgb * 0.15;
    return c;
}

void main() {
    // centre crop of the overscanned scene target
    vec2 uv = uSampleOrigin + fragCoord * uSampleScale;

    // global wall position (y down, matching the scene's pixel space)
    vec2 globalPx = uTileOffset + vec2(fragCoord.x, 1.0 - fragCoord.y) * uTileSize;
    vec2 g = globalPx / uGlobalSize - 0.5;

    // aspect-correct radial direction, centred on the wall
    float aspect = uGlobalSize.x / uGlobalSize.y;
    vec2 p = vec2(g.x * aspect, g.y);
    vec2 ca = p * (uChroma * uTexel);

    vec3 col;
    col.r = blurAt(uv + ca).r;
    col.g = blurAt(uv).g;
    col.b = blurAt(uv - ca).b;

    FragColor = vec4(col, 1.0);
}
