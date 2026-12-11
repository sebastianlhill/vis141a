#version 330 core

layout(location = 0) in vec3 aPos;

uniform mat4 uViewProj;
uniform vec4 uTileRect;   // xy = global UV origin, zw = global UV size
uniform float uSceneZoom;
uniform vec2  uScenePan;

void main() {
    vec4 clip = uViewProj * vec4(aPos, 1.0);
    vec2 ndc  = clip.xy / max(clip.w, 1e-6);
    ndc = ndc * uSceneZoom + uScenePan;

    vec2 uv  = ndc * 0.5 + 0.5;
    vec2 uvT = (uv - uTileRect.xy) / uTileRect.zw;
    vec2 ndcT = uvT * 2.0 - 1.0;

    gl_Position = vec4(ndcT * clip.w, clip.z, clip.w);
}
