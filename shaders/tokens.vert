#version 330 core

// One texel per token, sampled by gl_VertexID. Expected format GL_RGBA32F:
//   xyz = world position
//   w   = normalized sequence position, [0,1]

uniform mat4          uViewProj;
uniform mat4          uView;
uniform vec4          uTileRect;   // xy = global UV origin, zw = global UV size
uniform samplerBuffer uTokens;
uniform float         uPointSize;
uniform float         uSceneZoom;
uniform vec2          uScenePan;

flat out float vValue;
flat out float vSeq;
flat out float vDist;

vec2 tileNDC(vec2 ndc) {
    ndc *= 2;
    vec2 uv  = ndc * 0.5 + 0.5;
    vec2 uvT = (uv - uTileRect.xy) / uTileRect.zw;
    return uvT * 2.0 - 1.0;
}

void main() {
    vec4 tok = texelFetch(uTokens, gl_VertexID);
    vec3 world = tok.xyz;

    vec4 clip = uViewProj * vec4(world, 1);
    vec2 ndc  = clip.xy / max(clip.w, 1e-6);
    ndc = ndc * uSceneZoom + uScenePan;
    vec2 ndcT = tileNDC(ndc);

    float dist = -(uView * vec4(world, 1.0)).z;
    float blur = clamp((dist - 1.5) / 5.5, 0.0, 1.0);

    gl_Position  = vec4(ndcT * clip.w, clip.z, clip.w);
    gl_PointSize = uPointSize * (0.8 + 0.4 * tok.w) * (1.0 + 2.0 * blur);

    vValue = tok.w;
    vSeq   = tok.w;
    vDist  = dist;
}
