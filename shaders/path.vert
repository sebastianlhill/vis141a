#version 330 core

// One tapered quad per sub-segment of a quadratic Bezier in 3D.
// gl_InstanceID = edge * SEGMENTS + segment, gl_VertexID = 0..5.

const int SEGMENTS = 12;   // must match kPathSegments in renderer.cpp

uniform mat4          uViewProj;
uniform mat4          uView;
uniform vec4          uTileRect;   // xy = global UV origin, zw = global UV size
uniform vec2          uGlobalSize;
uniform samplerBuffer uTokens;
uniform usamplerBuffer uEdges;
uniform float         uPathThick;      // width at the endpoints (pixels)
uniform float         uPathThin;       // width in the middle (pixels)
uniform float         uPathCurvature;  // sideways bend as a fraction of edge length
uniform float         uSceneZoom;
uniform vec2          uScenePan;

out float vSide;
flat out float vSeq;
out float vDist;

vec3 bez(vec3 a, vec3 c, vec3 b, float t) {
    float it = 1.0 - t;
    return it*it*a + 2.0*it*t*c + t*t*b;
}

float width_at(float u) {
    float s = abs(2.0*u - 1.0);   // 1 at the endpoints, 0 in the middle
    return uPathThin + (uPathThick - uPathThin) * s * s;
}

vec2 tileNDC(vec2 ndc) {
    vec2 uv  = ndc * 0.5 + 0.5;
    vec2 uvT = (uv - uTileRect.xy) / uTileRect.zw;
    return uvT * 2.0 - 1.0;
}

void main() {
    int edge = gl_InstanceID / SEGMENTS;
    int seg  = gl_InstanceID % SEGMENTS;

    float t0 = float(seg)     / float(SEGMENTS);
    float t1 = float(seg + 1) / float(SEGMENTS);

    ivec2 e = ivec2(texelFetch(uEdges, edge).xy);
    vec4 tokA = texelFetch(uTokens, e.x);
    vec4 tokB = texelFetch(uTokens, e.y);

    vec3 a   = tokA.xyz;
    vec3 b   = tokB.xyz;
    vec3 mid = 0.5*(a + b);
    vec3 d   = b - a;
    float len = length(d);

    vec3 perp = vec3(1.0, 0.0, 0.0);
    if (len > 1e-6) {
        vec3 side = cross(d / len, vec3(0.0, 1.0, 0.0));
        if (length(side) > 1e-5) perp = normalize(side);
    }

    float r    = fract(float(edge) * 0.6180339887);
    float bend = (r * 2.0 - 1.0) * uPathCurvature;
    vec3  c    = mid + perp * bend * len;

    vec3 p0 = bez(a, c, b, t0);
    vec3 p1 = bez(a, c, b, t1);

    vec4 c0 = uViewProj * vec4(p0, 1.0);
    vec4 c1 = uViewProj * vec4(p1, 1.0);
    vec2 ndc0 = c0.xy / max(c0.w, 1e-6);
    vec2 ndc1 = c1.xy / max(c1.w, 1e-6);
    ndc0 = ndc0 * uSceneZoom + uScenePan;
    ndc1 = ndc1 * uSceneZoom + uScenePan;

    // expand in screen pixels so thickness stays consistent on the wall
    vec2 px0 = ndc0 * 0.5 * uGlobalSize;
    vec2 px1 = ndc1 * 0.5 * uGlobalSize;
    vec2 dp  = px1 - px0;
    float plen = length(dp);
    vec2 perpS = (plen > 1e-6) ? vec2(-dp.y, dp.x) / plen : vec2(0.0, 1.0);

    float w0 = 0.5 * width_at(t0);
    float w1 = 0.5 * width_at(t1);

    int   v    = gl_VertexID;
    bool  atB  = (v == 1) || (v == 2) || (v == 4);
    float side = (v == 0 || v == 1 || v == 3) ? -1.0 : 1.0;

    vec2  ndc   = atB ? ndc1 : ndc0;
    float w     = atB ? w1 : w0;
    float wclip = atB ? c1.w : c0.w;
    float zclip = atB ? c1.z : c0.z;

    vec2 off = perpS * (w * side) * (2.0 / uGlobalSize);
    ndc += off;

    vec2 ndcT = tileNDC(ndc);
    gl_Position = vec4(ndcT * wclip, zclip, wclip);

    vec3 pw = atB ? p1 : p0;
    vDist = -(uView * vec4(pw, 1.0)).z;
    vSide = side;
    vSeq  = max(tokA.w, tokB.w);   // wait for both endpoints to be drawn
}
