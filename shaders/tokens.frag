#version 330 core

flat in float vValue;
flat in float vSeq;
flat in float vDist;
out vec4 FragColor;

uniform float uTime;
uniform float uRevealSeconds;
uniform float uTokenOpacity;

vec3 palette(float t) {
    vec3 a = vec3(0.05, 0.10, 0.35);   // deep blue
    vec3 b = vec3(0.10, 0.75, 0.85);   // cyan
    vec3 c = vec3(1.00, 0.85, 0.30);   // yellow
    return t < 0.5 ? mix(a, b, t * 2.0)
                   : mix(b, c, (t - 0.5) * 2.0);
}

void main() {
    float progress = clamp(uTime / max(uRevealSeconds, 0.001), 0.0, 1.0);
    float reveal   = smoothstep(0.0, 0.015, progress - vSeq);
    if (reveal <= 0.0) discard;

    vec2  p  = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;

    float blur = clamp((vDist - 1.5) / 5.5, 0.0, 1.0);

    // near: crisp sprite, far: wide soft falloff
    float edge  = mix(0.55, 0.0, blur);
    float alpha = smoothstep(1.0, edge, r2);

    float t     = clamp(vValue, 0.0, 1.0);
    vec3  color = palette(t);

    // bright wavefront at the token currently being revealed
    float x    = (progress - vSeq) / 0.02;
    float head = exp(-x * x);
    color += vec3(0.8, 0.9, 1.0) * head * 0.8;

    color *= (0.7 + 0.6 * vSeq) * mix(1.0, 0.5, blur);
    FragColor = vec4(color, alpha * reveal * mix(1.0, 0.45, blur) * uTokenOpacity);
}
