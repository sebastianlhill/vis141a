#version 330 core

in float vSide;
flat in float vSeq;
in float vDist;
out vec4 FragColor;

uniform float uTime;
uniform float uRevealSeconds;

uniform float uPathOpacity;
uniform float uPathHead;
uniform float uPathFade;

void main() {
    float progress = clamp(uTime / max(uRevealSeconds, 0.001), 0.0, 1.0);

    // lines start nearly invisible and brighten as the wavefront passes
    float reveal = (uPathFade > 0.0)
        ? smoothstep(0.0, uPathFade, progress - vSeq)
        : step(0.0, progress - vSeq);
    if (reveal <= 0.0) discard;

    float blur = clamp((vDist - 1.5) / 5.5, 0.0, 1.0);

    float d    = abs(vSide);
    float glow = exp(-5.0 * d * d);

    float alpha = glow * uPathOpacity * reveal * mix(1.0, 0.5, blur);

    // extra brightness exactly at the currently-drawing wavefront
    float x    = (progress - vSeq) / 0.015;
    float head = exp(-x * x);
    alpha += glow * head * uPathHead * reveal;

    FragColor = vec4(vec3(1.0), alpha);
}
