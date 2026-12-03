#version 330 core

in float vSide;
flat in float vSeq;
in float vDist;
out vec4 FragColor;

uniform float uTime;
uniform float uRevealSeconds;

// Low per-line contribution: additive blending makes overlaps brighter,
// so regions where many lines cross read as denser / more common.
const float kLineOpacity = 0.8;
const float kHeadBoost   = 0.5;
const float kRevealFade  = 0.0;   // fade-in length in sequence units

void main() {
    float progress = clamp(uTime / max(uRevealSeconds, 0.001), 0.0, 1.0);

    // lines start nearly invisible and brighten as the wavefront passes
    float reveal = (kRevealFade > 0.0)
        ? smoothstep(0.0, kRevealFade, progress - vSeq)
        : step(0.0, progress - vSeq);
    if (reveal <= 0.0) discard;

    float blur = clamp((vDist - 1.5) / 5.5, 0.0, 1.0);

    float d    = abs(vSide);
    float glow = exp(-5.0 * d * d);

    float alpha = glow * kLineOpacity * reveal * mix(1.0, 0.5, blur);

    // extra brightness exactly at the currently-drawing wavefront
    float x    = (progress - vSeq) / 0.015;
    float head = exp(-x * x);
    alpha += glow * head * kHeadBoost * reveal;

    FragColor = vec4(vec3(1.0), alpha);
}
