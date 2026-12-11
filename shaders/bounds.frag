#version 330 core

out vec4 FragColor;
uniform vec4 uBoundsColor;

void main() {
    FragColor = uBoundsColor;
}
