#!/bin/bash
set -e
cd "$(dirname "$0")"

export DISPLAY="${DISPLAY:-:0}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"

exec mpiexec -np 1 \
    -x DISPLAY \
    -x WAYLAND_DISPLAY \
    ./program
