#!/bin/bash
set -e
cd "$(dirname "$0")"

NP="${NP:-4}"
export TILE_W="${TILE_W:-480}"
export TILE_H="${TILE_H:-270}"
export DISPLAY="${DISPLAY:-:0}"

echo "MPI ImGui test: ${NP} windows, ${TILE_W}x${TILE_H} tiles"

exec mpiexec -np "$NP" \
    -x DISPLAY \
    -x TILE_W \
    -x TILE_H \
    ./mpi_imgui_test
