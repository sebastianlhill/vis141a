#!/bin/bash
set -e
cd "$(dirname "$0")"

# One large window, live ggml producer, prompt typed in the ImGui box.
export VIZ_NP=1
export VIZ_TILE_W="${VIZ_TILE_W:-1280}"
export VIZ_TILE_H="${VIZ_TILE_H:-720}"

exec ./run_local_wall.sh
