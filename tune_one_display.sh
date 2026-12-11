#!/bin/bash
set -e
cd "$(dirname "$0")"

# One large window for tuning with the ImGui parameter panel.
export VIZ_NP=1
export VIZ_TILE_W="${VIZ_TILE_W:-1280}"
export VIZ_TILE_H="${VIZ_TILE_H:-720}"
export VIZ_UI_SCALE="${VIZ_UI_SCALE:-1}"

# Saved tokens, no model.
export VIZ_NO_GPT2=1
export VIZ_REPLAY=1
export VIZ_SHOW_BOUNDS="${VIZ_SHOW_BOUNDS:-1}"

exec ./run_local_wall.sh
