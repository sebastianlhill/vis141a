#!/bin/bash
set -e
cd "$(dirname "$0")"

# Use the logical output size so each of the 4 processes gets a full-screen
# tile, while still rendering the 2x2 global wall. Alt-tab between windows to
# inspect each grid position.
geom=""
if command -v kscreen-doctor >/dev/null 2>&1; then
    geom=$(kscreen-doctor -o 2>/dev/null |
           sed 's/\x1b\[[0-9;]*m//g' |
           awk '/Geometry:/{ print $3; exit }')
fi

if [ -n "$geom" ]; then
    export VIZ_TILE_W="${VIZ_TILE_W:-${geom%x*}}"
    export VIZ_TILE_H="${VIZ_TILE_H:-${geom#*x}}"
fi

export VIZ_NP=4
export VIZ_UI_SCALE="${VIZ_UI_SCALE:-2}"
export VIZ_SHOW_BOUNDS="${VIZ_SHOW_BOUNDS:-1}"

exec ./run_local_wall.sh
