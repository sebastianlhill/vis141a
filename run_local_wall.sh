#!/bin/bash
set -e
cd "$(dirname "$0")"

NP="${VIZ_NP:-4}"
TILE_W="${VIZ_TILE_W:-500}"
TILE_H="${VIZ_TILE_H:-380}"

export VIZ_LOCAL_WALL=1
export VIZ_TILE_W="$TILE_W"
export VIZ_TILE_H="$TILE_H"
export VIZ_SHOW_BOUNDS="${VIZ_SHOW_BOUNDS:-1}"
export DISPLAY="${DISPLAY:-:0}"

echo "Local wall: ${NP} display processes, tile ${TILE_W}x${TILE_H}"

EXTRA=()
if [ -n "${VIZ_NO_GPT2:-}" ]; then EXTRA+=(-x VIZ_NO_GPT2); fi
if [ -n "${VIZ_REPLAY:-}" ]; then EXTRA+=(-x VIZ_REPLAY); fi
if [ -n "${VIZ_FAKE_TOKENS:-}" ]; then EXTRA+=(-x VIZ_FAKE_TOKENS); fi
if [ -n "${VIZ_FAKE_COUNT:-}" ]; then EXTRA+=(-x VIZ_FAKE_COUNT); fi
if [ -n "${VIZ_SHOW_BOUNDS:-}" ]; then EXTRA+=(-x VIZ_SHOW_BOUNDS); fi
if [ -n "${VIZ_UI_SCALE:-}" ]; then EXTRA+=(-x VIZ_UI_SCALE); fi

exec mpiexec -np "$NP" \
  -x DISPLAY \
  -x VIZ_LOCAL_WALL \
  -x VIZ_TILE_W \
  -x VIZ_TILE_H \
  "${EXTRA[@]}" \
  ./program
