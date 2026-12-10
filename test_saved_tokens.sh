#!/bin/bash
set -e
cd "$(dirname "$0")"

# Replay saved resid_l8.bin frames forever, without running ggml.
export VIZ_NO_GPT2=1
export VIZ_REPLAY=1
exec ./run_local_wall.sh
