#!/bin/bash
set -e
cd "$(dirname "$0")"

# Deterministic 768-d fake tokens in a large Lissajous shape.
# No model, no saved file, no ggml child.
export VIZ_FAKE_TOKENS=1
export VIZ_FAKE_COUNT="${VIZ_FAKE_COUNT:-200}"
export VIZ_SHOW_BOUNDS=1
exec ./run_local_wall.sh
