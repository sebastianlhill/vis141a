#!/bin/bash
set -e
cd "$(dirname "$0")"

# Single window, maximized to the work area instead of fullscreen.
export VIZ_NO_FULLSCREEN=1

exec ./program
