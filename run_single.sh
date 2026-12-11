#!/bin/bash
set -e
cd "$(dirname "$0")"

# Single process without mpiexec. Useful locally when /dev/tty is not
# available under the MPI launcher.
export DISPLAY="${DISPLAY:-:0}"
exec ./program
