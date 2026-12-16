#!/usr/bin/env bash
# Bind both validation and launch to the approved existing physics worktree.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
bin=${I4H_ROOT:-"$here/../../i4h"}/i4h-standalone-simulator/.venv/bin
num=$("$bin/python" "$here/../v8/src/physics_path.py")
export I4H_DATA="$num/data"
export PYTHONPATH="$num/physics/src:$num/surgical/src:$num/endoluminal/src:$num/assessment/src:$num/host/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$bin/python" "$@"
