#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export CMR_CASE=${1:-03}
case "$CMR_CASE" in 03|08|12) ;; *) echo 'Expected 03, 08 or 12' >&2; exit 2;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONFAULTHANDLER=1
python_bin=${ASTRA_PYTHON:-"$HOME/.venvs/astra/bin/python"}
for stage in reconstruct mesh bundle; do
    "$python_bin" "$here/src/$stage.py"
done
