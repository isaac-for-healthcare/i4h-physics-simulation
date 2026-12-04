#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The catheter parity reference (scripts/parity/catheter.py --engine reference): catheter_vasculature_solver at this
# repo's v0.9.0 tag (the solver the i4h-workflows catheter-navigation reward branch installed from
# feature/newton-solverbase-isaaclab-integration; main has changed it since) on the old stack's warp-lang 1.13.0, with
# torch and numpy. The solver needs no Newton or Isaac Lab. Usage: scripts/parity/setup_reference.sh [DIR]
# (default .parity/reference). DIR/src is a detached Git worktree so the parity harness can verify provenance.
set -euo pipefail
REF=v0.9.0
REVISION=50056196775fc0ed8cca03bf16144fe71d183ca7  # catheter.py's REFERENCE_REVISION
DIR=${1:-.parity/reference}
ROOT=$(git rev-parse --show-toplevel)
if ! git -C "$ROOT" rev-parse -q --verify "$REF^{commit}" >/dev/null; then
    echo "setup_reference.sh: the reference $REF is not in this clone; fetch it and run again:" >&2
    echo "  git fetch --no-recurse-submodules origin tag $REF" >&2
    exit 1
fi
if [[ $(git -C "$ROOT" rev-parse "$REF^{commit}") != "$REVISION" ]]; then
    echo "setup_reference.sh: $REF must resolve to the pinned reference $REVISION" >&2
    exit 1
fi
if ! git -C "$ROOT" cat-file -e "$REF:physics_simulation/endoluminal/catheter-vasculature-solver"; then
    echo "setup_reference.sh: $REF has no catheter-vasculature-solver reference source" >&2
    exit 1
fi
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd -P)
if [[ -e "$DIR/src" || -L "$DIR/src" ]]; then
    if [[ ! -e "$DIR/src/.git" ]] ||
        [[ $(git -C "$DIR/src" rev-parse --show-toplevel) != "$DIR/src" ]] ||
        [[ $(git -C "$DIR/src" rev-parse HEAD) != "$REVISION" ]]; then
        echo "setup_reference.sh: $DIR/src is not a checkout of $REVISION; use a new DIR (existing files preserved)" >&2
        exit 1
    fi
    if [[ -n $(git -C "$DIR/src" status --porcelain --untracked-files=no) ]]; then
        echo "setup_reference.sh: $DIR/src has tracked changes; use a new DIR (existing files preserved)" >&2
        exit 1
    fi
else
    git -C "$ROOT" worktree add --detach "$DIR/src" "$REVISION"
fi
uv venv -q --python 3.12 "$DIR/venv"
VIRTUAL_ENV="$DIR/venv" uv pip install -q warp-lang==1.13.0 numpy torch
VIRTUAL_ENV="$DIR/venv" uv pip install -q --no-deps -e "$DIR/src/physics_simulation/endoluminal/catheter-vasculature-solver"
"$DIR/venv/bin/python" -c "import warp, catheter_vasculature_solver; print('reference ready: warp', warp.__version__)"
echo "run: $DIR/venv/bin/python scripts/parity/catheter.py run --engine reference --out parity/reference.npz"
