"""Locate the CMR worktree locally, or use the standard sibling checkout."""
import os
from pathlib import Path

I4H = Path(os.environ.get("I4H_ROOT", Path(__file__).resolve().parents[3] / "i4h")).resolve()
WORKTREE = I4H / "i4h-physics-simulation-worktrees/open-h-cmr-cases"
PHYSICS = WORKTREE if (WORKTREE / "numerical_sim").is_dir() else I4H / "i4h-physics-simulation"
NUM = PHYSICS / "numerical_sim"

if __name__ == "__main__":
    print(NUM)

if os.environ.get('I4H_NUM'):
    NUM = Path(os.environ['I4H_NUM']).resolve()
    PHYSICS = NUM.parent
