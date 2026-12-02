# Experimental liver grasp policy

Collect demonstrations, train a behavior-cloning policy and optionally fine-tune
with PPO on `liver_pinned_grasp_1x`. Requires CUDA, production data and RSL-RL 5.5.1.
This is a numerical experiment; tissue inversions and soft-attachment drift remain
limitations, and forces are not physically calibrated.

From `numerical_sim/`, prepare the workspace, then an isolated training overlay:

```bash
I4H_PYTHON="$PWD/.venv/bin/python" examples/liver_grasp/setup_training.sh
examples/liver_grasp/train.sh qualify --worlds 1 --episodes 25 \
  --data "$PWD/data" --output "$PWD/artifacts/liver-policy"
examples/liver_grasp/train.sh collect --worlds 16 --episodes 1000 \
  --data "$PWD/data" --output "$PWD/artifacts/liver-policy"
examples/liver_grasp/train.sh bc \
  --data "$PWD/data" --output "$PWD/artifacts/liver-policy"
examples/liver_grasp/train.sh evaluate --worlds 16 \
  --data "$PWD/data" --output "$PWD/artifacts/liver-policy" \
  --checkpoint "$PWD/artifacts/liver-policy/bc_best.pt"
```

Use a new output directory for each experiment. Snapshots, datasets and checkpoints
are generated locally and are not distributed. Setup adds the dependencies in
[requirements-training.txt](requirements-training.txt) without upgrading the base environment.

Actions are XYZ root increments plus grip at 30 Hz; physics runs at 60 Hz. Scoring
requires intended-patch acquisition, retention, destination hold, release and
relaxation. A completed training run alone does not establish task success.
`train.sh ppo` starts from the BC checkpoint; `train.sh resume` continues PPO while
preserving prior experiment outputs. Both accept the same data and output paths.

Interactive playback requires the separate
[standalone application](https://github.com/isaac-for-healthcare/i4h-standalone-simulator)
in the selected interpreter. See [train.py](train.py) and
[training_env.py](training_env.py) for CLI options and observation/scoring definitions.
