# Versius robot

Native Isaac Lab arm tasks that poke a tissue block or cholecystectomy anatomy.
Requires the [patched Lab environment](../../isaaclab/README.md#isaac-lab-compatibility),
a prepared robot USD, production data and RSL-RL for training.

From `numerical_sim/`, using that environment's interpreter:

```bash
LAB_PY=/absolute/path/to/lab-venv/bin/python
export I4H_DATA=/absolute/path/to/data
export I4H_VERSIUS_USD=/absolute/path/to/versius_poke.usda
"$LAB_PY" scripts/isaaclab_run.py --task I4h-Versius-Poke-Block-v0 \
  --validation scripted --episodes 10 --num_envs 2 --visualizer none --output /tmp/versius-run
"$LAB_PY" scripts/isaaclab_run.py --task I4h-Versius-Poke-Block-v0 \
  --train 5 --num_envs 2 --visualizer none --log_dir /tmp/versius-run
```

Choose a new output directory. Training requires a passing `scripted-gate.json`
with matching metadata in that directory. The robot asset is supplied separately;
this checkout does not generate it. Task IDs also include
`I4h-Versius-Poke-Chole-v0` and `I4h-Versius-Poke-Chole-1x-v0`.
The 1x profile has not passed its scripted task gate; training remains gated.
Cutting, grasping and force feedback are outside these tasks.

Viewer and teleoperation commands require the optional `i4h-isaaclab-standalone`
bridge from the [standalone simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).
[replay.json](replay.json) is a raw-position input fixture, not a trained policy.
