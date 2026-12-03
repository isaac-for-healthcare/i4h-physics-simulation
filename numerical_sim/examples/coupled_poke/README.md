# Coupled poke

A STAR arm presses a spherical probe into a deformable tissue block or liver
anatomy. Isaac Lab simulates the robot; the numerical component simulates tissue
and returns contact reactions to the arm.

## Run

Use the [supported Isaac Lab environment](../../isaaclab/README.md#isaac-lab-compatibility)
with production data, Newton's USD importer dependencies (`newton-usd-schemas>=0.5.0`)
and access to the published STAR asset. The default asset
comes from the same healthcare bundle as the Workflows STAR reach example.
Set `I4H_STAR_USD` or pass `--usd` to use a local STAR USD instead.

From `numerical_sim/`, with a new output directory for each run:

```bash
export I4H_DATA=/absolute/path/to/data
LAB_PY=/absolute/path/to/lab-venv/bin/python
"$LAB_PY" scripts/isaaclab_run.py --task I4h-Coupled-Poke-Block-v0 \
  --validation scripted --episodes 10 --num_envs 2 --visualizer none \
  --output /tmp/coupled-poke-block
"$LAB_PY" scripts/isaaclab_run.py --task I4h-Coupled-Poke-Chole-v0 \
  --validation scripted --episodes 10 --num_envs 2 --visualizer none \
  --output /tmp/coupled-poke-chole
```

Success means measured tissue indentation of **3 mm ±1.5 mm**, held continuously
for **0.5 seconds**, with the tip aligned to the patch. Episodes last at most
five seconds. Actions are normalized XYZ velocity commands; tool orientation is
fixed. The orange 6 mm sphere is the contact probe.

## Workflows

From an [i4h-workflows](https://github.com/isaac-for-healthcare/i4h-workflows)
checkout containing the matching physics revision:

```bash
./run.sh surgical_coupled_poke --rule-based --episodes 10 --presets newton
./run.sh surgical_coupled_poke_chole --rule-based --episodes 10 --presets newton
```

The workflows use Arena's policy runner and the same indentation controller.
See the [laparoscopic guide](https://github.com/isaac-for-healthcare/i4h-workflows/blob/main/docs/workflows/laparoscopic-robotics.md).

## Training and viewing

PPO requires RSL-RL and a passing `scripted-gate.json` with matching STAR task
metadata in the training output directory. Old robot checkpoints and gate files
are incompatible. After a successful block run:

```bash
"$LAB_PY" scripts/isaaclab_run.py --task I4h-Coupled-Poke-Block-v0 \
  --train 5 --num_envs 2 --visualizer none --log_dir /tmp/coupled-poke-block
```

Use the matching `i4h-isaaclab-standalone` bridge for standalone viewing and
teleoperation. [replay.json](replay.json) is an input fixture, not a trained policy.

The block and anatomy tasks passed 10/10 native scripted episodes with two
environments in both eager and CUDA-graph modes. Both Arena workflows also
passed 10/10 episodes. Contact, reaction, masked reset, rebuild and standalone
geometry checks passed; a one-iteration PPO smoke updated parameters and replayed
with finite state. The retained
`I4h-Coupled-Poke-Chole-1x-v0` profile is unqualified and training remains gated.
These tasks cover poking, without grasping or cutting.

For the alternative robot, see [PSM coupled poke](../psm_coupled_poke/README.md).

Teleoperation defaults to one-way coupling: tissue deforms and forces are
estimated without arm feedback. The Slang **One-way coupling** checkbox toggles
feedback; uncheck it for two-way coupling. `--coupling two_way` starts with
feedback enabled. Scripted tasks keep their two-way default.
