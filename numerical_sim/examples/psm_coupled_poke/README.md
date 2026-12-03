# PSM coupled poke

A da Vinci Research Kit PSM presses a 6 mm spherical probe into the reference
life-size liver. The jaws stay closed. Isaac Lab runs the robot with MuJoCo-Warp;
i4h handles tissue contact and estimates reaction forces. STAR examples remain
available.

Use the [supported Lab environment](../../isaaclab/README.md#isaac-lab-compatibility),
production data and the matching `i4h-isaaclab-standalone` bridge with its Slang
render dependencies. The robot uses the published healthcare PSM USD.
`I4H_PSM_USD` or `--usd` selects a local PSM asset.

```bash
export I4H_DATA=/absolute/path/to/data
i4h-lab-teleop --task I4h-Coupled-Poke-PSM-Chole-1x-v0 \
  --render slang --input keyboard
```

W/S, A/D and Q/E move the tip along world X/Y/Z. Space pauses input, R resets
and Esc exits. F1 toggles the standard panels; P pauses physics and N steps once.

The **One-way coupling** checkbox starts on: the arm deforms tissue and reports
forces without receiving them. Uncheck it for two-way arm feedback. The setting
survives resets. Use `--coupling two_way` to start with feedback enabled.

For scripted checks, run from `numerical_sim/` in the Lab environment:

```bash
python scripts/isaaclab_run.py --task I4h-Coupled-Poke-PSM-Chole-1x-v0 \
  --validation scripted --episodes 10 --num_envs 2 --visualizer none \
  --output /tmp/psm-liver-graph
```

Add `--no-graph` and use a separate output directory for eager execution.
`I4h-Coupled-Poke-PSM-Block-v0` selects the block fixture.
The goal remains 3 mm indentation ±1.5 mm, held for 0.5 seconds, with lateral
error below 6 mm and tip-to-patch distance below 12 mm. Episodes last five seconds.
Training requires a passing gate with matching PSM metadata; STAR checkpoints
and gates cannot be reused. The scaled anatomy retains its existing material
settings and remains mechanically uncalibrated. Its current scripted gate fails;
use it for manual exploration. The block passes 10/10 scripted episodes with
two environments in eager and CUDA-graph modes. This example covers poking.
