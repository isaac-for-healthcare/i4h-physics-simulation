# i4h-isaaclab

Isaac Lab environments for surgical and catheter cases. Lab owns the physics loop,
decimation, observations, rewards and episode reset.

## Isaac Lab compatibility

Use a separate, patched Lab environment. The numerical workspace does not install
Isaac Lab or RSL-RL.

The current dependency target is Newton **1.9.0** from PyPI, Warp **1.19.0** and MuJoCo
Core/Warp **4.1.0**. The host target is Isaac Lab `0e073af84d22439a71dcbb5078d37e354673c058`.
Runtime qualification of this combination is tracked in the
[repair report](../docs/numerical-review-01-07.md).

The table below records the earlier Lab stack for reproducibility. The direct
qualification scripts retain their checks for that stack; their historical
results do not qualify GA. Preserve existing environments and create a separate
one when qualifying the new target.

| Component | Lab environment |
| --- | --- |
| Python | 3.12 |
| Warp | 1.17.0 |
| Newton | `b70ad54cfcaf7570907d3a3aad6c60acc7443c33` |
| MuJoCo Core / MuJoCo-Warp | 4.0.1 |
| Isaac Lab | `release/3.0.0` at `39394453ceaac256349ad822e675a93485373667`, patched |
| Isaac Sim | 6.2 |
| Torch | 2.11.0 |

Use the patches and environment prepared by
[Workflows setup](https://github.com/isaac-for-healthcare/i4h-workflows/blob/d93c9cc5e4f5c29f2c800da378bc3110b05cb29e/third_party/setup.sh).
An unpatched checkout at the same revision is insufficient. Install the six built
i4h packages into that environment without replacing its host dependencies or
adding `usd-core`; Lab provides `pxr`. Do not sync the numerical workspace lockfile
into the Lab environment. Training also requires RSL-RL.

### Dependency-check exceptions

After installing the six packages, check the Lab environment:

```bash
uv pip check --python /absolute/path/to/lab-venv/bin/python
```

The check must be clean, apart from exactly these two messages. Both come from
Isaac Lab's own `uv.lock` at `39394453`, which pins `numpy` 2.5.1, `numba` 0.64.0
and `cmeel-boost` 1.89.0:

- `numba` requires `numpy>=1.22,<2.5`;
- `cmeel-boost` requires `numpy>=2.3,<2.4`.

On aarch64, the check also reports that `nvidia-cusparselt-cu13` "was built for a different platform".
Lab's torch 2.11.0+cu130 pins `nvidia-cusparselt-cu13==0.8.0`, and torch 2.14.0 in
this workspace's `uv.lock` pins `==0.8.1`. The aarch64 wheels of both releases
declare `Tag: py3-none-manylinux2014_sbsa` in their `WHEEL` file, which uv does not
match to aarch64. The `0.8.1.post1` wheel (2026-10-21) is tagged
`manylinux2014_aarch64`, but an `==0.8.1` pin excludes a post-release. The message
goes away once torch pins a correctly tagged release.

## Run a task

From `numerical_sim/`, with the packages installed in that environment:

```bash
LAB_PY=/absolute/path/to/lab-venv/bin/python
export I4H_DATA=/absolute/path/to/data
"$LAB_PY" scripts/isaaclab_run.py --task I4h-ReachTarget-Direct \
  --num_envs 2 --steps 200 --visualizer none
```

Tasks are `I4h-TwoWorlds-Direct`, `I4h-Chole-Direct`, `I4h-Aorta-Direct`,
`I4h-ReachTarget-Direct` and `I4h-GraspTarget-Direct`. Each also has a `-Manager`
variant with matching action and observation layouts. Use `-Direct` for tiled
RGB/depth cameras, staggered episodes and session replay. Add `--camera 128` for
128×128 camera observations.

## Train and evaluate

Use a new run directory:

```bash
"$LAB_PY" scripts/isaaclab_run.py --task I4h-ReachTarget-Direct \
  --num_envs 64 --train 50 --seed 0 --visualizer none --log_dir /path/to/new-run
"$LAB_PY" scripts/isaaclab_run.py --task I4h-ReachTarget-Manager \
  --num_envs 64 --steps 1500 --seed 0 --visualizer none \
  --policy checkpoint:/path/to/new-run/model_49.pt
```

These are 50 PPO learning iterations, not a task-success guarantee. Use
`--visualizer none` for headless Lab execution.

`--headless` is reserved for offscreen GL rendering with `i4h-lab-run --render gl`.
Using it with the default `--render none` is an argument error (exit status 2);
use `--visualizer none` for headless Lab training and evaluation.

## Custom tasks

Inside a compatible Lab process, subclass the configuration, register a Gym ID and
make the environment. `I4hEnv` needs a configuration instance, so pass the one the
registry names:

```python
import gymnasium as gym
from isaaclab.utils.configclass import configclass
from i4h_isaaclab.env import I4hEnvCfg

@configclass
class MyTaskCfg(I4hEnvCfg):
    case: str = "chole_tet_med"
    decimation: int = 4

gym.register(
    "My-I4h-Task-v0",
    entry_point="i4h_isaaclab.env:I4hEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}:MyTaskCfg"},
)

# inside an Isaac Lab process:
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
cfg = load_cfg_from_registry("My-I4h-Task-v0", "env_cfg_entry_point")
env = gym.make("My-I4h-Task-v0", cfg=cfg)
```

Subclass `I4hEnv` for custom rewards, terminations or resets. The
[component API](src/i4h_isaaclab/component.py) embeds physics in another Lab scene;
[manager terms](src/i4h_isaaclab/manager.py) support manager-based composition.
See [usage and integration](../DOCUMENTATION.md) for views, reset and continuation.

## Robot and interactive use

The [Coupled poke example](../examples/coupled_poke/README.md) runs native robot poking tasks.
Viewers, teleoperation and recording require the optional `i4h-isaaclab-standalone`
bridge from the [standalone simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).
Teleoperation devices are opt-in through
`i4h_isaaclab_standalone.devices.configure_teleop(cfg)`; camera observations do not
require that bridge.

## GL viewing: PHYS-6.2 / PHYS-7.1 protocol migration

For NVBug **7191077**, replace the protocol's
`python scripts/isaaclab_run.py --render gl ...` invocation with the installed
`i4h-lab-run --render gl ...` command. The physics-only launcher intentionally
exits with `Standalone viewing moved: use i4h-lab-run with the same options`;
this message is a migration instruction, not a failed physics step.

First install the optional `i4h-isaaclab-standalone` bridge and GL dependencies
into a separate, compatible Isaac Lab environment, following the standalone
simulator's [installation instructions](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).
Match its physics and framework pins to the stack being qualified. Installing
only the six packages from this repository does not install `i4h-lab-run`.
Keep the environment and dependency revisions in the qualification record;
the earlier Lab results above do not qualify the current dependency target.

For example, from `numerical_sim/` after that installation:

```bash
I4H_LAB_ENV=/absolute/path/to/compatible-lab-venv
export I4H_DATA=/absolute/path/to/data
"$I4H_LAB_ENV/bin/i4h-lab-run" --task I4h-Chole-Direct \
  --num_envs 2 --steps 200 --policy random --seed 0 --render gl --visualizer none
```

For the actual protocol case, retain its task ID, environment count, step count,
policy, seed and other supported options; change the executable. `--visualizer
none` disables the Isaac Lab visualizer while the bridge opens the GL window.
Run on a host with a working GL display. For an interactive run until the window
closes, use `--steps 0`; `--headless` instead requests offscreen GL and does not
fulfil a visible-window inspection.

Check that the requested scene appears and advances, then retain the command,
exit status and `GL view closed after ... steps, finite=True` output with the
protocol's visual observations. The migration message alone does not establish
a successful GL run. GL viewing copies state for presentation; use the existing
headless commands for physics timing.

## Threaded interactive robot viewing (draft)

The three-PSM Newton GL (`--render lab`) and Isaac Sim Kit (`--render kit`)
viewers use a CUDA physics worker by default. `--render-fps 30` changes the
presentation cap; `--no-threaded` restores the serial loop. Headless stepping,
solver settings, control mappings and tool speed retain their existing defaults.

The worker owns environment stepping and ordered pause/reset/edit commands.
Three preallocated GPU frames carry completed geometry, robot transforms and
readouts to the viewer. CUDA events order copies and buffer reuse. The viewer
selects the newest completed frame; obsolete frames and input samples do not
form a backlog. Reset invalidates earlier frames. Changing geometry capacities
requires stopping the viewer and rebuilding the scene.

`i4h_host.handoff` supplies the renderer-independent frame ring, command queue,
latest-input mailbox and pacing. `i4h_isaaclab.interactive` supplies the hosted
robot session. The standalone bridge must adopt these modules to use the same
mechanism for single-arm GL/Kit and single-/three-arm Slang viewing.

Control Hz, render FPS, snapshot age and command age are separate measurements.
Threading does not guarantee a solver speedup or eliminate GPU and lock
contention. The package tests in `tests/packages/test_render_handoff.py` cover
ownership, frame selection, reset invalidation, command ordering and failures
with mocked GPU events. They do not qualify actual CUDA or window behavior.

This is draft integration: serial/threaded trajectory comparisons, CUDA eager
and captured runs, slow-render behavior, reset/pause/recapture/shutdown and
visible GL/Kit/Slang checks remain outstanding. Physical devices require their
own qualification. The full numerical suite is recommended before merge because
stream ordering, capture coordination and reset handoff change. No runtime tests
were run while isolating this work; existing unrelated local changes were
excluded.
