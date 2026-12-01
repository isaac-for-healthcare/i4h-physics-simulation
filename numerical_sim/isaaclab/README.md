# i4h-isaaclab

Version 0.9.0, import `i4h_isaaclab`, Python `>=3.12,<3.13`.
Dependencies: i4h-physics, Torch and Pillow; compatible Isaac Lab runtime. The adapter (`newton_manager`, `newton_solver` / `lab30`, `views`, `env`) builds and steps physics cases with nothing else; cases with a `procedure:` (rewards, terminations, the procedure tasks) need i4h-assessment, the `apps` extra (`uv pip install './numerical_sim/isaaclab[apps]'`). Add the `surgical`/`endoluminal` extras for those domains. Install locally with `uv pip install ./numerical_sim/isaaclab`
or use the workspace lockfile for development.

```python
import i4h_isaaclab.tasks  # registers the preserved Gym task IDs
# Import within a compatible Isaac Lab process.
```

## Isaac Lab compatibility

This is the single list of current pins; other pages link here.

| Component | Version |
| --- | --- |
| Python | `>=3.12,<3.13` (development pins 3.12.12) |
| Warp | 1.17.0 |
| Newton | `b70ad54cfcaf7570907d3a3aad6c60acc7443c33` (1.9.0.dev0, pinned in `physics/pyproject.toml`) |
| MuJoCo Core / MuJoCo-Warp (coupling) | 4.0.1 |
| Isaac Lab | `release/3.0.0` at `39394453ceaac256349ad822e675a93485373667`, patched (below) |
| Isaac Sim | 6.2 |
| Torch | 2.11.0 |

Isaac Lab is installed from source and requires the Newton 1.9 VBD, deformable-group, actuator, metadata/cloner and
contact-observable compatibility patches maintained by
[Workflows setup](https://github.com/isaac-for-healthcare/i4h-workflows/blob/d93c9cc5e4f5c29f2c800da378bc3110b05cb29e/third_party/setup.sh).
Setup also handles upgrading the earlier optional-observable patch. Use the patched
Lab environment prepared by that setup, not an unpatched checkout at the same SHA.
Record the Workflows SHA, Lab SHA and applied patch diff with every qualification;
a revision number alone does not identify the patched runtime.

Install these packages into that Lab environment without replacing its host
dependencies or adding `usd-core`; Lab supplies `pxr` through `usd-exchange`.
The workspace lockfile is for the independent numerical environment and does not
replace the Lab environment's dependency contract. The installed-wheel setup in
`scripts/setup_direct_qualification.py` checks the exact host revision, patch set
and dependency origins before creating an isolated qualification environment.

The package supplies main pure/coupled solver adapters and a narrow release 3.0
manager bridge over the same authoring, binding and numerical core. Lab owns
allocation, stepping and capture; component bindings own views and episode
restoration. The alternate backend and `NewtonSim` have been removed.

`I4hComponent.save(state, control)` and `restore(state, control)` copy the i4h-owned rows of the live State and
Control to and from another pair of the host's Model. Rigid body state, host time and assessment are the host's to
restore. Restore last: write the host's own state, call the simulation's `forward()`, then restore the i4h rows,
because Lab runs the solver's cache reset for worlds written through its asset API at the next forward or step.

Earlier qualified stacks and the retired cloner patch are recorded in [history](../HISTORY.md#historical-isaac-lab-stacks).

## Custom tasks

Subclass `I4hEnvCfg` (case, `observe`, `camera`, `decimation`, `episode_length_s`, `gravity_from_case`, ...) and
register it with `entry_point="i4h_isaaclab.env:I4hEnv"`:

```python
import gymnasium as gym
from i4h_isaaclab.env import I4hEnvCfg
from isaaclab.utils.configclass import configclass

@configclass
class MyTaskCfg(I4hEnvCfg):
    case: str = "chole_tet_med"
    decimation: int = 4

gym.register("My-I4h-Task-v0", entry_point="i4h_isaaclab.env:I4hEnv",
             kwargs={"env_cfg_entry_point": f"{__name__}:MyTaskCfg"})  # as i4h_isaaclab.tasks registers its own

# inside an Isaac Lab process:
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
env = gym.make("My-I4h-Task-v0", cfg=load_cfg_from_registry("My-I4h-Task-v0", "env_cfg_entry_point"))
```

For custom rewards, terminations or resets, subclass `I4hEnv` and register that class instead. Overridden
`_get_rewards`/`_get_dones` read the zero-copy views (`obs_views`, `state_views`, `task_rows`) directly: the physics
manager orders torch after every physics call. Code outside the step calls `env.sync_views()` first. An overridden
`_reset_idx` runs on automatic resets too. Isaac Lab reset events (`EventCfg`, `mode="reset"`) run after the physical
reset, and the procedure resets after them.

## Manager-based env

Every task id also exists as `-Manager` (`I4h-ReachTarget-Manager`, ...): `i4h_isaaclab.manager.I4hManagerBasedRLEnv`,
an Isaac Lab `ManagerBasedRLEnv` over the same case. It has the same `policy` and `task` observations, the same
normalised actions (`workspace` 0.5), the same reward and dones, and uses the same PPO configs, so a checkpoint
trained on `-Direct` runs on `-Manager`. `tests/runtime/test_manager_env.py` checks this parity: bitwise for the
rod reach rollouts, and within the direct env's own run-to-run spread for tet tissue, whose float-atomic contact
sums differ between any two runs.

The pieces are ordinary manager terms for a host task that composes its own, such as a robot beside the tissue or
an Arena embodiment:

- `I4hActionTermCfg`;
- the observation functions `i4h_policy` and `i4h_task`;
- `procedure_reward`;
- the termination functions `procedure_terminated` and `procedure_timeout`;
- `I4hHostMixin`, mixed in front of any `ManagerBasedRLEnv` subclass. It constructs the env inside the component and
  resets physics, Lab's reset events, then the procedure, as `I4hEnv` does.

The scene needs the `I4H_ROOT` entry (an authored env root, no spawn), so that Lab replicates the worlds that hold
the particles. Use `-Direct` for the tiled camera (`rgb`/`depth`), staggered
episodes and session replay; the manager env has none of these.

Isaac Lab's manager-based step calls `reset_buf.nonzero()` (a host sync) every step, which `I4hEnv` avoids with its mask
reset. At 64 envs the measured difference is below 2% (`validation/performance/sofa-scaling/REPORT.md`).

Teleoperation devices are not configured by default; `i4h_isaaclab_standalone.devices.configure_teleop(cfg)`
installs the `i4h` device (requires the [optional bridge](https://github.com/isaac-for-healthcare/i4h-standalone-simulator)).

Production assets are supplied separately with `--data` or `I4H_DATA`; missing assets
fail explicitly. No production geometry or native device binaries are packaged.
See the numerical workspace README and architecture document for setup and package boundaries.
Licensed under Apache-2.0; see this package's LICENSE and NOTICE.

Native Versius robot tasks and their scripted, PPO and teleoperation commands are described in
[the Versius guide](versius.md). They use surgical contact-case YAMLs and the shared launchers.
