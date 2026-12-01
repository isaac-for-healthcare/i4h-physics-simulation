# Numerical simulation documentation

Start here. Package READMEs introduce their local APIs; this index connects them.

## Getting started

1. [Install the workspace and run the CPU example](README.md#quick-start).
2. [Provide the production assets](data/README.md) through `--data` or `I4H_DATA`.
3. Load a case directly from Python ([usage](README.md#load-and-step-a-case)) or run it in Isaac Lab
   ([Isaac Lab guide](isaaclab/README.md)).
4. Before changing code, read the [contribution checks](CONTRIBUTING.md).

## Concepts

- [Architecture](#architecture) and [state ownership](#state-ownership-and-continuation) on this page.
- [Component contracts](physics/component-contracts.md): ownership, frames, coupling schedule,
  GPU state access, continuation and known limits when i4h physics runs inside a host Newton scene.

## Isaac Lab

- [Isaac Lab guide](isaaclab/README.md): [compatibility](isaaclab/README.md#isaac-lab-compatibility),
  [custom tasks](isaaclab/README.md#custom-tasks) and the [manager-based env](isaaclab/README.md#manager-based-env).
- [ReachTarget training and evaluation](isaaclab/reach-target-example.md).
- [Versius robot tasks](isaaclab/versius.md) and their [results](examples/versius/README.md).

## Packages and guides

| Package | Owns | Guides |
| --- | --- | --- |
| [physics](physics/README.md) | Scene, staged systems, solver, binding and reset | [Component contracts](physics/component-contracts.md), [performance](physics/performance.md) |
| [surgical](surgical/README.md) | Tissue, instruments, appearance and grasp measurements | [Liver grasp contract](surgical/liver-grasp-contract.md), [experiment](examples/liver_grasp/README.md) |
| [endoluminal](endoluminal/README.md) | Vessels, catheter control and reach measurements | [Vessel regions](endoluminal/vessel-regions.md), [catheter parity](endoluminal/catheter-parity.md) |
| [assessment](assessment/README.md) | Executor, history and rewards | [Component contracts](physics/component-contracts.md) |
| [isaaclab](isaaclab/README.md) | Lab hosts, gym tasks and cameras | [Versius](isaaclab/versius.md), [ReachTarget](isaaclab/reach-target-example.md), [Versius results](examples/versius/README.md) |
| [host](host/README.md) | Neutral composition, camera geometry, appearance and controls | [Composition example](examples/composition/README.md) |

The [standalone application](https://github.com/isaac-for-healthcare/i4h-standalone-simulator) owns rendering, devices, calibration,
teleoperation, UI, XR and recording. Its optional `i4h-isaaclab-standalone` bridge
owns Lab presentation and teleoperation. Follow that repository for application
setup and contribution instructions. Physics and headless Lab need neither.
The [asset manifest](data/asset-manifest.json) and [asset instructions](data/README.md)
remain separate from package payloads.

## Architecture

Physics and assessment are neutral packages. Domains depend on physics, and import
neither hosts nor each other. Standalone owns device adapters, teleoperation, input
calibration, UI, rendering, XR and capture. Isaac Lab owns environments, tasks and
cameras; its cameras operate without standalone. Environment configurations declare no
teleop device by default; `i4h_isaaclab_standalone.devices.configure_teleop(cfg)` installs the `i4h`
device, whose case then follows the environment case.

`PhysicsBinding` owns physical lifetime and masked reset. Host teardown and replacement
invalidate bindings. Assessment evaluates every completed physics sample, before rewards
and termination checks. Empty reset selections leave assessment and host pacing alone.
`Stepper.step()` advances one standalone physics sample. In Lab, the native
manager advances physics and owns decimation; the hosted binding has no `step()`. Per-sample reward pulses and action totals retain
their existing meanings.

Loader and constructor maps are explicit. Ordinary owning sidecars carry presentation;
physical surfaces can render with host defaults without appearance metadata. Structural
edits require preparation before capture; staged kernel order is preserved.

Catheter material keys follow the backend: direct rods expose `young`, `torsion`, `bend`
and `twist`; PBD rods expose `stretch`, `bend` and `twist` multipliers. These are backend
fields, with no conversion between physical stiffness and PBD multipliers.

Mesh Euler angles use Rx @ Ry @ Rz; input orientation offsets use Rz @ Ry @ Rx. Explicit
helper names state these orders; existing YAML interpretation and compatibility aliases
are retained. There is no `i4h_sim` compatibility package.

Host adapters pass their episode horizon (`max_episode_length * step_dt`) through
`horizon_s` when constructing assessment. The earlier host horizon or procedure
deadline wins; completion takes precedence at that boundary. Terminal exports identify
`timeout_source` and the effective `timeout_s`. External hosts must supply their
horizon explicitly; assessment has no host dependency.

## State ownership and continuation

Particles, tet and surface topology, instruments, rods, catheter commands, mounts and the episode history of every
system are fields of the Newton Model, State and Control, declared on the builder before finalize. TipEvidence and
Procedure state are host-owned assessment state and are not part of it.

| Operation | Call | Effect |
| --- | --- | --- |
| Episode reset | `Stepper.reset`, `PhysicsBinding.reset`, `I4hSolver.restore_episode` | Selected worlds return to authored state, history and command defaults |
| Cache reset | `I4hSolver.reset(state, mask, flags=0)` | Derived caches are refreshed; history is kept |
| Continuation | `save_i4h` / `restore_i4h`, `PhysicsBinding.save` / `restore`, `I4hComponent.save` / `restore` | i4h rows are copied between containers of one Model; no reset runs |

Continuation excludes rigid solver history (including MuJoCo-Warp's), host time and episode counters, assessment,
procedure and tip evidence, renderer state and recordings. Details are in [component contracts](physics/component-contracts.md).

## Migration

### Renamed and removed cases

| Before | Now |
| --- | --- |
| `aorta`, `aorta_reach` | `aorta_static`, `aorta_static_reach` |
| `aorta_def`, `aorta_def_reach` | `aorta_shell`, `aorta_shell_reach` |
| `I4h-AortaDefReachTarget-Direct` | `I4h-ReachTarget-Direct` with `env_cfg.case = "aorta_shell_reach"` and `observe = "catheter"` |
| `i4h_physics/data/vessels/{vascular_templates,instrument_regions}.yaml` | `i4h_endoluminal/data/` |

The airway, airrc, colon, porcine CTA, S0065 and Syndaver cases are no longer shipped. Gym task ids
`I4h-Aorta-Direct` and `I4h-ReachTarget-Direct` are unchanged and now load `aorta_static` and `aorta_static_reach`.

### Standalone migration

| Previous symbol or command | Replacement |
| --- | --- |
| `i4h_isaaclab.composition` | `i4h_host.composition` |
| `i4h_isaaclab.appearance` | `i4h_host.appearance` |
| `i4h_isaaclab.camera.camera` | `i4h_host.camera.camera` |
| `i4h_isaaclab.camera.rig.resolve_tip`, `TIP_DEFAULTS` | `i4h_host.camera.tip` |
| `i4h_isaaclab.camera.rig.TipCamera` | `i4h_standalone.render.tip.TipCamera` |
| `i4h_isaaclab.views.controls` | `i4h_host.controls.controls` |
| `i4h_standalone.devices` | `i4h_isaaclab_standalone.devices` |
| `i4h_standalone.teleop` | `i4h_isaaclab_standalone.teleop` |
| `i4h_standalone.cartesian` | `i4h_isaaclab_standalone.cartesian` |
| `i4h_standalone.render.versius.Viewer` | `i4h_isaaclab_standalone.viewer.Viewer` |
| `i4h_isaaclab.versius.status.StatusPanel`, `guidance` | `i4h_isaaclab_standalone.status` |
| `scripts/isaaclab_run.py --render gl ...` | `i4h-lab-run --render gl ...` |
| `scripts/isaaclab_teleop.py ...` | `i4h-lab-teleop ...` |

Headless upstream `scripts/isaaclab_run.py` remains available. Its installed implementation
is `i4h_isaaclab.run`; `main(..., viewer_factory=..., view_loop_factory=...)` explicitly
accepts optional presentation. Old viewer invocations name the replacement command.
Task measurements and `failure_status` remain in `i4h_isaaclab.versius.status`.
No forwarding modules recreate dependencies between hosts. Ordinary app APIs and
`i4h-sim` remain available; case/YAML/action/recording contracts retain their formats.

The application owns its lockfile and setup; numerical packages retain their own pins.

## History

Historical acceptance records, retained failures, recovered reports and the disposition of the
former `docs/` directory are in [HISTORY.md](HISTORY.md). They do not verify the current source.
