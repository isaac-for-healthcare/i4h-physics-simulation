# i4h numerical simulation

GPU-parallel soft tissue, catheters, fluids and surgical instruments on [Warp](https://github.com/NVIDIA/warp) and
[Newton](https://github.com/newton-physics/newton). Cases run standalone from Python or as Isaac Lab tasks.

Start with the [documentation index](DOCUMENTATION.md) for guides, architecture and migration notes.

## Packages

Six distributions share one workspace lockfile. Each uses a `src/` layout and version `0.9.0`; the workspace root
is not a distributable package.

| Distribution | Import | Owns |
| --- | --- | --- |
| [i4h-physics](physics/README.md) | `i4h_physics` | Scene, Body, staged systems, solver, Stepper, physical binding/reset |
| [i4h-surgical](surgical/README.md) | `i4h_surgical` | Instruments, appearance, surgical systems, grasp measurements |
| [i4h-endoluminal](endoluminal/README.md) | `i4h_endoluminal` | Anatomy metadata, catheter control/binding, reach measurements |
| [i4h-assessment](assessment/README.md) | `i4h_assessment` | Shared executor, history, evidence consumption, reward products |
| [i4h-isaaclab](isaaclab/README.md) | `i4h_isaaclab` | Isaac Lab hosts, gym tasks, tiled camera |
| [i4h-host](host/README.md) | `i4h_host` | Case composition, procedures, camera geometry, appearance, controls |

The interactive viewer, device backends, capture and XR live in the separate
[standalone application](https://github.com/isaac-for-healthcare/i4h-standalone-simulator). Its optional
`i4h-isaaclab-standalone` bridge supplies `i4h-lab-run` and `i4h-lab-teleop`. This repository keeps headless Lab
training and evaluation and all task measurements.

## Quick start

Requires Linux (x86_64 or aarch64), Python `>=3.12,<3.13` and [uv](https://docs.astral.sh/uv/). The CPU example and
package tests run without a GPU.

```bash
cd numerical_sim
uv sync --locked --group dev
uv run python examples/core_synthetic.py --device cpu
I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q
```

Dependency pins (Warp, Newton, MuJoCo-Warp, Isaac Lab) are listed once, in
[Isaac Lab compatibility](isaaclab/README.md#isaac-lab-compatibility); the Newton revision itself is pinned in
`physics/pyproject.toml`.

## Assets

Production assets are included in `data/` and licensed under Apache-2.0, except the MIT-licensed dVRK instruments.
`data/asset-manifest.json` records each file's SHA-256, size and license; see [data/README.md](data/README.md). Assets
are excluded from wheels and source distributions.

`${DATA}` resolves from an explicit `--data PATH` (absolute and propagated to child processes), then `I4H_DATA`.
Installed packages do not search for a checkout or download assets. `scripts/fetch_assets.py --source PATH_OR_URL`
copies a matching asset tree into `data/` (or `$I4H_DATA`) and verifies every file.

Headless runs do not load unused textures. Surfaces without appearance sidecars use the host renderer's default
material. A requested texture that is missing raises an error naming its path; supply the original data tree rather
than substitute textures.

## Load and step a case

```python
from i4h_surgical import load_case
sim = load_case("two_worlds", data="/absolute/path/to/data", envs=2)
sim.step()
sim.reset([1])  # physical reset of world 1 only
```

Newton owns the simulation data: particles, topology, history and commands are fields of the Newton Model, State and
Control, declared before finalize. Systems hold views of them and keep only scratch, outputs and tables. A State and
Control pair can be saved and restored with `sim.physics.save(state, control)` and `sim.physics.restore(state, control)`;
see [component contracts](physics/component-contracts.md) for what that covers.

Assessment is constructed and advanced by the host after each completed physics sample, before rewards or
terminations. Episode reset resets both physical state and the assessment object. There is no `i4h_sim`
compatibility package.

## Isaac Lab

Isaac Lab tasks, custom tasks and the manager-based env are described in the [Isaac Lab guide](isaaclab/README.md).
See the [ReachTarget example](isaaclab/reach-target-example.md) for training and evaluation commands and the
[Versius guide](isaaclab/versius.md) for robot tasks. Camera observations are owned by Isaac Lab and need neither the
standalone application nor the bridge.

## Install built packages with uv

Run these commands from `numerical_sim/`, using a new environment path:

```bash
uv build --all-packages
uv venv --python 3.12.12 /tmp/i4h-domain
uv pip install --python /tmp/i4h-domain/bin/python --find-links dist \
  "i4h-endoluminal[usd]==0.9.0" \
  "newton @ git+https://github.com/newton-physics/newton.git@b70ad54cfcaf7570907d3a3aad6c60acc7443c33"
uv pip check --python /tmp/i4h-domain/bin/python
```

The explicit Newton requirement is needed because the `i4h-physics` wheel declares Newton as a Git URL dependency,
and uv rejects a transitive URL unless it is also supplied as a direct requirement or constraint
([uv's URL dependency rules](https://docs.astral.sh/uv/pip/compatibility/#transitive-url-dependencies), NVBug 7163738).
Keep the URL equal to the pin in `physics/pyproject.toml`. This workaround does not make the wheels publishable to
PyPI. The [external composition example](examples/composition/README.md) shows a complete install sequence.

## More

- [Contribution checks](CONTRIBUTING.md)
- [Performance measurements](validation/performance/sofa-scaling/REPORT.md)
- [License notices](../NOTICE)
