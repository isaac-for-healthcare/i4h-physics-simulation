# i4h numerical simulation

GPU simulation of soft tissue, catheters, fluids and surgical instruments, built on
[Warp](https://github.com/NVIDIA/warp) and [Newton](https://github.com/newton-physics/newton).
Run cases from Python or use Isaac Lab for policy training.

## Requirements

- Linux x86_64 or aarch64
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU for CUDA execution; the example below also runs on CPU

## Quick start

From the repository root:

```bash
cd numerical_sim
uv sync --locked --group dev
uv run python examples/core_synthetic.py --device cpu
```

Load a bundled case from the same directory:

```python
from i4h_surgical import load_case

sim = load_case("two_worlds", device="cpu", envs=2, data="/absolute/path/to/data")
sim.step()
sim.reset([1])
```

Use `numerical_sim/data` as the data path. Assets are included in the checkout but
excluded from built packages. See [assets](data/README.md) for verification and copying.

## Packages

| Package | Purpose |
| --- | --- |
| [physics](physics/README.md) | Scene construction, staged solvers, state and reset |
| [surgical](surgical/README.md) | Tissue, instruments, cutting, fluids and grasp tasks |
| [endoluminal](endoluminal/README.md) | Vessels, catheter control and reach tasks |
| [assessment](assessment/README.md) | Procedure progress, rewards and outcomes |
| [host](host/README.md) | Case composition, cameras and controls |
| [isaaclab](isaaclab/README.md) | Isaac Lab environments and policy training |

All six packages use version `0.9.0` and share `uv.lock`. The workspace root is not
an installable package. For Isaac Lab, use its [separate environment](isaaclab/README.md#isaac-lab-compatibility).

Interactive viewers, teleoperation, recording and XR are in the
[standalone simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).

## Install built packages with uv

From `numerical_sim/`, using a new environment path:

```bash
uv build --all-packages
uv venv --python 3.12.12 /tmp/i4h-domain
uv pip install --python /tmp/i4h-domain/bin/python --find-links dist \
  "i4h-endoluminal[usd]==0.9.0" \
  "newton @ git+https://github.com/newton-physics/newton.git@8cb799e785406b25c800de2a55a0599695e5d3a0"
uv pip check --python /tmp/i4h-domain/bin/python
```

Supply Newton's Git URL directly because uv rejects transitive URL dependencies.
Keep it equal to the pin in [physics/pyproject.toml](physics/pyproject.toml).
The current target is Newton 1.9.0rc1 with Warp 1.19.0 and optional MuJoCo
Core/Warp 4.1.0. This dependency repin requires fresh runtime qualification;
earlier results retain their original stack and do not qualify rc1.
See the [composition example](examples/composition/README.md) for an external application.

## Documentation

- [Usage and integration](DOCUMENTATION.md)
- [Examples](examples/README.md)
- [Contribution checks](CONTRIBUTING.md)
- [Validation results](validation/README.md)
- [License notices](../NOTICE)
