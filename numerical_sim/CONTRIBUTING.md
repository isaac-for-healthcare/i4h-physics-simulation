# Contributing

Follow the repository [contribution policy](../CONTRIBUTING.md), including commit
sign-off. Run the commands below from `numerical_sim/`.

## Setup

```bash
uv sync --locked --group dev
export I4H_DATA="$PWD/data"
```

Use the pinned dependencies. For Isaac Lab work, use its
[separate environment](isaaclab/README.md#isaac-lab-compatibility).

## Checks

During development, run focused tests for the changed behavior. Documentation-only
changes need Markdown, link and whitespace checks.

Before handing off code changes, run the configured suite once after the final edit:

```bash
uv run pytest tests/runtime tests/packages -q
uv run python examples/core_synthetic.py --device cpu
uv run ruff check physics/src surgical/src endoluminal/src assessment/src host/src isaaclab/src --select F
uv build --all-packages
uv run python scripts/check_artifacts.py dist
uv run python scripts/check_private_reaches.py
uv run python scripts/fetch_assets.py --check
```

CUDA, Isaac Lab, rendering and device checks are required when those paths change.
Run GPU checks sequentially. Report failures, skips and unavailable dependencies;
CPU tests and fake devices do not establish GPU or physical-device readiness.
Do not weaken assertions or tolerances to obtain a pass.

## Code conventions

- Keep systems explicit and ordered. Preserve case keys, task IDs and asset geometry.
- Launch batched kernels over `(env, local)`; do not loop over environments in Python.
- Keep kernel inputs and outputs separate. Avoid races between reads and writes.
- Declare persistent fields before Newton Model finalization; systems hold views
  and allocate only scratch, outputs and tables.
- Keep stepping capture-safe: no host readbacks, allocation or device-data branches.
  Apply structural changes through preparation outside capture.
- Preserve masked reset and environment isolation. Keep reset separate from continuation.
- Use public dependency APIs where available, retain source attribution for ports,
  and keep optional host, rendering and device imports lazy.
- Avoid hard-coded paths and automatic checkout or asset discovery.

See [usage and integration](DOCUMENTATION.md) for lifecycle and state access.
Viewer and device contributions belong in the
[standalone simulator](https://github.com/isaac-for-healthcare/i4h-standalone-simulator).
Commit, push and tag only when requested.
