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

Do not run tests automatically. Run them only when explicitly requested by the
developer; implementation and fix requests do not themselves request tests.
Documentation-only changes need Markdown, link and whitespace review rather than
runtime tests.

After changes to shared solvers, batching, CUDA capture, stream ordering or reset,
notify the developer that the full test suite is recommended and briefly explain
why. Do not run it automatically. The full-suite command is:

```bash
uv run pytest tests/runtime tests/packages -q
```

Other available checks, to select as appropriate when requested:

```bash
uv run python examples/core_synthetic.py --device cpu
uv run ruff check physics/src surgical/src endoluminal/src assessment/src host/src isaaclab/src --select F
uv build --all-packages
uv run python scripts/check_artifacts.py dist
uv run python scripts/check_private_reaches.py
uv run python scripts/fetch_assets.py --check
```

Recommend CUDA, Isaac Lab, rendering and device checks when those paths change;
run them only when requested. Do not rerun or broaden tests beyond the developer's
request. Run GPU checks sequentially. State when tests were not run, and report
failures, skips and unavailable dependencies when they are run;
CPU tests and fake devices do not establish GPU or physical-device readiness.
Do not weaken assertions or tolerances to obtain a pass.

## Cross-run comparisons

There is no supported universal cross-run tolerance. Floating-point reduction
order and nonlinear contact or topology changes can produce trajectory-dependent
differences. Choose a criterion for the particular case, output, units, duration,
device and execution mode, using repeated independent runs and retained results.
Check that the criterion still detects the regression it is intended to catch;
report failures rather than raising a tolerance solely to pass. Exact checks for
discrete state and same-run reset remain separate from cross-run float comparisons.

See the [regional vessel repeatability study](validation/repeatability/endoluminal-repeatability/REPORT.md)
for the approved **absolute tolerance of 0.001 scene units (`rtol=0`)** between
corresponding regional peak displacements over 600 steps in two environments.
It applies to the documented source/software/platform, separately for eager and
captured execution. Other cases or platforms require qualification. This does
not define a node-position or trajectory tolerance.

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
