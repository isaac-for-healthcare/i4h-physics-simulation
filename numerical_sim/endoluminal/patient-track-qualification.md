# Patient-track qualification: NVBugs 7048529, 7047862, 7048555

Baseline: `5fa7e55`, x86_64, RTX PRO 6000 Blackwell, Python 3.12.12,
Warp 1.17.0, Newton `b70ad54`, Torch 2.14.0. Dependency pins and production
asset bytes are unchanged. Raw commands, logs, synthetic bundles and measurements
are retained locally in `numerical_sim/.tmp_tests/patient-track/`.

## Per-bug results

- **7048529 — implemented and qualified on synthetic geometry.** The previous
  recipe's default construction put the root 2.236068 m from the test entry;
  stepping without a proximal command advanced the root 0 m. New optional
  `initial_start` and `initial_direction` constructor arguments author the whole
  rod, material frames and reset state. The runnable
  [`patient_bundle_insertion.py`](../../physics_simulation/endoluminal/catheter-vasculature-solver/examples/patient_bundle_insertion.py)
  uses these arguments, disables the floor/gravity, and issues a proximal command
  before each step. On the synthetic mirrored, translated bundle, the 60-step CPU
  and CUDA examples advance 0.0049996376 m against 0.005 m expected, with and
  without mesh collision (root error `3.6239624e-7` m, limit `1e-5` m).
- **7047862 — existing transform fix verified on synthetic geometry.** Executed
  the original track/mesh README snippets from commit `985043c`, changing only the
  bundle path and device. All six axis-order/reflection combinations pass entry
  containment and outward winding; omitting the affine translation puts the entry
  outside in all six. Twelve regression cases additionally cover meters versus
  millimeters, anisotropic spacing, nonzero origin, rotation and reflection.
  The full affine conversion is retained in the example; no digital-twin source
  changes are needed. Patient geometry helpers were read from digital-twin
  `206ac22` and sensor-simulation `ccf0843` without modifying either checkout.
- **7048555 — existing insertion contract revalidated.** The qualification now
  initializes all legacy rod frames through the constructor instead of editing
  positions and only the root orientation. All 8 CPU and 16 CUDA fixtures pass:
  one/two environments, +X and translated/rotated guides, 60 frames each of
  insertion/hold/withdrawal, and eager/captured CUDA execution. The legacy target
  accumulator remains unavailable and is reported as such.

| Metric | Worst CPU and CUDA measurement | Existing limit |
| --- | --- | --- |
| Root axial error | `5.3405762e-6` | `1e-5` |
| Guided shaft distance | `0` | `1e-4` |
| Numerical target integration error | `2.9057264e-8` | `1e-4` |

## Validation

- Constructor tests cover shared and distinct per-environment poses, unequal
  segment lengths, material-frame alignment, antiparallel/nearly antiparallel
  tangents, default compatibility, height precedence, invalid inputs before
  allocation, very large/small finite directions, full/masked reset, and actual
  CUDA graph/eager equivalence. All 53 new regression tests pass as part of the
  catheter package suite. Default positions and frames also compare bitwise
  equal to untouched baseline for one/two environments.
- Full catheter package suite: **382 passed, 5 skipped, 1 failed**. The legacy
  `NewtonXPBDRodSolver` wrapper calls the removed `Model.contacts()` method under
  the numerical workspace's pinned Newton revision.
  The identical test fails on untouched baseline `5fa7e55` in the same environment;
  it is retained as a compatibility limitation, not repaired or skipped here.
  Four skips require the real Isaac Lab Newton bridge; one requires Newton absent.
- Full numerical runtime/package suite: **1243 passed, 22 skipped, 0 failed**. Skips cover 11
  unavailable Isaac Lab integrations, nine opt-in Warp HashGrid regressions, one
  opt-in render test and one unconfigured digital-twin test. The complete run
  took 1272.51 seconds; its 86 warnings are preserved in the raw log.
- Core synthetic CPU example, all six numerical wheel/sdist builds and artifact
  checks, catheter wheel/sdist build and import from outside the source tree,
  private-import boundary check, changed-file Ruff F checks and whitespace checks
  pass. Production asset verification checks all 91 assets with zero fetched.
- Optional geometry-test dependencies were added only to the local test
  environment. The locked workspace was installed with `uv sync --locked --group dev`;
  existing dependency pins and lockfiles remain unchanged. The catheter dev extra
  includes PyYAML so package-only CI can load the bundle regression fixtures.

## Reproduction

Run from the repository root with the locked numerical environment installed.
For optional mesh tests, additionally supply the patient-twin and xray-simulator
source directories on `PYTHONPATH`, or install those packages in the test
integration environment. They are not solver dependencies. Install the patient's
geometry dependencies including scikit-image and nibabel in that environment.

```bash
export PYTHONPATH="$PWD/physics_simulation/endoluminal/catheter-vasculature-solver/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p numerical_sim/.tmp_tests/patient-track
numerical_sim/.venv/bin/python -m pytest physics_simulation/endoluminal/catheter-vasculature-solver/tests -q -rs
numerical_sim/.venv/bin/python numerical_sim/scripts/qualify_track_insertion.py --device cpu --output numerical_sim/.tmp_tests/patient-track/insertion-cpu.json
numerical_sim/.venv/bin/python numerical_sim/scripts/qualify_track_insertion.py --device cuda:0 --output numerical_sim/.tmp_tests/patient-track/insertion-cuda.json
```

Run GPU jobs sequentially. Run the numerical contribution checks from
`numerical_sim/` as specified in `CONTRIBUTING.md`, with `I4H_DATA` explicitly set
to the verified production tree. Optional integration dependencies must be kept
when invoking uv (`uv run --no-sync`) so a workspace sync does not remove them.

## Limits

No real patient bundle was supplied or found during the bounded inspection.
All bundle and recipe results above use explicitly synthetic regression data;
they establish coordinate conversion and numerical insertion behavior, not
patient-specific navigation, physical calibration or lumen containment.
No AArch64, visible simulator or physical-device qualification is claimed.
The broader containment, calibration, naming, lockfile and performance bugs remain
separate. Dependency pins and NVBugs state were not changed during qualification.
