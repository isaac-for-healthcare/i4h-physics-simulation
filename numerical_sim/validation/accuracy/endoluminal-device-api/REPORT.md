# NVBug7203807 typed device and SI material qualification

The typed device/material portion passes the bounded local checks below.
**NVBug7203807 and full DLV-010-38 remain open:** the separate F14 coupled-contact
candidate fails its first-frame geometry/strain gates. The dependent Workflows
scene, native recording/replay, rendering and QA platform matrix are not delivered
or qualified by this report. See the [contact draft](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/84).

API/source: [PR83](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/83),
final qualified source `20dceaf` (the subsequent report commit changes no runtime
source). Python 3.12.12, Warp 1.19.0, pinned Newton `8cb799e`, Linux x86_64,
RTX PRO 6000 Blackwell. These are local standalone numerical checks, not Isaac
Lab, DGX Spark/ARM or physical-device qualification.

## Device behavior

`Catheter`, `Guidewire`, `CurvedTip` and `DeviceAssembly` provide typed authoring;
`CatheterHandle` and `GuidewireHandle` expose distinct command widths. Compilation
uses the existing physics owner, persistent storage, controls and reset/continuation.
The SI path provides EA/GA/EI/GJ, E/nu plus solid/annular section conversion,
annular rotational inertia and exact normalized-director stretch Jacobians.
Legacy solver arithmetic/defaults are preserved.

F11 uses two independently driven free beams in two environments: 100 mm length,
41 nodes, passive angle 0.6 rad, radius 30 mm, initial bend direction +Y. It does
not model coaxial contact. CPU, CUDA eager and CUDA graph each pass:

- Unloaded shape retention, followed by 240 commanded frames (2 seconds), with
  2 mm catheter insertion, 4 mm guidewire insertion and 1.6 rad axial rotation.
- Passive tip angle/radius after commands and 100 zero-command frames, complete
  state/control save/restore across recapture, and selected-environment reset.
- Peak edge-length change checked at every completed frame, including continuation
  and the first post-reset frame: <=0.000513% (limit 1%).

Worst passive angle error is 0.000970%; worst fitted radius error is 0.0291%
(limit 5%). The introducer test separately verifies that an external guide can
straighten placement while retaining passive material curvature. The guidewire
has insertion/rotation commands only; active steering belongs to the catheter.

## Analytic stiffness checks

F12/F13 use an annular 100 mm beam, outer radius 1 mm, inner radius 0.5 mm,
E=10 MPa, nu=0.3 and density 1000 kg/m³. The same geometry/load is evaluated at
21/41/81 nodes and frame dt=1/60 and 1/120 s, each with 16 substeps and 16
iterations. Actual physics dt is 1/960 and 1/1920 s. Each run checks 120 completed
frames. Environment 1 doubles all four live rigidities and must halve response.

| Load | Analytic model | Worst response error | Worst doubled-stiffness ratio error | Peak edge-length change |
| --- | --- | --- | --- | --- |
| Axial 0.03 N | F L / EA | 0.1354% | 0.0704% | 0.12756% |
| Transverse 0.00003 N | F L³ / (3 EI) + F L / GA | 0.1754% | 0.0918% | 0.001413% |
| Torque 0.0000001 N m | T L / GJ | 0.0303% | 0.000069% | 0.001193% |

Limits: <=5% response/ratio error, correct stiffness ordering, <=1% peak edge
change. All 18 matrix cases pass. The independent CPU finite-difference check
also verifies the director constraint's world-rotation Jacobians.

These are small-load beam checks. An exploratory 1e-5 N m end torque produced
29.1% response error at the coarser tested step; its per-node angular prediction
was large. That operating point is not qualified. An earlier four-substep axial
experiment was unstable; the accepted matrix uses the explicit budgets above.
No claim is made for arbitrary loads, timesteps, composite braids or calibrated
clinical devices. The full failed-contact experiment remains separate.

## Test campaign and limits

The full runtime/package command ran on source `ac52ed7` with production data:

```bash
I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q
```

Result: **1512 passed, 22 skipped, one failed** in 1332.64 seconds. The failure
was the private-access architecture check (`DeviceAssembly` calling `_compile`).
It was fixed by making compilation a public definition/assembly boundary.
No shared physics source changed after that full run.

The final API/architecture set was then run on `20dceaf`:

```bash
I4H_DATA="$PWD/data" uv run pytest tests/runtime/test_device_api.py \
  tests/packages/test_rod_si_authoring.py tests/packages/test_director_jacobian.py \
  tests/packages/test_boundaries.py -q
```

Result: **57 passed, zero skipped/failed** in 203.43 seconds, including the fixed
architecture check and strengthened quarter-turn/edge-bound tests. This is a
full-run-plus-focused-correction campaign; a second clean full-suite run is not
claimed. Raw numeric observations, analytic predictions, source identities and
skip details are retained in [results.json](results.json).

The 22 broader-suite skips comprise 11 Isaac Lab cases/modules (Isaac Lab is not
installed in this numerical environment), nine opt-in upstream HashGrid regression
checks, one external patient-twin check and one opt-in rendering check. Skipped
recording/teleoperation tests do not establish native workflow acceptance.

All repository hooks, six-package builds, wheel/sdist artifact boundaries and
the private-access checker pass. No merge, release tag/default dependency pin or
NVBug write/closure was performed. The F14 contact gate prevents claiming the
remaining workflow and end-to-end milestone.
