# Containment depth qualification: NVBug 7048543

## Acceptance contract

`scripts/qualify_endoluminal.py` checks the existing `aorta_shell` and
`aorta_centreline` cases for 600 frames, with two independently commanded
environments in CUDA eager and captured modes. Every completed frame must have
finite state, finite nonnegative contact depths and counts, and contact depth at
most **0.01 scene units** in every environment. The expected containment system
must be present. Empty runs cannot qualify.

The fixed, case-specific engineering budget is 50% of each current case's
authored catheter radius (`0.02`). On 2026-12-04, the user explicitly revised it
from `0.002` to `0.01` scene units. This changes the acceptance policy, not the
solver behavior or the measured depths. It is not a physically calibrated safety
limit. The comparison uses the readout's floating-point precision, including at
the boundary. No command-line budget override is provided. Case units are not
silently interpreted as metres: the two existing case descriptions have
different scale annotations.

`contact_depth` records penetration encountered during constraint projection in
the **last substep**, before the associated corrections. The shell's analytic
triangle fixture and the centreline's straight-tube fixtures demonstrate that
this diagnostic retains its peak across corrections and clears at the next
substep. The straight-tube fixtures also check zero gap after projection while
the depth diagnostic remains positive. This qualification does not
measure the residual clearance after a frame, every internal substep, or
continuous collision containment.

## Output and failure behavior

The original `depth_sample_max` and `count_sample_sum` fields remain available,
now sampled after every frame instead of every 60 frames. Counts are sums of
the observed last-substep readouts, not all contacts across all substeps.
Results add units, depth semantics, the fixed budget, each system's peak depth
and its frame/environment, the first budget violation, and an overall `pass`.
Frame numbers start at one; environment indices start at zero.

A budget violation is latched even if subsequent frames recover. The run
continues to preserve the original duration, deformation, pinned-state and
masked-reset checks. Invalid telemetry or a failed lifecycle check ends the
case with a structured error. Failures return a nonzero process status,
including under `python -O`. The parent runs all four case/mode combinations
sequentially and fails if any child fails.

## Reproduction

From `numerical_sim/`, using the pinned Python 3.12 workspace:

```bash
uv sync --locked --group dev
export I4H_DATA="$PWD/data"
uv run python scripts/qualify_endoluminal.py
uv run pytest tests/packages/test_endoluminal_qualification.py -q
uv run python -O -m pytest tests/packages/test_endoluminal_qualification.py -q
uv run pytest tests/runtime/test_shell.py tests/runtime/test_centreline.py -q
```

The qualifier returns nonzero when production geometry exceeds the fixed
budget. Preserve failures and keep the budget, controls and solver settings
fixed throughout a qualification run. Acceptance-policy revisions require
explicit owner approval and must be recorded here with the earlier results
retained.

## Revised qualification (0.01 budget)

On 2026-12-04, reran the revised gate on base `413f719` plus this budget change,
using Python 3.12.12, Newton 1.9.0rc1 at
`8cb799e785406b25c800de2a55a0599695e5d3a0`, Warp 1.19.0 and an RTX PRO 6000
Blackwell. Raw evidence is retained locally under
`numerical_sim/.tmp_tests/budget-001/`.

| Case | Mode | Peak depth | Peak frame / env | Gate |
| --- | --- | --- | --- | --- |
| `aorta_shell` | Captured | `0.0017850492` | 551 / 1 | Pass |
| `aorta_shell` | Eager | `0.0017844066` | 551 / 1 | Pass |
| `aorta_centreline` | Captured | `0.0027500372` | 29 / 0 | Pass |
| `aorta_centreline` | Eager | `0.0027500372` | 29 / 0 | Pass |

All four runs completed 600 frames with two environments, passed their pin,
masked-reset and finite-state checks, and had no depth-budget violation. The
parent returned exit status **0**. The centreline now passes the revised policy;
its measured peak remains above the earlier `0.002` limit. No solver, geometry
or control changes are part of this revision. Float-atomic trajectories can
differ between runs.

The 43 focused gate/CLI tests passed normally and under Python optimization,
including acceptance at `0.01`, rejection of the next larger float32 depth,
latched first/final-frame violations and nonzero CLI failure propagation.
Full pre-commit lint and whitespace checks passed. The full numerical suite was
not rerun for this acceptance-policy change.

## Historical qualification (0.002 budget)

The results below used the earlier `0.002` scene-unit budget. Their original
pass/fail classifications are retained; they are not results against `0.01`.

Baseline: merged PR #41 at `a472bc2`. Raw commands, logs and measurements are
retained locally under `numerical_sim/.tmp_tests/containment/`. Qualification used
x86_64, RTX PRO 6000 Blackwell, Python 3.12.12, Warp 1.17.0 and the pinned Newton
`b70ad54` revision. All 91 production assets verified with zero fetched.

| Case | Mode | Peak depth | Peak frame / env | Gate |
| --- | --- | --- | --- | --- |
| `aorta_shell` | Captured | `0.0017651003` | 551 / 1 | Pass |
| `aorta_shell` | Eager | `0.0017759092` | 551 / 1 | Pass |
| `aorta_centreline` | Captured | `0.0027500372` | 29 / 0 | **Fail** |
| `aorta_centreline` | Eager | `0.0027500372` | 29 / 0 | **Fail** |

Both centreline runs first exceeded the budget at **frame 17, environment 1**,
depth `0.0023601791`. All four completed 600 frames and passed their pin,
masked-reset and finite-state checks. The parent returned exit status **1**.
The centreline depth violation prevented claiming that case met the earlier
acceptance contract; the qualification fix did not repair that solver behavior.
The later budget revision does not change this historical finding. Solver
changes require a separate reproduction and scoped patch.

The original unmodified script returned success for all four runs. Its
60-frame sampling reported shell maxima `0.0014620833` / `0.0014377851` and
centreline maxima `0.0022583269` / `0.0022586174` (captured / eager). Every-frame
sampling exposes a larger peak and an earlier failure. Float-atomic trajectories
can differ between runs; no repeated run was selected to obtain a pass.

Validation:

- 43 focused gate/CLI tests pass normally and under Python optimization. They
  cover the float32 boundary and its next representable value, first/final and
  between-sample violations, both environment indices, invalid telemetry,
  missing systems, empty runs, mode/reset/finite-state failures, structured JSON
  and actual child exit propagation.
- 99 affected subsystem and gate tests pass, including analytic shell and
  linear/spline centreline diagnostic semantics.
- Core synthetic CPU example, all six wheel/sdist builds, artifact boundaries,
  private-import boundary checks and changed-file pre-commit hooks pass.
- Full numerical runtime/package suite: **1288 passed, 22 skipped, 0 failed**
  in 1360.98 seconds, with 86 warnings retained in the raw log. Skips cover
  unavailable Isaac Lab integrations, opt-in Warp HashGrid/render tests and an
  unconfigured digital-twin test. The complete configured suite ran once after
  the final functional change; subsequent edits were documentation and comments.

The implementation changes qualification and tests only. Solver settings,
assets, dependency pins, other repositories and NVBugs status remain unchanged.
Patient-specific and hardware qualification are outside this batch.
