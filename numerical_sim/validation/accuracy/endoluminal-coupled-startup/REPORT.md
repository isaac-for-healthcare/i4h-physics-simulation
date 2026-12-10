# NVBug7203807 coupled startup gate: failed

## Default gate and provisional tolerance experiment

The default static-vessel residual gate remains **1e-6 scene units**. The
**1e-4 scene-unit** experiment is selected explicitly with
`--static-vessel-tolerance 1e-4`; it is a provisional value pending physics/QA
owner sign-off, not an approved replacement default or a clinical requirement.
It equals 0.5% of the authored catheter radius (0.02). The earlier 1e-6 value
was a numerical test choice, without a demonstrated physical requirement for
that exact value. Catheter/wire clearance stays at 1e-6, peak edge-length error
at 1%, and deformable-vessel tolerance at 0.01. Changing an oracle tolerance
does not change runtime solver arithmetic.

The finite iteration budget permits residual elasticity/contact error, including
small penetration. This trades convergence accuracy against runtime cost;
compliant, gradual corrections can help robustness in stiff coupled contacts.
More passes need not improve every measurement monotonically because the
constraints interact and the active contact set can change. Zero residual is
therefore not a general promise of this solver. Nevertheless, acceptable error
must be justified for the scene scale and use, independently of whether a run
passes. The provisional experiment below is sensitivity evidence; it does not
establish an accepted penetration budget or waive the remaining failed gates.

Reran the corrected static setup with two environments, full insertion actions
[1,1] in env 0, env 1 holding, requesting 1500 frames. The test stops at its first
failed completed frame. New raw data, source diff and exact case snapshots are
in [the 1e-4 summary](results/vessel-1e-4/summary.json); the earlier 1e-6 data is
preserved separately.

| CPU extra passes | First failed frame | Insertion of each device | Peak edge error | Vessel residual at failure | Failed gates |
| --- | --- | --- | --- | --- | --- |
| 4 | 912 | 7.599970 | 1.017749% | 1.899898e-7 | Edge length |
| 8 | 988 | 8.233294 | 1.283038% | 1.630187e-5 | Edge length |
| 16 | 989 | 8.241627 | 2.139121% | 6.462820e-4 | Edge length, vessel |
| 32 | 990 | 8.249960 | 0.968552% | 7.161982e-4 | Vessel |
| 64 | 987 | 8.224960 | 0.533867% | 5.594883e-4 | Vessel |

All five CPU candidates fail before reaching their 9.55/10.55 insertion caps;
all retain passing wire clearance through their failed frame. At 64 passes the
vessel residual is 5.59 times the provisional limit, with edge error still below 1%.
The
4-pass CPU numerical measurements exactly match the earlier run over its first
127 frames when gates are excluded: the change affects acceptance, not physics.
The archived overlapping negative control still fails under 1e-4. CUDA was
interrupted during the 4-pass rerun after reporting frame 200 with passing gates,
because that budget already failed the mandatory CPU gate; no complete CUDA
acceptance is claimed at the new tolerance. The separate CPU budgets run
concurrently for accuracy, without a timing claim.

The larger tolerance removes the earlier small-residual failures but does not
make any tested CPU insertion candidate pass. The historical 41-test run
below predates the tolerance experiment; current revision regression results
are recorded separately under review follow-up.

```bash
export I4H_DATA="$PWD/data"
.venv/bin/python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-4 --passes 4 8 16 32 64 \
  --command both --insertion-actions 1 1 --frames 1500 \
  --output .tmp_tests/7203807/vessel-1e-4/cpu-full-insertion.json
```

## Review follow-up: 2026-12-10

The default static-vessel gate is restored to 1e-6. All 1e-4 reproduction
commands select that provisional value explicitly. The unpublished QA message
is removed; no NVBug update is implied. The example and package README now
document the corrected placement, guided tips and full guide travel limits.

Two asset-free packaged-case checks lock both cases' catheter tip at [6.35, 0, 1],
wire tip at [5.35, 0, 1], shared guide exit, full insertion bounds and guided tips.
The focused regression suite was rerun after these code changes:
**43 passed, 0 failed, 0 skipped**, with 80 existing Newton `add_particles`
deprecation warnings, in 7.82 seconds. It covers CPU, CUDA eager/captured
projection and ordinary production-vessel cases with masked reset. Repository
hooks pass. No shared solver arithmetic changed, and the longer insertion
qualification sweeps were not rerun or reclassified as passing.

```bash
I4H_DATA="$PWD/data" .venv/bin/python -m pytest \
  tests/packages/test_guidewire_containment.py \
  tests/runtime/test_guidewire_cases.py -q
```

[JUnit results](results/review-followup/focused-regression.xml.gz) and
[source hashes and command](results/review-followup/source.json) identify the
post-review code under test, based on `5cc2dfe` with local changes before commit.

## Startup placement correction and retest

The recorded measurements below used the original overlapping static startup,
now archived in `repro/aorta_static_guidewire_overlapping.yaml`. The current
`aorta_static_guidewire` case instead retains the 9.55-unit rods but shifts their
roots to x=-3.2 (catheter) and x=-4.2 (wire). Their tips start at x=6.35 and
x=5.35; both fixed guides end at the documented vessel entry [6.35, 0, 1].
Insertion travel limits now match the full track lengths (9.55 for the catheter,
10.55 for the wire), allowing each root to reach the entry. Both controls guide their distal
nodes while inside the track, matching `aorta_centreline`'s `guide_tip` setup.
The centreline dual-device case already had retracted placement; it receives
the same guided-tip setting. The original single-device cases are unchanged.

The historical failures do not qualify or reject this corrected startup. The
retest below evaluates the corrected local configuration. Use
`--original-startup` to reproduce the historical overlapping measurements;
omit it to investigate the corrected current case.

## Earlier corrected-startup retest at 1e-6: startup passes, insertion fails

Tested the local changes on `8ac720397b143b0289a7ca67c94ac03c1b6266af`,
not the unchanged remote PR head. Exact case snapshots, hashes, local source
diff, summary and gzip-compressed raw per-frame JSON are in
[retracted-startup results](results/retracted-startup/summary.json).
Warp 1.19.0 / pinned Newton `8cb799e`, two environments, unchanged thresholds.
CPU and GPU accuracy runs overlapped; these runs provide no timing acceptance.

- CPU zero commands: **all budgets {4,8,16,32,64} pass 300 frames**. Worst peak
  edge error is 0.001908%; vessel residual is zero.
- CPU ordinary schedule, no experimental passes: **300 low-rate insertion
  frames pass**, with normalized actions [0.1, 0.4] in env 0 and zero in env 1.
- CUDA eager, 4 extra passes: the same **300 low-rate frames pass**; worst peak
  edge error 0.003589%, vessel residual 8.196e-8 scene units.
- Archived original negative control still reproduces 0.031558262 scene units
  centerline distance at frame 3 against 0.007 available clearance.

The low-rate run only reaches insertion targets 0.25 (catheter) and 1.0 (wire).
It does not establish deep insertion or the increased travel limits. To exercise
those limits, requested 1500 frames with **normalized insertion actions [1,1]**
(the keyboard's full insertion speed, 0.5 scene units/s for each device), env 1
holding. Every completed frame was checked, without a settling exemption.

| CPU extra passes | First failed frame | Insertion of each device | Peak edge error through failure | Worst vessel residual [scene units] |
| --- | --- | --- | --- | --- |
| 4 | 127 | 1.058333 | 0.087846% | 2.431683e-5 |
| 8 | 207 | 1.724999 | 0.069726% | 3.205799e-5 |
| 16 | 128 | 1.066666 | 0.048483% | 1.418591e-5 |
| 32 | 207 | 1.724999 | 0.047195% | 8.473173e-6 |
| 64 | 665 | 5.541668 | 0.075591% | 1.428463e-5 |

All five candidates fail **only the vessel-residual gate** at their first failed
frame. The <=1% edge gate and catheter/wire clearance gate pass through those
frames. At 64 passes, residual is 14.28 times the unchanged 1e-6 scene-unit limit;
the 9.55/10.55 insertion caps are not reached. More passes do not monotonically
delay failure. The ordinary CPU schedule at full speed also fails its first gate
at frame 82; its diagnostic run retains all 300 frames.

CUDA graphs independently fail during full-speed insertion at frames 128, 155
and 226 for budgets 4, 8 and 16. Their worst vessel residuals are 1.239404e-5,
4.982576e-6 and 4.140660e-5 scene units. Edge error and clearance still pass.
The remaining CUDA sweep was stopped during budget 32 after all CPU budgets
failed; there is no completed CUDA 32/64 or full-depth acceptance claim. The
earlier CUDA eager sweep was stopped after its completed passing 4-pass row to
prioritize the longer insertion gate.

The corrected placement removes the original immediate, large startup failure.
It does **not** close F14: every CPU budget still fails deeper insertion. Full
CPU/CUDA command, post-reset, continuation/recapture, timing and visible workflow
qualification remain gated. No tolerance was relaxed. Vessel checks retain
their documented activation-shell/open-end remit; passing these probes alone
would not establish arbitrary escaped-segment or CCD coverage.

Focused regression: **41 passed, 0 failed, 0 skipped**, 80 existing Newton
`add_particles` deprecation warnings, 8.03 seconds. Ran
`tests/packages/test_guidewire_containment.py` and
`tests/runtime/test_guidewire_cases.py`, covering base projection, continuation,
CUDA eager/graphs and both ordinary aorta cases with masked reset. These checks
do not establish the experimental candidate's full acceptance matrix. Raw pytest
log and JUnit XML are retained as gzip files beside the numerical results.

Current-case reproduction (the candidate commands return exit code 1 on failure):

```bash
export I4H_DATA="$PWD/data"
.venv/bin/python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-6 --passes 4 8 16 32 64 --frames 300 \
  --output .tmp_tests/7203807/retest/cpu-zero.json
.venv/bin/python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-6 --passes 4 8 16 32 64 \
  --command both --insertion-actions 1 1 --frames 1500 \
  --output .tmp_tests/7203807/retest/cpu-full-speed.json
.venv/bin/python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-6 --device cuda:0 --capture --passes 4 \
  --command both --insertion-actions 1 1 \
  --frames 1500 --output .tmp_tests/7203807/retest/cuda-full-speed.json
```

`--baseline` now means the ordinary schedule and expects a positive qualification
unless combined with `--original-startup`, which retains negative-control exit
semantics. `--insertion-actions` defaults to the previous [0.1,0.4] and validates
finite normalized values in [-1,1].

## Historical overlapping-startup experiment

The coupled-contact milestone is **not accepted**. No tested fixed pass budget
meets the existing strict clearance/vessel checks and <=1% peak edge-length error
from the first completed frame in the original overlapping fixture. The recorded
experiment did not change shipping cases/defaults. Do not
merge this experiment as a contact fix or close the bug from these results.

This is stacked on the typed device/SI rod work. `qualify.py` contains a
capture-safe experimental schedule outside the production system registry. It
repeats **both rod elasticity solves, both shaft controls, sliding and both vessel
contacts** on the final outer iteration. Rod XPBD multipliers persist across
these passes; commands, time integration and telemetry clearing do not repeat.
The ordinary case still has four outer iterations and eight substeps. A budget
of 64 means 64 additional coupled passes per substep, not 64 total projections.

The earlier contact-only startup candidate is preserved in its original local
worktree. Repeating it unchanged would omit elasticity reconciliation. This
experiment adds elasticity and exercises the normalized-director constraint;
it still fails, so a larger default is not presented as a solution.

## Reproduction

Use the pinned environment from `numerical_sim/`:

```bash
uv sync --locked --group dev
export I4H_DATA="$PWD/data"
uv run python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-6 --original-startup --baseline --frames 20 \
  --output .tmp_tests/7203807/baseline.json
uv run python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --static-vessel-tolerance 1e-6 --original-startup --passes 4 8 16 32 64 --frames 300 \
  --output .tmp_tests/7203807/budgets.json
```

The archived baseline command succeeds only if the negative control exhibits a
failed gate. The candidate command returns exit code 1 on a failed gate. Each candidate
stops at its first failing completed frame and retains the actual frame count;
there is no settling exemption or unreported warmup. Options also expose the
other reference case, independent commands, CUDA eager/capture, and the legacy
midpoint constraint for subsequent experiments. Those additional combinations
are not established by the checked-in CPU results.

## Measured result

Source: `dc2d9e1c224a124c629d155658c6f9dedba697df`, built on typed API commit
`ac52ed7`. Warp 1.19.0 / pinned Newton `8cb799e`, CPU eager, two environments,
`aorta_static_guidewire`, zero commands, original asset geometry/startup placement.
The reference is an enlarged legacy fixture, not a calibrated SI device.

| Additional coupled passes | Completed frames | Peak edge error | Clearance excess | Worst vessel residual |
| --- | --- | --- | --- | --- |
| 4 | 1 | 154.579% | 5.704 mm | 2.297 mm |
| 8 | 1 | 143.169% | 5.576 mm | 1.694 mm |
| 16 | 1 | 15.568% | 7.658 mm | 0.690 mm |
| 32 | 1 | 3.720% | 5.349 mm | 0.716 mm |
| 64 | 1 | 3.169% | 4.539 mm | 0.649 mm |

Limits: edge error <=1%; clearance excess <=0.001 mm; static vessel residual
<=0.001 mm. The independent clearance oracle uses float64 exhaustive nearest
active, nondegenerate segments and the reference's open-end exclusions. Vessel
residual is queried at completed-frame positions. The deformable-vessel oracle
retains its separate documented sampled-spline remit and threshold; it was not
used to pass this static fixture.

The original, unmodified negative control reproduces **31.558262 mm** distance
from the catheter centerline at frame 3, against 7 mm available radial clearance
(24.558263 mm excess). Both environments reproduce it. Raw frame data and
budget results are in [results](results/cpu-director.json) and the
[negative control](results/cpu-original-negative-control.json).

Exploratory schedules with the legacy midpoint model, alternate fixed response
ratios, and an additional length-bound projection also failed the first-frame
combined gate. They were not promoted to runtime code or shipping settings.
The normalized-director constraint alone does not solve coupled contact.

## Gate and handoff

The historical static zero-command case rejected every candidate budget. The
300-frame plus post-reset matrix, continuation/recapture, CUDA acceptance,
matched timing and visible dual-device Workflows validation are **not reached**
for a candidate. No 30 Hz result is claimed. A failed physics gate cannot be
converted into acceptance by rendering an unscored rollout.

The corrected startup now passes the quiet-start gate, but insertion still fails
completed-frame vessel residuals. Investigate these residuals before choosing
further solver changes. A joint elasticity/contact constraint solve with a consistent unilateral
active set and interaction weights remains a possible direction if failures
persist; the overlapping-startup evidence alone does not establish that it is
required. Any candidate must pass the same independent oracles and the 1% edge
gate at every completed frame before the dependent workflow is qualified.
Preserve this negative control and the original startup candidate.
