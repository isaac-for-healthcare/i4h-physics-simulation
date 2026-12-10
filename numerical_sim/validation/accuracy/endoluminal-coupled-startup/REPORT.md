# NVBug7203807 coupled startup gate: failed

The coupled-contact milestone is **not accepted**. No tested fixed pass budget
meets the existing strict clearance/vessel checks and <=1% peak edge-length error
from the first completed frame. No shipping case/default was changed. Do not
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
  --baseline --frames 20 --output .tmp_tests/7203807/baseline.json
uv run python validation/accuracy/endoluminal-coupled-startup/qualify.py \
  --passes 4 8 16 32 64 --frames 300 --output .tmp_tests/7203807/budgets.json
```

The baseline command succeeds only if the negative control exhibits a failed
gate. The candidate command returns exit code 1 on a failed gate. Each candidate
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

The static zero-command case already rejects every candidate budget. The
300-frame plus post-reset matrix, continuation/recapture, CUDA acceptance,
matched timing and visible dual-device Workflows validation are **not reached**
for a candidate. No 30 Hz result is claimed. A failed physics gate cannot be
converted into acceptance by rendering an unscored rollout.

The next contact implementation needs a joint elasticity/contact constraint
solve, with a consistent unilateral active set and interaction weights, rather
than another final projection-order cleanup. It must pass the same independent
oracles and the 1% edge gate at every completed frame before the dependent
workflow is qualified. Preserve this negative control and the original startup
candidate while replacing this experimental schedule.
