---
kind: repeatability
domain: endoluminal
status: measured; acceptance criterion approved 2026-12-09
summary: Twenty independent 600-step runs on RTX PRO 6000 Blackwell; regional peak-displacement spread reaches 4.65e-4 scene units, while sampled node positions differ by up to 8.05e-3.
---

# Regional vessel repeatability (NVBug 7048561)

On 2026-12-09, ten independent processes per execution mode ran the regional
vessel scenario for 600 steps with two environments. The largest difference
between runs in a region's peak displacement was **4.65343706e-4 scene units**
with CUDA graphs and **1.42523553e-4** with eager execution. Every sampled state
was finite. All trials used identical initial positions and actions.

Peak displacement and position at the same time are different measurements.
At retained 60-step checkpoints, the same vessel node differed between runs by
up to **8.04567815e-3 scene units** with graphs and **7.91806632e-3** in eager
mode. Those position differences occurred at frame 600. A tolerance for peak
displacement does not establish a tolerance for trajectories or node positions.

## Measurements

| Execution | Independent runs | Largest regional peak difference | Median pairwise peak difference | Largest sampled node separation |
| --- | ---: | ---: | ---: | ---: |
| CUDA graph | 10 | 0.000465343706 | 0.000128959306 | 0.00804567815 |
| Eager | 10 | 0.000142523553 | 0.000112301670 | 0.00791806632 |

All numbers are **scene units**. Each mode has 45 pairwise comparisons sharing
the same ten trials; these are not 45 independent samples. The largest
cross-mode difference in regional peaks, over all 100 captured/eager pairs,
was 0.000472535379. This cross-mode comparison is separate from same-mode
repeatability.

The largest same-mode peak differences were both in environment 1's `unassigned`
region: captured trials 2 and 4, and eager trials 1 and 6. The largest sampled
node separation was at vessel node 47, environment 1, frame 600: captured trials
2 and 4, and eager trials 6 and 10. Only frames 0, 60, ..., 600 were retained as
full vessel positions; separation between those checkpoints can be larger.

Per-region range of peak displacement across all ten runs:

| Region | Captured env 0 | Captured env 1 | Eager env 0 | Eager env 1 |
| --- | ---: | ---: | ---: | ---: |
| unassigned | 8.53543170e-5 | 4.65343706e-4 | 7.63607677e-5 | 1.42523553e-4 |
| branch_0 | 9.77516174e-5 | 4.28706408e-5 | 1.22606754e-4 | 5.91427088e-5 |
| branch_1 | 1.05679035e-4 | 5.45382500e-5 | 1.31666660e-4 | 1.01864338e-4 |
| branch_2 | 1.05738640e-4 | 5.32418489e-5 | 1.33156776e-4 | 1.02937222e-4 |

## Scenario and metric

The regional membership and commands follow the `regional_case` QA fixture:
start from `aorta_centreline`, assign centreline branches 0, 1 and 2 to separate
regions, leave other branches `unassigned`, and attach the instrument regions
sidecar. Use two environments and the 600-step qualification insertion schedule:
insertion rates 0.4 and 0.7; the second action component is 0.15 for the first
120 steps; the third is +0.1 for the first 60 steps and -0.1 for the next 60.
The latter two components are zero thereafter.

For each region and environment, find the largest Euclidean displacement of any
incident vessel-tree node from its own initial position, over all 600 steps.
For two independent runs, take the largest absolute difference of those regional
peaks across the four regions and two environments. The reported spread is the
largest such difference among all pairs within a mode. This is the QA metric,
not the maximum pointwise difference between complete simulation states.

The harness uses the **current case and physics source**, including the current
128-node catheter. It is not a replay of the historical v0.9.0 binary. The
current case already declares its vessel material provider; the harness keeps
it and inserts only a missing provider. Calling the old fixture unchanged would
duplicate that provider. The fixture's UI declaration is omitted because no UI
is constructed. The generated case and sidecar are retained with the evidence.

Each trial started a fresh Python process, loaded and prepared the case, then
executed the complete schedule. Captured trials explicitly checked that a CUDA
graph existed; eager trials checked that it did not. Runs executed sequentially
without resetting and reusing a prior trial. All ten captured trials preceded
the ten eager trials. This is not a performance comparison.

## Scope and approved criterion

The measured ranges contradict a general `1e-7` repeatability claim. They are
finite-sample observations for this scenario and platform, not guaranteed upper
bounds. They also do not explain which solver operation causes the variation.
The earlier L4 observation requires separate qualification on that hardware and
software; this campaign does not supersede it.

The owner approved an **absolute tolerance of 0.001 scene units (`rtol=0`)** on
2026-12-09 between corresponding regional peaks for this exact 600-step,
two-environment scenario on the qualified source/software/platform below,
assessed separately for eager and captured execution. For every region and
environment, `abs(peak_run_a - peak_run_b) <= 0.001` must hold; the campaign
passes only if every pair satisfies the limit in both modes. All 90 same-mode
pairs in the retained campaign pass. No trial is omitted or accepted by majority.

This engineering criterion is about 2.15 times the largest observed same-mode
spread. It is not a measured confidence bound or a position/trajectory tolerance.
No deliberate fault or regional-edit sensitivity was qualified here, and this
criterion does not replace the existing environment-isolation assertions.
Requalification is needed before extending it to another case, duration, source
version or GPU/software stack. Existing pytest tolerances remain unchanged.

The [analysis command](repro/analyze.py) checks this limit and returns a nonzero
exit status on failure. Its [criterion check](criterion-check.json) recomputes
the retained measurements with the approved limit. The earlier raw readback is
retained as originally produced, before the criterion was approved.

## Source and machine

| Setting | Value |
| --- | --- |
| Physics commit | `e9e53df2af2b41bc97ffdf72e9b34b8e0bedc52e` |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| Driver | 615.71.09 |
| Python | 3.12.12 |
| Warp | 1.19.0 |
| Newton | 1.9.0rc1, commit `8cb799e785406b25c800de2a55a0599695e5d3a0` |
| NumPy / USD | 2.4.6 / 26.5 |
| Physical step | 0.016666667, 8 substeps, 1 iteration |
| Horizon | 600 steps, approximately 10 simulated seconds |
| Bodies / regions | Two environments; four vessel regions |
| Source changes | Documentation/comment correction and measurement harness; no solver edits |

The complete source commit, hashes of package source, case inputs, assets and
lockfile, and per-trial package origins are in the
[manifest](raw/2026-12-09/manifest.json) and trial records. The campaign confirmed
that the hashed sources, assets and generated case were unchanged throughout.
The exact measurement script used in the campaign is preserved as
[measured-source.txt](raw/2026-12-09/measured-source.txt); its hash matches the
measurement-script entry in the manifest. The archive retains the paths used during
the original runs. The current measurement script includes formatting changes
and an updated example command. The analysis adds the approved acceptance check.
The physics inputs and measured trial arrays are unchanged.

## Reproduce and inspect

From `numerical_sim/`, using the pinned environment:

```bash
uv sync --locked --group dev
uv run python validation/repeatability/endoluminal-repeatability/repro/measure.py \
  --output .tmp_tests/7048561-new-run --trials 10
uv run python validation/repeatability/endoluminal-repeatability/repro/analyze.py \
  .tmp_tests/7048561-new-run --output .tmp_tests/7048561-new-run/readback.json
```

Use a new output directory for each campaign. `--data` can select an explicit
production data directory; the default is this checkout's `data/`.

All 20 trials, logs, 600-frame regional displacement traces, peak frames, actions,
initial positions, full vessel positions every 60 frames, and final scene
positions/velocities are retained under [raw/2026-12-09](raw/2026-12-09/).
The [CSV](raw/2026-12-09/peaks.csv) exposes all 160 regional/environment peaks.
The [summary](raw/2026-12-09/summary.json) retains all 90 same-mode pairwise
comparisons, and the [independent readback](raw/2026-12-09/readback.json) records
the pointwise comparison and verifies the traces and checkpoints. Raw files have
[SHA-256 checksums](raw/2026-12-09/checksums.json).

Validation: 20/20 complete trials; finite positions and velocities after every
step; identical initial vessel positions, actions, membership, software and GPU
identity across all trials; summary recomputed from retained traces; regional
trace values at checkpoints independently recomputed from retained positions.
No trial failed or was discarded. Focused Python lint and whitespace checks
passed. The runtime pytest suite was not run for this measurement-only change.
