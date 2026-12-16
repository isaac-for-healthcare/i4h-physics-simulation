---
kind: repeatability
domain: endoluminal
status: measured, regional peak criterion approved 2026-12-09
summary: Over ten runs per execution mode, regional peak displacement varied by up to 0.000465 scene units and individual sampled node positions by up to 0.00805.
---

# How repeatable is vessel motion during catheter insertion?

**Both execution modes met the 0.001 scene-unit limit for regional peak displacement.**
The largest difference between repeated runs was **0.000465** with CUDA graphs and
**0.000143** with eager execution. At the same simulation step, individual vessel
nodes differed by as much as **0.00805 scene units**.

For a robot learning task, the distinction matters. A reward based on the maximum
movement of a vessel region can be similar across runs even when a particular point
on the vessel follows a different path. If a policy depends on the position of a
specific node at each step, check that quantity directly.

![Regional peak differences for both execution modes and the maximum separation of corresponding vessel nodes at eleven checkpoints.](figures/vessel-repeatability.png)

*Left, the number after each region identifies the environment. The dashed limit applies
only to regional peaks. Right, each point shows the largest separation between corresponding
nodes at that checkpoint. The two panels use different scales.*

## What we repeated

We replayed the same insertion and steering commands with the same starting positions
in **20 independent processes**. Each process simulated a 128-node catheter inside a
deformable aorta for 600 steps, about 10 simulated seconds. Two parallel environments
used different insertion rates. We compared each environment only with its counterpart.

- **CUDA graph** execution records the GPU work for a step and replays it. We ran ten trials.
- **Eager** execution submits the operations individually. We ran another ten trials.

The experiment measures variation between runs on the same system. It does not measure
how accurately the simulated vessel matches a physical vessel or how fast the two modes run.

## What we measured

**Regional peak displacement.** For each of four regions, we found the largest distance
any vessel node moved from its starting position over all 600 steps. We compared these
peaks between every pair of trials within each mode, keeping region and environment fixed.
For each pair, we kept the largest of the eight differences (four regions in two
environments). The table gives the maximum and median of those 45 values per mode.
The pairs share trials and are statistically dependent.

**Node separation at a checkpoint.** Every 60 steps, we compared the 3D positions of the
same node in the same environment across runs. The largest separation can involve a
different node or pair of runs at each checkpoint. Differences between checkpoints may be larger.

All distances are in the simulation's scene units. The vessel geometry uses an enlarged
coordinate system, so these values should not be read as millimetres of anatomical motion.

| Execution | Runs | Largest peak difference | Median pairwise peak difference | Largest sampled node separation |
| --- | ---: | ---: | ---: | ---: |
| CUDA graph | 10 | 0.000465 | 0.000129 | 0.008046 |
| Eager | 10 | 0.000143 | 0.000112 | 0.007918 |

The largest sampled separation in both modes occurred at **step 600** for node 47 in
environment 1. The largest regional peak difference also occurred in environment 1,
in the region containing the other branches. These observations do not identify
which solver operation caused the variation.

### Which regions varied most?

Each cell is the largest peak minus the smallest peak across ten runs. Branches
0, 1 and 2 are tracked separately. All other branches form the `unassigned` region.

| Region | CUDA graph, env 0 | CUDA graph, env 1 | Eager, env 0 | Eager, env 1 |
| --- | ---: | ---: | ---: | ---: |
| Other branches | 0.000085 | 0.000465 | 0.000076 | 0.000143 |
| Branch 0 | 0.000098 | 0.000043 | 0.000123 | 0.000059 |
| Branch 1 | 0.000106 | 0.000055 | 0.000132 | 0.000102 |
| Branch 2 | 0.000106 | 0.000053 | 0.000133 | 0.000103 |

Across the 100 comparisons between CUDA graph and eager trials, the largest difference
in corresponding regional peaks was **0.000473 scene units**. The acceptance rule
assesses each mode separately.

## What the limit covers

The approved absolute tolerance is **0.001 scene units** with zero relative tolerance.
Every corresponding regional peak must meet it for every pair of runs in both modes.
The threshold was approved on 2026-12-09 for this specific two-environment, 600-step
scenario. The limit is an engineering criterion. It gives no statistical guarantee for future
runs and sets no tolerance on individual node positions, trajectories or policy rewards.

The measured spread exceeded the earlier proposed `1e-7` tolerance. Other hardware,
including the previously investigated L4, needs its own qualification. Changes to the
source, case, duration or software stack also require requalification. The study leaves
the existing environment-isolation checks and pytest tolerances unchanged.

## Experiment settings and evidence

| Setting | Value |
| --- | --- |
| Physics commit | `e9e53df2af2b41bc97ffdf72e9b34b8e0bedc52e` |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| Driver | 615.71.09 |
| Python | 3.12.12 |
| Warp | 1.19.0 |
| Newton | 1.9.0rc1, commit `8cb799e785406b25c800de2a55a0599695e5d3a0` |
| NumPy / USD | 2.4.6 / 26.5 |
| Physical step | 1/60 s, eight substeps, one iteration per substep |
| Insertion rates | 0.4 in environment 0 and 0.7 in environment 1 |
| Steering inputs | Second action component 0.15 for steps 1–120. Third component +0.1 for steps 1–60 and −0.1 for 61–120. Both zero thereafter. |

The [analysis](repro/analyze.py) verified that the initial positions, actions, region
membership, software and GPU were consistent. All 20 trials completed with finite
positions and velocities. The [criterion check](criterion-check.json) reports the
largest differences and the trial pairs that produced them.

The [recorded campaign](raw/2026-12-09/) includes [regional peaks](raw/2026-12-09/peaks.csv),
[summary statistics](raw/2026-12-09/summary.json), [checkpoint verification](raw/2026-12-09/readback.json),
[checksums](raw/2026-12-09/checksums.json) and the [source manifest](raw/2026-12-09/manifest.json).
The retained readback predates the approval of the peak limit. Tracking reference NVBug 7048561.

The [archived case](raw/2026-12-09/case.yaml) now includes the [vessel region definitions](raw/2026-12-09/aorta_regions.yaml)
directly. It can move with the archive and uses `I4H_DATA` for the production assets.
We replaced machine-specific paths with portable references, hashed the GPU identifier
and refreshed the checksums. All 20 trial arrays and their measured values are unchanged.
The manifest retains the original case hash alongside the portable case hash.
The [original archive](https://github.com/isaac-for-healthcare/i4h-physics-simulation/tree/0018400d24e8e024f82b33a77bbde16af813a69f/numerical_sim/validation/repeatability/endoluminal-repeatability/raw/2026-12-09)
preserves the files as recorded.

## Reproduction

From `numerical_sim/` with production data and CUDA available, use the
[comparison command](../../COMPARISON.md) to repeat the campaign and compare with the
published values. Use `--answer N` to discard the proposed changes.

```bash
uv sync --locked --group dev
I4H_DATA="$PWD/data" uv run --locked --with matplotlib python validation/compare.py --only repeatability --answer N
```

To keep all trial arrays and logs for independent analysis, use a new output directory.

```bash
uv run --locked python validation/repeatability/endoluminal-repeatability/repro/measure.py \
  --output .tmp_tests/vessel-runs --trials 10
uv run --locked python validation/repeatability/endoluminal-repeatability/repro/analyze.py \
  .tmp_tests/vessel-runs --output .tmp_tests/vessel-runs/readback.json
```

The analysis returns a nonzero exit status if the regional peak criterion fails.
