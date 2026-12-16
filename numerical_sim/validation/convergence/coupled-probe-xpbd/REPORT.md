---
kind: convergence
domain: coupling
status: measured on corrected XPBD, release verification pending
summary: Halving the timestep changed mean probe force by at most 2.02% at 128 tissue and contact updates per substep.
---

# How sensitive is probe force to the simulation timestep?

**At 128 tissue sweeps with contact updated on every sweep, halving the timestep changed
the mean normal force by at most 2.02%.** This was the lowest tested setting that met
the 5% limit in both scenes. At 256 sweeps, the largest change fell to 0.29%.

For a robot learning to press on tissue, a change in simulation settings can change the
force signal the policy receives. This study measures how sensitive that signal is to the
timestep. It uses a simulated tissue block and has no physical force measurement.

![A spring-supported probe pushes up against a hanging tissue block. The chart compares force changes for two meshes at five solver settings.](figures/probe-convergence.png)

*The tissue pushes down on the probe. Shorter bars mean the measured reaction changed
less when we halved the timestep. Both bars must end within the shaded 5% region.*

## What we simulated

A spring-supported holder raises a spherical probe against a soft block fixed at the top.
MuJoCo-Warp moves the holder. The i4h extended position-based dynamics (XPBD) solver
deforms the block and returns the contact force to the holder, which can move back
under load. We disabled friction to isolate the normal reaction.

We ran two scenes with different block grids. The second scene was also translated
and rotated 90° around the vertical axis. Each scene is compared with **itself** at a
smaller timestep. The experiment does not isolate the effect of changing the mesh.

| Setting | Value |
| --- | --- |
| Block grids | 4 × 4 × 4 in scene 0 and 3 × 3 × 3 in scene 1, with 20 mm cells |
| Probe | 15 mm radius, 10 mm offset from the holder, 2 mm contact margin |
| Holder | 1 kg mass, 1,000 N/m spring, 100 N·s/m damping, 0.15 m slide target |
| Tissue | 1,000 N/m per edge, 10¹⁰ N/m⁵ per tetrahedron, relaxation factor 4 |
| Frame interval | 1/60 s and 1/120 s, each with four substeps |
| Duration | Four simulated seconds, averaging the final second |

## How the force changed

A **tissue sweep** updates the tissue constraints once. A **contact update** corrects
the interaction between probe and block. We varied both counts within each substep.
A valid comparison requires continuous contact throughout the averaging window and
a finite downward mean force in each scene at both timesteps.

We divide the absolute difference between the two mean vertical forces by the
magnitude of the mean at 1/60 s. The existing qualification rule allows at most
**5% change per scene**. We use unrounded measurements to make that decision.

| Tissue sweeps | Contact updates | Scene 0 change | Scene 1 change | Both within 5%? |
| ---: | ---: | ---: | ---: | --- |
| 32 | 3 | 20.20% | 23.89% | No |
| 32 | 32 | 10.21% | 10.37% | No |
| 64 | 64 | 5.85% | 4.99% | No |
| 128 | 128 | 2.02% | 1.35% | Yes |
| 256 | 256 | 0.29% | 0.02% | Yes |

**Why 128 sweeps?** Updating contact on every sweep reduced the largest change at
32 sweeps from 23.89% to 10.37%. At 64 sweeps, scene 1 met the limit but scene 0
still exceeded it. The 128-sweep setting costs 512 tissue and contact updates per
frame. These are offline qualification settings. The study does not measure real-time performance.

### Measured forces at 128 sweeps

| Scene | Mean at 1/60 s (N) | Mean at 1/120 s (N) | Absolute difference (N) |
| --- | ---: | ---: | ---: |
| 0 | −5.6561 | −5.7702 | 0.1141 |
| 1 | −5.2876 | −5.3591 | 0.0715 |

Negative values indicate a downward reaction on the probe. For example, in scene 0
the mean force changed by 0.1141 N relative to 5.6561 N, giving 2.02%.

### What explains the difference?

We also held the internal substep duration fixed at 1/480 s. We compared eight substeps
per frame at 1/60 s with four at 1/120 s, using 128 tissue and contact updates per substep.

The mean normal forces differed by **0.0000863% in scene 0** and **0.0000718% in scene 1**.
The much smaller difference at equal substep duration suggests that the internal
solver schedule contributed to the original discrepancy. This check cannot isolate the cause.

## Scope and qualification history

The earlier 0.14 m slide target relied on excess sag in the block. After the
[XPBD correction](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/75),
one scene lost contact at 1/60 s and both lost contact at 1/120 s. We raised the
target by 10 mm before the iteration study to restore a loaded comparison.
With the new target, the unloaded probe would reach 7.19 mm above the undeformed
bottom of the block, including the contact margin. Contact can still push the holder
back. The force limit stayed at 5%. Verification on the intended release remains pending.

All ten timestep runs maintained contact and finite states. The reaction passed to
the holder matched the force recorded by i4h at every sampled frame. The separate
[coupling qualification](raw/qualification.rows.json) passed **8 of 8 checks**,
including holder deflection, contact moment and three catheter checks.
All **12 CPU tests** of the acceptance rule passed.

The [full results](raw/matrix.json) include the unrounded normal and full-vector
changes. The [per-run summaries](raw/probe-summaries.json) include force variability,
contact fractions and settling checks. See the [source fingerprints](raw/provenance.json)
and [probe driver](repro/probe_study.py) for the recorded settings.

## Reproduction

The original study ran on 2026-12-09 on an NVIDIA RTX PRO 6000 Blackwell Workstation
Edition, driver 615.71.09, Python 3.12.12, Warp 1.19.0, Newton 1.9.0rc1 (`8cb799e`)
and MuJoCo-core/MuJoCo-Warp 4.1.0. The matrix used revision `e282287` with
explicit fixture overrides. Tracking reference NVBug 6952732.

From `numerical_sim/` with production data and CUDA available, run the
[comparison command](../../COMPARISON.md) to reproduce the matrix and qualification.
Use `--answer N` to review results without replacing the saved evidence.

```bash
I4H_DATA="$PWD/data" uv run --locked --all-packages --extra coupled --group dev --with matplotlib \
  python validation/compare.py --only probe --answer N
```

For a single run with a full per-frame trace, use the following command.

```bash
uv run --locked --all-packages --extra coupled python \
  validation/convergence/coupled-probe-xpbd/repro/probe_study.py \
  --target 0.15 --iterations 128 --contact-iterations 128 --substeps 4 \
  --dt 0.016666666666666666 --output probe-dt60.json
```
