---
kind: convergence
domain: coupling
status: measured on corrected XPBD; release verification pending
summary: Loaded probe passes the unchanged 5% timestep-refinement bound with 128 interleaved tissue/contact sweeps; 256 sweeps reduce the differences further.
---

# Loaded XPBD probe qualification (NVBug 6952732)

The corrected Tet XPBD solver needs an intentionally loaded probe fixture and a
converged tissue/contact schedule. The qualification slide target changes from
**0.14 to 0.15 m**, and each of four substeps now runs **128 tissue sweeps with
contact projected every sweep**, replacing 32 tissue sweeps and three contact
events. The normal-force refinement bound remains **5%**. Catheter configuration,
material stiffness, contact model and other acceptance bounds are unchanged.

These are offline qualification settings. They do not change production case
budgets or establish interactive performance. Four substeps with 128 iterations
means 512 tissue/contact sweeps per outer frame. A faster solver is separate work.

This change depends on the consistent-Jacobi XPBD correction in
[PR #75](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/75).
Verification on the intended merged release is still required.

## Why the fixture changes

The legacy fixture relied on excessive tissue sag from the inconsistent XPBD
update. After that update was corrected, the probe loses sustained contact: the
previous unchanged qualification fell from 7/8 to 5/8 passing rows. Retained traces
showed last-second contact in 60/60 frames in world 0 and 0/60 in world 1 at
`dt=1/60`, and no contact in either world at `dt=1/120`. A zero-load relative-force
comparison cannot qualify convergence.

The new target was selected before the iteration study to raise the unloaded
sphere by 1 cm. With holder start z=-0.1 m, target 0.15 m, mass 1 kg, spring
1000 N/m and gravity 9.81 m/s², its unloaded equilibrium is z=0.04019 m. Including
the 0.015 m sphere radius and 0.002 m contact margin, its top reaches z=0.05719 m,
7.19 mm above the undeformed block bottom at z=0.05 m. Contact still deflects the
holder, so the two-way interaction remains active. This is a documented fixture
revision, not a passing result for the old load placement.

The updated qualification additionally requires negative finite mean normal
reaction and contact on every frame of the final averaging window in both worlds
at both timesteps. Invalid or unloaded runs fail the refinement check without a
zero-denominator division.

## Convergence study

Each row uses target 0.15 m, four substeps, four simulated seconds and the
last-second mean at `dt=1/60` versus `1/120`. Materials remain spring=1000 N/m per
edge and volume=1e10 N/m⁵ per tet, with Tet relaxation=4 and frictionless contact.
Mesh variants, environment transforms, masses, rigid slide and damping are retained.

| Tissue sweeps | Contact events | World 0 normal change | World 1 normal change | Original 5% bound |
| ---: | ---: | ---: | ---: | --- |
| 32 | 3 | 20.1978% | 23.8917% | fail |
| 32 | 32 | 10.2096% | 10.3680% | fail |
| 64 | 64 | 5.8474% | 4.9911% | fail |
| 128 | 128 | 2.0167% | 1.3531% | pass |
| 256 | 256 | 0.2922% | 0.0177% | pass |

Loading alone does not solve the failure. Increasing the solve budget and
interleaving contact with tissue are necessary for this fixture. Settling time
alone is insufficient: the lower-budget runs had steady final-second means.

At 128 sweeps the mean normal forces are [-5.65610625, -5.28755406] N at `1/60`
and [-5.77017192, -5.35910043] N at `1/120`. The full-vector changes are 2.0149%
and 1.6673%, reported for information. At 256 sweeps the full-vector changes are
0.2957% and 0.6085%; this check supports convergence rather than replacing the
normal-force acceptance rule.

All matrix runs remain finite, have contact in both worlds throughout the final
second, and report exact reaction == ToolForce for every sampled frame. This
identity checks the reaction mapping, not independent material accuracy.

An isolation run at `dt=1/60` with eight substeps and 128 sweeps has the same
internal duration `h=1/480` as `dt=1/120` with four substeps. Their settled mean
normal forces differ by only 0.0000863% and 0.0000718%. This supports internal
finite-iteration tissue/contact error as the dominant source in this scenario;
it does not establish accuracy of every coupling configuration.

## Environment and evidence

The final implementation passes **8/8 qualification rows**, including sustained
loaded contact, reaction identity, holder deflection, moment bounds and all three
unchanged catheter checks. The CPU guard tests pass **12/12**, covering the
unchanged 5% rule and rejection of intermittent, unloaded, upward or non-finite
mean reactions in either timestep run.

Measured on 2026-12-09 using RTX PRO 6000 Blackwell Workstation Edition, driver
615.71.09, Python 3.12.12, Warp 1.19.0, Newton 1.9.0rc1 at
`8cb799e785406b25c800de2a55a0599695e5d3a0`, MuJoCo-core/MuJoCo-Warp 4.1.0.
The matrix used physics source `e282287c0779f96e865235b6ea1d53c6fcaff266` with
explicit fixture overrides. Runs were sequential. Other GPU processes were
present, so no performance comparison is claimed.

- [Consolidated matrix](raw/matrix.json).
- [Per-run summaries](raw/probe-summaries.json), including force variability,
  consecutive averaging windows, continuous contact and finite-state results.
- [Study provenance](raw/provenance.json), including source and lock fingerprints.
- [Final qualification rows](raw/qualification.rows.json).

## Reproduction

Run from `numerical_sim/` with production data present:

```bash
uv sync --locked --all-packages --extra coupled --group dev
I4H_DATA="$PWD/data" uv run --locked python scripts/qualify_coupling.py --json coupling.json
uv run --locked pytest tests/packages/test_coupling_qualification.py -q
```

To reproduce a matrix point, run the retained study driver; it records per-frame
forces, torques, finite state, contact counts, holder positions and ToolForce error:

```bash
uv run --locked python validation/convergence/coupled-probe-xpbd/repro/probe_study.py \
  --target 0.15 --iterations 128 --contact-iterations 128 --substeps 4 \
  --dt 0.016666666666666666 --output probe-dt60.json
```

Repeat with `--dt 0.008333333333333333`; compare the absolute difference in mean
normal force divided by the absolute coarse-timestep mean. Retain the 5% bound
and both loaded-contact validity checks. The study driver can also reproduce the
legacy 32/3 schedule with `--iterations 32 --contact-iterations 3`; use target
0.14 m to inspect the old placement explicitly.
