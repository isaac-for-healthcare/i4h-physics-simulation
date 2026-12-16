---
kind: parity
domain: surgical
status: measured
summary: Across nine liver loading states, i4h’s mean RMS position error ranged from 3.844 to 3.851 mm against Newton VBD, FEBio and SOFA.
---

# Liver deformation parity with Newton VBD, FEBio and SOFA

We compared the positions of 1,986 liver surface markers in i4h with those
in three reference simulations. Across nine loading states, the root mean
square (RMS) position error averaged **3.851 mm against Newton VBD** and
**3.844 mm against both FEBio and SOFA**. The largest difference at a
single marker was **10.783 mm**. All three comparisons showed the largest
RMS error on patch 6, a load we held out of calibration.

The solvers already differed [under gravity alone](#deformation-under-gravity).
Against FEBio, the RMS position error was **3.764 mm for i4h PBD** and
**0.123 mm for Newton VBD** at their respective benchmark settings.

## Experimental setup

We fixed part of the liver in place and let the rest settle under gravity.
This gave the first of nine loading states. For each of the other eight
states, we moved a small patch of the liver surface in a prescribed direction
and measured the resulting deformation. Each patch started from gravity
equilibrium, so the displacements did not accumulate.

![The liver settles under gravity, patch 6 moves, and i4h and Newton VBD surface positions are compared.](figures/liver-protocol.gif)

**Figure 1.** We held 391 surface markers fixed (teal), then moved the 37
markers of patch 6 (gold) by 19.96 mm. The animation interpolates between
the saved rest, gravity and loaded shapes to illustrate the sequence.
The final frame maps the distance between corresponding i4h and Newton VBD
markers using their saved 3D positions. [View the still diagram](figures/liver-setup.png).

| Parameter | Value |
| --- | --- |
| Geometry | `liver_h12`, 1.5 L liver, 12 mm tetrahedral mesh, 3,842 nodes |
| Measurement points | 1,986 corresponding surface markers in every solver |
| Reference material | Young’s modulus 5,287.924 Pa, Poisson’s ratio 0.45, density 1,060 kg/m³ |
| Boundary conditions | Nodes inside a fixed sphere held in place, gravity of 9.81 m/s² along −y |
| Patch displacement | 5.50–19.96 mm across eight independent loads |
| Reference solvers | Newton 1.6.1 VBD (20 substeps, 40 iterations), FEBio 4.12 and SOFA v25.12 (neo-Hookean tetrahedra) |
| i4h solver | Position-based dynamics (PBD) at 60 Hz, density-lumped masses, particle damping 0.97 |

In i4h we applied each patch displacement over 0.25 s, held it for 3 s and
allowed the liver to settle. For both gravity and patch loading, every node
had to move less than 0.1 mm over a one-second interval within 30 s.
All selected runs met this criterion. The [loading protocol](repro/data/protocol.json)
specifies the fixed markers, driven patches and displacement vectors.

### Patch 6 across the four solvers

![Loaded liver surfaces in i4h PBD, Newton VBD, FEBio and SOFA. Movement is more localised around patch 6 in i4h.](figures/liver-solver-views.png)

**Figure 2.** We rendered the saved surface positions for patch 6 with the
same camera and scale. Colour shows how far the surface moved from each
solver’s gravity equilibrium (grey outline). The i4h panel uses the run
compared with Newton VBD.

Movement was more localised in i4h. Of the 1,558 surface markers that were
neither fixed nor driven, 123 moved at least 10 mm in i4h, compared with
209 in Newton VBD and 214 in both FEBio and SOFA.

## Calibration

The PBD `spring` gain controls edge length and the `volume` gain controls
tetrahedral volume. These numerical gains depend on the mesh and solver
settings. We evaluated all nine combinations of `spring` (0.5, 1.0, 1.5)
and `volume` (0.1, 0.5, 1.0) separately for each reference.

We selected the gains using gravity and patches 1–4. The fit accounted for
both final marker positions and movement from gravity equilibrium.
**Patches 5–8 were held out** and played no part in selecting the gains.

| Parameter | Newton VBD | FEBio | SOFA |
| --- | ---: | ---: | ---: |
| Selected spring gain | 1.0 | 1.0 | 1.0 |
| Selected volume gain | 1.0 | 1.0 | 1.0 |
| i4h substeps per frame | 8 | 8 | 8 |
| i4h iterations per substep | 8 | 8 | 8 |

All three fits selected the default gains in the
[i4h liver case](../../../surgical/src/i4h_surgical/cases/liver_h12.yaml).
The [calibration script](repro/scripts/calibrate_pbd.py) ranks settled fits
by the sum of their mean relative RMS errors in position and incremental
displacement. The historical regression limits play no part in selecting
the gains.

## Parity results

- **Position error** is the distance between corresponding i4h and reference
  markers in the final shape. We used all 1,986 surface markers.
- **Incremental displacement error** measures how much the two solvers differ
  in their response to a patch load. We subtracted each solver’s own gravity
  equilibrium from its loaded positions, then compared the displacement
  vectors at markers that were neither fixed nor driven.

We calculated the RMS error across markers for each state, then averaged
those values with equal weight per state. Position errors cover all nine
states. Incremental errors cover the eight patch loads. The held-out means
cover patches 5–8 only.

| Measured error (mm) | Newton VBD | FEBio | SOFA |
| --- | ---: | ---: | ---: |
| Mean position RMS | 3.851 | 3.844 | 3.844 |
| Mean position RMS on held-out loads | 3.952 | 3.968 | 3.968 |
| Highest position RMS | 4.677 | 4.745 | 4.745 |
| Largest position error at one marker | 10.783 | 10.591 | 10.591 |
| Mean incremental displacement RMS | 0.803 | 0.815 | 0.815 |
| Mean incremental displacement RMS on held-out loads | 0.843 | 0.879 | 0.879 |
| Highest incremental displacement RMS | 1.834 | 1.956 | 1.956 |
| Largest incremental displacement error at one marker | 7.667 | 7.321 | 7.322 |

**Patch 6** imposed the largest movement (19.96 mm). It produced the
highest RMS errors in both position and incremental displacement against
every reference. **Patch 1** produced the largest individual marker errors
against Newton VBD, at 10.783 mm for position and 7.667 mm for incremental
displacement.

![Errors in millimetres for each loading state and reference, with calibration loads separated from held-out loads.](figures/liver-parity.png)

**Figure 3.** Darker cells indicate larger errors within each metric.
Bold numbers mark the largest error in each row. Gravity alone has no
incremental displacement. The [per-state results](raw/liver-parity-by-state.csv)
retain full precision.

## Deformation under gravity

### Direct solver comparison

Before moving a patch, we compared the settled 3D positions of all 1,986
surface markers for every pair of solvers. The table uses the original
benchmark runs, with 8 substeps and 8 iterations per substep for i4h PBD
and 20 substeps and 40 iterations per substep for Newton VBD.

| Solver pair | RMS difference (mm) | Largest marker difference (mm) |
| --- | ---: | ---: |
| i4h PBD vs Newton VBD | 3.768 | 9.235 |
| i4h PBD vs FEBio | 3.764 | 9.084 |
| i4h PBD vs SOFA | 3.765 | 9.084 |
| Newton VBD vs FEBio | 0.123 | 0.655 |
| Newton VBD vs SOFA | 0.123 | 0.655 |
| FEBio vs SOFA | 0.00012 | 0.00132 |

FEBio and SOFA predicted nearly identical shapes. We therefore used FEBio
as the common reference for the following comparisons.

### Effect of VBD substeps and iterations

We ran Newton VBD 1.6.1 under gravity alone at 60 Hz, varying the number of
substeps per frame and iterations per substep. We kept the mesh, material
inputs, fixed nodes and gravity unchanged. The i4h row gives the original
result for comparison.

| Solver | Substeps per frame | Iterations per substep | RMS difference from FEBio (mm) |
| --- | ---: | ---: | ---: |
| i4h PBD | 8 | 8 | 3.764 |
| Newton VBD | 8 | 8 | 2.070 |
| Newton VBD | 8 | 40 | 0.179 |
| Newton VBD | 20 | 8 | 0.190 |
| Newton VBD | 20 | 40 | 0.123 |

At 8 × 8, Newton VBD’s RMS difference from FEBio was **45% smaller** than
i4h PBD’s. Increasing either VBD setting alone reduced the difference to
below 0.2 mm. Matching the counts does not ensure equal computational cost.
The [full-precision results](raw/gravity-comparisons.csv) distinguish the
archived 20 × 40 reference from the separate 20 × 40 run in this table.

### Where the liver sagged

![Compared with FEBio, i4h sags more on the left and less on the right. Newton VBD at 20 × 40 closely matches FEBio on both sides.](figures/gravity-comparison.png)

**Figure 4.** Colour shows the difference in **vertical movement** from
FEBio on the original mesh. Orange indicates more downward movement and
blue indicates less. The numbers average the free surface markers on
each side of the dashed line at x = 0. The tables above use distances
in all three dimensions.

In this view, i4h sagged **2.43 mm more** than FEBio on the left and
**1.73 mm less** on the right. Newton VBD at 8 × 8 sagged more on both
sides. At 20 × 40, its mean vertical difference was under 0.1 mm on
each side.

### What might explain the difference?

The [i4h PBD solver](../../../physics/src/i4h_physics/systems/mechanics/tet.py)
repeatedly corrects edge lengths and tetrahedral volumes. The
[Newton VBD driver](repro/scripts/newton_run.py) derives its elastic
parameters from the same Young’s modulus and Poisson’s ratio used by
[FEBio](repro/scripts/febio_run.py) and [SOFA](repro/scripts/sofa_run.py).

**Hypothesis.** A single pair of PBD gains may make some regions of this
mesh effectively too stiff and others too compliant relative to the
neo-Hookean models. The opposite directions of the sag differences are
consistent with this explanation. The VBD runs show that solver settings
also affect agreement. These comparisons cannot isolate how much of the
remaining difference comes from the material model or the numerical method.

## Historical regression limits

The [original benchmark](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/c5a168a3bd09e67da0f071a76a8bb986cfb2e8d3/numerical_sim/validation/parity/surgical-liver-softbody/REPORT.md#calibration-and-comparison)
carried forward the error range of an earlier experiment so that future
runs could detect a loss of agreement with the reference solvers.

| Metric | Worst historical error (mm) | Historical regression limit (mm) |
| --- | ---: | ---: |
| Position RMS error | 4.745 | 5 |
| Maximum position error | 10.783 | 11 |
| Incremental displacement RMS error | 1.956 | 2 |
| Maximum incremental displacement error | 7.667 | 8 |

We checked the limits against the October–November 2026 runs with both
PBD gains set to 1.0. For each metric, the table shows the largest error
across all states and all three references in the [archived results](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/361c2f1b34deaa0148e86d8f4c833308754f4f8d/numerical_sim/validation/parity/surgical-liver-softbody/raw/pbd-reference-comparison.json).
Rounding each value up to the next whole millimetre reproduces all four
limits. We inferred this rounding rule from the data. The original benchmark
documents the purpose of the limits but gives no rounding formula.

The current worst errors match the historical values to three decimal places.
This shows that i4h reproduced the earlier level of agreement on these loads.
It leaves open how much error a particular surgical task can tolerate.

## Scope and reproduction

The study compares simulations. It does not establish accuracy against
physical liver measurements or cover contact, cutting or the complete
surgical scene. Changes to mesh, scale, mass, boundary conditions or solver
schedule can affect effective stiffness and require recalibration.

We ran i4h at revision [82fbc97](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/82fbc97dc1c4ce340e3c6f55566b61c2ff2c2844)
against the [archived reference states](repro/MANIFEST.json) from October–November
2026. The Newton comparison used the corrected rest-coordinate check described
in the [reproduction instructions](repro/README.md). The correction leaves
the simulated deformations and historical regression limits unchanged.

[Summary by calibration and held-out states](raw/liver-parity-summary.csv) ·
[Newton VBD fit](raw/vbd/calibration.json) · [FEBio fit](raw/febio/calibration.json) ·
[SOFA fit](raw/sofa/calibration.json)
