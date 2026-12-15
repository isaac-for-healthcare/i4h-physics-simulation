---
kind: parity
domain: surgical
status: measured
summary: The default i4h PBD gains met the error limits for all nine liver loading states against each of Newton VBD, FEBio and SOFA.
---

# Liver deformation parity with Newton VBD, FEBio and SOFA

We compared the deformation of a simulated liver in i4h with archived
simulations from Newton VBD, FEBio and SOFA. **All 27 comparisons passed**,
including the 12 comparisons on loads held out of calibration. Each reference
independently selected the default i4h gains for this liver model.

## Experimental setup

We fixed part of the liver in place and let the rest settle under gravity.
This gave the first of nine loading states. For each of the other eight
states, we moved a small patch of the liver surface in a prescribed direction
and measured the resulting deformation. Each patch started from gravity
equilibrium, so the displacements did not accumulate.

![The liver mesh before and after gravity settling, with the fixed region in teal and patch 6 in gold.](figures/liver-setup.png)

**Figure 1.** The i4h liver before loading (left) and after settling under
gravity (right). The grey outline shows the original shape. We held 391
surface markers fixed (teal). For patch 6, we then moved the 37 gold
markers together by 19.96 mm in the direction of the arrow.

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

| Parameter or result | Newton VBD | FEBio | SOFA |
| --- | ---: | ---: | ---: |
| Selected spring gain | 1.0 | 1.0 | 1.0 |
| Selected volume gain | 1.0 | 1.0 | 1.0 |
| i4h substeps per frame | 8 | 8 | 8 |
| i4h iterations per substep | 8 | 8 | 8 |
| Mean position RMS error across nine states (mm) | 3.851 | 3.844 | 3.844 |

For each reference, the default gains in the [i4h liver case](../../../surgical/src/i4h_surgical/cases/liver_h12.yaml)
were the only pair in the search that passed every state. The mean above
gives each state equal weight.

## Parity results

- **Position error** is the distance between corresponding i4h and reference
  markers in the final shape. We used all 1,986 surface markers.
- **Incremental displacement error** measures how much the two solvers differ
  in their response to a patch load. We subtracted each solver’s own gravity
  equilibrium from its loaded positions, then compared the displacement
  vectors at markers that were neither fixed nor driven.

For each state we calculated the root mean square (RMS) and the largest
individual marker error. The table shows the **worst value** across nine
states for position and eight patch loads for incremental displacement.

| Metric | Acceptance limit | Newton VBD | FEBio | SOFA |
| --- | ---: | ---: | ---: | ---: |
| Position RMS error (mm) | ≤ 5 | 4.677 | 4.745 | 4.745 |
| Maximum position error (mm) | ≤ 11 | 10.783 | 10.591 | 10.591 |
| Incremental displacement RMS error (mm) | ≤ 2 | 1.834 | 1.956 | 1.956 |
| Maximum incremental displacement error (mm) | ≤ 8 | 7.667 | 7.321 | 7.322 |
| States passed | 9/9 | **9/9** | **9/9** | **9/9** |
| Held-out states passed | 4/4 | **4/4** | **4/4** | **4/4** |

![Heatmap of all three comparisons by loading state. Patch 6 has the largest RMS errors for every solver.](figures/liver-parity.png)

**Figure 3.** Each cell shows the error in millimetres. Darker cells are
closer to that metric’s limit. Gravity alone has no incremental displacement.
The [per-state results](raw/liver-parity-by-state.csv) retain full precision.

**Patch 6** imposed the largest translation (19.96 mm) and produced the
highest RMS errors against all three references. For FEBio and SOFA, its
incremental displacement RMS error reached 1.956 mm, just 0.044 mm below
the 2 mm limit. The largest individual position error was 10.783 mm against
Newton VBD on patch 1.

## Scope and reproduction

These engineering limits measure agreement between simulations. The study
does not establish accuracy against physical liver measurements or cover
contact, cutting or the complete surgical scene. Changes to mesh, scale,
mass, boundary conditions or solver schedule can affect effective stiffness
and require recalibration.

We ran i4h at revision [82fbc97](https://github.com/isaac-for-healthcare/i4h-physics-simulation/commit/82fbc97dc1c4ce340e3c6f55566b61c2ff2c2844)
against the [archived reference states](repro/MANIFEST.json) from October–November
2026. The Newton comparison used the corrected rest-coordinate check described
in the [reproduction instructions](repro/README.md). The correction leaves
the simulated deformations and acceptance limits unchanged.

[Summary by calibration and held-out states](raw/liver-parity-summary.csv) ·
[Newton VBD fit](raw/vbd/calibration.json) · [FEBio fit](raw/febio/calibration.json) ·
[SOFA fit](raw/sofa/calibration.json)
