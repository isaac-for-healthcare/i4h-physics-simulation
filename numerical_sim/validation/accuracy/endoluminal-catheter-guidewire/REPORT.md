---
kind: accuracy
domain: endoluminal
status: current
summary: Simulated catheter and guidewire centrelines and tip positions compared with CT scans of the Imperial Elastrat phantom.
---

# Catheter and guidewire validation

## Experimental setup

This experiment evaluates how accurately the i4h physics simulator predicts
the shape and tip position of catheters and guidewires during insertion into
a vascular phantom.

### Physical experiment

Researchers at Imperial College London used a physical silicone vascular
phantom manufactured by Elastrat (Geneva, Switzerland). The phantom reproduces
the geometry of the abdominal aorta and its arterial branches.

![Elastrat phantom with the insertion point at lower right and the iliac arteries, aortic bifurcation, descending aorta and maximum insertion depth labelled.](figures/elastrat-phantom-luboz-2010.jpg)

**Figure 1.** Physical Elastrat silicone vascular phantom used for catheter and
guidewire validation, showing the anatomical landmarks and instrument insertion
point. Source: [Luboz et al. (2010)](https://www.hamlynsymposium.org/wp-content/uploads/2021/08/Proceedings_HSMR10.pdf#page=66).

The researchers inserted six commercial guidewires and three commercial
catheters individually into the phantom. They imaged each instrument using
computed tomography (CT) at three insertion depths. The tip positions
corresponded to the following anatomical landmarks.

1. Iliac bifurcation
2. Aortic bifurcation
3. Left renal artery origin

The CT scans provided the three-dimensional centreline and tip position of
each instrument at each depth, giving [27 experimental reference configurations](repro/elastrat/phantom/references/).
[Korzeniowski et al. (2014)](https://doi.org/10.1007/978-3-319-12057-7_13)
describe the phantom and scanning protocol in *Simulation of Catheters and
Guidewires for Cardiovascular Interventions Using an Inextensible Cosserat Rod*,
ISBMS 2014, pp. 112–121.

### Simulation experiment

We used a [digital reconstruction of the phantom](repro/elastrat/phantom/phantom.usdc)
derived from the CT scans. We modelled each instrument as an elastic rod in
i4h using experimental measurements and documented instrument dimensions.

We inserted each virtual instrument through the corresponding phantom inlet
and kept the alignment between the mesh and CT scans fixed. We used the CT
centrelines to match insertion lengths and assess accuracy. We did not use
them to steer the instruments or fit their stiffness.

### Accuracy assessment

We used two three-dimensional measurements to compare each simulated
configuration with its CT reference.

- **Centreline RMS error (mm)** is the root mean square of the distances from
  each simulated node beyond the entry plane to its nearest measured CT sample.
- **Tip position error (mm)** is the Euclidean distance between the simulated
  and measured instrument tips.

## Simulation parameters and results

We advanced each instrument at 25 mm/s without steering and assumed
frictionless contact with the phantom wall. In all 27 comparisons summarised
in the table, the simulated length beyond the entry plane matched the
measured length to within 0.27 mm.

The six guidewires used measured stiffness profiles along the shaft. An
independent bench force curve for Cook Straight gave an apparent bending
rigidity (EI) of **246.65 N·mm²**. We scaled the other wires' rigidities from
this value assuming a common effective cross-section. We used a contact
diameter of 0.889 mm for all guidewires and approximated the unloaded shape
of each curved tip with a common initial roll angle.

The three catheter models used uniform shaft stiffness. We excluded Cordis
from the CT comparison because it had no matching scan. The separate
[shaft bending parity report](../../parity/endoluminal-guidewire-bending/REPORT.md)
compares bending forces across solvers.

![Deepest CT insertion for Cook Straight, Bentson and Cook Beacon. Measured and simulated centrelines are overlaid on the registered phantom silhouette.](figures/phantom-insertion.png)

*Projection onto the CT x–z plane at the deepest insertion. The circle marks the measured tip and the cross marks the simulated tip. The table reports three-dimensional errors.*

| Instrument | Iliac RMS (mm) | Aortic RMS (mm) | Left renal RMS (mm) | Left renal tip error (mm) |
| --- | ---: | ---: | ---: | ---: |
| Cook Straight | 2.21 | 1.95 | 2.77 | 2.38 |
| Cook Safe-T-J | 2.30 | 2.45 | 3.34 | 6.61 |
| Cook Rosen | 2.70 | 1.66 | 2.35 | 6.54 |
| Amplatz Super Stiff | 3.45 | 3.98 | 2.89 | 11.07 |
| Bentson | 5.43 | 5.74 | 5.21 | 32.77 |
| Terumo Stiff Angled | 3.48 | 2.92 | 2.34 | 1.75 |
| Terumo Straight 4 Fr | 2.28 | 2.35 | 5.68 | 13.69 |
| Terumo Straight 5 Fr | 2.05 | 2.16 | 6.13 | 11.59 |
| Cook Beacon 5 Fr | 1.77 | 2.66 | 2.53 | 5.13 |

Using a measured stiffness profile improved tip accuracy for some guidewires
and reduced it for others. With uniform stiffness, Amplatz Super Stiff escaped
the lumen at depths 2 and 3 and its deepest tip missed by 82.14 mm. With its
measured profile, the deepest tip error fell to 11.07 mm. Bentson’s deepest
tip error rose from 8.30 to 32.77 mm, even though the centreline RMS error
with the measured profile was only 5.21 mm.

The surface check found all sampled simulated points inside the reconstructed
lumen in the 18 saved profiled-guidewire configurations and nine saved catheter
configurations. This check covers only the sampled frames.

## Reproduce the CT comparison

The public sync replay reproduced all 45 archived comparisons using the
original open phantom mesh. In addition to the comparisons in the table,
the replay included 18 comparisons using uniform guidewire stiffness with
the same guidewire scans.

See the [environment setup](repro/README.md#environment-and-quick-check),
[Elastrat run commands and results](repro/README.md#elastrat-phantom) and
[experimental inputs](repro/README.md#experimental-inputs-and-provenance).

To reproduce the table, each centreline RMS and tip error must round to the
published value in millimetres at two decimal places. This
[reporting criterion](repro/README.md#published-table-reproduction-criterion)
does not set a physical accuracy tolerance or require byte-identical traces.
