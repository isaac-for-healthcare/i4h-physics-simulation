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

![Digital Elastrat mesh with the inlet at lower right and tip positions at the iliac bifurcation, aortic bifurcation and left renal artery origin.](figures/elastrat-digital-phantom.png)

**Figure 2.** Digital reconstruction of the Elastrat vascular phantom used in
the i4h simulation. Orange markers indicate the measured Cook Straight
guidewire tip positions at the three experimental insertion depths. The
phantom inlet is shown at the lower right.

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

### Simulation parameters

We advanced each instrument at a constant speed of 25 mm/s without active
steering and assumed frictionless contact with the phantom wall. Across all
27 experimental configurations, the simulated length beyond the entry plane
matched the measured insertion length to within 0.27 mm.

- **Guidewires.** We derived stiffness profiles along each shaft from
  experimental flexural modulus measurements. An independent bending test
  established a reference bending rigidity (EI) of **246.65 N·mm²** for the
  Cook Straight guidewire. We scaled the other guidewires’ rigidities relative
  to this value assuming a common effective cross-section. All guidewires
  used a contact diameter of 0.889 mm. We approximated the unloaded geometry
  of the curved tips and assumed a common initial roll angle.
- **Catheters.** We modelled each catheter with uniform shaft stiffness
  derived from its [measured flexural modulus and cross-sectional dimensions](repro/imperial/catheter_bending/inputs.csv).
  Three catheters had matching CT scans. We excluded the Cordis catheter
  because no corresponding scan was available.

### Quantitative results

Across all 27 experimental configurations, the median centreline RMS error
was **2.66 mm** and the median tip position error was **6.08 mm**.

At the deepest insertion, corresponding to the left renal artery origin,
tip position errors ranged from 1.75 mm for the Terumo Stiff Angled guidewire
to 32.77 mm for the Bentson guidewire. A close match along much of the shaft
can still leave the tip far from its measured position. For example, the
Bentson guidewire had a centreline RMS error of 5.21 mm at this depth.

![Deepest CT insertion for Cook Straight, Bentson and Cook Beacon. Measured and simulated centrelines are overlaid on the registered phantom silhouette.](figures/phantom-insertion.png)

*Projection onto the CT x–z plane at the deepest insertion. The circle marks the measured tip and the cross marks the simulated tip. The table reports three-dimensional errors.*

Each RMS column represents a different insertion depth, named for the
anatomical landmark reached by the instrument tip in the CT scan. At each
depth, we calculated the centreline RMS error over the **entire inserted
length** of the instrument. The final column reports tip position error
separately for the deepest insertion, at the left renal artery origin.

| Instrument | RMS at iliac insertion (mm) | RMS at aortic insertion (mm) | RMS at renal insertion (mm) | Tip error at renal insertion (mm) |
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

### Sensitivity to guidewire stiffness

We compared the six guidewires modelled with measured stiffness profiles
against additional simulations with uniform shaft stiffness at the same
three insertion depths.

With uniform stiffness, the Amplatz Super Stiff guidewire escaped the vessel
lumen at the second and third insertion depths. Using its measured stiffness
profile reduced the deepest tip position error from 82.14 mm to 11.07 mm.
For the Bentson guidewire, the deepest tip position error increased from
8.30 mm to 32.77 mm.

Measured stiffness profiles therefore did not consistently improve tip
accuracy across instruments. Further work could examine how material
properties, unloaded tip geometry and contact assumptions affect these errors.

A geometric containment check confirmed that all sampled instrument points
lay inside the reconstructed lumen in the 18 saved configurations with
profiled guidewires and the nine saved catheter configurations. This check
covered only the sampled frames.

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
