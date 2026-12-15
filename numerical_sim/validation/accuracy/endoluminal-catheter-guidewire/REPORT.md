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

The centreline and tip error tables use **profiled stiffness for the six
guidewires** and **uniform stiffness for the three catheters**. Profiled
stiffness varies along the shaft according to the
[measured flexural modulus](repro/imperial/measured/flexural_modulus_profiles_SI.csv).
Uniform stiffness stays constant along each shaft but can differ between
instruments.

Across these 27 configurations, the median centreline RMS error was
**2.66 mm** and the median tip position error was **6.08 mm**. The additional
uniform-guidewire runs are excluded from both medians.

![Deepest CT insertion for Cook Straight, Bentson and Cook Beacon. Measured and simulated centrelines are overlaid on the registered phantom silhouette.](figures/phantom-insertion.png)

**Figure 3.** Projection onto the CT x–z plane at the deepest insertion. The
circle marks the measured tip and the cross marks the simulated tip.

Both tables report three-dimensional errors in millimetres. The three
insertion depths correspond to the iliac bifurcation, aortic bifurcation
and left renal artery origin in the CT scans.

#### Centreline RMS error

At each depth, we calculated the RMS error over the **entire inserted length**
of the instrument.

| Instrument | Iliac insertion (mm) | Aortic insertion (mm) | Left renal insertion (mm) |
| --- | ---: | ---: | ---: |
| Cook Straight | 2.21 | 1.95 | 2.77 |
| Cook Safe-T-J | 2.30 | 2.45 | 3.34 |
| Cook Rosen | 2.70 | 1.66 | 2.35 |
| Amplatz Super Stiff | 3.45 | 3.98 | 2.89 |
| Bentson | 5.43 | 5.74 | 5.21 |
| Terumo Stiff Angled | 3.48 | 2.92 | 2.34 |
| Terumo Straight 4 Fr | 2.28 | 2.35 | 5.68 |
| Terumo Straight 5 Fr | 2.05 | 2.16 | 6.13 |
| Cook Beacon 5 Fr | 1.77 | 2.66 | 2.53 |

#### Tip position error

At each depth, we compared the simulated tip position with the tip position
measured on CT.

| Instrument | Iliac insertion (mm) | Aortic insertion (mm) | Left renal insertion (mm) |
| --- | ---: | ---: | ---: |
| Cook Straight | 3.34 | 3.92 | 2.38 |
| Cook Safe-T-J | 5.06 | 1.37 | 6.61 |
| Cook Rosen | 7.12 | 2.96 | 6.54 |
| Amplatz Super Stiff | 11.06 | 9.70 | 11.07 |
| Bentson | 17.04 | 21.83 | 32.77 |
| Terumo Stiff Angled | 8.93 | 7.27 | 1.75 |
| Terumo Straight 4 Fr | 2.47 | 0.84 | 13.69 |
| Terumo Straight 5 Fr | 0.68 | 1.85 | 11.59 |
| Cook Beacon 5 Fr | 4.13 | 6.08 | 5.13 |

Tip error varied with insertion depth. From the iliac to the left renal
insertion, it rose from 17.04 mm to 32.77 mm for Bentson and fell from
8.93 mm to 1.75 mm for Terumo Stiff Angled. At the deepest insertion,
Bentson had a centreline RMS error of 5.21 mm despite its 32.77 mm tip error.

### Influence of guidewire stiffness and analysis of positional errors

We compared the [uniform](repro/elastrat/guidewires/results.csv) and
[profiled](repro/elastrat/guidewires_profiled/results.csv) guidewire models
against the same CT scans at all three insertion depths.
At the deepest insertion (left renal artery origin), the profiled model had
a smaller tip error for five of the six guidewires. Bentson was the exception.

| Guidewire | Uniform stiffness tip error (mm) | Profiled stiffness tip error (mm) | Effect of profiling |
| --- | ---: | ---: | --- |
| Cook Straight | 5.24 | 2.38 | Lower error |
| Cook Safe-T-J | 13.77 | 6.61 | Lower error |
| Cook Rosen | 11.91 | 6.54 | Lower error |
| Amplatz Super Stiff | 82.14 | 11.07 | Lower error |
| Bentson | 8.30 | 32.77 | Higher error |
| Terumo Stiff Angled | 11.41 | 1.75 | Lower error |

The [profiled model](repro/elastrat/run.py) scales both bending and torsional
stiffness along the shaft. For Cook Safe-T-J, Cook Rosen and Terumo Stiff
Angled, it also adds an approximation of the unloaded tip curvature. For
those three wires, the comparison cannot isolate the effect of stiffness.
Bentson and Amplatz Super Stiff have straight unloaded tips in both models.

![CT y–z projections at the deepest insertion. The simulated Bentson bends sharply and falls short of its CT tip. The simulated Amplatz tip differs mainly along the y-axis.](figures/guidewire-tip-comparison-yz.png)

**Figure 4.** Distal guidewire shapes at the deepest insertion, projected
onto the CT y–z plane. The dotted lines join the measured and simulated tips.
The labelled errors are three-dimensional distances. Both simulations use
profiled stiffness.

#### Bentson

**Observation.** The simulated guidewire bends sharply near the tip, leaving
it **32.77 mm** from the measured tip. To quantify the bend, we measured the
straight-line distance from the tip to a point 60 mm back along each
centreline. The distance was **59.15 mm on CT** and **36.99 mm in the
profiled simulation**. The simulated tip therefore fell short even though
the inserted lengths matched to within 0.04 mm. The largest component of
the tip error was along CT z (28.91 mm).

**Hypothesis.** The model may make the distal section too flexible under
wall contact. The saved shapes show the bend, but they cannot distinguish
the effects of bending stiffness, torsional stiffness and contact response.

#### Amplatz Super Stiff

**Observation.** With uniform stiffness, the simulated wire escaped the lumen
at the second and third depths. At the deepest insertion, the
[containment check](repro/elastrat/guidewires/lumen_check.csv) found 66 of 152
sampled points more than 1 mm outside the lumen. The largest excursion was
63.58 mm. The tip error was **82.14 mm**.

With profiled stiffness, the tip error fell to **11.07 mm**. The absolute
offsets were 2.30 mm along CT x, **10.46 mm along CT y** and 2.80 mm along
CT z. Figure 4 shows the y offset that the x–z projection omits.

**Hypothesis.** A difference in how the distal shaft bends against the wall
could change the direction of the tip. The archived positions alone cannot
establish whether the stiffness profile or the frictionless contact assumption
accounts for the remaining offset.

#### Containment in the main comparison

All sampled points were inside the reconstructed lumen in the
[18 profiled-guidewire configurations](repro/elastrat/guidewires_profiled/lumen_check.csv)
and [nine catheter configurations](repro/elastrat/catheters/lumen_check.csv).
This check covers only the saved frames.

## Reproduce the CT comparison

The public sync replay reproduced all 45 archived comparisons using the
original open phantom mesh. These comprise the 27 configurations in the
main accuracy tables and 18 additional uniform-guidewire comparisons.

See the [environment setup](repro/README.md#environment-and-quick-check),
[Elastrat run commands and results](repro/README.md#elastrat-phantom) and
[experimental inputs](repro/README.md#experimental-inputs-and-provenance).

To reproduce the tables, compare the 27 centreline RMS errors and 27 tip
errors in the main results, plus the six additional uniform-guidewire tip
errors at the deepest insertion. Each value must round to the published
value in millimetres at two decimal places.
This [reporting criterion](repro/README.md#published-table-reproduction-criterion)
does not set a physical accuracy tolerance or require byte-identical traces.
