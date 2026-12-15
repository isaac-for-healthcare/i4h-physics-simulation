---
kind: parity
domain: endoluminal
status: current
summary: Three-point bending forces for 15 shafts with matched material inputs. i4h differed from SOFA by at most 0.42% and from Newton VBD by at most 0.54% at the reporting displacements.
---

# Guidewire and catheter shaft bending: i4h, SOFA and Newton VBD

We compared the forces that i4h RodDirect, SOFA and Newton VBD predicted in a
simulated three-point bending test for 11 guidewire shafts and four catheter
shafts. The comparison measures solver agreement. For instrument shapes and
tip positions measured against CT scans, see the
[Elastrat phantom accuracy report](../../accuracy/endoluminal-catheter-guidewire/REPORT.md).

## Shaft bending

We modelled a 60 mm section of each shaft on two sliding guides 40 mm apart.
The loading nose pushed the midpoint down 5 mm at 20 mm/min.

![Three-point bending of a 60 mm shaft section on guides 40 mm apart, before loading and after 5 mm of midpoint travel.](figures/three-point-bending.svg)

*The shaft slides through the guides as it bends. The dashed line marks its
starting position. At 20 mm/min, the midpoint travels 5 mm in 15 seconds.*

All three solvers used the same bending rigidity (EI) for each shaft. The i4h
fixture solves both guide reactions and the nose reaction together with the rod
at a **1 ms substep and two iterations**.

For the guidewires, we derived EI from the published initial force slope over
the first 0.3 mm using **EI = slope × span³ / 48**. For the catheters, we used
the Imperial flexural modulus measured 31 cm from the tip and the documented
outer and lumen diameters. The guidewire slopes set the inputs, and the
catheter archive has no independent force traces.

[Harrison et al., *Guidewire Stiffness: What’s in a Name?* (2011)](https://doi.org/10.1583/11-3592.1) · [Catheter inputs](../../accuracy/endoluminal-catheter-guidewire/repro/imperial/catheter_bending/inputs.csv)

Across all 15 shafts, i4h's force differed by at most **0.42% from SOFA** and
**0.54% from Newton VBD** at the reporting displacements. Over 0.3–4.8 mm,
the worst normalized RMS force-curve differences were **0.53%** and **0.68%**,
respectively. The public sync branch reproduced all 15 coupled CPU traces
and both CUDA checks sample for sample.

![Reporting-point shaft forces for i4h RodDirect, SOFA and Newton VBD.](figures/shaft-solver-comparison.png)

*The figure plots the rounded forces in the table below at 4.407 mm displacement
for guidewires and 4 mm for catheters. Each bar shows a solver prediction for
the same material inputs.*

| Instrument | Displacement (mm) | i4h (N) | SOFA (N) | Newton VBD (N) |
| --- | ---: | ---: | ---: | ---: |
| Amplatz Extra Stiff | 4.407 | 2.633 | 2.630 | 2.631 |
| Lunderquist Extra Stiff | 4.407 | 14.296 | 14.280 | 14.276 |
| Cordis Angiographic 4 Fr | 4.0 | 0.536 | 0.535 | 0.534 |
| Terumo Straight 4 Fr | 4.0 | 0.270 | 0.269 | 0.269 |
| Terumo Straight 5 Fr | 4.0 | 0.228 | 0.227 | 0.227 |
| Cook Beacon Royal Flush 5 Fr | 4.0 | 0.871 | 0.869 | 0.867 |

## Reproduce the bending comparison

Follow the [coupled fixture instructions](../../accuracy/endoluminal-catheter-guidewire/repro/rod_coupled_gpu/README.md)
to run all 15 shafts on CPU or CUDA and compare i4h with the archived SOFA and
Newton VBD force curves. Regenerating the SOFA curves requires Linux x86_64.
On Linux aarch64, use the [archived SOFA results](../../accuracy/endoluminal-catheter-guidewire/repro/README.md#platform-support).

Under the [published-table reproduction criterion](../../accuracy/endoluminal-catheter-guidewire/repro/README.md#published-table-reproduction-criterion),
each i4h, SOFA and archived Newton VBD force must round to the published value
in newtons at three decimal places. A regenerated Newton VBD force must be
within 0.5% of its archived value because native VBD results vary by platform.
These checks apply to the reported forces and do not require byte-identical
traces or establish a numerical repeatability bound.

Tang et al. describe the Imperial bending methods in *A Realistic Elastic Rod
Model for Real-time Simulation of Minimally Invasive Vascular Interventions*.

The bending and phantom studies share a [reproduction directory](../../accuracy/endoluminal-catheter-guidewire/repro/).

| What | Where |
| --- | --- |
| i4h results | [`repro/harrison_i4h/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_i4h/) |
| SOFA results and launcher | [`repro/harrison_sofa/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_sofa/) |
| Newton VBD results and launcher | [`repro/harrison_vbd/`](../../accuracy/endoluminal-catheter-guidewire/repro/harrison_vbd/) |
| XPBD results | [`repro/xpbd/`](../../accuracy/endoluminal-catheter-guidewire/repro/xpbd/) |
| Three-way comparison | [`compare_harrison_backends.py`](../../accuracy/endoluminal-catheter-guidewire/repro/compare_harrison_backends.py) |
| Reproduction commands | [`repro/README.md`](../../accuracy/endoluminal-catheter-guidewire/repro/README.md) |
