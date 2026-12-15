---
kind: accuracy
domain: endoluminal
status: current
summary: Simulated catheter and guidewire centrelines and tip positions compared with CT scans of the Imperial Elastrat phantom.
---

# Catheter and guidewire validation

We compared simulated centrelines and tip positions with CT scans of six
guidewires and three catheters at three insertion depths in the Elastrat phantom.
For the comparison of bending forces across solvers, see the
[shaft bending parity report](../../parity/endoluminal-guidewire-bending/REPORT.md).

## Shape inside the Elastrat phantom

We inserted each virtual instrument into the registered silicone phantom under frictionless contact, using a common 25 mm/s feed without steering. For each scan, we matched the length beyond its entry plane within 0.27 mm. We kept the registration fixed and used no CT coordinates to steer the rod or fit its stiffness. The three depths correspond to the iliac bifurcation, aortic bifurcation and left renal artery origin. The public sync replay reproduced all 45 archived comparisons using the original open phantom mesh.

The six guidewires use measured stiffness profiles along the shaft. Cook Straight has an independent bench force curve giving an apparent EI of **246.65 N·mm²**. The other wires scale from this value under a common effective-section assumption. Guidewire contact diameter was set to 0.889 mm throughout. The curved tips use approximate unloaded geometry and a common assumed roll. The three catheter models use uniform shaft stiffness. Cordis has no matching CT scan.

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

**Centreline RMS** is the root mean square distance from each inserted simulated node to its nearest measured CT sample. **Tip error** is the direct distance between the simulated and scanned tips. Bentson illustrates the distinction: its deepest shaft RMS was 5.21 mm while its tip missed by 32.77 mm.

The guidewire stiffness profile changed the outcome in both directions. With a uniform shaft, Amplatz Super Stiff escaped the lumen at depths 2 and 3 and its deepest tip missed by 82.14 mm. With its measured profile, the deepest tip error fell to 11.07 mm. Bentson’s deepest tip error rose from 8.30 to 32.77 mm. The surface check found all sampled simulated points inside the lumen in the 18 saved profiled-guidewire configurations and nine saved catheter configurations. This check covers the sampled frames in the reconstructed mesh.

## Reproduce the CT comparison

See the [environment setup](repro/README.md#environment-and-quick-check),
[Elastrat run commands and results](repro/README.md#elastrat-phantom) and
[experimental inputs](repro/README.md#experimental-inputs-and-provenance).

To reproduce the table, each centreline RMS and tip error must round to the
published value in millimetres at two decimal places. This
[reporting criterion](repro/README.md#published-table-reproduction-criterion)
does not set a physical accuracy tolerance or require byte-identical traces.

Korzeniowski et al. describe the phantom and scan protocol in *Simulation of
Catheters and Guidewires for Cardiovascular Interventions Using an Inextensible
Cosserat Rod*, ISBMS 2014, pp. 112–121.
