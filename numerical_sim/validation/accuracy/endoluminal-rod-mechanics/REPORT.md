---
kind: accuracy
domain: endoluminal
status: current
summary: Simulated extension, bending and twist of a hollow catheter shaft agree with small-load beam theory to within 0.18% across 18 configurations.
---

# Analytical validation of catheter rod mechanics

## Objective

We compared the extension, bending and twist of a simulated catheter shaft
in i4h with predictions from beam theory. **All 18 configurations passed the
5% error threshold.** The largest response error was 0.175% in bending.

## Experimental setup

We modelled a straight, hollow catheter shaft 100 mm long. We held one end
fixed and applied a force or torque to the free end. This arrangement is
known as a cantilever. The equations below provide the reference values
for each load. No physical catheter or vessel phantom was used.

![Three loading diagrams. A fixed shaft extends under an axial force, deflects under a transverse force and rotates about its axis under torque.](figures/shaft-loading.svg)

**Figure 1.** The left end is fixed in each test. We measured the movement of
the free end along the shaft for axial loading, perpendicular to the shaft
for bending, and about the shaft axis for torsion. The diagrams exaggerate
the deformation for clarity.

## Simulation parameters

| Parameter | Value |
| --- | --- |
| Shaft length | 100 mm |
| Outer diameter | 2 mm |
| Inner diameter | 1 mm |
| Young’s modulus | 10 MPa |
| Poisson’s ratio | 0.3 |
| Density | 1,000 kg/m³ |
| Nodes along the shaft | 21, 41 or 81 |
| Frame interval | 1/60 or 1/120 s |
| Substeps per frame | 16 |
| Solver iterations per substep | 16 |

We tested three loads at three spatial resolutions and two frame intervals,
giving 18 configurations. We measured the response after 120 frames. Each
configuration also ran with twice the axial, shear, bending and torsional
rigidities. Beam theory predicts that doubling these rigidities halves the
response under the same load.

## Analytical reference

| Loading condition | Applied load | Predicted response at the free end |
| --- | ---: | --- |
| Axial stretching | 30 mN | Extension $\delta = \frac{FL}{EA}$ |
| Bending | 30 µN | Transverse deflection $\delta = \frac{FL^3}{3EI} + \frac{FL}{GA}$ |
| Torsion | 0.1 µN·m | Twist angle $\theta = \frac{TL}{GJ}$ |

$F$ is the applied force, $T$ the applied torque and $L$ the shaft length.
$E$ is Young’s modulus and $G$ is the shear modulus. $A$ is the cross-sectional
area, $I$ the second moment of area and $J$ the polar moment of area. The
transverse deflection includes both bending and shear.

## Results

The middle columns compare the predicted and simulated responses at the
original stiffness, using 81 nodes and a frame interval of 1/120 s. The last
column gives the maximum percentage error for each load across all resolutions,
frame intervals and both stiffness settings. We calculated each error as the
absolute difference divided by the predicted response, expressed as a percentage.

| Response | Beam theory | Simulation | Maximum error |
| --- | ---: | ---: | ---: |
| Axial extension | 0.12732 mm | 0.12724 mm | 0.135% |
| Transverse deflection | 1.35845 mm | 1.35673 mm | 0.175% |
| Twist angle | 1.76556 mrad | 1.76559 mrad | 0.030% |

Doubling the rigidities halved each response to within 0.1%. The largest
change in length of any shaft segment was 0.128%, below the 1% limit.

## Limitations

These results apply to a homogeneous shaft under small loads. In a separate
trial at the longer frame interval, increasing the torque by a factor of 100
to 10 µN·m produced a **29.1% response error**. An earlier axial loading trial
with four substeps per frame was unstable. Both trials fall outside the 18
configurations summarised above.

This study does not establish accuracy for large deformations, braided
catheters or contact with vessel walls.

## Reproduction

From `numerical_sim/`, run the [analytical beam tests](../../../tests/runtime/test_device_api.py#L22-L67)
on a CUDA device with the repository’s pinned dependencies.

```bash
uv run --locked pytest tests/runtime/test_device_api.py::test_si_analytic -q
```

The [archived results](results.json) include the predicted and simulated
values for both stiffness settings. The table uses the 18
`test_si_analytic` entries in `final.metrics` from revision `20dceaf`.
