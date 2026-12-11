# Typed catheter and guidewire devices (NVBug 7203807)

`i4h_endoluminal` provides device definitions above the physics layer. They
compile into the existing particle, rod and controller composition; the runtime
retains one physics owner for stepping, masked reset, continuation and capture.
These APIs do not themselves establish vessel or coaxial contact qualification.

```python
from i4h_endoluminal import Catheter, CurvedTip, DeviceAssembly, Guidewire
from i4h_physics.rod_material import CircularSection

catheter_section = CircularSection(outer_radius=0.001, inner_radius=0.0007)
wire_section = CircularSection(outer_radius=0.0003)
catheter = Catheter(
    name="catheter", length=0.2, nodes=81, section=catheter_section,
    stiffness=catheter_section.stiffness(young_modulus=20e6, poisson_ratio=0.3),
    steering_edges=12,
)
wire = Guidewire(
    name="guidewire", length=0.22, nodes=89, section=wire_section,
    stiffness=wire_section.stiffness(young_modulus=40e9, poisson_ratio=0.3),
    passive_tip=CurvedTip(angle=0.6, radius=0.03, plane=(0, 1, 0)),
)
runtime = DeviceAssembly((catheter, wire)).build(device="cuda:0", envs=2)
runtime.sim.prepare()
runtime["catheter"].command([[0.1, 0.2, 0.0], [0, 0, 0]])
runtime["guidewire"].command([[0.2, 0.1], [0, 0]])
runtime.sim.step()
runtime.reset([0])  # reset both devices in selected environment only
```

This example has **no contact systems**. To add vessels or containment, pass
an explicit base composition to `DeviceAssembly.case(base)` and append the
ordered contact systems before constructing a runtime. `case` compiles a copy;
it does not mutate the caller's composition. Existing YAML authoring remains
supported and shares the same solver implementation.

Lengths/radii use metres, angles radians, density kg/m³, and moduli Pa.
`RodStiffness(axial, shear, bending, torsional)` accepts EA/GA [N] and EI/GJ
[N m²] directly. For a solid or annular section, area is pi(ro²-ri²),
I=pi(ro⁴-ri⁴)/4, J=2I, and G=E/[2(1+nu)]. The caller can supply a shear
correction factor; its default is 1. These are homogeneous isotropic beam
rigidities, not a calibration of a specific clinical device or composite braid.

The SI solver option uses translation compliance
R diag(L/GA,L/GA,L/EA) R^T / dt² and rotational compliance L/(4 EI dt²),
L/(4 GJ dt²). The factor four follows from the existing quaternion-vector
constraint C=sin(theta/2). The tangent is frozen within a Newton projection.
Typed devices select physical rotational inertia (including the hollow section)
and a normalized average-director stretch constraint. Legacy cases retain their
original midpoint constraint, scalar compliance and arithmetic by default.

Passive tip angle and radius determine the distal material rest shape; `plane`
is the initial world bend direction, perpendicular to the shaft. Zero active
steering retains that rest shape. An introducer can straighten its placement
while it is inside the guide; the passive material curvature remains stored.
A guidewire exposes insertion/rotation only.
A catheter adds active steering over `steering_edges`. Commands are normalized
rates in [-1,1], scaled by the definition's SI rate fields. Startup/reset frames
and preferred curvature belong to the same device; normal stepping does not
reseed them. Resolutions with more than 1% circular chord error are rejected.

Live SI rigidities are available through `runtime[name].stiffness`, with one
value per environment. Edit arrays in place, then prepare/recapture outside
stepping. Rigidities must remain positive. Legacy regional multipliers cannot
be combined with the SI model. Section geometry and solver/stretch model are
structural and require reconstruction.

Qualification is tracked separately from API availability. The F11-F14 and
1% edge-length gates must pass before this milestone is described as complete.
