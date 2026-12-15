# i4h-endoluminal

Rod drive control and lumen geometry, with static, shell and centreline-based cases.

The [naming migration](naming-migration.md) introduces compatible public names;
legacy imports and YAML types remain supported.

The [API naming proposal](naming-proposal.md) for NVBug 7048566 is pending approval;
the existing names remain the current API.

Use the [workspace setup](../README.md#quick-start). Outside Isaac Lab, USD vessel
assets need the `usd` extra. Procedure cases also need `assessment`.

```python
import numpy as np
from i4h_endoluminal import load_case
from i4h_host.controls import controls

sim = load_case("aorta_static", device="cpu", envs=2, data="/absolute/path/to/data")
control = controls(sim)[0]
control.actions.assign(np.array([[0.1, 0, 0], [0, 0, 0]], dtype=np.float32))
for _ in range(60):
    sim.step()
sim.reset([0])
```

Actions are normalized `(envs, 3)` rates in `[-1, 1]`: insertion, axial rotation
and tip bend. Case settings supply rate scales and target bounds.

| Case | Vessel |
| --- | --- |
| `aorta_static` | Static surface |
| `aorta_shell` | Deformable shell |
| `aorta_centreline` | Deformable centreline tree |

Each has a `_reach` variant with a reach objective. See
[assessment](../assessment/README.md) to evaluate a procedure.

The additional `aorta_static_guidewire` and `aorta_centreline_guidewire` cases
couple independently driven rods through a separate reference sliding system.
See [catheter and guidewire](../examples/catheter_guidewire.md) for configuration,
the corrected retracted startup and guide travel limits, headless commands,
control arrays and the preserved model limitations.

## Patient bundles

Export vessels with `body.export_patient_twin(...)` from
[i4h-digital-twin](https://github.com/isaac-for-healthcare/i4h-digital-twin).
A centreline bundle supplies `centerline_points.npy`, `centerline_edges.npy` and
`centerline_radii.npy`; optional `centerline_regions.npy` assigns region IDs.
Start from the [aorta_centreline case](src/i4h_endoluminal/cases/aorta_centreline.yaml):

```yaml
aorta:
  type: lumen_geometry
  path: /data/patient_bundle/patient_anatomy.usdc
  prim: /HumanBody/Anatomy/aorta
  prim_transform: true
  scale: 0.01
  centreline:
    path: /data/patient_bundle
    root_position: [0.0, 0.0, 0.0]
```

Place this entry under `assets`. Set `scale` from the bundle's units and intended
case scale; `0.01` follows the shipped aorta case and is not a universal SI conversion.
The mesh and centreline use the same transform. `root_position` selects the nearest
node as the access root in case coordinates.

## Vessel regions

The optional `vessel_regions.yaml` maps integer branch IDs to named regions:

```yaml
schema_version: 1
default: unassigned
branches: {0: aorta, 1: iliac}
young_modulus_kpa: {aorta: 400.0, iliac: 800.0}
territory: {aorta: aortic, iliac: peripheral}
```

`rod_pbd_material` must precede the vessel's `rod_pbd` system. Bend and twist start
at each modulus divided by `reference_young_modulus_kpa` (default 400); stretch
stays 1. Set the reference to `null` to ignore moduli. Multipliers are in `[0, 10]`
and depend on timestep and solver settings; literature moduli do not calibrate
motion. Territory defaults are in [vascular_templates.yaml](src/i4h_endoluminal/data/vascular_templates.yaml).
The [containment depth qualification](containment-qualification.md) enforces a
fixed budget after every frame of the shell and centreline anatomy runs. It
reports projection diagnostics and any failed case explicitly.

### Routed root control

For `rod_drive_control` with `root_mode: track` and `track_path`, insertion is arc
length along the polyline. Stored targets are clamped to the intersection of
`[0, route_length]` and the configured insertion bounds, so reversing at a stop
responds immediately. `max_delta` still limits actual position changes.

Segment frames are parallel-transported from the authored root orientation.
The requested frame is `route_frame * local_Z_twist`: route bends introduce no
extra axial roll. `max_angular_speed` (live, per environment, default `2*pi`
rad/s) limits the complete orientation change using the actual substep duration.
At a sharp corner the applied orientation temporarily lags the route tangent.
The angular history belongs to State and participates in reset/save/restore.

Root and shaft guidance remain fixed to the patient in component coordinates,
including after reset. Mount motion does not translate or rotate the routed root.
`mount_position_error` reports holder displacement from the authored introducer
in metres; `mount_rotation_error` is the shortest axis-angle error vector in
radians, in component axes. Both are `(E, 3)` state products for routed track control and zero when
unmounted. Straight-track and external-pose observation layouts retain their
existing `targets` product. Reaction moments remain measured about the actual routed root.

The path must start within 1 micrometre of the authored root and its first tangent
within 0.0001 radians of the authored direction. Repeated adjacent points, exact
tangent reversals, multiple numerical geometry variants sharing one path, and
insertion bounds with no route intersection are rejected. Cumulative lengths and
segment frames are cached in Model; root lookup uses binary search.

Without `track_path`, insertion retains the straight-track behavior.
`root_mode: external_pose` retains caller-owned root positions and orientations.
See [routed-root qualification](routed-root-qualification.md) for the regression,
validation scope and remaining navigation limitations.

### Environment isolation

```python
body = sim.scene.body("aorta")
body.region_properties.edit({"bend": 0.5}, "aortic_trunk", envs=[0])
body.region_properties.restore(envs=[0])
```

Region names come from the loaded sidecar. Episode reset preserves material edits.
See [usage and integration](../DOCUMENTATION.md) for units, state access and coupling.
For validation results, see the [CT phantom comparison](../validation/accuracy/endoluminal-catheter-guidewire/REPORT.md)
and the [shaft bending solver comparison](../validation/parity/endoluminal-guidewire-bending/REPORT.md).

The opt-in numerical coupling integration with routed control, reset/history
contracts and release gates is documented in
[coupling integration qualification](coupling-integration-qualification.md).
