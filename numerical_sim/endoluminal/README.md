# i4h-endoluminal

Catheter control and vessel anatomy, with static, shell and centreline-based cases.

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

## Patient bundles

Export vessels with `body.export_patient_twin(...)` from
[i4h-digital-twin](https://github.com/isaac-for-healthcare/i4h-digital-twin).
A centreline bundle supplies `centerline_points.npy`, `centerline_edges.npy` and
`centerline_radii.npy`; optional `centerline_regions.npy` assigns region IDs.
Start from the [aorta_centreline case](src/i4h_endoluminal/cases/aorta_centreline.yaml):

```yaml
aorta:
  type: vessel_mesh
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

### Environment isolation

```python
body = sim.scene.body("aorta")
body.region_properties.edit({"bend": 0.5}, "aortic_trunk", envs=[0])
body.region_properties.restore(envs=[0])
```

Region names come from the loaded sidecar. Episode reset preserves material edits.
See [usage and integration](../DOCUMENTATION.md) for units, state access and coupling,
and [catheter and guidewire validation](../validation/accuracy/endoluminal-catheter-guidewire/REPORT.md) for measured results.
