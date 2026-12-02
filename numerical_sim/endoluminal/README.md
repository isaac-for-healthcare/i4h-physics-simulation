# i4h-endoluminal

Version 0.9.0, import `i4h_endoluminal`, Python `>=3.12,<3.13`.
Dependencies: i4h-physics; procedure cases and their measurements need i4h-assessment (the `assessment` extra); USD assets need `pxr`: the `usd` extra (`usd-core`) outside Isaac Lab, Lab's own USD inside it. Install locally with `uv pip install './numerical_sim/endoluminal[usd]'`
(inside Isaac Lab, `uv pip install ./numerical_sim/endoluminal`; every bundled case loads a USD vessel)
or use the workspace lockfile for development.

```python
from i4h_endoluminal import load_case
sim = load_case("aorta_static", data="/path/to/data", device="cpu")
```

Production assets are supplied separately with `--data` or `I4H_DATA`; missing assets
fail explicitly. No production geometry or native device binaries are packaged.
See the numerical workspace README and architecture document for setup and package boundaries.
Licensed under Apache-2.0; see this package's LICENSE and NOTICE.

## Vessel centrelines from i4h-digital-twin

A `vessel_mesh` asset's `centreline` reads the arrays that an
[i4h-digital-twin](https://github.com/isaac-for-healthcare/i4h-digital-twin)
patient bundle writes; there is no other centreline format. Export the vessels
to simulate from the twin:

```python
body.export_patient_twin("patient_bundle", vessel_names=["aorta", "iliac_artery_left", "iliac_artery_right"])
```

| File | Content |
| --- | --- |
| `centerline_points.npy` | (N, 3) points in the bundle's frame and units (see `patient_twin.yaml`) |
| `centerline_edges.npy` | (E, 2) point-index pairs |
| `centerline_radii.npy` | (N,) lumen radius per point |
| `centerline_regions.npy` | Optional (E,) region ID per edge; every edge is region 0 without it |
| `vessel_regions.yaml` | Optional region names and wall moduli ([vessel regions](vessel-regions.md)) |

Start from the `aorta_centreline` case and point its vessel at the bundle:

```yaml
  aorta:
    type: vessel_mesh
    path: /data/patient_bundle/patient_anatomy.usdc
    prim: /HumanBody/Anatomy/aorta   # one anatomy prim; the centreline covers every exported vessel
    prim_transform: true             # the twin places each prim with a transform; apply it to match the arrays
    scale: 0.01                      # bundle units (mm for CT) to scene units
    translation: [0.0, 0.0, 0.0]
    rotation_euler_degrees: [0.0, 0.0, 0.0]
    centreline:
      path: /data/patient_bundle     # or its patient_twin.yaml
      root_position: [0.0, 0.0, 0.0] # scene point at the access site; the nearest node becomes the root
      radius_scale: 1.0
```

The mesh and the centreline share the vessel transform. Weld and stitch
tolerances (`weld_epsilon`, `stitch_threshold`) are in bundle units. The
`rod_pbd_material` system starts each region's bend and twist from the bundle's
wall moduli ([vessel regions](vessel-regions.md)). The shipped
`data/vessels/aorta_centreline/` is the `aorta_centreline` centreline in this layout.

## Catheter and guidewire validation

[Bench and phantom results](../validation/accuracy/endoluminal-catheter-guidewire/REPORT.md) · [Reproduce the measurements](../validation/accuracy/endoluminal-catheter-guidewire/repro/README.md)

The [containment depth qualification](containment-qualification.md) enforces a
fixed budget after every frame of the shell and centreline anatomy runs. It
reports projection diagnostics and any failed case explicitly.

### Routed root control

For `catheter_control` with `root_mode: track` and `track_path`, insertion is arc
length along the polyline, starting at its first point and clamped to its
endpoints. The proximal frame follows the route tangent while retaining authored
roll and commanded axial rotation. A moving mount transports that sampled pose
relative to the authored root; shaft guidance remains in component coordinates.
Without `track_path`, insertion retains the straight-track behavior.
`root_mode: external_pose` retains caller-owned root positions and orientations.
See [routed-root qualification](routed-root-qualification.md) for the regression,
validation scope and remaining navigation limitations.

### Environment isolation

Compare an uncommanded environment against its own zero-command trajectory with
the same initial state, step count, timestep and execution mode. Motion relative
to the initial state may be settling; it does not by itself establish command
leakage. The existing regression ceiling is `atol=1e-3, rtol=1e-4`, applied
componentwise to positions in **case-coordinate units**, using NumPy's
`abs(actual - baseline) <= atol + rtol * abs(baseline)` rule. This is a numerical
regression ceiling, not a physical millimetre accuracy claim.

`tests/runtime/test_rods.py::test_aorta_env_isolation` exercises static, shell and
centreline anatomy at 60 and 100 steps, eager and captured, with commands only in
environment 0. It compares environment 1's catheter and deformable anatomy with
the matched baseline. Masked resets separately require exact preservation of
unselected environments. The insertion acceptance limits are pinned in
`tests/runtime/test_rods.py` and `scripts/qualify_track_insertion.py`.
