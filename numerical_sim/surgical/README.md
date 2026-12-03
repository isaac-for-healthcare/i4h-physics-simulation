# i4h-surgical

Soft tissue and surgical instruments, with contact, grasping, cutting, clipping,
thermal effects, fluids and suction.

Use the [workspace setup](../README.md#quick-start). From `numerical_sim/`:

```python
from i4h_surgical import load_case

sim = load_case("two_worlds", device="cpu", data="/absolute/path/to/data")
for _ in range(60):
    sim.step()
sim.reset([0])
```

| Case | Contents |
| --- | --- |
| `two_worlds` | Generated tissue blocks, probe, rod and fluid |
| `tissue_contact` | Soft-body contact |
| `liver` | Liver tissue |
| `chole_tet_med` | Cholecystectomy anatomy and five instruments |
| `chole_grasp` | Chole scene with a grasp objective |
| `liver_pinned_grasp_1x` | Experimental liver-grasp fixture |

Case YAMLs are in [src/i4h_surgical/cases](src/i4h_surgical/cases).
USD cases need the `usd` extra outside Isaac Lab. Procedure cases also need
`assessment`; the workspace installs both domains and assessment.

Instrument `actions` are float32 `(envs, tools, 10)`:
`[px, py, pz, qx, qy, qz, qw, grip, energy, fire]`. Positions are in the component
frame, quaternions are XYZW, and grip runs from 0 (open) to 1 (closed).
See [controls and lifecycle](../DOCUMENTATION.md#positions-and-commands).

The liver [policy example](../examples/liver_grasp/README.md) is experimental;
inversions and soft-attachment drift remain limitations. Grasp measurements are
available through [GraspTargetProbe](src/i4h_surgical/grasp_probe.py).
