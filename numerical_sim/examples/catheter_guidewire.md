# Catheter and guidewire: reference sliding

The system is registered by `i4h_endoluminal`; load its configurations with
`i4h_endoluminal.load_case` or `i4h_host.composition.load_case`.

This is the first containment delivery for NVBug 7203807. `GuidewireContainment`
is a separate system; it does not change either rod solver. It preserves the
reference's node-based Jacobi sliding behavior, including its user-selected
response ratio. It is not a calibrated physical catheter/guidewire material API.

From `numerical_sim/`, run the asset-free, two-environment sample:

```bash
uv run python examples/catheter_guidewire.py --device cpu
uv run python examples/catheter_guidewire.py --device cuda:0 --cuda-graph
```

The first environment inserts and retracts the pinned wire root; the second holds
its root. Both rods deform. The sample uses the reference's unequal node counts
and PBD solvers. It runs headlessly and checks finite positions.

## Sliding configuration

List the system after both rod solvers and controls, before vessel containment:

```yaml
- type: guidewire_containment
  id: sliding
  body: guidewire
  catheter: catheter
  inner_radius: 0.002
  centerline: false
  mode: nearest
  stiffness: 1.0
  weight_ratio: 0.5
  tip_fade: true
```

- `mode: nearest` associates each wire node with the nearest active,
  nondegenerate catheter segment. Association may switch at folds.
- `mode: insertion` associates by cumulative rest arclength, initial axial root
  offset, and relative control insertion. Optional `wire_control` and
  `catheter_control` name earlier catheter-control systems. The live `insertion`
  value adds an extra relative offset in scene units. Unequal segment lengths
  are supported. Corrections have their axial component removed.
- `centerline: false` corrects only radial clearance violations, using
  `inner_radius - wire.radius`. `centerline: true` attracts the centrelines
  together, with no clearance dead zone.
- `weight_ratio` selects catheter response: 0 moves only the wire, 1 only the
  catheter. The default 0.5 shares the response regardless of node masses;
  inverse mass identifies pinned nodes only. Inactive nodes are skipped.
- `tip_fade: true` fades the correction across the final catheter segment.
  Both ends are open. Out-of-range material coordinates in insertion mode remain
  free. This intentionally does not enforce hard clearance at the distal exit.

`inner_radius`, `stiffness`, `weight_ratio` and `insertion` are live per-environment
arrays. Change them in place. Changing `mode`, `centerline` or `tip_fade` requires
`sim.prepare()` to recapture. Catheter corrections from multiple wire nodes are
averaged before application. There are no interior segment samples, segment CCD,
friction or self-contact; coarse wire segments may cross a curved lumen between
nodes. These limitations are preserved, not treated as physical qualification.

## Aorta cases

`aorta_static_guidewire` and `aorta_centreline_guidewire` retain the reference's
rod geometry, material settings and four coupled iterations per substep, with
corrected startup placement and guide settings described below. Their
`sliding` entry defaults to **centreline attraction**, as in the reference demo.
Both rods have independent existing block-Thomas solvers; the reference's paired
batch optimization is not required or included. The centreline variant uses the
public patient-twin arrays and regional vessel material. Original single-device
cases are unchanged. These aorta cases retain their existing enlarged scene scale and
legacy stiffness settings; they do not establish SI material calibration.

Both dual-device cases start the catheter tip at the vessel entry [6.35, 0, 1]
and the wire tip at [5.35, 0, 1]. In the static case the 192-node, 9.55-unit rods
now start at x=-3.2 and x=-4.2, replacing the overlapping startup. The catheter
and wire tracks are 9.55 and 10.55 units long, respectively, and their insertion
limits match those lengths. Both tracks end at the entry. The centreline case
retains its 128-node placement and 6.35/7.35-unit tracks. Both cases enable
`guide_tip` so distal nodes remain guided while inside the track.

### Iteration budget and contact accuracy

The iterative solver uses a finite number of elasticity and contact corrections.
It can leave small residual constraint errors, including penetration, after a
completed step. A bounded iteration budget trades convergence accuracy for
runtime cost; compliant, gradual corrections also help avoid abrupt responses
in stiff coupled contacts. More iterations cost time and do not guarantee
monotonic improvement when the active contacts change. This is a practical
performance/robustness tradeoff, not an exact nonpenetration guarantee.

Acceptable residuals must still be defined and checked for the particular scene,
scale, timestep and use. Expected numerical error does not justify arbitrary
penetration or silently relaxing a failed gate. The startup correction passes
the documented quiet-start checks, but deeper full-speed insertion remains
unqualified. The [coupled-contact report](../validation/accuracy/endoluminal-coupled-startup/REPORT.md)
retains both strict-gate results and an explicit provisional-tolerance experiment.

To drive the independent controls from a host:

```python
import numpy as np
from i4h_host.composition import load_case

sim = load_case("aorta_static_guidewire", device="cuda:0", envs=2,
                data="/absolute/path/to/data")
controls = {s.id: s for s in sim.systems if s.is_control}
controls["catheter_control"].actions.assign(np.float32([[.1, 0, 0], [0, 0, 0]]))
controls["guidewire_control"].actions.assign(np.float32([[.4, 0, 0], [0, 0, 0]]))
sim.prepare()
for _ in range(60):
    sim.step()
sim.reset([0])
```

The internal reference's Slang viewer, dual keyboard mappings, sliders and Shift
speed boost belong to the standalone application and are not part of this physics
port. See [host composition](../host/README.md) for the public integration boundary.

## Qualification

Focused checks, from `numerical_sim/`:

```bash
uv run pytest tests/packages/test_guidewire_containment.py -q
I4H_DATA=/absolute/path/to/data uv run pytest tests/runtime/test_guidewire_cases.py -q
```

The package tests cover the reference projection expectations on CPU, CUDA eager
and captured execution, independent environment settings, continuation and
masked reset. The aorta integration tests need production vessel assets and CUDA.
Neither passing finite-state checks nor copying this system closes NVBug 7203807:
the [typed device and SI material API](endoluminal_devices.md) now has
[bounded local qualification](../validation/accuracy/endoluminal-device-api/REPORT.md),
but full PHYS-END-F11–F14 acceptance still requires the coupled-contact and
workflow gates.
