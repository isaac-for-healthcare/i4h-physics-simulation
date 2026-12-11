---
kind: parity
domain: surgical
status: calibration protocol
summary: Calibrate default softbody PBD gains against separate Newton VBD, FEBio and SOFA references at a fixed mesh and solver schedule.
---

# Liver softbody: calibrating PBD against reference solvers

The default softbody model, including `chole_tet_med`, is **PBD with edge-distance
and tetrahedral-volume constraints**. Its `spring` and `volume` values are gains,
not Young's modulus and Poisson's ratio. They require manual tuning against a
reference for the **same geometry, mesh, scale, mass, boundary conditions,
substeps and constraint iterations**. Changing the schedule changes effective
stiffness and requires recalibration.

This benchmark supplies the case, reference marker positions, loading protocol,
comparison method and engineering limits for **NVBug 7048535**. It compares with
reference simulations; measured anatomical deformation is outside its scope.

## Reference experiment

| Item | Definition |
| --- | --- |
| Case | `liver_h12`: 1.5 L liver, 12 mm mesh, 3,842 nodes; identical geometry in every backend |
| Inputs | E = 5,287.924 Pa, ν = 0.45, density = 1,060 kg/m³; literature porcine liver material input |
| Constraints | Pin sphere fixed; gravity (0, −9.81, 0) m/s²; eight independent surface-patch translations of 5.50–19.96 mm |
| Markers | 1,986 corresponding original surface nodes; exact fixed/driven IDs and vectors in [protocol.json](repro/data/protocol.json) |
| References | Separate frozen Newton 1.6.1 VBD (20×40), FEBio 4.12 neo-Hookean tet4, and SOFA v25.12 neo-Hookean tet4 states |
| PBD schedule | 60 Hz, default 8 substeps × 8 constraint iterations, density-lumped masses, particle damping 0.97 |
| Loading | Gravity settling; then 0.25 s displacement ramp, 3 s hold and settling; < 0.1 mm maximum nodal motion per second, 30 s cap per settling phase |

## Calibration and comparison

The [sample script and commands](repro/README.md) search candidate `spring` and
`volume` gains **separately for each reference**. They fit gravity and patch
states 1–4, then evaluate all nine states, including held-out patches 5–8.
Inspect the selected gains and deformation before applying them to a case.
This liver-only fit does not qualify the full chole scene, its other tissues,
contact, cutting, or a differently scaled mesh.

Per-state RMS is `sqrt(mean(||x_PBD − x_ref||²))`; maximum error is the largest
marker error. Patch-increment errors compare each solver's movement from its
own gravity equilibrium on free, undriven markers. The engineering comparison
limits are **RMS ≤ 5 mm and maximum ≤ 11 mm at every state; patch-increment
RMS ≤ 2 mm and maximum ≤ 8 mm at every patch state**. These bounds retain the
previous experiment's regression envelope; they are not clinical tolerances.
The script reports each state and fails if a bound is exceeded or settling is
not reached. A fit is not guaranteed to pass. No current-release calibration
pass is claimed here; the bundled references originate from October–November
2026. Data provenance and regeneration commands are in the reproduction folder.

## Next release

We will likely move toward **XPBD and/or VBD and/or neural physics solvers** in
the next release. The selection remains subject to accuracy, convergence and
integration checks. PBD remains the current default.
