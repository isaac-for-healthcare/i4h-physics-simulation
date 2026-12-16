# CMR 08 V9 qualification

Acceptance: **passed**.

This is a synthetic solid reconstruction. Hidden branches, scale, stiffness, support and attachments are modelling assumptions. No patient-specific anatomy or tissue-force validation is claimed.

## Rest geometry

| Part | Particles | Tetrahedra | Minimum float32 rest volume (mm³) |
|---|---:|---:|---:|
| liver | 11,378 | 43,340 | 0.00290487 |
| fat | 56,679 | 247,323 | 0.000256708 |
| gallbladder | 13,158 | 47,705 | 0.00913148 |
| biliary | 9,105 | 34,331 | 0.00155303 |
| arterial | 43,716 | 181,720 | 9.59125e-07 |

The exporter checks all tissue pairs and both fixed surrounding surfaces. The bundle carries separate part-local nodes and explicit barycentric mechanical attachments. Full values and source hashes are in `geometry.json`.

The liver retains its posterior support and has an additional soft hilar support sphere. Other tissues have no direct pins. Arterial root springs represent omitted proximal connective tissue. These support choices are explicit modelling assumptions.

The optional positive-volume guard repairs near-collapsed cells on movable nodes, then backtracks local corrections. It adds numerical stabilization, not a tissue force law. Global fallback events: 0; peak per-frame average fraction of node events limited per sweep: 0.007516740941902839.

## Simulation

Observed 300 gravity steps on cuda:1, CUDA graph = True. Each observed step is checked for finite state and signed volume. Frames are retained every ten steps.

Maximum inverted cells: **0**; minimum volume/rest-volume ratio: 0.1; maximum connector extension: 1.3849 mm.

Rest volume constraints below the configured cutoff: 0. Median/p95 synchronized physics step: 218.992/226.409 ms. Compilation and capture are excluded.

| Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |
|---:|---:|---:|---:|---:|
| 5 | 1.1128 | 3.7693 | 4.9635 | 97.9% |
| 10 | 3.1264 | 8.3722 | 10.0633 | 84.6% |
| 15 | 5.4196 | 13.0396 | 15.1522 | 58.0% |

| Traction (mm) | Duct nonrigid node RMS (mm) | Artery RMS (mm) | Fat RMS (mm) | Patch error (mm) |
|---:|---:|---:|---:|---:|
| 5 | 0.1909 | 0.6737 | 0.6880 | 0.00000 |
| 10 | 0.5455 | 1.5210 | 1.5602 | 0.00000 |
| 15 | 0.9688 | 2.4266 | 2.4819 | 0.00000 |

Nonrigid node RMS removes the best rigid alignment to the matched control. It measures shape change, not calibrated tissue strain.


Patch: Gallbladder body, nearest surface to 20 mm from cystic duct neck toward fundus; direction: [-0.6, 0.8, 0.0].

Traction prescribes a 4 mm radius gallbladder patch over 450 steps, holds for 60 steps and releases for 180 steps. Response and recovery are measured against a matched zero-displacement hold and release from the same gravity endpoint coordinates, starting at zero velocity. This is distinct from instrument grasping.

## Sampled total part volume

Samples every ten steps; ratios are total part volume divided by rest volume.

| Part | Minimum sampled ratio | Maximum sampled ratio |
|---|---:|---:|
| liver | 0.99997 | 1.00005 |
| fat | 1.00014 | 1.02232 |
| gallbladder | 0.99422 | 1.00451 |
| biliary | 1.00004 | 1.05042 |
| arterial | 0.99990 | 1.02111 |

End-of-gravity particle speed p50/p95/max (mm/s): [0.1747034713625908, 0.8600122779607773, 2.700000286102295]. The 300-step endpoint is not a claim of static equilibrium.

Production case without the validation patch: median/p95 218.456/226.345 ms over 300 isolated synchronized frames. Compilation and graph capture are excluded.

## V8.3 comparison

Unchanged V8.3 case: 300 gravity steps, 249 maximum inverted cells, 14.096 ms median and 14.173 ms p95, on cuda:1. Runs use isolated GPU timing; case settings and topology differ.

## Standalone viewer

{
  "placement_error_mm": 0.007871652022004128,
  "max_held_gallbladder_particles": 64,
  "tool_motion_mm": 1.5000346899032593,
  "max_inverted_tets": 0,
  "limiter_global_fallbacks": 0,
  "window": "Slang standalone",
  "keyboard_events": "X11 Space close/release and K traction",
  "max_held_particles": 64,
  "held_after_release": 0,
  "motion_mm": {
    "liver": 0.009113196283578873,
    "fat": 0.9682052135467529,
    "gallbladder": 3.2338690757751465,
    "biliary": 1.1754660606384277,
    "arterial": 0.7344008684158325
  },
  "passed": true,
  "case_yaml_sha256": "48a778dccea31361c61d7ddb1771cfd0a44de5c9ecd7405c512e2f6428829e23",
  "bundle_manifest_sha256": "bf6ec9dc1b4f17a6fa98279253a8c7bf147306503c30089f44aaec1de216d503"
}

## Known limits

Inter-tissue collision refinement, lumens, dissection and cutting are deferred. The fixed foreground fat is a V9 copy with hidden channels carved around the trees, as approved; the enclosing cavity is copied from V8.3. The six V8 cases remain unchanged. Small rest clearances and compliant attachments do not establish collision-free dynamics. Hidden channels in the copied floor provide initial clearance for the reconstructed trees.

See `APPROVED_PLAN.md` in the V9 root for the required sequential acceptance gates. Earlier failed experiments are retained locally for diagnosis.

Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0.
