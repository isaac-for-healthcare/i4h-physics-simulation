# CMR 03 V9 qualification

Acceptance: **passed**.

This is a synthetic solid reconstruction. Hidden branches, scale, stiffness, support and attachments are modelling assumptions. No patient-specific anatomy or tissue-force validation is claimed.

## Rest geometry

| Part | Particles | Tetrahedra | Minimum float32 rest volume (mm³) |
|---|---:|---:|---:|
| liver | 9,459 | 35,560 | 0.00544481 |
| fat | 47,148 | 204,120 | 7.64616e-05 |
| gallbladder | 10,102 | 38,926 | 0.00704075 |
| biliary | 8,896 | 33,770 | 3.67111e-05 |
| arterial | 41,631 | 172,940 | 1.74538e-05 |

The exporter checks all tissue pairs and both fixed surrounding surfaces. The bundle carries separate part-local nodes and explicit barycentric mechanical attachments. Full values and source hashes are in `geometry.json`.

The liver retains its posterior support and has an additional soft hilar support sphere. Other tissues have no direct pins. Arterial root springs represent omitted proximal connective tissue. These support choices are explicit modelling assumptions.

The optional positive-volume guard repairs near-collapsed cells on movable nodes, then backtracks local corrections. It adds numerical stabilization, not a tissue force law. Global fallback events: 0; peak per-frame average fraction of node events limited per sweep: 0.008744943722254445.

## Simulation

Observed 300 gravity steps on cuda:1, CUDA graph = True. Each observed step is checked for finite state and signed volume. Frames are retained every ten steps.

Maximum inverted cells: **0**; minimum volume/rest-volume ratio: 0.1; maximum connector extension: 1.9929 mm.

Rest volume constraints below the configured cutoff: 0. Median/p95 synchronized physics step: 194.045/206.809 ms. Compilation and capture are excluded.

| Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |
|---:|---:|---:|---:|---:|
| 5 | 1.1462 | 4.2817 | 5.1887 | 96.4% |
| 10 | 2.6138 | 9.1054 | 10.2862 | 86.7% |
| 15 | 4.7511 | 13.9715 | 15.3726 | 58.4% |

| Traction (mm) | Duct nonrigid node RMS (mm) | Artery RMS (mm) | Fat RMS (mm) | Patch error (mm) |
|---:|---:|---:|---:|---:|
| 5 | 0.1715 | 0.5826 | 0.6867 | 0.00000 |
| 10 | 0.4165 | 1.2929 | 1.5798 | 0.00000 |
| 15 | 0.7876 | 2.0635 | 2.4303 | 0.00000 |

Nonrigid node RMS removes the best rigid alignment to the matched control. It measures shape change, not calibrated tissue strain.


Patch: Gallbladder body, nearest surface to 20 mm from cystic duct neck toward fundus; direction: [-0.6, 0.8, 0.0].

Traction prescribes a 4 mm radius gallbladder patch over 450 steps, holds for 60 steps and releases for 180 steps. Response and recovery are measured against a matched zero-displacement hold and release from the same gravity endpoint coordinates, starting at zero velocity. This is distinct from instrument grasping.

## Sampled total part volume

Samples every ten steps; ratios are total part volume divided by rest volume.

| Part | Minimum sampled ratio | Maximum sampled ratio |
|---|---:|---:|
| liver | 1.00001 | 1.00032 |
| fat | 1.00019 | 1.02419 |
| gallbladder | 0.96713 | 1.00591 |
| biliary | 1.00004 | 1.04124 |
| arterial | 0.99755 | 1.01194 |

End-of-gravity particle speed p50/p95/max (mm/s): [0.3255418837070465, 1.2240022718906403, 2.700000286102295]. The 300-step endpoint is not a claim of static equilibrium.

Production case without the validation patch: median/p95 197.141/209.413 ms over 300 isolated synchronized frames. Compilation and graph capture are excluded.

## V8.3 comparison

Unchanged V8.3 case: 300 gravity steps, 154 maximum inverted cells, 13.855 ms median and 13.932 ms p95, on cuda:1. Runs use isolated GPU timing; case settings and topology differ.

## Standalone viewer

{
  "placement_error_mm": 0.01710003800690174,
  "max_held_gallbladder_particles": 64,
  "tool_motion_mm": 1.4999303817749023,
  "max_inverted_tets": 0,
  "limiter_global_fallbacks": 0,
  "window": "Slang standalone",
  "keyboard_events": "X11 Space close/release and K traction",
  "max_held_particles": 64,
  "held_after_release": 0,
  "motion_mm": {
    "liver": 0.05044291168451309,
    "fat": 1.225446105003357,
    "gallbladder": 3.032937526702881,
    "biliary": 1.5080338716506958,
    "arterial": 1.464338779449463
  },
  "passed": true,
  "case_yaml_sha256": "737a0952f52bad4fa7e9aa89bf93e71609a07e82ac19d96d0492019c35953331",
  "bundle_manifest_sha256": "c7af4f23c1a3568b4d27ce4221a647c420b428d10ddcda616b53962bda4460c5"
}

## Known limits

Inter-tissue collision refinement, lumens, dissection and cutting are deferred. The fixed foreground fat is a V9 copy with hidden channels carved around the trees, as approved; the enclosing cavity is copied from V8.3. The six V8 cases remain unchanged. Small rest clearances and compliant attachments do not establish collision-free dynamics. Hidden channels in the copied floor provide initial clearance for the reconstructed trees.

See `APPROVED_PLAN.md` in the V9 root for the required sequential acceptance gates. Earlier failed experiments are retained locally for diagnosis.

Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0.
