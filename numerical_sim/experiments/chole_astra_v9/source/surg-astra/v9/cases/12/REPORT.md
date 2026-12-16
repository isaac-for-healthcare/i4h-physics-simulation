# CMR 12 V9 qualification

Acceptance: **passed**.

This is a synthetic solid reconstruction. Hidden branches, scale, stiffness, support and attachments are modelling assumptions. No patient-specific anatomy or tissue-force validation is claimed.

## Rest geometry

| Part | Particles | Tetrahedra | Minimum float32 rest volume (mm³) |
|---|---:|---:|---:|
| liver | 10,670 | 40,911 | 0.00109698 |
| fat | 53,810 | 235,056 | 7.20272e-05 |
| gallbladder | 14,094 | 50,426 | 0.0243281 |
| biliary | 9,421 | 35,628 | 0.000752182 |
| arterial | 45,013 | 186,306 | 7.38977e-05 |

The exporter checks all tissue pairs and both fixed surrounding surfaces. The bundle carries separate part-local nodes and explicit barycentric mechanical attachments. Full values and source hashes are in `geometry.json`.

The liver retains its posterior support and has an additional soft hilar support sphere. Other tissues have no direct pins. Arterial root springs represent omitted proximal connective tissue. These support choices are explicit modelling assumptions.

The optional positive-volume guard repairs near-collapsed cells on movable nodes, then backtracks local corrections. It adds numerical stabilization, not a tissue force law. Global fallback events: 0; peak per-frame average fraction of node events limited per sweep: 0.002979979483272518.

## Simulation

Observed 300 gravity steps on cuda:1, CUDA graph = True. Each observed step is checked for finite state and signed volume. Frames are retained every ten steps.

Maximum inverted cells: **0**; minimum volume/rest-volume ratio: 0.1; maximum connector extension: 1.5230 mm.

Rest volume constraints below the configured cutoff: 0. Median/p95 synchronized physics step: 210.501/215.163 ms. Compilation and capture are excluded.

| Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |
|---:|---:|---:|---:|---:|
| 5 | 0.7477 | 2.4888 | 4.2128 | 97.0% |
| 10 | 1.7933 | 6.4608 | 9.2172 | 79.9% |
| 15 | 3.0829 | 10.3842 | 14.4359 | 54.0% |

| Traction (mm) | Duct nonrigid node RMS (mm) | Artery RMS (mm) | Fat RMS (mm) | Patch error (mm) |
|---:|---:|---:|---:|---:|
| 5 | 0.1179 | 0.2753 | 0.2852 | 0.00000 |
| 10 | 0.2934 | 0.7834 | 0.7896 | 0.00000 |
| 15 | 0.5162 | 1.3709 | 1.3385 | 0.00000 |

Nonrigid node RMS removes the best rigid alignment to the matched control. It measures shape change, not calibrated tissue strain.


Patch: Gallbladder body, nearest surface to 20 mm from cystic duct neck toward fundus; direction: [-0.6, 0.8, 0.0].

Traction prescribes a 4 mm radius gallbladder patch over 450 steps, holds for 60 steps and releases for 180 steps. Response and recovery are measured against a matched zero-displacement hold and release from the same gravity endpoint coordinates, starting at zero velocity. This is distinct from instrument grasping.

## Sampled total part volume

Samples every ten steps; ratios are total part volume divided by rest volume.

| Part | Minimum sampled ratio | Maximum sampled ratio |
|---|---:|---:|
| liver | 0.99988 | 0.99997 |
| fat | 1.00019 | 1.03234 |
| gallbladder | 0.99703 | 1.00672 |
| biliary | 1.00005 | 1.05502 |
| arterial | 0.99992 | 1.03900 |

End-of-gravity particle speed p50/p95/max (mm/s): [0.49625086784362793, 1.3715578019618984, 2.700000286102295]. The 300-step endpoint is not a claim of static equilibrium.

Production case without the validation patch: median/p95 207.821/213.343 ms over 300 isolated synchronized frames. Compilation and graph capture are excluded.

## V8.3 comparison

Unchanged V8.3 case: 300 gravity steps, 722 maximum inverted cells, 13.142 ms median and 13.283 ms p95, on cuda:1. Runs use isolated GPU timing; case settings and topology differ.

## Standalone viewer

{
  "placement_error_mm": 0.01122396532446146,
  "max_held_gallbladder_particles": 64,
  "tool_motion_mm": 1.499849796295166,
  "max_inverted_tets": 0,
  "limiter_global_fallbacks": 0,
  "window": "Slang standalone",
  "keyboard_events": "X11 Space close/release and K traction",
  "max_held_particles": 64,
  "held_after_release": 0,
  "motion_mm": {
    "liver": 0.2872180938720703,
    "fat": 1.4480923414230347,
    "gallbladder": 3.209341287612915,
    "biliary": 2.2987756729125977,
    "arterial": 1.634570837020874
  },
  "passed": true,
  "case_yaml_sha256": "2724925ac65c01eff56a0d4d710556d04185f09552c7b644befd6c180db7b87a",
  "bundle_manifest_sha256": "8e58ee22a809f152eaa779d3fc66270cf92121fce68fcc3ae559669cc2b4b9c5"
}

## Known limits

Inter-tissue collision refinement, lumens, dissection and cutting are deferred. The fixed foreground fat is a V9 copy with hidden channels carved around the trees, as approved; the enclosing cavity is copied from V8.3. The six V8 cases remain unchanged. Small rest clearances and compliant attachments do not establish collision-free dynamics. Hidden channels in the copied floor provide initial clearance for the reconstructed trees.

See `APPROVED_PLAN.md` in the V9 root for the required sequential acceptance gates. Earlier failed experiments are retained locally for diagnosis.

Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0.
