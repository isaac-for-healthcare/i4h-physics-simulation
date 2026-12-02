# Routed catheter root control

## Failure and change

The numerical mounted-arm navigation investigation in
[Workflows PR #322](https://github.com/isaac-for-healthcare/i4h-workflows/pull/322)
found a mismatch between the prescribed root and shaft guidance. `track_path`
guided the shaft along the curved vessel, but the root continued along
`track_start + direction * insertion`. The pinned root could leave the lumen
without being corrected by containment. The first segment then stretched
between that root and the guided shaft. A short insertion sweep did not expose
the longer-feed failure.

With `root_mode: track` and a path, root control now samples the path at the
insertion arc length, clamps position to its endpoints, and follows its tangent.
It preserves the authored roll and composes commanded axial rotation. The
minimal tangent frame handles the negative-Z antipode explicitly. Root motion
still respects `max_delta`. The target accumulator and its configured limits
are unchanged; a command beyond an endpoint does not extend the route.

A mount transports the sampled position and orientation relative to the
authored root frame. The guide path remains in component coordinates, as
before. Straight tracks without a path and caller-owned `external_pose` roots
retain their existing behavior. There are no new fields, host readbacks,
allocation, solver settings or dependencies in the stepping path.

## Regression coverage

`tests/runtime/test_catheter_route_root.py` covers CPU eager, CUDA eager and CUDA
graph execution: curved arc-length feed, absolute and rate commands, authored
roll and twist, moved mounts, fixed guide coordinates, endpoint clamping,
retraction, slew limits, the negative-Z tangent, finite sustained feed,
independent worlds and selected reset. The curved-root assertion fails on main
with the old straight root position. Existing catheter mount and command tests
cover the surrounding straight-track, reaction and external-pose contracts.

## Patient-workflow evidence and limits

The original Workflows recording held W at 9 mm/s, with no rotation, bend or
C-arm commands. It reached the position-based goal, but recorded a 331.12%
maximum segment length relative to rest, a kink and 10.254 mm peak penetration
against the live vessel. Such a goal-labelled recording is unsuitable expert
training data.

After an earlier diagnostic override, the native implementation was replayed
in visible Isaac Lab with CUDA Slang fluoroscopy, the same patient, calibrated
arm pose, materials, eight constraint iterations and 567 recorded controls.
The run completed with 2,268 observed physics steps and finite positions and
velocities throughout. The source path and SHA-256 were asserted/recorded to
verify the native implementation was loaded, rather than the prototype hook.

| Metric | Original recording | Native route-following root |
| --- | ---: | ---: |
| Maximum segment / rest | 331.12% | 105.20% |
| Maximum kink count | 1 | 0 |
| Peak live-wall penetration | 10.254 mm | 0.152 mm |
| Frames with samples outside | 407 | 2 |
| Closest tip-to-goal distance | 2.835 mm | 8.802 mm |

Startup node error was at most 2.013 micrometres, within the unchanged 10
micrometre tolerance. Maximum arm joint change sampled at control calls was
0.00003344 rad. The recording contains 567 fluoroscopy frames. This is a
recorded-action replay, not qualification of physical keyboard hardware.

The native run missed the unchanged 8 mm / 15-step arrival criterion and
retained one outside sample in its last two frames. Those observations remain
open; no physical gate or goal threshold is relaxed here. Policy training and
checkpoint success are not claimed. The patient check used Workflows
`ffd68aa8` with this native endoluminal source override; it does not establish
that Workflows already pins this fix.

`contact_depth` is the last substep's pre-correction projection diagnostic.
The live-wall gaps above measure the committed geometry after a control step;
they are distinct measurements. The case-specific budget in
[containment qualification](containment-qualification.md) is not silently
transferred to this metre-scale patient scene.

## Native implementation checks

The standalone coupled replay uses the native implementation, the exported
patient/mount configuration, eight constraint iterations and the same 567
recorded controls. All states remain finite. Startup nodes differ from the
authored positions by at most 2.013 micrometres (within the unchanged 10
micrometre tolerance). Maximum segment/rest is 105.36%, there are no kinks, and
the live-wall gap reaches 0.276 mm in the last three control frames (one sample
outside). The largest last-substep pre-correction projection depth is 0.906 mm.
These are distinct diagnostics; residual contact remains unresolved. The
Lab run above measured 0.923 mm maximum projection depth, separately from its
0.152 mm committed live-wall gap.

## Contribution checks

The focused root-control module passes all 18 tests across CPU, CUDA eager and
CUDA graph execution. Its curved-root regression fails against the original
control implementation, as expected.

The full runtime/package suite completed with **1,305 passed, 22 skipped and one
failure**: `test_smoke_masked_reset_and_capture` failed its 5 mm source-centre
comparison between captured and eager surgical smoke. That individual test
passed when run separately with both the original and modified root control;
the full-suite failure remains reported, without a tolerance change or a claim
that the suite passed. No surgical source is changed by this patch.

The generated CPU example, all six package builds (wheel and source), artifact
and import-boundary checks, production-asset verification (91 verified), Ruff
and repository pre-commit hooks pass. Raw test and patient-run artifacts are
retained locally; diagnostic recordings are excluded from training data.
