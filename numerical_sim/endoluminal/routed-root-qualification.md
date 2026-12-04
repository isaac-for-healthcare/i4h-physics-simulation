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

With `root_mode: track` and a path, root control samples insertion arc length
on the patient-fixed route. Stored targets stop at the route/configuration
limits; `max_delta` limits position motion. Parallel-transported segment frames
preserve authored roll and right-multiplied commanded local-Z twist.
`max_angular_speed` defaults to 2*pi rad/s and bounds the complete orientation
change per actual substep; the applied frame temporarily lags sharp corners.

Both root and guide stay in patient/component coordinates when the arm moves,
including episode reset. Holder position and axis-angle errors are observable
state products. Reactions still use the actual routed root as moment origin.
Straight-track and caller-owned external-pose stepping retain their semantics.
Cumulative lengths and segment frames are cached before stepping; lookup uses
binary search, with no allocation or host readback during a physics step.

## Regression coverage

`tests/runtime/test_catheter_route_root.py` covers CPU eager, CUDA eager and CUDA
graph execution: curved arc-length feed, absolute and rate commands, authored
roll and twist, moved mounts, fixed guide coordinates, endpoint clamping,
retraction, slew limits, the negative-Z tangent, finite sustained feed,
independent worlds and selected reset. The curved-root assertion fails on main
with the old straight root position. Existing catheter mount and command tests
cover the surrounding straight-track, reaction and external-pose contracts.

## Earlier patient-workflow evidence and limits (before review fixes)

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
checkpoint success are not claimed. The maintained Workflows integration was
merged as `5d86ddbc`. The earlier patient check used a native endoluminal source
override; it does not establish that Workflows already pins this fix.

`contact_depth` is the last substep's pre-correction projection diagnostic.
The live-wall gaps above measure the committed geometry after a control step;
they are distinct measurements. The case-specific budget in
[containment qualification](containment-qualification.md) is not silently
transferred to this metre-scale patient scene.

## Earlier native implementation checks (before review fixes)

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

## Earlier contribution checks (before review fixes)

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

## cdinea review follow-up (2026-12-03)

The review fixes also cover Workflows' host route driver, including legacy
arm navigation. Both backends keep the route patient-fixed; host per-environment
routes remain supported. Host angular history and authored-roll latches are
included in continuation and settled selected-reset restoration.

The unchanged 567 controls / 2,268 physics steps were replayed in the coupled
standalone fixture with the same geometry, material parameters and eight
iterations. Exported assets and system settings, including materials, match
the Lab case exactly. The unsettled run starts exactly at the authored nodes. A matched
settled run passed the existing settling criterion after six simulated seconds.

| Metric | Unsettled | Settled |
| --- | ---: | ---: |
| Maximum segment / rest | 105.402% | 105.404% |
| Maximum kink count | 0 | 0 |
| Peak committed live-wall penetration | 0.2791 mm | 0.2793 mm |
| Control frames with outside samples | 3 | 3 |
| Closest tip-to-goal distance | 8.8054 mm | 8.8057 mm |
| Maximum consecutive controls inside 8 mm | 0 | 0 |
| Peak last-substep projection depth | 0.9071 mm | 0.9068 mm |

The same controls also completed in Isaac Lab, with 2,268 saved physics steps
per run and finite positions, vessel points, root frames and moment products.

| Lab metric | Unsettled | Settled |
| --- | ---: | ---: |
| Closest tip-to-goal distance (mm) | 8.8053 | 8.8056 |
| Peak committed live-wall penetration (mm) | 0.2791 | 0.2793 |
| Maximum segment / rest (%) | 105.403 | 105.404 |
| Maximum consecutive controls inside 8 mm | 0 | 0 |

All four runs remain finite. The largest observed standalone substep turn is 0.05236002 rad against
0.05235988 rad (2*pi*dt), within float32 roundoff. Peak raw root moment product is
2.293e-7 in both runs; this product is not a torque in Nm.

Arrival still fails the unchanged 8 mm / 15-control hold criterion. At closest
approach (control 535, zero-based), the tip is about 6.32 mm laterally from the
authored route and has about 6.13 mm of route arc remaining. Settling changes the
closest distance by less than 0.001 mm. The route fix therefore does not convert
this old wall-tunnelling recording into a successful contained trajectory.
The root orientation is within 0.000008 rad of its requested frame at closest
approach. Residual distal contact and arrival remain open; the recording is not accepted
training data. The recorded action values were unchanged.

A separate diagnostic disables only the new turning limit. Closest arrival is
8.8007 mm, a change of about 0.005 mm from the bounded run, and the 15-step hold
still never starts. Maximum root turn rises from 0.05236002 to 0.16271482 rad per
physics step. This isolates the remaining miss from the angular-speed limit;
it is a trajectory/geometric miss rather than a failure to finish turning.
The diagnostic is not the selected controller configuration.

Raw inputs, source selection, trajectories, root frames/moments, measurements and
workflow logs are retained in Workflows `runs/cdinea-review/`. Qualification uses
explicit local source overrides and the compatible isolated dependency setup
from the settled-reset work. The user's normal Arena environment and dependency
pins are unchanged. These results do not qualify the default pinned install.
Historical measured results above are retained. Standalone uses a fixed joint
servo whereas Lab uses its DLS hold, so their trajectories are not asserted
bitwise equal.

### Review coverage

“Fixed” means implemented locally; no remote review threads were resolved.

| Review comment | Change and evidence | Status |
| --- | --- | --- |
| [r4776814505](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814505): path-dependent roll | Authored-seeded parallel transport; independent material-axis and non-planar tests | Fixed |
| [r4776814521](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814521): near-negative-Z singularity | No global-Z construction during lookup; near/exact -Z tests | Fixed |
| [r4776814523](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814523): corner impulses | Shortest-path angular-speed cap; forward/reverse corner plus twist tests | Fixed |
| [r4776814528](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814528): endpoint windup | Clamp stored targets; hold-at-both-stops and immediate-reversal tests | Fixed |
| [r4776814531](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814531): route alignment and variants | Explicit position/direction tolerances; shared numerical multi-variant path rejected | Fixed |
| [r4776814539](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814539): moving root/fixed guide split | Patient-fixed root and guide; holder translation/rotation reported separately | Fixed |
| [r4776814551](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814551): local-Z twist convention | Right multiplication documented and independently tested | Fixed |
| [r4776814563](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814563): self-repeating test oracle | Matrix/material-axis geometric oracles replace Z-reference expectation | Fixed |
| [r4776814569](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814569): physical moved-mount consequence | Matched worlds at 2/5 mm holder displacement plus rotation have identical catheter state and segment stretch | Fixed |
| [r4776814578](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814578): arrival and workflow reference | Unchanged replay rerun, failure retained and diagnosed; merged reference 5d86ddbc | Investigated; arrival remains failing |
| [r4776814588](https://github.com/isaac-for-healthcare/i4h-physics-simulation/pull/49#discussion_r4776814588): documentation | Frame, target, angular lag and mount semantics updated | Fixed |
| Review-body lookup cost | Cached cumulative lengths plus binary search | Fixed |

### Follow-up checks

The routed-controller and unchanged Isaac Lab view tests pass together (34
checks), covering CPU eager, CUDA eager and CUDA graph execution. The original
straight-track observation-column assertion is preserved: tracking-error
products extend routed controls only. Host driver, per-world anatomy, action,
settling, frame and continuation checks pass (126), and workflow configuration,
arm embodiment and mounted-reset contracts pass (47).

Numerical and legacy patient workflows, each with and without the arm, passed
two selected resets in a two-environment runtime. The reset restores physical
and angular history and preserves the active neighbour. Numerical preparation
settled in six simulated seconds; legacy preparation settled in ten. Package
builds, artifact boundaries, private-reach checks and the generated CPU example
also pass. Final full-suite and standalone smoke results are recorded below.

The final numerical runtime/package suite passes: **1,317 passed, 22 skipped**.
The preliminary run was interrupted after a new observation-width regression
was identified; restricting tracking-error products to routed control corrected
it, preserving the original straight/external observation-column assertion.
The final complete rerun has no failures.

Standalone worker and settled-reset checks pass **22 tests**, including routed
angular-history restoration in eager and captured execution. The native Slang
viewer completed 120 steps with the production settling option and live vessel
cage. Bridge runtime/package/Versius checks pass **26 tests, 1 skipped** with
EULA configured. These are software checks, not physical-device or XR hardware
qualification.

Broader standalone normal and render-enabled suites both stop during collection
at the existing unchanged `tests/runtime/test_centreline.py` import of removed
`load_centreline_json`. Their full coverage is unavailable. Package/Versius
checks pass 58 tests in the source-override environment; its installed-only test
initially failed because that interpreter has no installed standalone package.
That exact test passes separately in a fresh, non-editable built-wheel environment
outside both checkouts. The installed package graph also passes the check that
Torch, MuJoCo, Lab and editable siblings are absent. No import assertion was
weakened. Standalone/bridge builds, artifact and private-reach checks pass.

Repository hooks pass for the changed physics and Workflows files. The standalone
checkout has no pre-commit configuration; its focused runtime and package checks
are reported above. No commits, pushes or dependency-pin updates were made.
