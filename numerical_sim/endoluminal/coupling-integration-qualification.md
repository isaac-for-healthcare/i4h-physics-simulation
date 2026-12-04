# Routed catheter and coupling integration

This local candidate combines physics PR #18 at `66b2de8b` and PR #49 at
`d8895d0e`, with the Workflows PR #341 implementation at `015d6b39` plus the
integration changes described here. It does not replace the historical
[routed-root results](routed-root-qualification.md).

## rc1 integration candidate

The release candidate retains sequential coupling by default and pins Newton
`8cb799e785406b25c800de2a55a0599695e5d3a0` (1.9.0rc1), Warp 1.19.0,
and MuJoCo Core/Warp 4.1.0. Newton retains the experimental coupled import
alias used by both adapters. The dedicated native attachment CI job uses this
same Newton/Warp pair.

The measurements below are historical qualification on the earlier dependency
stack. They are preserved and do not qualify the rc1 candidate. New immutable
revision, runtime and downstream results are retained separately in Workflows
`runs/coupling-rc1-release/`. Physics and Workflows merges require those checks;
HashGrid capture limitations, the unchanged recording's arrival miss and the
failed difficult-load diagnostic are not converted into passing results.

## Root and load contract

- A routed root and its guide belong to the patient. Insertion and axial twist
  are explicit catheter commands; holder displacement is tracking error.
- A freely carried catheter may instead use body-owned root control. Legacy
  `drive_root_sync` and native proxy-root control reject a patient route and
  reject competing latched root commands.
- Numerical proxy coupling updates the observed mount pose, respecting either
  controller contract. It does not impose a new root pose.
- Routed legacy workflows select `drive_wrench_reference="root"`. The reported
  root wrench is translated to the flange before transfer to its centre of
  mass, matching numerical coupling. Existing custom hosts can retain the old
  `mount` convention explicitly. The complete reported root wrench is treated
  as an equivalent arm load; no separate support-load partition is introduced.
- Diagnostic mount reactions remain raw frame-averaged products. Newton's
  relaxed feedback is a separate continuation buffer.

## Integration

Both Isaac Lab adapters expose `coupling_solver="sequential"|"proxy"`,
`coupling_iterations`, `coupling_relaxation="fixed"|"aitken"` and
`proxy_mode="lagged"|"staggered"`. The default remains sequential. Proxy mode
requires declared mounts, one rigid substep and a compatible Newton/Warp stack.
Settings are structural and cannot change on a live model.

Workflows can opt in with `I4H_CATHETER_COUPLING=proxy`, keeping
`--catheter-backend numerical` explicit. The iteration and relaxation settings
are `I4H_CATHETER_COUPLING_ITERATIONS` and
`I4H_CATHETER_COUPLING_RELAXATION`. The default relaxation for this host trial is
fixed. Newton's Aitken reduction spans a mapping, so the adapter uses one mapping
per environment for Aitken: a disturbed world cannot change its neighbour's
weight. This experimental mode duplicates parent-sized feedback arrays and is
not a large-batch memory qualification; fixed relaxation uses one mapping.

Selected settled restores and recording continuation include proxy feedback,
controller history, rigid history and current Newton `joint_target_q` /
`joint_target_qd` command buffers, with the older names still supported.
Continuation identity includes the coupling settings. Cache resets preserve
pending feedback; episode resets clear the selected worlds' feedback.

Legacy compatibility fixes read body labels from current Newton Models and
accept both older E-row masks and current E+1-row masks, ignoring the shared
world row because no rod belongs to that world.

## Native legacy attachment test

The original fixture used scalar gravity, different rod and rigid gravity, and
no authored holder inertia. Correcting gravity alone still reproduced a
3.07 mm final miss against its 1 mm limit. A matched zero-gravity diagnostic
also exposed intermediate separation hidden by a last-frame-only check.

The corrected fixture authors a 1 kg holder with 0.01 kg m² diagonal inertia,
keeps its visual sphere massless, and uses matching rod/rigid placement and
zero gravity. It retains the 1 mm limit and checks every step. The diagnostic
peak separation was below 1 nm with two fixed iterations. This is a fixture
correction, not a claim that small rotational inertia is solved. The original
small-inertia stress case remains unqualified; rotational proxy inertia is
still outside the adapter. A dedicated CPU CI job installs the coupled extra,
requires the coupled API, and runs its attachment/snapshot tests.

## Evidence and release gates

Raw scripts, source/input provenance, results and failed setup diagnostics are
retained in `i4h-workflows/runs/catheter-coupling-qualification/`. Runs use
explicit source overrides and a compatible patched Isaac Lab environment;
ordinary dependency pins are unchanged. Short scripted reset checks establish
engineering properties, not successful navigation episodes or policy readiness.

### Measured results, 4 December 2026

The full numerical runtime/package suite passed: **1,332 passed, 22 skipped**.
The legacy CPU suite passed: **322 passed, 18 skipped, 88 GPU cases deselected**.
Affected Workflows tests passed: **372 passed, one skipped**. Focused numerical
proxy/route checks passed all 44 cases. A separate CPU eager run passed seven
proxy ownership, continuation/reset and isolation checks. These include eager and CUDA graph
execution, selected feedback resets, transported orientation and angular slew,
independent environment response under Aitken, and raw mount reaction reporting.

Two-environment scripted workflow runs passed with numerical unarmed,
numerical arm sequential, numerical arm proxy fixed, numerical arm proxy
Aitken, legacy unarmed and legacy arm configurations. Selected settled resets
preserved neighbouring environments. Proxy continuation additionally restored
selected physical, angular and feedback history. These are engineering checks;
no navigation policy checkpoint was qualified. The runtime adapter exercised
was the compatible Isaac Lab 3.0 stack; the newer Lab adapter still needs its
own supported-runtime qualification.

Six numerical distributions and both standalone distributions built. Numerical
wheel/sdist boundaries and private-import checks passed. An independent minimal
installation loaded the built wheels outside the source trees without Torch,
MuJoCo, Lab, either bridge, or editable siblings. No dependency pins changed.

### Unchanged recording: arrival fails

All four replays used the original **567 controls / 2,268 physics steps**,
geometry, materials, integration settings and success criterion. They were
finite, with no qualifying arrival hold:

| Solver | Reset | Closest distance | Arrival at 8 mm for 15 controls |
| --- | --- | ---: | --- |
| Sequential | Unsettled | 8.805697 mm | Failed |
| Sequential | Settled | 8.805763 mm | Failed |
| Proxy, two fixed iterations | Unsettled | 8.803721 mm | Failed |
| Proxy, two fixed iterations | Settled | 8.805601 mm | Failed |

Peak live penetration was 0.27908–0.27933 mm; maximum segment/rest-length ratio
was 105.4023–105.4041%. Orientation lag at closest approach was about
0.0000074 rad, so there is no evidence that the angular limiter causes this
remaining miss. The closest tip is about 6.32 mm off the reference route with
about 6.13 mm of route arc remaining. This unchanged feed-only recording leaves
a geometric tip/trajectory error. Settling and changing the coupling do not
resolve it. Root-moment comparisons retain the raw internal products; these
numbers must not be labelled N m without the documented conversion.

### Matched performance

On an RTX PRO 6000 Blackwell with Warp 1.17.0, a 120-segment, one-environment
fixture was timed in five warmed 120-step trials per case:

| Coupling | Eager median | Captured median |
| --- | ---: | ---: |
| Sequential | 10.712 ms/physics step | 10.694 ms/physics step |
| Proxy, two fixed iterations | 21.949 ms/physics step | 21.828 ms/physics step |

The proxy costs 2.049 times eager and 2.041 times captured sequential stepping.
These are physics-only measurements, not rendered frame rates, and are not an
A6000 reproduction. Construction from a warm cache is separate from the fresh
legacy compilation measurement retained with the evidence. A separate fresh-cache
legacy 120-segment run compiled `xpbd_rod_solver` in 531.856 s and reached the
first step in 532.877 s; the second step took 4.780 ms. Construction before the
first step took 0.078 s. This confirms a substantial cold-start problem on this
machine; it does not reproduce or invalidate the quoted A6000 timing. No
cold-compilation optimization was made.

### Decision

Retain sequential coupling and existing backend defaults. Keep the integrated
proxy adapter explicit and experimental. Do not remove legacy or mark the
original recording as accepted expert data. Promotion requires a demonstrated
benefit under difficult loads, qualification of the intended release's Lab
runtime and selected-reset paths, and an independently accepted navigation
trajectory without weakening the arrival gate. Small rotational-inertia proxy
behaviour remains a separate unsolved stress case.

### Difficult-load diagnostic: promotion rejected

The contact-output diagnostic passed: rigid `CONTACT_F` and i4h wrench outputs
coexist, contact forces are nonzero and finite, and the published rigid force
buffer matches the rigid solver's output.

A separate predeclared pinned-tip fixture used holder masses of 10 g and 50 g,
rod Young parameters of 1 MPa and 1 GPa (with the direct solver's unchanged
stretch compliance), drive damping of zero and 100, a 2 mm
transverse command, and sequential, two-fixed-pass proxy and four-Aitken-pass
proxy settings. Limits were finite state, stretch at most 110%, root/mount
gap at most 0.1 mm, and root motion at most 20 mm. Each case stopped at its
first violation. **All 24 cases failed within two steps.** The eight sequential
cases remained finite but violated a geometric limit. Five of eight cases for
each proxy setting produced non-finite particle or mount positions; the others
also failed the gap limit. Large finite values can overflow the recorded
float32 gap norm. Zero maxima in a non-finite case are not evidence of zero
error. A logging-only repeat retained the same cases and rejection criteria
and added explicit finite flags and root/mount samples.

This is a deliberately difficult synthetic fixture, not the original recorded
trajectory or a calibrated patient case. It supplies no basis to promote the
proxy as a stability improvement. Numerical proxy mounts remain kinematic;
rotational proxy inertia and low-inertia stability are not established by the
passing ordinary fixture.

### Downstream and existing blockers

The additional full legacy GPU selection finished with **87 passed, one
failed, 340 deselected**. The unchanged optional `NewtonXPBDRodSolver` wrapper
calls removed `Model.contacts()` in `test_newton_bridge_constructs_and_steps`.
The workflow-tested legacy `XPBDRodSolver` and the corrected native coupling
test are separate paths. This failure is retained, not counted as a pass.

The required standalone normal and rendering commands both stop during
collection: `tests/runtime/test_centreline.py` imports the absent
`load_centreline_json`. Neither that test nor the loader changed in this
integration. The focused settled-worker checks passed all four cases. Full
standalone qualification remains blocked even if the remaining tests pass.

The asset manifest check also fails for the existing
`vessels/vascular_templates.yaml` size/hash. The shared production asset was
preserved. The CPU core example, numerical artifact/private-import checks,
standalone artifact/private-import checks and independent installed-wheel
boundary check passed. A first bridge attempt used the unpatched Lab checkout
and failed its removed `request_contact_attributes` API; that setup log is
retained separately from the rerun against the compatible Lab copy used by the
workflow trials. With the compatible Lab paths, the full standalone bridge
suite passed: **26 passed, one skipped** (recording, replay and teleoperation).

Running the remaining standalone suite with only the collection blocker
excluded gave **212 passed, 35 skipped, three failed**. The hook-acquisition
assertion and PBD regional-material declaration failure both reproduce with
an archived, untouched PR #18 baseline (`66b2de8b`), using the identical tests.
They are inherited cross-repository blockers, not attributed to this patch.
The third failure is the source-run boundary subprocess finding no installed
`i4h_standalone`; the same exact test passed in the separate built-wheel
installation outside both source trees. These supplementary results do not
turn the original blocked normal/rendering commands green.

### Remaining release work

1. Fix and independently qualify the difficult-load/low-inertia response before
   claiming that iterative coupling improves stability. Neither extra passes
   nor Aitken passed the declared sweep.
2. Address the separate old Newton wrapper, standalone centreline API mismatch
   and production asset-manifest mismatch; rerun their blocked suites.
3. Qualify the intended supported Lab release without private compatibility
   overrides, then consider dependency pins in an explicitly scoped follow-up.
4. Improve cold compilation as a separate measured change.
5. Author and independently qualify a new successful navigation trajectory.
   Preserve this failed recording and its unchanged acceptance result.

### Review coverage

| Concern | Implemented response | Qualification / remaining gate |
| --- | --- | --- |
| Settling and steady-state reset | Retained settled reset; added proxy feedback and current Newton command buffers to selected restore and continuation | Numerical and legacy workflow reset checks pass; proxy continuation checked independently |
| PR #49 patient root versus PR #18 drive-owned root | Explicitly separate routed patient ownership from freely carried body ownership; reject conflicting legacy configurations | Routed proxy eager/graph, CPU and real workflow checks pass |
| Arm tracking error versus catheter commands | Arm motion only updates the observed mount for routed control; explicit commands control insertion and twist | Routed-root tests and two-environment arm workflows pass; no separate support-load calibration |
| Native attachment claim | Matched gravity, authored holder inertia, retained 1 mm limit and checked every step | Corrected native CPU test passes; original small-inertia stress case remains unqualified |
| Two-way reaction reporting | Preserve raw mount products; transfer legacy routed moments from the actual root; expose relaxed feedback separately | Independent wrench oracle and numerical suites pass |
| Iteration cost | Keep an explicit optional proxy adapter; benchmark matched eager/captured fixtures | About 2.04–2.05 times sequential cost at 120 segments; no arrival benefit demonstrated |
| Cold compilation | Separate fresh-cache measurement from warm throughput | Fresh-cache first step 532.877 s here; no cold-start optimization claimed |
| Navigation arrival | Preserve original recording and success test | All four matched replays fail; recording unchanged |
