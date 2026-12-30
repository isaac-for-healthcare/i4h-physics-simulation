# Numerical simulation repair qualification: findings 01–07

The maintained numerical repair series is on `repair/numerical-review-01-07` in
Physics and Workflows. Sequential coupling remains the default. Integration and
release remain open pending the strict fresh robot replay checks.

## Integration refresh, 16 December 2026

The repair branches incorporate Physics `8628528` and Workflows `bb6b7eb`.
The numerical-only navigation path uses schema 2. Use matching revisions for
older recordings because the recorded state and source identity have changed.

- Physics validates the selected world's resolved mount transforms and feedback
  mask. A single shared offset can match a row from a heterogeneous batch.
  The fixed and Aitken regressions transfer loaded state from the second of two
  different rods into a singleton, compare the next step and reject a changed mount.
- Workflows saves the selected anatomy, padded geometry, effective rest curvature,
  resolved mount and actuator targets. Physics owns portable proxy loads. Raw
  mapping buffers remain local to settling. The native qualification driver
  records scene and navigation state together and uses Lab's `reset_to` for
  fresh single-world HDF5 replay.
- Focused Physics CPU and CUDA coverage yielded 399 passes and 16 skips.
  The focused Workflows suite passed all 96 tests.
- A native mounted-arm run with two different synthetic femoral patients
  saved the second patient with a nonzero Aitken load. Fresh replay in one
  world through Lab and direct restore into world 0 of the reversed pair
  reproduced state and observations exactly. Maximum error over four control
  steps was zero for catheter positions and all robot joints in both cases.
  The unselected peer's recorded arrays were byte-identical across restore.
  These synthetic results do not replace the original s0011 matrix.

The full-suite, packaging and native results below describe the earlier GA
baseline. They do not qualify the refreshed branches.

## Original baselines and scope

- Physics baseline: upstream `main`, `eb90380e08d1f6e333c2fd154dc2757dded6b3f8`.
- Workflows baseline: upstream `main`, `4398e1549c0d18590843aaf94c2f0c56690f3cec`.
- The full suite initially ran on `1675b89` plus the GA dependency transition and
  these repairs. The GA transition subsequently merged upstream. Rebasing onto
  the merged baseline left the qualified runtime source files byte-identical.
  A subsequent spawn-cap preparation validation change received the focused
  fluid, smoke and emission suite below.
- Existing dirty checkouts were preserved. No existing draft development branch
  was used. Legacy implementations, backend selection/removal and findings 08–16
  are outside this repair series. Already merged upstream changes are baseline.

## Changes and regression mapping

| ID | Repair | Regression evidence |
| --- | --- | --- |
| 01 | Build on the merged PyPI GA pin; check wheel and installed metadata, lock provenance, dependency consistency and isolated imports; align diagnostics and installation guides | The original Git-only requirement extraction raises `StopIteration` against GA. Both documented clean installations and the installed composition entry point pass. Historical VCS qualification assertions remain intact. |
| 02 | Shared finite, bounded emission accounting; static vector/scalar and reconfigured spawn-cap validation; normalize ring addresses for point/tool emitters, bleeding and smoke | Original negative-to-positive point emission writes a neighboring world's particles on CPU and eager/captured CUDA. Four-producer invalid-rate regressions pass; authored/reconfigured invalid configuration is rejected. Valid fractional carry and seeded spawning are retained. |
| 03 | Place ordinary mounted geometry after host reset events, host writes and selected FK; rebase existing straight-rod positions/history/frames/root/velocities; keep patient-fixed routes unchanged | Original manager order reproduces a `0.04` scene-unit old-pose error for both instrument and catheter. The repaired actual mixin order passes with ordinary, restored and untouched worlds. Rotated CPU/CUDA placement checks preserve histories and peers. |
| 04 | Clear Newton-owned pending loads on feedback transitions, mask harvesting on device, preserve diagnostics and cache-only resets, clear selected episode loads/estimates | Loaded feedback toggles match structural one-way response while disabled, in eager/captured execution and fixed/Aitken, lagged/staggered modes. Selected reset and cache-only preservation regressions pass. |
| 05 | Add accepted-step `System.step_commit()` publication and move tip evidence there | One/two/three trial iterations publish exactly one accepted tip per physical interval, with correct assessment time and no artificial overflow in eager/captured execution and both coupling/relaxation modes. Standalone/sequential publication remains once per interval. |
| 06 | Physics-owned float32 `proxy_feedback_v1` plus validated layout; stable mount declaration order deduplicates bodies; canonical component-axis COM wrenches scatter through destination body/mapping tables | Loaded clean/loaded destinations, world remapping, swapped episodes and batch sizes 1/2/3 pass focused first-step checks. Shared-body mapping, configuration, type/shape and finite-value rejection checks pass before mutation. Live catheter replay is exact; the separate robot exactness failure is recorded below. |
| 07 | Validate active instrument consumers and numerical rod controllers during preparation/re-preparation; clear disabled transient instrument/grasp/reaction products and direct-rod scratch | Invalid producer dependencies fail preparation; disabled instruments and direct/PBD producers cannot replay stale products. Authored commands and legitimate static geometry remain intact. |

Portable navigation no longer duplicates raw proxy load serialization. Host-owned
robot/controller/sensor/task/provenance state remains in Workflows. Same-allocation
settling snapshots retain raw feedback arrays. New proxy recordings require the
new fields and matching configuration/source identity; older recordings require
their original revisions. Component capture/validate/restore signatures are unchanged.

## Dependency and artifact qualification

- Python 3.12.12; Newton 1.9.0 from PyPI; Warp 1.19.0;
  MuJoCo Core and MuJoCo-Warp 4.1.0.
- Isaac Lab `0e073af84d22439a71dcbb5078d37e354673c058` with maintained host patches.
  Reconstructed the pinned files plus this clean Workflows checkout's setup
  patches and compared all 15 affected files with the installed dependency:
  **zero mismatches**.
- Six wheels and source archives build and pass archive-boundary checks.
- Both documented isolated wheel installations pass `uv pip check`, GA metadata,
  lock provenance and isolated import checks.
- The installed composition executable passes grasp, movement, release, isolation,
  reset and structural rejection in eager and captured CUDA execution.
- All **109** production assets verified locally; none fetched.
- Ruff, private-reach checks and both repositories' pre-commit hooks pass.

## Test runs

These are separate, overlapping runs, not a combined count of unique tests.

| Check | Result |
| --- | --- |
| `I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q` | **1,646 passed, 38 skipped**, 3,075 dependency warnings; 1,506.17 seconds |
| Expanded hosted reset, proxy, emission, rotated placement and portable-feedback matrix | **162 passed, 16 skipped** |
| Swapped loaded episodes: first resumed step, both proxy and relaxation modes, eager/captured | **8 passed** |
| Final emission/fluid/smoke checks, including invalid reconfigured spawn caps | **87 passed, 16 skipped** |
| Targeted numerical Workflows reset, settling, continuation, configuration and artifact tests | **62 passed, 11 legacy-specific cases deselected** |
| Recording/qualification-driver checks | **18 passed** |

An earlier CPU-only package run had one private-reach registry failure. Avoidable
cross-object private accesses were removed and the alternate-constructor field
was registered with its reason; the failing test and final private-reach checker
pass. The initial qualification HDF5 writer did not handle NumPy scalar episode
fields; a scalar round-trip regression and the repaired live checkpoint export
pass. These resolved harness/check failures are retained in the local evidence.

## Live numerical Workflows qualification

The schema-2 s0011 mounted-arm workflow explicitly selected the numerical backend.
Runs used the existing pinned binary environment with verified imports from the
candidate worktrees. GPU runs were serial within this qualification.

| Case | State, observation and HDF5 round trip | Catheter continuation | Robot continuation / verdict |
| --- | --- | --- | --- |
| Aitken source, 8 worlds | Exact; finite nonzero pending proxy load | Same-process exact | Same-process exact; **pass** |
| Fixed-relaxation source, 1 world | Exact; finite nonzero pending proxy load | Same-process exact | Same-process exact; **pass** |
| Sequential source, 1 world | Exact | Same-process exact | Same-process exact; **pass** |
| Fresh Aitken, 8 → 1 worlds | Exact | `0.0 m` error for all four control intervals | `7.450580596923828e-09 rad` on `panda_joint3`; **fail** |
| Fresh Aitken, world 4 → world 1 in an 8-world batch | Exact; unselected peers byte-identical | `0.0 m` error | Maximum `1.4901161193847656e-08 rad`; **fail** |
| Fresh fixed relaxation, 1 → 8 worlds, destination world 1 | Exact; unselected peers byte-identical | `0.0 m` error | Maximum `1.4901161193847656e-08 rad` on Panda joints 1/3; **fail** |
| Fresh sequential candidate, 1 world | Exact | `0.0 m` error | `7.450580596923828e-09 rad` on `panda_joint3`; **fail** |
| Fresh sequential **unmodified merged GA Physics baseline**, 1 world | Exact | `0.0 m` error | Same `7.450580596923828e-09 rad` on `panda_joint3`; **fail** |

Source runs also pass configuration mismatch rejection, selected reset/restore,
native rate/bend limits and terminal-before-reset checks. The eight-world Aitken
checkpoint contains maximum pending force norm `0.0004124742990825325` and moment
norm `9.255549957742915e-05`, so the proxy replay checks are loaded, not zero-force
round trips.

The existing robot gate requires **zero difference**, a bitwise reproducibility
test convention. It has not been relaxed. The fresh sequential discrepancy
reproduces from the first control interval on the unmodified merged GA baseline,
so it predates these repairs. The exact numerical cause remains unestablished.
These fresh robot replay cases are not counted as passes; integration and release
remain gated while the repair series is presented as draft PRs.

Evidence is retained in Physics under `.tmp_tests/numerical-review-01-07/` and in
Workflows under `runs/endoluminal_navigation/20261214_numerical_review_01_07/`, including
JSON verdicts, HDF5 initial-state recordings, NPZ trajectories, import provenance,
Lab patch comparison and complete test/build logs.

## v0.11 hardening campaign (2026-12-16)

The approved hardening plan is being qualified separately from the historical
results above. Do not treat historical four-step results as 120-step qualification.
The runtime repair is Physics `a9438a6`; additional proxy regression assertions are
in `fd22389`. Workflows pins `fd22389` immutably, with its matching license URL.

| Finding | Repair and regression |
| --- | --- |
| P1 | Read the bound Model feedback arrays before resetting reactions. Repeated settings return without clearing mount or proxy buffers; genuine transitions retain the existing clearing callback. The loaded disabled regression failed in both eager and captured execution before the fix. Enabled proxy preservation is covered for both proxy modes and relaxation modes. |
| W1 | Validate both comparison operands and the computed discrepancy before reduction, including nonfinite values at first, middle and final steps. The diagnostic includes step, environment, quantity, element index and values. |
| W2 | Validate coupling solver, iteration and relaxation environment overrides in episode loading and the launcher before constructing the replay environment. Missing overrides and matching overrides remain accepted. |
| W3 | Require mounted-arm joint references and validate selected-world dimensions, floating dtype, finiteness and complete length before restoration. Armless replay remains supported. Additional velocity, target, proxy and contact references are validated when applicable. |
| W4 | Reject nonfinite robot position and velocity targets during validation, before restore reaches a mutating host boundary. Six negative cases reject NaN and both infinity signs while preserving destination and peer arrays. Other host fields retain their existing sentinel rules. |

Qualification infrastructure now supports `--continuation-steps` (default four),
`--moving-arm` and `--loaded-destination`. The motion fixture uses the existing
holder approach and IK servo for a 2 mm displacement along the insertion tangent.
The gates require 0.1 mm flange displacement and joint excursion above 1e-4 rad,
a checkpoint with targets different from measured joints, sustained contact and,
where applicable, finite nonzero proxy reactions. These are excitation checks;
continuation still requires zero differences.

The companion NPZ stores all actions, catheter positions, robot positions and
velocities, actuator targets, proxy reactions and available contact counts.
Trajectories are retained before excitation checks, including on failure. JSON
records per-step errors, first divergence, package paths, source fingerprints,
both revisions and working-tree status, dependency versions, GPU configuration
and launch arguments. The qualification-only scripted device in Workflows uses
Isaac Lab's actual recording loop; sequence exhaustion fails rather than accepting
an unsuccessful episode. It does not establish physical keyboard readiness.

Separate, overlapping checks completed in this campaign:

| Check | Result |
| --- | --- |
| Physics coupling and proxy suites | 112 passed; final enabled-proxy matrix separately passed 8 cases |
| Focused Workflows validation | 64 passed |
| Expanded affected Workflows regressions and launchers | 486 passed, 2 skipped; after the termination-layout repair, 397 affected checks passed |
| Patient geometry and scripted-device checks | 24 passed |
| Six wheel and source builds; archive boundaries | Passed |
| Both documented isolated installations, metadata, isolated imports, `uv pip check` | Passed |
| Production assets | 142 verified, zero fetched |
| Private reaches and pre-commit | Passed |

The complete maintained Physics suite passed: **1,759 passed, 38 skipped**, with
3,365 dependency warnings in 1,449.50 seconds. The command used the existing pinned
`.venv/bin/python -m pytest tests/runtime tests/packages -q`, after `uv run` hit a
cross-filesystem cache rename error. Skipped configurations include opt-in
rendering/Slang coverage, unsupported CPU capture and backend-specific cases;
the standard `-q` run does not preserve a per-test skip-reason table. The installed
composition executable passed both eager and CUDA-captured grasp, displacement,
release, isolation, reset and structural rejection.

### Native 120-step results

These runs retain the zero-difference gate. They are **failed qualification**,
including where errors are far below the separate workflow replay tolerance.

| Scenario | Excitation and contact | Continuation result |
| --- | --- | --- |
| s0011 sequential, moving arm | 1.9993 mm flange displacement; 0.002818 rad joint excursion | Catheter and robot positions and actuator targets exact; joint velocity differs from step 0, maximum 1.1641532182693481e-10 rad/s. Fail. |
| Starting Physics `c406875`, same sequential fixture | Same motion fixture and four-channel action sequence | Same maximum velocity discrepancy, 1.1641532182693481e-10 rad/s. This discrepancy predates P1. Fail. |
| s0011 fixed and Aitken loaded attempts | Approximately 1.9975 mm motion and finite proxy load; zero recorded vessel contacts | Sustained contact gate failed. Retained as failed attempts. |
| Narrow synthetic patient, fixed proxy, moving arm | 1.9998 mm motion; 0.002850 rad excursion; 36–42 contacts throughout all 120 steps | Maximum catheter error 7.636845111846924e-7 m; joint error 4.76837158203125e-7 rad; velocity error 3.867913619615138e-6 rad/s. Fail. |
| Narrow synthetic patient, Aitken proxy, moving arm | 1.9998 mm motion; 0.002849 rad excursion; 36–42 contacts throughout all 120 steps | Maximum catheter error 5.830079317092896e-7 m; joint error 7.450580596923828e-9 rad; velocity error 1.1322583759465488e-8 rad/s. Fail. |

The narrow patient is an independent generated qualification asset with a 3 mm
lumen radius, 1 mm in-plane voxels and 4 mm axial voxels. Production patient
bundles and manifests were not edited. Maximum proxy force/torque magnitudes were
2.8682e-5 N / 7.1549e-6 Nm for fixed relaxation and 2.9423e-5 N / 7.2153e-6 Nm for
Aitken. Derived per-step force and torque magnitudes are retained separately in
`loaded-force-torque-derived.json`, avoiding a norm that mixes force and torque
units. Native JSON files identify their actual clean committed source revisions;
the loaded motion fixture was run from Workflows `ef5796c8` against Physics
`fd22389`.

### Final pinned source and fresh-process reruns

With Workflows `e2aed264` frozen and the native environment isolated, both source
and fresh-process loaded runs used clean Physics `fd22389`. Every fresh run first
established a nonzero destination load, then restored exactly matching initial
state and observations. Sustained contact and nonzero reactions passed across
all 120 comparisons. All four continuation verdicts remain **failures**.

| Relaxation | Same-process catheter / joint max error | Fresh-process catheter / joint max error |
| --- | --- | --- |
| Fixed | 6.430782377719879e-7 m / 4.76837158203125e-7 rad | 6.128102540969849e-7 m / 4.76837158203125e-7 rad |
| Aitken | 7.557682693004608e-7 m / 4.76837158203125e-7 rad | 5.569308996200562e-7 m / 4.76837158203125e-7 rad |

Both modes maintained 36–42 contacts per control step and approximately 1.9997 mm
flange displacement. The fresh destinations had maximum pending force norms
3.111918340437114e-5 N (fixed) and 3.0980554583948106e-5 N (Aitken) before restore.
Their JSON evidence records the first resumed step separately in the per-step
error arrays and identifies divergence from step 0.

A matched sequential moving-arm comparison used the final Workflows revision
against repaired Physics `fd22389` and unmodified current upstream Physics
`8628528`. Both have exactly zero catheter, robot-position and actuator-target
errors, but the same **2.3283064365386963e-10 rad/s** maximum joint-velocity
error. This establishes that this strict sequential velocity failure also exists
on current upstream; it is not waived. The `matched-sequential-*-120.json` files
retain actual imported paths, fingerprints, revisions and clean status. The
pinned Physics checkout was restored to `fd22389` after the baseline run.

Two intervening fresh attempts intentionally failed the source-identity guard
because they used checkpoints from before the optional termination-provenance
repair. Those failures were preserved; the guard was not bypassed. The matching
regenerated checkpoints described here replace them as current qualification
evidence without deleting their failed artifacts.

### Actual recording and replay

Scripted input exercised Isaac Lab's actual `record_demos.py`: free and mounted
navigation exported successful demonstrations through the existing arrival and
hold criteria. The initial mounted replay exposed a further integration defect:
recording removes the timeout termination, whereas replay kept its inert slot.
The state validator correctly rejected the different termination-buffer shape.

Workflows `e2aed264` repairs this by recording optional active-termination-name
provenance and reconstructing that layout before replay. State fields, public
continuation signatures and schema version 2 are unchanged. Metadata remains
optional for older compatible recordings. Invalid names reject before changing
configuration; criteria on retained terms are not replaced by this repair.

The final mounted recording exported **384 actions** and replayed all **384 steps**
through `run.sh --replay` and Isaac Lab's actual `replay_demos.py`, with **0.0000 mm**
maximum tip error. This passes the separate **0.1 mm workflow replay tolerance**;
it does not establish exact numerical continuation. Physical keyboard operation
was not exercised.

An Arena two-world mixed-patient, vessel-contrast recording attempt did not
complete an episode after more than six minutes and was stopped with this worktree's recorded-process launcher. Logs and
the partial HDF5 are retained. The host refused debugger attachment, so its cause
remains unresolved. It is not counted as a recording pass.

### Remaining gates

Full integration and release acceptance remain **open**. Exact 120-step
continuation fails under genuine excitation. The complete resize, destination
index, heterogeneous/reordered patient and three-repeat fresh-process matrix has
not been completed in this campaign. Arena mixed-patient recording/replay and
selected reconstruction with an unrelated copied bundle unavailable are not
qualified. The separate physical keyboard check remains manual.

Both isolated wheel environments pass `uv pip check`. The reused native simulator
dependency set reports **46 incompatibilities**, including Isaac Sim's published
Newton/MuJoCo requirements and optional GR00T requirements. The original shared
native environment reports the same 46 issue lines: **zero introduced issues**.
No dependency versions were changed to suppress these failures. Duplicate Physics
metadata in the first reused environment was isolated before the final successful
recording and replay; its provenance resolver then confirmed the immutable
`fd22389` checkout. Live CI status must be read from the PR checks; successful CPU/lint checks do
not replace the missing native matrix and strict continuation gates.

Evidence: Physics `numerical_sim/.tmp_tests/v011-hardening/`; Workflows
`runs/endoluminal_navigation/20261216_v011_hardening/`. The isolated wheel
installations are recorded in Physics `install-root.txt`. The separate native
qualification environment is `/tmp/i4h-v011-native`; it installs the six Physics
packages from Workflows' clean pinned `third_party/i4h-physics-simulation` checkout
and reuses the existing native simulator dependencies without modifying them.
