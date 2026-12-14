# Numerical simulation repair qualification: findings 01–07

Candidate branch: `repair/numerical-review-01-07` in Physics and Workflows.
Physics baseline: upstream `main` at `1675b89f72e9defbad43a787677b41e2710ba5f8`.
Workflows baseline: upstream `main` at `1132100c2abc2f1bdbaca2149e14f469222802aa`.
Existing dirty checkouts are preserved. No draft branches or legacy implementation changes are included.
Sequential coupling remains the default. Historical qualification scripts and numerical tolerances are preserved.

## Implementation and regression mapping

| Finding | Repair | Regression evidence |
| --- | --- | --- |
| 01: GA packaging | PyPI Newton requirement and lock; installed distribution and wheel metadata checks; aligned installation guides and finalizer diagnostic | Original CI requirement extraction raises `StopIteration` against GA. Both documented isolated installs pass `uv pip check` and isolated imports. Final entry-point execution pending GPU availability. |
| 02: world isolation | Shared finite, bounded emission accounting; authored scalar/vector validation; normalized ring addressing for point/tool, bleeding and smoke | Original negative-to-positive point emission corrupts world 0 on CPU, eager CUDA and captured CUDA (3 failures). Expanded four-producer CPU tests pass; final CUDA qualification pending. |
| 03: reset ordering | Post-event placement hook after host writes and selected FK; mounted tool histories; straight-rod rigid rebasing; routed geometry remains patient-fixed | Original post-event placement tests fail for instrument and catheter. Focused repaired tests pass; CPU rotated placement and mixed restored/ordinary lifecycle checks pass. Final host qualification pending. |
| 04: live feedback | `Mounts.set_feedback` clears Newton pending loads on both transitions; device feedback masks guard harvesting; selected episode reset clears estimates and pending loads | Original loaded feedback transition regressions fail. Repaired eager/captured transition tests pass; raw estimates remain active while disabled. |
| 05: accepted publication | `System.step_commit` publishes once after successful standalone/sequential or outer proxy solve; tip evidence uses commit | Original two/three-trial tip tests fail (four failures); repaired one/two/three-iteration tests pass in lagged and staggered modes. |
| 06: portable feedback | Physics-owned float32 `proxy_feedback_v1` plus validated layout; stable declaration order deduplicates bodies; destination body/mapping scatter; component-axis COM wrenches | Original format assertions fail for fixed/Aitken. Repaired cross-world tests and 18 batch-size/first-step/swapped-mapping checks pass. Shared-body CPU mapping tests pass. Final combined suite pending. |
| 07: producer lifecycle | Active instrument consumer/controller dependency validation; neutral transient instrument and reaction products; disabled direct-rod scratch clearing | Original disabled-producer preparation test fails. New loaded direct/PBD and instrument transition checks await final combined qualification. |

## Dependency target

- Python 3.12.12
- Newton 1.9.0 (PyPI wheel)
- Warp 1.19.0
- MuJoCo Core and MuJoCo-Warp 4.1.0
- Isaac Lab `0e073af84d22439a71dcbb5078d37e354673c058`, with maintained host compatibility patches. Reconstructed the pinned files plus this clean Workflows checkout's setup patches and compared all 15 affected files against the installed dependency: no mismatches.

The Workflows lock's stale transitive Newton VCS requirement is replaced with the GA requirement.
Portable navigation no longer serializes duplicate raw proxy loads. Same-allocation settling still preserves raw arrays.
New proxy recordings require the Physics feedback fields and matching source/configuration identity; older recordings require their original revisions.

## Executed checks and current gates

- Package builds: all six wheels and source archives build.
- Both documented wheel installs: dependency consistency, GA metadata and isolated imports pass.
- Source lint: Ruff F rules pass; whitespace check passes.
- Initial focused run: 54 passed, 4 skipped, 2 failed due to a test expectation omitting the destination world's rotation. Corrected expectations pass; subsequent portable batch checks: 18 passed.
- Targeted Workflows CPU checks: 43 passed, 11 legacy-specific cases deselected.
- Full maintained Physics run was deliberately interrupted after discovering another session's GPU suite: 119 passed, 9 skipped, no failures at interruption. This is not a full-suite pass.
- CPU package suite: 566 passed, 12 skipped, 262 deselected; one private-reach registry failure occurred before the final API cleanup. Avoidable cross-object private accesses were removed; the alternate-constructor field was registered with its reason. The failing boundary test now passes, as does the full private-reach checker.
- Expanded focused checks: 191 passed and 16 skipped, with 12 publication-test failures caused by requesting full-action validation before the action buffer was complete. Corrected the test to validate the completed action; all 12 eager/captured publication and elapsed-time variants pass. The implementation and evidence capacity were preserved.
- Additional HDF5/Workflows metadata checks: 22 passed, including a real Lab dataset-file round trip preserving float32 loads, uint8 layout identity and host fields.
- Full maintained Physics runtime and package suite: **1,646 passed, 38 skipped**, 3,075 dependency warnings, 1,506.17 seconds. Command: `I4H_DATA="$PWD/data" uv run pytest tests/runtime tests/packages -q`.
- Final Workflows CPU checks: **62 passed, 11 legacy-specific cases deselected**. Both repositories' pre-commit hooks pass.
- Additional manager-event and fixed/Aitken matrix extensions: **162 passed, 16 skipped**. The baseline manager reset sequence reproduced a 0.04-unit old-pose error for both the instrument and catheter. The repaired actual mixin sequence passes with ordinary, restored and untouched worlds. Installed composition execution and live Workflows checks are running/pending.
- Release pin and new `[v0.11]` draft PRs are authorized. Integration remains gated by the unchanged exact robot replay check. Upstream GA changes merged during qualification and are incorporated as baseline before publishing.

Evidence is retained under `.tmp_tests/numerical-review-01-07/`. CPU-only skips and the deliberately interrupted run do not establish CUDA or host acceptance.

## Live numerical Workflows results

On the schema-2 s0011 patient and numerical mounted-arm workflow, the eight-world
Aitken source run passed finite nonzero proxy loading, HDF5 checkpoint round trip,
configuration rejection, exact state/observation round trip, exact same-process
catheter/robot continuation, selected reset/restore and terminal ordering.

Fresh HDF5 replay preserved the catheter trajectory exactly (`0.0 m`) and initial
state/observations exactly. The unchanged robot bitwise gate failed: 8 → 1 worlds
showed `7.450580596923828e-09 rad` on `panda_joint3`, beginning in the first control
interval; world 4 → world 1 within eight worlds showed a maximum
`1.4901161193847656e-08 rad`. Unselected replay peers were byte-identical.
The required robot gate is **zero**, an exact reproducibility test convention;
these results are not counted as passes. Root cause is not yet established.
The integration/release gate remains open. Numerical tolerances were not changed.

The initial live qualification writer did not handle NumPy scalar episode fields.
The writer now converts each selected row through `np.asarray`; a scalar HDF5
regression passes, and the repaired live checkpoint write/read passes.
