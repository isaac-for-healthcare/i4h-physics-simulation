# History and audit records

This page collects historical acceptance records, retained failures and the disposition of the former
`docs/` directory. None of it verifies the current source. For maintained guides see the
[documentation index](DOCUMENTATION.md).

## Historical reports and audit tools

Tracked checkpoint reports, plans, inventories, retired patches and qualification
records are available unchanged at baseline `44c62f1ae44241cb034f3ef194558c04c47a1572`. There is no local history archive.
Ignored raw evidence in `.tmp_tests/` and local artifacts is separate from those
tracked reports; Git cannot recover evidence that was never committed. Historical
acceptance does not establish current numerical, rendering, device or policy readiness.

Recover a tracked report from the repository root:

```bash
git show 44c62f1ae44241cb034f3ef194558c04c47a1572:numerical_sim/docs/stage-c44.md > /tmp/stage-c44.md
```

The Stage C source-inventory generator and checker are retired. Historical
examples are records of their checkpoint and are not current runnable instructions.
To investigate an old inventory, recover the checker, generator, inventory and
source together from the matching historical revision.

Do not regenerate old inventories or hashes to make them match current source.
Historical qualification JSONs and certificate/reference hashes are retained in
Git at the same baseline. Current checks belong to the patch being reviewed.

| Historical record | Disposition |
| --- | --- |
| [qualification/c30-core.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/c30-core.json) | Git history only |
| [qualification/c30-main.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/c30-main.json) | Git history only |
| [qualification/c30-lab30.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/c30-lab30.json) | Git history only |
| [qualification/approved-references.sha256](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/approved-references.sha256) | Git history only |
| [qualification/c43-certificate.sha256](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/c43-certificate.sha256) | Git history only |
| [qualification/c44-certificate.sha256](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/c44-certificate.sha256) | Git history only |

## Original file dispositions

The table accounts for every file in the former documentation directory. Maintained
guides and required data moved; architecture and migration were consolidated above.
The remaining reports, inventories and patches are retained only in Git.

| Original | Disposition |
| --- | --- |
| [docs/asset-manifest.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/asset-manifest.json) | Relocated to [data/asset-manifest.json](data/asset-manifest.json) |
| [docs/catheter-parity.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/catheter-parity.md) | Removed; the decision is summarized in the component contracts (section 4) |
| [docs/component-contracts.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/component-contracts.md) | Relocated to [physics/component-contracts.md](physics/component-contracts.md) |
| [docs/current-stack-assessment-20261116.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/current-stack-assessment-20261116.md) | Git history only |
| [docs/dlv-010-29.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/dlv-010-29.md) | Git history only |
| [docs/internal-pr21-pr23-migration.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/internal-pr21-pr23-migration.md) | Git history only |
| [docs/liver-consolidation-results.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/liver-consolidation-results.md) | Results summarized in [liver example](examples/liver_grasp/README.md); report in Git |
| [docs/liver-grasp-contract.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/liver-grasp-contract.md) | Relocated to [surgical/liver-grasp-contract.md](surgical/liver-grasp-contract.md) |
| [docs/liver-grasp-results.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/liver-grasp-results.md) | Results summarized in [liver example](examples/liver_grasp/README.md); report in Git |
| [docs/liver-grasp-workflows-integration-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/liver-grasp-workflows-integration-plan.md) | Git history only |
| [docs/liver-policy-results.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/liver-policy-results.md) | Results summarized in [liver example](examples/liver_grasp/README.md); report in Git |
| [docs/newton18-lab30-cloner.patch](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/newton18-lab30-cloner.patch) | Relocated to [isaaclab/patches/newton18-lab30-cloner.patch](isaaclab/patches/newton18-lab30-cloner.patch) |
| [docs/newton18-lab30.patch](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/newton18-lab30.patch) | Git history only |
| [docs/newton18-qualification.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/newton18-qualification.md) | Git history only |
| [docs/package-migration.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/package-migration.md) | Consolidated in this index |
| [docs/performance.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/performance.md) | Relocated to [validation/performance/sofa-scaling](validation/performance/sofa-scaling/REPORT.md) |
| [docs/pr12-coupling-qualification.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/pr12-coupling-qualification.md) | Git history only |
| [docs/reach-target-example.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/reach-target-example.md) | Relocated to [isaaclab/reach-target-example.md](isaaclab/reach-target-example.md) |
| [docs/stage-b-b1-followup.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-b1-followup.md) | Git history only |
| [docs/stage-b-exclusive-timing.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-exclusive-timing.md) | Git history only |
| [docs/stage-b-host.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-host.md) | Git history only |
| [docs/stage-b-parity-investigation.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-parity-investigation.md) | Git history only |
| [docs/stage-b-refresh-audit.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-refresh-audit.md) | Git history only |
| [docs/stage-b-v3.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-v3.md) | Git history only |
| [docs/stage-b.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b.md) | Git history only |
| [docs/stage-c-closure.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-closure.md) | Rules extracted into [component contracts](physics/component-contracts.md); report in Git |
| [docs/stage-c-field-contracts.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-field-contracts.md) | Git history only |
| [docs/stage-c-inventory-c1-accepted.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-inventory-c1-accepted.json) | Git history only |
| [docs/stage-c-inventory.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-inventory.json) | Git history only |
| [docs/stage-c-scratch-audit.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-scratch-audit.md) | Git history only |
| [docs/stage-c.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c.md) | Git history only |
| [docs/stage-c21-closure.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c21-closure.md) | Git history only |
| [docs/stage-c21-followup.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c21-followup.md) | Git history only |
| [docs/stage-c22.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c22.md) | Git history only |
| [docs/stage-c23.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c23.md) | Git history only |
| [docs/stage-c24.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c24.md) | Git history only |
| [docs/stage-c25.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c25.md) | Git history only |
| [docs/stage-c3-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c3-plan.md) | Git history only |
| [docs/stage-c30.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c30.md) | Git history only |
| [docs/stage-c31.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c31.md) | Git history only |
| [docs/stage-c32.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c32.md) | Git history only |
| [docs/stage-c33.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c33.md) | Git history only |
| [docs/stage-c4-inventory.json](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c4-inventory.json) | Git history only |
| [docs/stage-c4-inventory.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c4-inventory.md) | Git history only |
| [docs/stage-c4-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c4-plan.md) | Git history only |
| [docs/stage-c40.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c40.md) | Git history only |
| [docs/stage-c41-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c41-plan.md) | Git history only |
| [docs/stage-c41.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c41.md) | Git history only |
| [docs/stage-c42-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c42-plan.md) | Git history only |
| [docs/stage-c42.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c42.md) | Git history only |
| [docs/stage-c43-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c43-plan.md) | Git history only |
| [docs/stage-c43.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c43.md) | Git history only |
| [docs/stage-c44-plan.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c44-plan.md) | Git history only |
| [docs/stage-c44.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c44.md) | Git history only |
| [docs/standalone-split-validation.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/standalone-split-validation.md) | Git history only |
| [docs/standalone-split.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/standalone-split.md) | Consolidated in this index |
| [docs/versius-consolidation-results.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/versius-consolidation-results.md) | Results summarized in [Versius example](examples/versius/README.md); report in Git |
| [docs/versius.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/versius.md) | Relocated to [isaaclab/versius.md](isaaclab/versius.md) |
| [docs/warp117-hashgrid-capture.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/warp117-hashgrid-capture.md) | Git history only |
| [docs/warp117-hashgrid-capture.patch](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/warp117-hashgrid-capture.patch) | Git history only |
| [docs/xr.md](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/xr.md) | Git history only |

## Stage C acceptance and verification limits

Stage C was accepted on 2026-11-16 under the rule allowing only `aorta_shell`
catheter-impulse reference failures. The final frozen campaign passed 35/36
reference groups and 17/18 chole trials (each group at least 2/3).
That acceptance is historical; it does not verify today's source or fix the deferred
defects listed in [component contracts](physics/component-contracts.md#deferred-beyond-stage-c). The ownership and continuation rules remain the maintained contract.
See the [closure report](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c-closure.md) and
[final checkpoint](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c44.md) for exact stack and endpoints.

## Retained failures

None of these was attributed; the user declined attribution work for the first.

| Failure | Where seen | Evidence |
| --- | --- | --- |
| `aorta_shell` catheter impulse above three times its noise floor | Zero to two of six groups per campaign (none in C4.0 and C4.2; two in C4.1 and C4.3; Lab 3.0 eager in C4.4) | exact endpoints for C3.1 to C4.4 in the C4.4 certificate |
| Chole trial failures within the 2-of-3 rule | One to four of 18 trials per campaign; four in C4.3, with eight products not seen before or since | each certificate's `failures` list |
| Clipping count intermittent (`test_tracker_and_clip`) | Earlier campaigns; did not recur in C4.2 to C4.4 | [C3.0](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c30.md) through [C4.1](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c41.md) |
| `two_worlds` fluid count intermittent | Earlier campaigns; did not recur in C4.2 to C4.4 | same |
| `test_chole_batched_matches_single` over its 0.2 limit | Once in the C4.3 development selection; single trials over the limit in C4.0 and C4.1 | [C4.3](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-c43.md) |

Raw certificates and approved references are in git-ignored `.tmp_tests`, separate from tracked reports. Historical hash lists are retained only in [Git](https://github.com/isaac-for-healthcare/i4h-physics-simulation/tree/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/); those hashes do not publish the raw evidence.

## Historical Isaac Lab stacks

The historical Stage C stack used Newton
`7f0c13af6e4dd75253709c31dc65c0edcaf22b44` (1.9.0.dev0), Warp 1.17.0,
MuJoCo/MuJoCo-Warp 3.17.0, Lab main `4cfdfcfa52d7cb64eb83ab293b2fcfc92452aaf1`,
and patched Lab 3.0 `e53cd288727a5ca3dae7187d1d415b4d32b67e11`; the exact pins are in
[historical qualification records](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/qualification/).
These records describe prior acceptance, not current verification.

The historical patched 3.0 stack additionally needed the explicit
[cloner compatibility delta](isaaclab/patches/newton18-lab30-cloner.patch): Newton uses public
`surface_label` / `volume_label` and their corresponding private particle starts.
The supplied checkout remains unchanged; qualification uses an isolated worktree
based on e53cd288 with that patch. See [adapter evidence](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b-host.md)
and [Stage B status](https://github.com/isaac-for-healthcare/i4h-physics-simulation/blob/44c62f1ae44241cb034f3ef194558c04c47a1572/numerical_sim/docs/stage-b.md) for historical checks and retained gates.
