# V9: independently deformable hidden anatomy

Implementation of [the approved plan](APPROVED_PLAN.md), proceeding through CMR 03 before CMR 08 and CMR 12. All V8 inputs and six existing cases are retained.

Current status: CMR03 passed geometry,300-step gravity,5/10/15 mm traction and release, native keyboard grasp, browser inspection and extracted-download launch checks. Its [inspection page and archive](http://10.80.37.73:8080/d01713c6ccafd6619306a5fa031bccaa/v9/cases/03/Inspect.html) are published. CMR08 is also qualified and published; CMR12 is under construction after passing the sequential gate. See [STATUS.md](STATUS.md).

Launch the qualified CMR03 case with `./v9/run.sh 03`. Rebuilding invalidates its qualification until the checks are repeated.

Rebuild and qualify cases with the sequential pipeline in the existing Astra generation environment and pinned standalone runtime:

```bash
export DISPLAY=:99
export V9_ARCHIVE_CHECK_ROOT=/path/to/isolated/v9-package-check
~/.venvs/astra/bin/python -u v9/src/pipeline.py 03 08 12
```

The archive check needs a separate base physics checkout named `v9-package-check`; it extracts each download and launches its bundled entry point. The pipeline rebuilds each case, records its source context, checks geometry and silhouettes, runs the corresponding unchanged V8.3 baseline and all V9 traction trials, exercises the native viewer, benchmarks production settings, checks the inspection page, and packages and publishes only accepted cases. It stops on failure. Use `pipeline.py 08 12` only when CMR03 already has valid acceptance and delivery records.

For development, `./v9/build.sh 03` runs reconstruction, meshing and export. `CMR_CASE=03` selects the case for individual helpers in `src/`. After changing an asset or physics source, write a new qualification context and repeat all affected checks. `finish.py --publish` handles the final benchmark, presentation, browser, archive and publication stages for an already qualified case. It does not rebuild geometry. The `web/build.py` publisher verifies delivery checksums before listing a case.

Generation reuses the V7.1 centreline definitions, V8 volumes and native solid boundaries, and copied V8.3 fixed surfaces with approved hidden floor channels. The 0.1 mm patch overrides every label, including background, inside its box; the outer volume stays at 0.6 mm. `LabelVolume` in `src/volume.py` reads this unified representation. Trees are solid unions of sampled centreline spheres. The V9 floor copy is carved around the trees, and the independent trees are separated from one another. Duct and artery channels have independent nodes and compliant attachments to the surrounding fat. Fat is regularized on a 0.1 mm grid; the gallbladder retains its original boundary. Local liver surface refinement supplies a transition to the original bulk surface.

`mesh.py` rebuilds all meshes by default. `--resume` is for a partial build with identical inputs only. Do not reuse meshes after changing routes or shared generation logic. Source hashes accompany each bundle. The standalone launcher binds the existing physics worktree through explicit package paths. `ASTRA_ROOT` can locate this source tree if scripts are copied into a physics checkout; `I4H_ROOT` selects the sibling i4h repositories.

The numerical qualification criteria are 300 gravity steps, finite state, zero inverted cells throughout the observed steps, active rest volume constraints, connector extension under 2 mm, and measurable (>0.05 mm) coupled response of ducts, arteries and fat to each prescribed 5/10/15 mm gallbladder traction, followed by positive recovery relative to a matched stationary hold and release control. Viewer grasp qualification is a separate required gate. Prescribed displacement is not an instrument grasp test. V8.3 comparison runs retain the original V8.3 settings, even when they fail these checks.

Hidden anatomy, physical scale, material stiffness, attachments and support are modelling assumptions. No patient-specific mechanical validation, lumens, cutting or dissection is claimed. Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0.

## Numerical safeguards

V9 explicitly opts into `positive_tets`, which repairs near-collapsed cells on movable nodes and backtracks local corrections to maintain a positive fraction of rest volume. Prescribed nodes remain fixed during local trials; infeasible inputs can trigger a diagnostic global fallback, which qualification rejects. This adds numerical stabilization. Qualification rejects any global fallback and limits the fraction of affected node events. Existing cases omit the system. An optional `pin_regions` loader field supplies liver-only soft hilar support alongside the original posterior support. Root springs represent omitted proximal connective tissue; these supports are modelling assumptions.

The native full suite is recommended for these opt-in engine extensions. The current focused checks cover loader compatibility, restricted supports, unequal variant capacities and adversarial positive-volume behavior in eager and captured CUDA modes.
