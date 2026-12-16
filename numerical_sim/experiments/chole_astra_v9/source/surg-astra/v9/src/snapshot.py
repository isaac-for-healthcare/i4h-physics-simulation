"""Publish a reproducible, case-scoped source snapshot into the physics worktree.

Run after qualification; original Astra inputs are copied, never modified.
"""
from common import *
import shutil

def main():
    destination=NUM/'experiments/chole_astra_v9'
    project=destination/'source/surg-astra'
    inputs=[]
    inputs += list((ROOT/'v9/src').glob('*.py')) + [ROOT/'v9/src/view.html']
    inputs += [ROOT/'v9'/name for name in ('README.md','STATUS.md','APPROVED_PLAN.md','requirements.txt','build.sh','run.sh','runtime.sh')]
    if (ROOT/'v9/RESULTS.md').exists():inputs.append(ROOT/'v9/RESULTS.md')
    inputs += [ROOT/name for name in ('v71/src/layout.py','v71/src/sdf.cpp','v71/CREDIT.md','v8/src/physics_path.py','v8/src/projection.py','v8/src/labels.py','v8/src/rest_layers.cpp')]
    for case in ('03','08','12'):
        for name in (f'v7_cases/work/{case}/model.json',f'v7_cases/work/{case}/source.png',f'v4/assets/{case}_regions.png',f'v8/cases/{case}/cavity/scope-full.jpg'):
            inputs.append(ROOT/name)
        inputs.append(ROOT/('v8/labels.npz' if case=='08' else f'v8/cases/{case}/labels.npz'))
    excluded={'_repair_report.py','probe_guard.py','probe_first_fallback.py','probe_finalize.py'}
    hashes={}
    for source in inputs:
        if source.name in excluded:continue
        target=project/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);hashes[str(source.relative_to(ROOT))]=sha(source)
    (project/'v71/models').mkdir(parents=True,exist_ok=True)
    (project/'v71/models/.gitkeep').write_text('')
    locator=project/'v8/src/physics_path.py'
    override="\nif os.environ.get('I4H_NUM'):\n    NUM = Path(os.environ['I4H_NUM']).resolve()\n    PHYSICS = NUM.parent\n"
    locator.write_text(locator.read_text().replace('\nif __name__ == "__main__":',override+'\nif __name__ == "__main__":',1))
    for case in ('03','08','12'):
        casehome=ROOT/f'v9/cases/{case}'
        delivery=casehome/'delivery.json'
        if not delivery.exists() or not json.loads(delivery.read_text()).get('passed'):continue
        for name in ('REPORT.md','acceptance.json','delivery.json','archive.json','archive-check.json','geometry.json','independent-geometry.json','silhouette.json','runtime.json','baseline.json','viewer.json','benchmark.json','browser.json','reconstruction.json','qualification-context.json'):
            source=casehome/name
            if source.exists():
                target=destination/'reports'/case/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        derived=['labels.npz','labels-local.npz','work/routes.npz','Inspect.html','scene.js','opaque.jpg','transparent.jpg','anatomy.jpg','v8-rest.jpg','gravity.mp4','traction.mp4','viewer-39.png','viewer-99.png','viewer-149.png',f'chole_astra_{case}_1x_anatomy.yaml','INSTALL.md']
        derived += ['REPORT.md','acceptance.json','geometry.json','independent-geometry.json','silhouette.json','runtime.json','runtime-metrics.json','baseline.json','viewer.json','benchmark.json','browser.json','reconstruction.json','qualification-context.json','archive-check.json']
        for name in derived:
            source=casehome/name
            if source.exists():
                target=project/f'v9/cases/{case}'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for name in ('regression.json','patch-check.json','native-tests.log','final-checks.json'):
        if (ROOT/'v9'/name).exists():shutil.copy2(ROOT/'v9'/name,destination/name)
    save_json(destination/'source-manifest.json',dict(source_sha256=hashes,locator_adaptation='Copied physics_path.py additionally accepts I4H_NUM; source anatomy files are unchanged'))
    (destination/'rebuild.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export I4H_NUM="${I4H_NUM:-$(cd -- "$here/../.." && pwd)}"
exec bash "$here/source/surg-astra/v9/build.sh" "${1:-03}"
''')
    (destination/'README.md').write_text('''# CMR V9 anatomy experiment

This pipeline builds separate tet bundles with independently deformable solid biliary and layout-A arterial trees. Accepted cases are listed in the per-case reports. Existing six V8 scenes are retained. Case-specific reports and acceptance evidence are in `reports/`. Read their status before use.

The source snapshot includes the synthetic centreline definitions, original case metadata, source images, region masks, coarse label inputs, generator, inspection page and validation scripts. Reconstruct one case with `ASTRA_PYTHON=/path/to/astra/python bash rebuild.sh 03`. Install `source/surg-astra/v9/requirements.txt` in a separate generation environment. C++17 and the system libraries required by Gmsh/PyMeshLab are needed. Compile `source/surg-astra/v71/src/sdf.cpp` to `sdf.so` with `g++ -O3 -shared -fPIC source/surg-astra/v71/src/sdf.cpp -o source/surg-astra/v71/src/sdf.so` before meshing. Output is the existing checkout's `numerical_sim/data` and a new anatomy YAML; V8 assets remain inputs.

`source-manifest.json` records the copied input hashes. The copied locator adds an explicit I4H_NUM override for this repository layout. Runtime scripts additionally expect I4H_ROOT to contain the physics and standalone simulator checkouts. Use each downloadable case's launcher with the standalone Python environment for a direct launch from an installed physics checkout.

The optional `positive_tets` system repairs near-collapsed cells and backtracks local updates. Qualification rejects global fallbacks. The optional tet_bundle `pin_regions` list restricts additional soft supports to a named part. V9 supports the liver; all four other tissues deform without direct pins. Three-direction proximal arterial springs apply corrections to the artery to avoid concentrated liver loads. These choices are synthetic support assumptions, not calibrated biomechanics.

The focused native tests cover compatibility, restricted supports, unequal variant capacities, eager and captured CUDA, environment isolation and masked reset. The full native suite is recommended for these opt-in engine additions and has not run automatically.

Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0. Full source attribution is in `source/surg-astra/v71/CREDIT.md`.
''')
    print(destination,flush=True)
if __name__=='__main__':main()
