"""A standalone i4h add-on archive, preserving every V8 case and common asset."""
from common import *
from qualification_context import valid as context_valid
import zipfile

def main():
    scene=HOME/SCENE.name
    assert scene.exists()
    assert json.loads((HOME/'acceptance.json').read_text())['passed'], 'Package only accepted cases'
    assert context_valid(), 'Sources or assets changed after qualification'
    install=f'''# CMR {CASE} V9 anatomy add-on

Extract this archive at the physics repository root. Existing V8 cases are untouched.
Common i4h grasper, environment and texture assets must already be installed.
This archive includes the opt-in positive-volume system and the tet_bundle loader
extension for part-restricted soft supports. The launcher binds those source files;
use the standalone simulator’s existing Python environment.

From the standalone simulator checkout, using its pinned environment:

```bash
/path/to/i4h-standalone-simulator/.venv/bin/python /path/to/i4h-physics-simulation/run_cmr_{CASE}_v9.py --render slang --input keyboard
```

Space closes the jaw; I/K move forward/back, J/L left/right and U/O down/up.
G toggles gravity, Backspace resets and Home restores the camera.

Read REPORT.md before interpreting this experimental reconstruction. Units are metres;
hidden anatomy, scale and mechanics are assumptions. No lumens, cutting or dissection.
'''
    install+='\nValidated against physics base 22309b7 plus the included opt-in extensions, and standalone simulator 1262e08.\n'
    (HOME/'INSTALL.md').write_text(install)
    launcher=HOME/f'run_cmr_{CASE}_v9.py'
    launcher.write_text("""# Run with the installed i4h standalone simulator Python environment.
from pathlib import Path
import os, sys, functools
root=Path(__file__).resolve().parent/'numerical_sim'
for package in ('physics','surgical','endoluminal','assessment','host'):
    sys.path.insert(0,str(root/package/'src'))
os.environ['I4H_DATA']=str(root/'data')
from i4h_physics.systems import SYSTEMS
from i4h_physics.systems.mechanics.positive_tets import PositiveTets
SYSTEMS.setdefault('positive_tets',PositiveTets)
import slangpy as spy
spy.create_device=functools.partial(spy.create_device,enable_hot_reload=False)
from i4h_standalone.app.cli import main
sys.argv.insert(1,str(root/'surgical/src/i4h_surgical/cases/"""+SCENE.name+"""'))
raise SystemExit(main())
""")
    dest=HOME/f'CMR_{CASE}_V9.zip'
    with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        archive.write(launcher,launcher.name)
        archive.write(ROOT/'v71/CREDIT.md','CREDIT.md')
        archive.write(NUM.parent/'LICENSE','LICENSE')
        archive.write(NUM.parent/'NOTICE','NOTICE')
        for file in ('physics/src/i4h_physics/systems/mechanics/positive_tets.py','surgical/src/i4h_surgical/loaders/tet_bundle.py'):
            archive.write(NUM/file,'numerical_sim/'+file)
        archive.write(scene,'numerical_sim/surgical/src/i4h_surgical/cases/'+scene.name)
        for file in sorted(OUT.rglob('*')):
            if file.is_file():archive.write(file,'numerical_sim/data/'+str(file.relative_to(OUT.parent)))
        for name in ['labels.npz','labels-local.npz']:
            archive.write(HOME/name,'reconstruction/'+name)
        archive.write(WORK/'routes.npz','reconstruction/routes.npz')
        for name in ['INSTALL.md','REPORT.md','geometry.json','reconstruction.json','runtime.json','baseline.json','viewer.json','acceptance.json','independent-geometry.json','silhouette.json','benchmark.json','browser.json','qualification-context.json','runtime-metrics.json','gravity.mp4','traction.mp4','viewer-39.png','viewer-99.png','viewer-149.png']:
            file=HOME/name
            if file.exists():archive.write(file,name)
    with zipfile.ZipFile(dest.with_suffix('.part')) as archive:
        assert archive.testzip() is None
    dest.with_suffix('.part').replace(dest)
    save_json(HOME/'archive.json',dict(filename=dest.name,sha256=sha(dest),bytes=dest.stat().st_size))
    print(dest,flush=True)
if __name__=='__main__':main()
