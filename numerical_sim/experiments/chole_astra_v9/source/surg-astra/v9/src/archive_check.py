"""Extract and launch the downloadable add-on against an isolated base checkout."""
from common import *
import subprocess,zipfile,sys
root=Path(sys.argv[1]).resolve()
assert root.name=='v9-package-check' and (root/'numerical_sim/physics/src').is_dir()
archive=HOME/f'CMR_{CASE}_V9.zip'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for name in z.namelist():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
    z.extractall(root)
python=I4H/'i4h-standalone-simulator/.venv/bin/python'
result=subprocess.run([str(python),str(root/f'run_cmr_{CASE}_v9.py'),'--render','noop','--input','noop','--steps','2'],cwd=root/'numerical_sim',text=True,capture_output=True)
(HOME/'archive-launch.log').write_text(result.stdout+result.stderr)
assert result.returncode==0,(HOME/'archive-launch.log').read_text()[-4000:]
save_json(HOME/'archive-check.json',dict(passed=True,archive_sha256=sha(archive),base_commit='22309b7',steps=2,renderer='noop',scope='Extracted download launched in isolated base checkout with its bundled source extensions; native Slang window verified separately'))
print('Archive launch passed',flush=True)
