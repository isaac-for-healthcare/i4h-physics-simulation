"""Package an already-qualified canonical case; never rebuild its physics assets."""
from common import *
import subprocess

def main():
    assert not VARIANT,'Finish canonical cases only'
    python=os.environ.get('ASTRA_PYTHON',str(Path.home()/'.venvs/astra/bin/python'))
    env=dict(os.environ,CMR_CASE=CASE,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(args):subprocess.run(args,cwd=ROOT,env=env,check=True)
    run([python,'v9/src/qualification_context.py'])
    run([python,'v9/src/report.py'])
    assert json.loads((HOME/'acceptance.json').read_text())['passed'],'Qualification incomplete'
    run(['bash','v9/runtime.sh','-u','v9/src/benchmark.py'])
    run([python,'v9/src/report.py'])
    run([python,'v9/src/present.py'])
    run([python,'v9/src/present.py','--films'])
    run([python,'v9/src/browser_check.py'])
    run([python,'v9/src/package.py'])
    if os.environ.get('V9_ARCHIVE_CHECK_ROOT'):
        run([python,'v9/src/archive_check.py',os.environ['V9_ARCHIVE_CHECK_ROOT']])
    archive=json.loads((HOME/'archive.json').read_text())
    archive_check=json.loads((HOME/'archive-check.json').read_text()) if (HOME/'archive-check.json').exists() else {}
    browser=json.loads((HOME/'browser.json').read_text())
    ready=bool(archive_check.get('passed') and archive_check.get('archive_sha256')==archive['sha256'] and browser.get('passed') and browser.get('inspect_sha256')==sha(HOME/'Inspect.html') and browser.get('scene_sha256')==sha(HOME/'scene.js'))
    names=['Inspect.html','scene.js','opaque.jpg','transparent.jpg','anatomy.jpg','v8-rest.jpg','gravity.mp4','traction.mp4','viewer-39.png','viewer-99.png','viewer-149.png','REPORT.md','geometry.json','runtime.json','viewer.json','benchmark.json','browser.json','archive.json','archive-check.json',archive['filename']]
    save_json(HOME/'delivery.json',dict(case=CASE,passed=ready,files={name:sha(HOME/name) for name in names if (HOME/name).exists()}))
    if '--publish' in sys.argv:
        assert ready,'Browser and extracted-archive checks are required before publication'
        run([python,'web/build.py'])
if __name__=='__main__':main()
