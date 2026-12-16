"""Bind qualification to the exact case, assets, solver and fixture sources."""
from common import *
from datetime import datetime,timezone

def fingerprint():
    files={}
    for package in ('physics','surgical','host'):
        for path in sorted((NUM/package/'src').rglob('*.py')):
            files['numerical_sim/'+str(path.relative_to(NUM))]=sha(path)
    for name in ('validate.py','validation_patch.py','viewer_check.py'):
        files['v9/src/'+name]=sha(ROOT/'v9/src'/name)
    return dict(files=files,case_yaml_sha256=sha(SCENE),bundle_manifest_sha256=sha(OUT/'bundle-manifest.json'))

def valid():
    path=HOME/'qualification-context.json'
    if not path.exists() or json.loads(path.read_text()).get('fingerprint')!=fingerprint():
        return False
    manifest=json.loads((OUT/'bundle-manifest.json').read_text())
    for name,expected in manifest.items():
        asset=OUT/name
        if not asset.resolve().is_relative_to(OUT.resolve()) or not asset.is_file() or sha(asset)!=expected:
            return False
    return True

if __name__=='__main__':
    if '--write' in sys.argv:
        save_json(HOME/'qualification-context.json',dict(captured_utc=datetime.now(timezone.utc).isoformat(),fingerprint=fingerprint()))
    else:
        assert valid(),'Qualification sources, case or assets changed; qualify the current files again'
        print('Qualification context matches current files',flush=True)
