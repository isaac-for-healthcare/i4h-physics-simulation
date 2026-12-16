"""Compatibility smoke checks for the six unchanged V8 scenes and assets."""
from common import *
import subprocess,gc,warp as wp
from i4h_standalone.config import read_case,load_case
root=NUM.parent
paths=[]
for case in ('03','08','12'):
    paths += [f'numerical_sim/data/choly-astra-{case}',f'numerical_sim/data/choly-astra-{case}-cavity']
    paths += [f'numerical_sim/surgical/src/i4h_surgical/cases/chole_astra_{case}_1x_{variant}.yaml' for variant in ('deformation','cavity')]
changed=subprocess.check_output(['git','status','--porcelain','--',*paths],cwd=root,text=True)
assert not changed,changed
rows=[]
for case in ('03','08','12'):
    for variant in ('deformation','cavity'):
        path=BASE/f'chole_astra_{case}_1x_{variant}.yaml'
        cfg=read_case(str(path),data=NUM/'data');cfg['sim']['device']=os.environ.get('V9_REGRESSION_DEVICE','cuda:0')
        assert all(s['type']!='positive_tets' for s in cfg['systems'])
        assert 'pin_regions' not in cfg['assets']['tissue']
        sim=load_case(cfg);sim.prepare()
        for _ in range(5):sim.step()
        wp.synchronize()
        q=sim.scene.field('q',sim.scene.body('tissue')).numpy()
        assert np.isfinite(q).all()
        rows.append(dict(case=case,variant=variant,steps=5,finite=True,yaml_sha256=sha(path),new_features_enabled=False))
        print(rows[-1],flush=True)
        del sim;gc.collect()
save_json(ROOT/'v9/regression.json',dict(passed=True,original_files_unchanged=True,checks=rows,note='Five-step finite-state compatibility smoke check; does not establish long-term V8 stability'))
