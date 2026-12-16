"""Time the unmodified production case, excluding loading, compilation and capture."""
from common import *
import warp as wp,time
from i4h_standalone.config import read_case,load_case
cfg=read_case(str(SCENE),data=NUM/'data')
sim=load_case(cfg);sim.prepare();sim.step();wp.synchronize();sim.reset()
times=[]
for i in range(300):
    wp.synchronize_device(sim.scene.device);start=time.perf_counter();sim.step();wp.synchronize_device(sim.scene.device)
    times.append((time.perf_counter()-start)*1000)
save_json(HOME/'benchmark.json',dict(steps=300,device=str(sim.scene.device),step_ms_p50_p95=np.percentile(times,[50,95]).tolist(),case_yaml_sha256=sha(SCENE),bundle_manifest_sha256=sha(OUT/'bundle-manifest.json'),scope='Production case without validation fixture; compilation/capture excluded; synchronized per frame'))
print(json.dumps(json.loads((HOME/'benchmark.json').read_text()),indent=2),flush=True)
