"""Exercise the real standalone Slang window and keyboard grasp path on X11.

Positions the jaws at an exposed gallbladder surface, then injects X11 Space and
movement events. Captured grasp counts and coupled tissue displacements establish
what actually happened. The window remains a native standalone renderer.
"""
from common import *
import time,subprocess,functools
import warp as wp
from i4h_standalone.config import read_case,load_case
from i4h_standalone.render import make_renderer
from i4h_standalone.app.instruments import InstrumentDriver
import slangpy as spy


def main():
    spy.create_device=functools.partial(spy.create_device,enable_hot_reload=False)
    cfg=read_case(str(SCENE),data=NUM/'data')
    cfg['sim']['device']=os.environ.get('V9_VIEWER_DEVICE','cuda:0')
    sim=load_case(cfg);sim.prepare()
    scene=sim.scene;body=scene.body('tissue')
    control=next(s for s in sim.systems if type(s).__name__=='InstrumentControl')
    grasp=next(s for s in sim.systems if type(s).__name__=='VolumetricGrasp')
    # Keep actual case gravity and settled state for grasp qualification.
    for _ in range(300):sim.step()
    wp.synchronize()
    q=scene.field('q',body).numpy()[0];reference=q.copy()
    gb=body.parts['gallbladder'];ids=np.arange(gb.particle_start,gb.particle_start+gb.particle_count)
    # Choose a front-facing surface particle above the fundus, close to the source camera.
    folder=OUT/'gallbladder';faces=np.loadtxt(folder/'model.tris',dtype=int)
    surface=np.unique(faces)+gb.particle_start
    nearest=surface[np.argmax(q[surface,2])]
    target=q[nearest]
    actions=control.actions.numpy()
    # Place the open tool, then restore the qualified physical state.
    saved={name:scene.field(name,body).numpy().copy() for name in ('q','q_prev','qd')}
    speed=control.max_velocity.numpy().copy();control.max_velocity.fill_(.3)
    for _ in range(12):
        jaw=control.sphere_q.numpy()[0,:int(grasp.jaw_count.numpy()[0])].mean(0)
        if np.linalg.norm(target-jaw)<.00002:break
        actions[0,0,:3]+=target-jaw;actions[0,0,7]=0;control.actions.assign(actions)
        for __ in range(60):
            control.step_start(scene,sim.dt)
            if np.linalg.norm(control.root.numpy()[0,0]-actions[0,0,:3])<.000001:break
    placement_error=float(np.linalg.norm(control.sphere_q.numpy()[0,:int(grasp.jaw_count.numpy()[0])].mean(0)-target)*1000)
    for name,value in saved.items():scene.field(name,body).assign(value)
    control.max_velocity.assign(speed)
    print('Tool placement error mm',placement_error,flush=True)
    render_cfg=dict(cfg['render']);render_cfg.update(size=[960,540],window=True)
    renderer=make_renderer(render_cfg,sim)
    driver=InstrumentDriver(sim,control,cfg.get('inputs',{}),'keyboard',renderer)
    driver.hub.speed=.0125
    renderer.publish();renderer.draw()
    result=subprocess.run(['xdotool','search','--name','^i4h_physics'],capture_output=True,text=True,check=True)
    window=result.stdout.strip().splitlines()[-1]
    subprocess.run(['xdotool','windowfocus','--sync',window],check=True)
    maxheld=0;maxheldgb=0;before=None;peak=None;tool_before=None;tool_peak=None;inversions=0;fallbacks=0
    guard=next(s for s in sim.systems if type(s).__name__=='PositiveTets')
    t=body.tet.tets[0]
    def key(what,name):subprocess.run(['xdotool',what,'--window',window,name],check=True)
    try:
        for frame in range(150):
            if frame==10:key('keydown','space')
            if frame==40:
                before=scene.field('q',body).numpy()[0].copy();tool_before=control.root.numpy().copy();key('keydown','k')
            if frame==44:key('keyup','k')
            if frame==100:
                peak=scene.field('q',body).numpy()[0].copy();tool_peak=control.root.numpy().copy();key('keyup','space')
            driver.update(frame/60);sim.step();renderer.publish();renderer.draw()
            if frame%25==0:print('viewer frame',frame,'held',grasp.count.numpy().tolist(),flush=True)
            maxheld=max(maxheld,int(grasp.count.numpy().max()))
            held=grasp.particle.numpy()[grasp.active.numpy()!=0]
            maxheldgb=max(maxheldgb,int(((held>=gb.particle_start)&(held<gb.particle_start+gb.particle_count)).sum()))
            positions=scene.field('q',body).numpy()[0][t].astype('d')
            volume=np.einsum('ij,ij->i',np.cross(positions[:,1]-positions[:,0],positions[:,2]-positions[:,0]),positions[:,3]-positions[:,0])
            inversions=max(inversions,int((volume<=0).sum()));fallbacks+=int(guard.fallbacks.numpy().sum())
            if frame in (39,99,149):
                from PIL import Image
                frame_rgb=renderer.read_frame()
                if frame_rgb is not None:Image.fromarray(np.clip(frame_rgb[:,:,:3]*255,0,255).astype('B')).save(HOME/f'viewer-{frame}.png')
        released=int(grasp.count.numpy().max())
        motion={}
        if before is not None and peak is not None:
            for name,part in body.parts.items():
                sl=slice(part.particle_start,part.particle_start+part.particle_count)
                motion[name]=float(np.linalg.norm(peak[sl]-before[sl],axis=1).max()*1000)
        tool_motion=float(np.linalg.norm(tool_peak-tool_before,axis=-1).max()*1000)
        report=dict(placement_error_mm=placement_error,max_held_gallbladder_particles=maxheldgb,tool_motion_mm=tool_motion,max_inverted_tets=inversions,limiter_global_fallbacks=fallbacks,window='Slang standalone',keyboard_events='X11 Space close/release and K traction',max_held_particles=maxheld,
                    held_after_release=released,motion_mm=motion,passed=bool(maxheldgb>0 and released==0 and motion.get('gallbladder',0)>.5 and tool_motion>.5 and inversions==0 and fallbacks==0 and placement_error<.1),
                    case_yaml_sha256=sha(SCENE),bundle_manifest_sha256=sha(OUT/'bundle-manifest.json'))
        save_json(HOME/'viewer.json',report);print(json.dumps(report,indent=2),flush=True)
    finally:
        key('keyup','space');key('keyup','k');driver.close();renderer.close()
if __name__=='__main__':main()
