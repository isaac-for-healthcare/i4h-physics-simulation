"""Case qualification: isolated CUDA timings, gravity and displacement/release trials.

The controlled traction is a prescribed patch displacement, distinct from instrument
qualification. It uses the public live particle fields and leaves shared solvers intact.
Every step is checked for finite coordinates and signed volume; frames every ten steps
are retained for playback. A failing acceptance check is recorded and exits nonzero.
"""
from common import *
import argparse,time,gc
import warp as wp
from i4h_standalone.config import read_case, load_case


def signed(q,t):
    p=q[t].astype('d')
    return np.einsum('ij,ij->i',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0])/6

def run(path, baseline=False, settle=300, traction=True,device=None,limiter=False,amplitudes=(5,10,15),patch_offset_mm=20.,traction_direction=(-.6,.8,0.)):
    destination=HOME if Path(path).resolve() in (SCENE.resolve(),(BASE/f'chole_astra_{CASE}_1x_cavity.yaml').resolve()) else HOME/'experiments'/Path(path).stem
    if limiter:destination=HOME/'experiments'/(Path(path).stem+'-limiter')
    destination.mkdir(parents=True,exist_ok=True)
    cfg=read_case(str(path),data=NUM/'data')
    if device:cfg['sim']['device']=device
    if traction or limiter:
        from i4h_standalone.composition.registry import maps
        from i4h_host.composition import load_case as host_load
        loaders,systems=maps(cfg)
        if traction:
            from validation_patch import PrescribedPatch
            systems['prescribed_patch']=PrescribedPatch
            position=next((i for i,s in enumerate(cfg['systems']) if s['type']=='tet'),len(cfg['systems']))
            cfg['systems'].insert(position,dict(type='prescribed_patch',body='tissue'))
        if limiter and not any(s['type']=='positive_tets' for s in cfg['systems']):
            from positive_tets import PositiveTets
            systems['positive_tets']=PositiveTets
            cfg['systems'].append(dict(type='positive_tets',tet='tet'))
        sim=host_load(cfg,loaders=loaders,systems=systems)
    else:sim=load_case(cfg)
    sim.prepare()
    sc=sim.scene;b=sc.body('tissue')
    field=lambda n:sc.field(n,b)
    q0=field('q').numpy()[0].copy();t=b.tet.tets[0]
    rest=signed(q0,t)
    assert np.all(rest>0)
    parts={k:slice(p.particle_start,p.particle_start+p.particle_count) for k,p in b.parts.items()}
    c=b.connectors
    records=[];frames=[];labels=[];worst_inv=0;minratio=1.;maxstretch=0.
    guard=next((s for s in sim.systems if type(s).__name__=='PositiveTets'),None)
    limiter_peak=0;limiter_fallbacks=0
    link_names=[s['path'] for s in cfg['assets']['tissue']['connectors']]
    link_peak=np.zeros(len(link_names))
    def measure(stage,step,reference=q0):
        nonlocal worst_inv,minratio,maxstretch,limiter_peak,limiter_fallbacks
        if guard is not None:
            limiter_peak=max(limiter_peak,int(guard.limited_events.numpy().max()))
            limiter_fallbacks+=int(guard.fallbacks.numpy().sum())
        q=field('q').numpy()[0]
        finite=bool(np.isfinite(q).all())
        if not finite:raise ValueError('Nonfinite particle positions')
        ratio=signed(q,t)/rest
        inverted=int((ratio<=0).sum());worst_inv=max(worst_inv,inverted);minratio=min(minratio,float(ratio.min()))
        anchor=(q[c.tri[0]]*c.bar[0,:,:,None]).sum(1)
        gaps=np.linalg.norm(q[c.particle[0]]-anchor,axis=1)
        stretch=gaps-c.rest[0]
        maxstretch=max(maxstretch,float(stretch.max()*1000))
        for index in range(len(link_names)):
            link_peak[index]=max(link_peak[index],float(stretch[c.group==index].max()*1000))
        by_part={k:int(((ratio<=0)&(b.tet.part==i)).sum()) for i,k in enumerate(parts)}
        row=dict(stage=stage,step=step,volume_ratio_by_part={k:float((ratio[b.tet.part==i]*rest[b.tet.part==i]).sum()/rest[b.tet.part==i].sum()) for i,k in enumerate(parts)},inverted_by_part=by_part,inverted=inverted,min_volume_ratio=float(ratio.min()),max_connector_extension_mm=float(stretch.max()*1000),
                 displacement_mm={k:float(np.linalg.norm(q[s]-reference[s],axis=1).max()*1000) for k,s in parts.items()})
        if step%10==0:
            records.append(row);frames.append(q.copy());labels.append(stage+':'+str(step))
        return row
    # Compilation and capture are excluded from timings. Reset before measurements.
    sim.step();wp.synchronize_device(sc.device);sim.reset()
    times=[]
    for step in range(settle):
        wp.synchronize_device(sc.device);start=time.perf_counter();sim.step();wp.synchronize_device(sc.device)
        times.append((time.perf_counter()-start)*1000)
        measure('gravity',step)
        if step%50==0:print('gravity',step,records[-1],flush=True)
    settled=field('q').numpy()[0].copy()
    ending_speed=np.linalg.norm(field('qd').numpy()[0],axis=1)*1000
    result=dict(case=CASE,bundle_manifest_sha256=sha(OUT/'bundle-manifest.json') if not baseline and (OUT/'bundle-manifest.json').exists() else None,case_yaml_sha256=sha(Path(path)),validation_script_sha256=sha(Path(__file__)),baseline=baseline,gravity_steps=settle,device=str(sc.device),cuda_graph=sim.graph is not None,
        step_ms_p50_p95=np.percentile(times,[50,95]).tolist(),end_gravity_speed_mm_s_p50_p95_max=np.percentile(ending_speed,[50,95,100]).tolist(),parts={k:s.stop-s.start for k,s in parts.items()},trials=[])
    # Confirm volume cutoff on actual mass-weighted gradients at rest.
    im=field('inv_mass').numpy()[0];p=q0[t].astype('d')
    grad=np.stack([np.cross(p[:,1]-p[:,2],p[:,3]-p[:,2]),np.cross(p[:,2]-p[:,0],p[:,3]-p[:,0]),
                   np.cross(p[:,0]-p[:,1],p[:,3]-p[:,1]),np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])],axis=1)/6
    denom=(np.sum(grad*grad,axis=2)*im[t]).sum(1)
    epsilon=next(s for s in cfg['systems'] if s['type']=='tet')['volume_epsilon']
    result['volume_cutoff']=dict(epsilon=epsilon,rest_constraints_below_cutoff=int((denom<=epsilon).sum()),minimum_rest_denom=float(denom.min()))
    result['gravity_passed']=bool(settle==300 and worst_inv==0 and maxstretch<2. and limiter_fallbacks==0)
    if traction and not result['gravity_passed']:
        result['skipped_traction_reason']='Gravity qualification failed; iterate before traction'
    if traction and result['gravity_passed']:
        ramp_steps,hold_steps,release_steps=450,60,180
        forced_steps=ramp_steps+hold_steps
        result['traction_schedule']=dict(ramp_steps=ramp_steps,hold_steps=hold_steps,release_steps=release_steps,dt=sim.dt)
        gb=parts['gallbladder'];ids=np.arange(gb.start,gb.stop)
        # Infundibulum traction: load the gallbladder neck and cystic duct junction.
        routes=np.load(WORK/'routes.npz');neck=routes['biliary__Cystic duct'][0,:3]*AXES*.001+SHIFT
        distance=np.linalg.norm(q0[ids]-neck,axis=1)
        fundus=ids[distance.argmax()]
        direction=q0[fundus]-neck;direction/=np.linalg.norm(direction)
        hint=neck+direction*(patch_offset_mm*.001)
        surface=np.unique(np.loadtxt(OUT/'gallbladder/model.tris',dtype=int))+gb.start
        center=surface[np.linalg.norm(q0[surface]-hint,axis=1).argmin()]
        result['traction_patch_selection']=f'Gallbladder body, nearest surface to {patch_offset_mm:g} mm from cystic duct neck toward fundus'
        result['traction_patch_center_world_m']=q0[center].tolist()
        selected=ids[np.linalg.norm(q0[ids]-q0[center],axis=1)<.004]
        assert len(selected)>2
        result['traction_patch_particles']=len(selected)
        traction_direction=np.asarray(traction_direction,dtype='d');traction_direction/=np.linalg.norm(traction_direction)
        result['traction_direction_world']=traction_direction.tolist()
        # Match the zero-displacement hold and release schedule, including mass.
        patch=next(s for s in sim.systems if type(s).__name__=='PrescribedPatch')
        field('qd').zero_()
        weights=field('inv_mass').numpy();weights[0,selected]=0;field('inv_mass').assign(weights)
        mask=np.zeros(patch.mask.shape,dtype='i');mask[0,selected]=1;patch.mask.assign(mask)
        patch.targets.assign(settled[None])
        control=[]
        for step in range(forced_steps+release_steps):
            if step==forced_steps:
                patch.mask.zero_();weights[0]=im;field('inv_mass').assign(weights)
            sim.step();control.append(field('q').numpy()[0].copy());measure('control',step,settled)
            if step%100==0:print('control',step,'inversions',worst_inv,'max extension mm',maxstretch,flush=True)
        result['control_passed']=bool(worst_inv==0 and maxstretch<2. and limiter_fallbacks==0)
        if not result['control_passed']:
            result['skipped_traction_reason']='Matched stationary hold/release control failed; iterate before traction'
        for amplitude in (amplitudes if result['control_passed'] else ()):
            # Restore exactly the measured settled physical state between trials.
            for name in ('q','q_prev'):field(name).assign(settled[None])
            field('qd').zero_()
            weights=field('inv_mass').numpy();weights[0,selected]=0;field('inv_mass').assign(weights)
            mask=np.zeros(patch.mask.shape,dtype='i');mask[0,selected]=1;patch.mask.assign(mask)
            targets=settled[None].copy()
            peak=None
            for step in range(forced_steps):
                targets[0,selected]=settled[selected]+traction_direction*(amplitude*.001*min(1,(step+1)/ramp_steps))
                patch.targets.assign(targets);sim.step()
                peak=measure(f'traction-{amplitude}',step,settled)
                if step%100==0:print('traction',amplitude,step,'inversions',worst_inv,'max extension mm',maxstretch,flush=True)
            peak_q=field('q').numpy()[0].copy()
            peak['deformation_rms_mm']={}
            for name,span in parts.items():
                a=control[forced_steps-1][span].astype('d');bq=peak_q[span].astype('d')
                a-=a.mean(0);bq-=bq.mean(0)
                u,_,vt=np.linalg.svd(a.T@bq)
                rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
                peak['deformation_rms_mm'][name]=float(np.sqrt(np.mean(np.sum((a@rotation-bq)**2,axis=1)))*1000)
            peak['traction_response_mm']={k:float(np.linalg.norm(peak_q[span]-control[forced_steps-1][span],axis=1).max()*1000) for k,span in parts.items()}
            patch.mask.zero_()
            weights[0]=im;field('inv_mass').assign(weights)
            for step in range(release_steps):
                sim.step();release=measure(f'release-{amplitude}',step,settled)
                if step%100==0:print('release',amplitude,step,'inversions',worst_inv,'max extension mm',maxstretch,flush=True)
            end=field('q').numpy()[0]
            patch_peak=np.linalg.norm(peak_q[selected]-control[forced_steps-1][selected],axis=1).mean()*1000
            patch_end=np.linalg.norm(end[selected]-control[forced_steps+release_steps-1][selected],axis=1).mean()*1000
            result['trials'].append(dict(amplitude_mm=amplitude,peak=peak,release=release,patch_target_error_mm=float(np.linalg.norm(peak_q[selected]-targets[0,selected],axis=1).max()*1000),
                patch_peak_mm=float(patch_peak),patch_residual_mm=float(patch_end),recovery_fraction=float(1-patch_end/max(patch_peak,1e-9))))
            print('trial completed',json.dumps(result['trials'][-1]),flush=True)
            if maxstretch>=2. or worst_inv or limiter_fallbacks or result['trials'][-1]['patch_target_error_mm']>=.05 or result['trials'][-1]['recovery_fraction']<=0 or min(peak['deformation_rms_mm'][n] for n in ('biliary','arterial','fat'))<=.02:
                result['remaining_trials_skipped_reason']='Prior traction phase failed a numerical or nonrigid coupling criterion'
                break
    limiter_fraction=limiter_peak/(b.count*sim.substeps*(sim.iterations+1))
    result['peak_connector_extension_by_group_mm']=dict(zip(link_names,link_peak.tolist()))
    result['numerical_limiter']=dict(enabled=guard is not None,peak_limited_node_events=limiter_peak,peak_limited_fraction_per_sweep=limiter_fraction,fallbacks=limiter_fallbacks)
    result.update(max_inverted_tets=worst_inv,minimum_volume_ratio=minratio,max_connector_extension_mm=maxstretch,
                  finite=True,interactive_grasp='pending standalone viewer qualification')
    result['acceptance_criteria']=dict(gravity_steps=300,maximum_inverted_tets=0,all_rest_volume_constraints_active=True,minimum_coupled_response_mm=.05,maximum_connector_extension_mm=2.,positive_recovery=True,minimum_nonrigid_deformation_rms_mm=.02,limiter_global_fallbacks=0,maximum_limited_node_fraction_per_sweep=.01)
    result['accepted']=bool((guard is None or (limiter_fallbacks==0 and limiter_fraction<.01)) and settle==300 and worst_inv==0 and maxstretch<2. and (baseline or traction)  and (baseline or (len(result['trials'])==3 and result['volume_cutoff']['rest_constraints_below_cutoff']==0 and
        all(trial['peak']['traction_response_mm']['biliary']>.05 and trial['peak']['traction_response_mm']['arterial']>.05 and trial['peak']['traction_response_mm']['fat']>.05 and min(trial['peak']['deformation_rms_mm'][n] for n in ('biliary','arterial','fat'))>.02 and trial['recovery_fraction']>0 and trial['patch_target_error_mm']<.05 for trial in result['trials']))))
    label='baseline' if baseline else 'runtime'
    save_json(destination/(label+'.json'),result)
    np.savez_compressed(destination/(label+'-frames.npz'),q=np.asarray(frames,dtype='f'),labels=labels)
    save_json(destination/(label+'-metrics.json'),records)
    print(json.dumps(result,indent=2),flush=True)
    del sim;gc.collect();wp.synchronize()
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--limiter',action='store_true');parser.add_argument('--amplitudes',default='5,10,15');parser.add_argument('--patch-offset-mm',type=float,default=20.);parser.add_argument('--direction',default='-.6,.8,0');parser.add_argument('--device');parser.add_argument('--case');parser.add_argument('--baseline',action='store_true');parser.add_argument('--gravity-only',action='store_true');parser.add_argument('--steps',type=int,default=300)
    args=parser.parse_args()
    path=BASE/f'chole_astra_{CASE}_1x_cavity.yaml' if args.baseline else SCENE
    if args.case:path=Path(args.case)
    amplitudes=tuple(map(int,args.amplitudes.split(',')))
    assert amplitudes and set(amplitudes)<={5,10,15} and len(set(amplitudes))==len(amplitudes)
    direction=tuple(map(float,args.direction.split(',')))
    assert len(direction)==3 and np.isfinite(direction).all() and np.linalg.norm(direction)>0 and 0<args.patch_offset_mm<60
    result=run(path,args.baseline,args.steps,not args.baseline and not args.gravity_only,args.device,args.limiter,amplitudes,args.patch_offset_mm,direction)
    raise SystemExit(0 if result['accepted'] else 1)
