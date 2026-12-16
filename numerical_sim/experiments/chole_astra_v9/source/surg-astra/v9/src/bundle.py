"""Export five independently deformable solids with explicit mechanical interfaces."""
from common import *
os.environ['CMR_CASE']=CASE
import trimesh, yaml
from PIL import Image
import projection
from mesh import EDGES

def write(folder,key,a):
    np.savetxt(folder/('model.'+key),a,fmt='%d' if a.dtype.kind in 'iu' else '%.11g')

def connect(source,target,tag,limit,meshes,info,near=None,region_radius=None,stiffness=.05):
    a,b=meshes[source],meshes[target]
    ids=np.unique(a.faces)
    if near is not None:
        near=np.atleast_2d(near)
        from scipy.spatial import cKDTree
        ids=ids[cKDTree(near).query(a.vertices[ids])[0]<region_radius]
    pts,gaps,faces=trimesh.proximity.closest_point(b,a.vertices[ids])
    keep=(gaps>.015)&(gaps<limit)
    ids,pts,gaps,faces=ids[keep],pts[keep],gaps[keep],faces[keep]
    # Keep attachment density comparable across refinement levels.
    _,selected=np.unique(np.floor(a.vertices[ids]/.8).astype(int),axis=0,return_index=True)
    ids,pts,gaps,faces=ids[selected],pts[selected],gaps[selected],faces[selected]
    if tag=='gallbladder-fat':
        # Native connectors sum corrections. Avoid concentrating multiple
        # grasp-driven springs onto the same refined fat vertex.
        used=np.zeros(len(b.vertices),dtype=bool);chosen=[]
        for index in np.argsort(gaps,kind='stable'):
            triangle=b.faces[faces[index]]
            if not used[triangle].any():
                chosen.append(index);used[triangle]=True
        ids,pts,gaps,faces=ids[chosen],pts[chosen],gaps[chosen],faces[chosen]
    if len(ids)<3:raise ValueError(f'{tag}: only {len(ids)} attachments')
    triangles=b.faces[faces]
    weights=trimesh.triangles.points_to_barycentric(b.vertices[triangles],pts)
    assert np.isfinite(weights).all() and weights.min()>-1e-5
    weights=np.clip(weights,0,1);weights/=weights.sum(1,keepdims=True)
    rows=np.c_[ids,gaps*.001,triangles,weights]
    path=tag+'.connector'
    np.savetxt(OUT/path,rows,fmt='%d %.11g %d %d %d %.11g %.11g %.11g')
    info[path]=dict(particle=source,triangle=target,count=len(ids),gap_mm=np.percentile(gaps,[0,50,100]).tolist(),stiffness=stiffness,target_vertex_degree_max=int(np.unique(triangles,return_counts=True)[1].max()))
    return dict(path=path,particle_part=source,triangle_part=target,stiffness=stiffness,weight_ratio=.5 if tag=='gallbladder-fat' else .99 if target=='liver' else .95 if target=='gallbladder' else .8)

def main():
    cfg=yaml.safe_load((BASE/f'chole_astra_{CASE}_1x_cavity.yaml').read_text())
    delta=SHIFT-OLD_SHIFT
    for asset in cfg['assets'].values():
        if 'translation' in asset:asset['translation']=(np.asarray(asset['translation'])+delta).tolist()
    tissue=cfg['assets']['tissue'];tissue['path']='${DATA}/'+BUNDLE_NAME
    tissue['radius']=.00003  # 0.03 mm; smaller than the 0.3 mm tree channels.
    tissue['pin']['center']=(np.asarray(tissue['pin']['center'])+delta).tolist()
    cfg['render']['camera']['position']=(np.asarray(cfg['render']['camera']['position'])+delta).tolist()
    for instrument in cfg.get('instruments',{}).values():
        instrument['initial']['position']=(np.asarray(instrument['initial']['position'])+delta).tolist()
        if 'trocar' in instrument:instrument['trocar']=(np.asarray(instrument['trocar'])+delta).tolist()
    for system in cfg['systems']:
        if system['type']=='bounds':
            for key in ('lower','upper'):system[key]=(np.asarray(system[key])+delta).tolist()
    for device in cfg.get('inputs',{}).values():
        settings=device.get('settings',{})
        if 'position_offset' in settings:settings['position_offset']=(np.asarray(settings['position_offset'])+delta).tolist()
    tissue['parts'].update(biliary=dict(spring=1.,volume=1.),arterial=dict(spring=1.,volume=1.))
    # Each V9 bundle carries its own fixed surrounding surfaces and textures.
    import shutil
    for slot,name in [('cavity','lining'),('fat_floor','floor')]:
        shutil.copytree(NUM/'data'/f'choly-astra-{CASE}-cavity'/name,OUT/name,dirs_exist_ok=True)
        asset=cfg['assets'][slot]
        asset['path']='${DATA}/'+BUNDLE_NAME+'/'+name
        for key,value in asset.get('visual',{}).items():
            source=NUM/'data'/value.removeprefix('${DATA}/')
            destination=OUT/name/source.name
            if source.resolve()!=destination.resolve():shutil.copyfile(source,destination)
            asset['visual'][key]=asset['path']+'/'+source.name
    stats=dict(parts={},connectors={},clearance_mm={},source_hashes={},model_origin_mm=FRAME_MM.tolist(),world_translation_m=SHIFT.tolist())
    meshes={}
    for name in PARTS:
        z=np.load(WORK/(name+'.npz'));q,t,tri,e=[z[k] for k in ('q','t','tri','e')]
        m=meshes[name]=trimesh.Trimesh(q,tri,process=False)
        folder=OUT/name;folder.mkdir(exist_ok=True)
        world=(q*.001*AXES).astype('f')+SHIFT.astype('f')
        six=np.linalg.det(world[t[:,1:]].astype('d')-world[t[:,:1]].astype('d'))
        assert six.min()>0, name
        assert m.is_volume
        if name in PARTS[:3]:uv,_=projection.bake(name,q,folder)
        else:
            # Hidden anatomy uses a projected UV map with a solid procedural base.
            xy=projection.pixels(q,1672,941)
            uv=(xy-xy.min(0)+2)/(np.ptp(xy,axis=0)+4);uv[:,1]=1-uv[:,1]
            color=(193,164,89) if name=='biliary' else (158,46,51)
            Image.new('RGB',(64,64),color).save(folder/'projection.png')
        for k,a in [('vertices',q*.001*AXES),('tetras',t),('tris',tri),('edges',e),('uvs',uv)]:write(folder,k,a)
        pid,inv=np.unique(tri,return_inverse=True)
        for k,a in [('render.particles',pid),('render.tris',inv.reshape(-1,3)),('render.uvs',uv[pid])]:write(folder,k,a)
        tissue['parts'][name]['visual']=dict(diffuse=tissue['path']+'/'+name+'/projection.png')
        lengths=np.linalg.norm(q[t[:,EDGES[:,0]]]-q[t[:,EDGES[:,1]]],axis=2)
        stats['parts'][name]=dict(particles=len(q),tetrahedra=len(t),watertight=m.is_watertight,
            volume_ml=float(six.sum()/6*1e6),min_volume_mm3=float(six.min()/6*1e9),
            edge_mm_percentiles=np.percentile(lengths,[0,5,50,95,100]).tolist())
        stats['source_hashes'][name]=sha(WORK/(name+'.npz'))
    for a,b in combinations(PARTS,2):
        cm=trimesh.collision.CollisionManager();cm.add_object(a,meshes[a])
        gap=float(cm.min_distance_single(meshes[b]));intersects=bool(cm.in_collision_single(meshes[b]))
        # Check containment as well as crossing surfaces.
        contained=meshes[a].contains(meshes[b].vertices[meshes[b].faces[0,:1]])[0] or meshes[b].contains(meshes[a].vertices[meshes[a].faces[0,:1]])[0]
        stats['clearance_mm'][a+'-'+b]=gap
        save_json(HOME/'geometry-partial.json',stats)
        assert gap>.025 and not intersects and not contained,(a,b,gap,intersects,contained)
    from floor_channels import carve
    stats['fixed_floor_channels']=carve()
    stats['static_clearance_mm']={}
    for obstacle in ('lining','floor'):
        fixed=read_surface(OUT/obstacle)
        manager=trimesh.collision.CollisionManager();manager.add_object(obstacle,fixed)
        for name,mesh in meshes.items():
            gap=float(manager.min_distance_single(mesh))
            stats['static_clearance_mm'][obstacle+'-'+name]=gap
            assert gap>.30 and not manager.in_collision_single(mesh),(obstacle,name,gap)
            # All anatomy is inside the enclosing lining and outside the solid floor.
            inside=fixed.contains(mesh.vertices[np.unique(mesh.faces)[::200]])
            assert bool(inside.all()) if obstacle=='lining' else not bool(inside.any())
    z=np.load(WORK/'routes.npz')
    def ends(prefix,names):return np.array([z[prefix+'__'+n][-1,:3] for n in names])
    hint=ends('biliary',['Hepatic branch A','Hepatic branch B']).mean(0)
    point,_,face=trimesh.proximity.closest_point(meshes['liver'],hint[None])
    support_center=point[0]-meshes['liver'].face_normals[face[0]]*5.
    tissue['pin_regions']=[dict(part='liver',center=(support_center*AXES*.001+SHIFT).tolist(),radius=.025)]
    support_count=int((np.linalg.norm(meshes['liver'].vertices-support_center,axis=1)<25).sum())
    assert support_count>0
    stats['support']=dict(posterior=tissue['pin'],hilar_center_model_mm=support_center.tolist(),hilar_radius_mm=25.,hilar_liver_particles=support_count,other_parts_pinned=0)
    conn=[]
    def add(*args,**kw):conn.append(connect(*args,meshes=meshes,info=stats['connectors'],**kw))
    add('fat','liver','fat-liver',3.8,stiffness=.5)
    add('gallbladder','fat','gallbladder-fat',1.35,stiffness=.8)
    add('biliary','gallbladder','neck',1.4,near=z['biliary__Cystic duct'][:1,:3],region_radius=5,stiffness=.15)
    add('biliary','liver','hepatic-duct-roots',8,near=ends('biliary',['Hepatic branch A','Hepatic branch B']),region_radius=4,stiffness=.12)
    add('arterial','liver','hepatic-artery-roots',10,near=ends('arterial',['Right hepatic artery','Left hepatic artery']),region_radius=4,stiffness=.2 if CASE=='08' else .12)
    from root_support import build as proximal_support
    conn.append(proximal_support(meshes,stats['connectors'],support_center=support_center))
    add('arterial','gallbladder','cystic-terminals',1.4,near=ends('arterial',['Superficial branch','Deep branch']),region_radius=4,stiffness=.4)
    add('biliary','fat','duct-fat',1.3,stiffness=.2)
    add('arterial','fat','artery-fat',1.3,stiffness=.35)
    tissue['connectors']=conn
    tissue['parts']['fat']['volume']=1.
    tissue['parts']['fat']['spring']=.5
    tissue['parts']['gallbladder']['volume']=.8
    for system in cfg['systems']:
        if system['type']=='tet':system.update(iterations=5,volume_epsilon=1e-22)
        if system['type']=='static_contact':system.update(parts=PARTS,margin=.00002,search=.00025,stiffness=.1,max_correction=.000012)
        if system['type']=='attachments':system['stiffness']=.02
        if system['type']=='instrument_control':system['max_velocity']=.0015
        if system['type']=='particles':system.update(damping=.9,damping_at_finalize=True,max_velocity=.003)
    cfg['systems'].append(dict(type='positive_tets',tet='tet',particles='particles',fraction=.05,backtracks=64,repair_iterations=32))
    cfg['render']['size']=[1280,720]
    staged_yaml=f'# V9 CMR {CASE}: synthetic solid biliary and layout-A arterial trees. Metres.\n'+yaml.safe_dump(cfg,sort_keys=False)
    (OUT/'case.yaml').write_text(staged_yaml)
    from importlib.metadata import version
    versions={name:version(name) for name in ['numpy','scipy','trimesh','pymeshlab','gmsh','scikit-image','manifold3d']}
    source_files=['common.py','reconstruct.py','mesh.py','gmsh_mesh.py','voxel_solid.py','adaptive_fat.py','root_support.py','floor_channels.py','bundle.py']
    provenance=dict(case=CASE,layout='A',versions=versions,
        generation_source_sha256={name:sha(ROOT/'v9/src'/name) for name in source_files},
        coordinate_system='Assets: original model camera millimetres converted to metres; world origin near hilum',
        model_origin_mm=FRAME_MM.tolist(),world_translation_m=SHIFT.tolist(),
        arterial_surface_regularization_mm=.005,arterial_regularization_seed=1000+int(CASE))
    save_json(OUT/'generation-provenance.json',provenance)
    stats['model_files_sha256']={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='bundle-manifest.json'}
    save_json(OUT/'bundle-manifest.json',stats['model_files_sha256'])
    save_json(HOME/'geometry.json',stats)
    print(json.dumps(stats['parts'],indent=2),flush=True)
def publish():
    import subprocess,uuid,shutil
    stage=OUT.parent/('.'+BUNDLE_NAME+'.staging-'+uuid.uuid4().hex)
    environment=dict(os.environ,V9_STAGE_PATH=str(stage))
    try:
        subprocess.run([sys.executable,__file__,'--staged'],env=environment,check=True)
        yaml_text=(stage/'case.yaml').read_text()
        previous=None
        previous=OUT.parent/('.'+BUNDLE_NAME+'.previous-'+uuid.uuid4().hex)
        if OUT.exists():OUT.rename(previous)
        stage.rename(OUT)
        SCENE.write_text(yaml_text)
        (HOME/SCENE.name).write_text(yaml_text)
        save_json(HOME/'acceptance.json',dict(case=CASE,passed=False,reason='New bundle requires runtime and viewer qualification'))
    except BaseException:
        # A rejected build remains inspectable; it never replaces the live bundle.
        raise

if __name__=='__main__':
    from itertools import combinations
    if '--staged' in sys.argv:main()
    else:publish()
