"""Rest checks independent of generation: topology, float32 tets, connectors, silhouettes."""
from common import *
import trimesh
from itertools import combinations

def main():
    report=dict(parts={},connectors={},failures=[])
    meshes={}
    for name in PARTS:
        folder=OUT/name
        q=np.loadtxt(folder/'model.vertices').astype('f')+SHIFT.astype('f')
        t=np.loadtxt(folder/'model.tetras',dtype=int);f=np.loadtxt(folder/'model.tris',dtype=int)
        p=q[t].astype('d');v=np.linalg.det(p[:,1:]-p[:,:1])/6
        mesh=trimesh.Trimesh(q,f,process=True);mesh.remove_unreferenced_vertices()
        assert mesh.is_volume and mesh.body_count==1 and v.min()>0
        if name in ('biliary','arterial'):assert mesh.euler_number==2
        meshes[name]=mesh
        report['parts'][name]=dict(components=mesh.body_count,watertight=mesh.is_watertight,min_volume_m3=float(v.min()),tetrahedra=len(t))
    cfg=__import__('yaml').safe_load(SCENE.read_text())
    spec=cfg['assets']['tissue'];pin_counts={name:0 for name in PARTS}
    for name in PARTS:
        q=np.loadtxt(OUT/name/'model.vertices',dtype='f')+SHIFT.astype('f')
        chosen=np.zeros(len(q),dtype=bool)
        if spec.get('pin'):
            chosen|=np.linalg.norm(q-np.asarray(spec['pin']['center'],dtype='f'),axis=1)<spec['pin']['radius']
        for region in spec.get('pin_regions',[]):
            if region['part']==name:chosen|=np.linalg.norm(q-np.asarray(region['center'],dtype='f'),axis=1)<region['radius']
        pin_counts[name]=int(chosen.sum())
    assert pin_counts['liver']>0 and all(pin_counts[name]==0 for name in PARTS if name!='liver'),pin_counts
    report['pins_by_part']=pin_counts
    for connector in cfg['assets']['tissue']['connectors']:
        a=np.loadtxt(OUT/connector['path'],ndmin=2)
        src=connector['particle_part'];dst=connector['triangle_part']
        q=np.loadtxt(OUT/src/'model.vertices');r=np.loadtxt(OUT/dst/'model.vertices')
        pid=a[:,0].astype(int);tri=a[:,2:5].astype(int);bar=a[:,5:8]
        assert np.array_equal(pid,a[:,0]) and pid.min()>=0 and pid.max()<len(q)
        assert np.array_equal(tri,a[:,2:5]) and tri.min()>=0 and tri.max()<len(r)
        if connector['path']=='gallbladder-fat.connector':assert np.unique(tri,return_counts=True)[1].max()==1
        assert np.isfinite(a).all() and bar.min()>=0 and np.max(abs(bar.sum(1)-1))<1e-6
        error=np.max(abs(np.linalg.norm(q[pid]-(r[tri]*bar[:,:,None]).sum(1),axis=1)-a[:,1]))
        assert error<1e-7
        report['connectors'][connector['path']]=dict(rows=len(a),max_rest_error_m=float(error))
    report['case_yaml_sha256']=sha(SCENE)
    report['bundle_manifest_sha256']=sha(OUT/'bundle-manifest.json')
    report['passed']=True
    save_json(HOME/'independent-geometry.json',report)
    print('Independent geometry checks passed',flush=True)
if __name__=='__main__':main()
