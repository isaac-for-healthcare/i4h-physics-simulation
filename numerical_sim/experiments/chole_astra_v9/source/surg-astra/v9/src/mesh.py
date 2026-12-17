"""Carve independent interfaces and adapt Gmsh sizing to the hidden trees."""
from common import *
import trimesh, pymeshlab as ml
from scipy.spatial import cKDTree
from itertools import combinations

FACES=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
EDGES=np.array(list(combinations(range(4),2)))
def topology(t):
    faces=t[:,FACES].reshape(-1,3)
    _,first,count=np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    assert count.max()<=2
    return faces[first[count==1]],np.unique(np.sort(t[:,EDGES].reshape(-1,2),axis=1),axis=0)

def routes():
    z=np.load(WORK/'routes.npz');return np.vstack([z[k] for k in z.files])

def distance(points, samples):
    dist,idx=cKDTree(samples[:,:3]).query(points,k=8,workers=4)
    return (dist-samples[idx,3]).min(1)

def remesh(m, edge):
    # Keep topology: unconstrained quadric collapse can open these thin trees.
    ms=ml.MeshSet();ms.add_mesh(ml.Mesh(np.asarray(m.vertices),np.asarray(m.faces)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max(1000,int(m.area/edge**2*3)),
        preservetopology=True,preservenormal=True)
    ms.meshing_isotropic_explicit_remeshing(iterations=8,targetlen=ml.PureValue(edge),
        featuredeg=175.,checksurfdist=False)
    p=ms.current_mesh();m=trimesh.Trimesh(p.vertex_matrix(),p.face_matrix())
    trimesh.smoothing.filter_taubin(m,lamb=.45,nu=.46,iterations=3)
    m.fix_normals();assert m.is_volume and m.body_count==1
    return m


def clean_interface(m,name,samples):
    # Boolean intersections create tiny triangles; simplify inside a manifold first.
    if name in ('fat','gallbladder'):
        import manifold3d as mf
        solid=mf.Manifold(mf.Mesh(np.asarray(m.vertices,dtype='f'),np.asarray(m.faces,dtype='I'))).simplify(.035)
        solid=solid.refine_to_length(.65 if name=='fat' else .9)
        raw=solid.to_mesh()
        result=trimesh.Trimesh(raw.vert_properties[:,:3],raw.tri_verts)
        assert result.is_volume
        return result
    # Remesh the liver only in the local region.
    ms=ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(m.vertices),np.asarray(m.faces),v_scalar_array=distance(m.vertices,samples)))
    if name!='fat':
        ms.compute_selection_by_condition_per_vertex(condselect='q < 7')
        ms.compute_selection_transfer_vertex_to_face(inclusive=True)
    ms.meshing_isotropic_explicit_remeshing(iterations=8,selectedonly=name!='fat',
        targetlen=ml.PureValue({'liver':.85,'fat':.65,'gallbladder':.85}[name]),
        featuredeg=175.,checksurfdist=True,maxsurfdist=ml.PureValue(.08))
    p=ms.current_mesh();result=trimesh.Trimesh(p.vertex_matrix(),p.face_matrix())
    result.fix_normals()
    assert result.is_volume and result.body_count==1
    return result

def main():
    samples=routes(); stats={}
    channels=[]
    for n in PARTS[3:]:
        raw=trimesh.load_mesh(WORK/(n+'-channel.ply'))
        reduced=raw.simplify_quadric_decimation(face_count=80000)
        channels.append(reduced if reduced.is_volume else raw)
    selected=PARTS if '--parts' not in sys.argv else sys.argv[sys.argv.index('--parts')+1].split(',')
    assert set(selected)<=set(PARTS)
    for name in selected:
        dest=WORK/(name+'.npz')
        if '--resume' in sys.argv and dest.exists():
            print('reusing',name,flush=True);continue
        print('meshing',name,flush=True)
        if name in PARTS[:3]:
            m=read_surface(ORGAN_SOURCE/name)
            original_volume=m.volume
            if name=='fat':
                from voxel_solid import carved
                m=carved(name)
            elif name=='gallbladder':
                # Retessellation preserves every original planar face exactly.
                import manifold3d as mf
                solid=mf.Manifold(mf.Mesh(np.asarray(m.vertices,dtype='f'),np.asarray(m.faces,dtype='I'))).refine_to_length(.9)
                raw=solid.to_mesh();m=trimesh.Trimesh(raw.vert_properties[:,:3],raw.tri_verts)
            else:
                m=trimesh.boolean.difference([m,*channels],engine='manifold')
                if m.body_count>1:m=max(m.split(only_watertight=True),key=lambda x:x.volume)
                m.fix_normals()
                m=clean_interface(m,name,samples)
            print('carved mL',(original_volume-m.volume)/1000,flush=True)
        else:
            edge=.6 if name=='biliary' else .30
            m=remesh(trimesh.load_mesh(WORK/(name+'-raw.ply')),edge)
        assert m.is_volume and m.body_count==1
        if name=='arterial':
            # Sub-voxel regularization removes nearly coplanar PLC degeneracies.
            rng=np.random.default_rng(1000+int(CASE))
            m.vertices+=m.vertex_normals*rng.uniform(-.005,.005,(len(m.vertices),1))
            assert m.is_volume
        m.export(WORK/(name+'-boundary.ply'))
        if FRAME_CASE:
            # The low-resolution builder welds these surfaces before meshing.
            continue
        from gmsh_mesh import tetrahedralize
        fine={'liver':1.5,'fat':.65,'gallbladder':.9,'biliary':.6,'arterial':.3}[name]
        coarse={'liver':8.,'fat':1.85,'gallbladder':2.35,'biliary':.8,'arterial':.5}[name]
        q,t=tetrahedralize(m,samples,fine,coarse)
        t=t.astype('i');tri,e=topology(t)
        six=np.linalg.det(q[t[:,1:]]-q[t[:,:1]])
        assert six.min()>0
        final=trimesh.Trimesh(q,tri,process=False)
        check=final.copy();check.remove_unreferenced_vertices()
        assert check.is_volume and check.body_count==1
        np.savez_compressed(dest,q=q,t=t,tri=tri,e=e)
        print(name,len(q),len(t),'minimum mm3',six.min()/6,flush=True)
if __name__=='__main__':main()
