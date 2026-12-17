"""Regularize thin carved tissues on the same 0.1 mm reconstruction lattice."""
from common import *
import ctypes as ct
from scipy import ndimage as nd
from skimage.measure import marching_cubes
import trimesh
from reconstruct import balls

def carved(name):
    source=read_surface(ORGAN_SOURCE/name)
    h=.1;lo=np.floor(source.bounds[0])-2;hi=np.ceil(source.bounds[1])+2
    shape=tuple((np.ceil((hi-lo)/h).astype(int)+1).tolist())
    print('regularizing',name,shape,flush=True)
    triangles=np.ascontiguousarray((source.vertices[source.faces]-lo)/h,dtype='d')
    mask=np.zeros(shape,'B')
    lib=ct.CDLL(os.environ.get('ASTRA_SDF',str(ROOT/'v71/src/sdf.so')))
    lib.fill(len(triangles),ct.c_void_p(triangles.ctypes.data),*shape,ct.c_void_p(mask.ctypes.data))
    z=np.load(WORK/'routes.npz');routes={k:z[k] for k in z.files}
    if name=='gallbladder':routes={k:v for k,v in routes.items() if k.startswith('biliary__')}
    channel=balls(routes,lo,shape,h,.45 if name=='fat' else .25)
    mask[channel]=0
    del channel
    # Two binary openings prevent sub-resolution fat bridges between channels.
    thin_sheet = CASE == '07' and name == 'fat'
    mask=nd.binary_opening(mask,iterations=7 if thin_sheet else 4)
    mask=nd.gaussian_filter(mask.astype('f'),3.2 if thin_sheet else 2.)>.5
    mask=nd.binary_opening(mask,iterations=2)
    field=nd.gaussian_filter(mask.astype('f'),1.5 if thin_sheet else .65)
    v,f,*_=marching_cubes(field,.5,allow_degenerate=False)
    m=trimesh.Trimesh(lo+v*h,f)
    components=m.split(only_watertight=True)
    m=max(components,key=lambda s:s.volume);m.fix_normals()
    assert m.is_volume and m.body_count==1
    import pymeshlab as ml
    if thin_sheet:
        # Isotropic remeshing folds the narrow sheets on either side of
        # the channels in 07. Simplify directly on the voxel surface.
        import manifold3d as mf
        obj = mf.Manifold(mf.Mesh(np.asarray(m.vertices, 'f'), np.asarray(m.faces, 'I')))
        raw = obj.simplify(.06).to_mesh()
        reduced = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts)
        assert reduced.is_volume and reduced.euler_number == m.euler_number
        check = ml.MeshSet()
        check.add_mesh(ml.Mesh(np.asarray(reduced.vertices), np.asarray(reduced.faces)))
        check.compute_selection_by_self_intersections_per_face()
        assert check.current_mesh().selected_face_number() == 0
        return reduced
    ms=ml.MeshSet();ms.add_mesh(ml.Mesh(np.asarray(m.vertices),np.asarray(m.faces)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(m.area/(.45**2)*3),preservetopology=True,preservenormal=True)
    for edge in ([.6,.4] if name=='fat' else [.85]):
        ms.meshing_isotropic_explicit_remeshing(iterations=8,targetlen=ml.PureValue(edge),
            featuredeg=175.,checksurfdist=False)
    ms.compute_selection_by_self_intersections_per_face()
    assert ms.current_mesh().selected_face_number()==0, 'Self-intersecting reconstructed surface'
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(.005))
    ms.meshing_remove_null_faces();ms.meshing_remove_duplicate_faces();ms.meshing_remove_unreferenced_vertices()
    raw=ms.current_mesh();m=trimesh.Trimesh(raw.vertex_matrix(),raw.face_matrix())
    m.fix_normals();assert m.is_volume
    from adaptive_fat import coarsen
    m=coarsen(m,np.vstack(list(routes.values())))
    print('regularized' ,name,len(m.faces),'volume mL',m.volume/1000,flush=True)
    return m
