"""Carve hidden channels into a V9 copy of the fixed foreground fat.

The source V8.3 floor is untouched. Visible original faces retain their UV mapping;
new interior channel faces inherit the nearest source-fat texture coordinates.
"""
from common import *
import trimesh,manifold3d as mf

def carve():
    folder=OUT/'floor'
    original=read_surface(folder)
    original_uv=np.loadtxt(folder/'model.uvs')
    channels=[]
    for name in PARTS[3:]:
        raw=trimesh.load_mesh(WORK/(name+'-floor-channel.ply'))
        reduced=raw.simplify_quadric_decimation(face_count=80000)
        channels.append(reduced if reduced.is_volume else raw)
    mesh=trimesh.boolean.difference([original,*channels],engine='manifold')
    solid=mf.Manifold(mf.Mesh(np.asarray(mesh.vertices,dtype='f'),np.asarray(mesh.faces,dtype='I'))).simplify(.003)
    raw=solid.to_mesh();mesh=trimesh.Trimesh(raw.vert_properties[:,:3],raw.tri_verts)
    # Match the native loader's actual float32, micrometre-welded topology.
    world=(mesh.vertices*.001*AXES).astype('f')+SHIFT.astype('f')
    _,first,inv=np.unique(np.rint(world.astype('d')*1e6).astype('int64'),axis=0,return_index=True,return_inverse=True)
    mesh=trimesh.Trimesh(mesh.vertices[first],inv[mesh.faces],process=False)
    mesh.update_faces(mesh.nondegenerate_faces());mesh.update_faces(mesh.unique_faces());mesh.remove_unreferenced_vertices()
    assert mesh.is_volume and mesh.is_watertight
    near,dist,face=trimesh.proximity.closest_point(original,mesh.vertices)
    weights=trimesh.triangles.points_to_barycentric(original.triangles[face],near)
    uv=(original_uv[original.faces[face]]*weights[:,:,None]).sum(1)
    assert np.isfinite(uv).all()
    for key,a in [('vertices',mesh.vertices*.001*AXES),('tris',mesh.faces),('uvs',uv)]:
        np.savetxt(folder/('model.'+key),a,fmt='%d' if a.dtype.kind in 'iu' else '%.11g')
    # Repeat the native weld after serialization/translation, without needing CUDA.
    q=np.loadtxt(folder/'model.vertices',dtype='f')+SHIFT.astype('f')
    _,inv=np.unique(np.rint(q.astype('d')*1e6).astype('int64'),axis=0,return_inverse=True)
    checked=trimesh.Trimesh(q,inv[mesh.faces],process=False)
    assert checked.is_watertight and checked.is_winding_consistent
    return dict(source_sha256=sha(NUM/'data'/f'choly-astra-{CASE}-cavity/floor/model.vertices'),
                volume_removed_ml=float((original.volume-mesh.volume)/1000),triangles=len(mesh.faces),
                maximum_nearest_texture_extension_mm=float(dist.max()),fixed=True)
