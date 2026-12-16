"""Distributed proximal supports into the liver using the native connector format.

Three independent directions avoid the free rotation of a single long tether.
These springs represent omitted proximal connective tissue, not calibrated anatomy.
"""
from common import *

def build(meshes,info,filename='proximal-arterial-support.connector',support_center=None):
    a,b=meshes['arterial'],meshes['liver']
    z=np.load(WORK/'routes.npz')
    centers=[z['arterial__Common hepatic artery'][0,:3],z['arterial__Gastroduodenal artery'][-1,:3]]
    surface=np.unique(a.faces);centroids=b.triangles_center
    rows=[];anchors=[]
    for center in centers:
        ids=surface[np.linalg.norm(a.vertices[surface]-center,axis=1)<3.5]
        delta=centroids-center;dist=np.linalg.norm(delta,axis=1)
        allowed=(dist>3)&(dist<80)
        if support_center is not None:allowed&=(np.linalg.norm(b.triangles-support_center,axis=2)<24.).all(1)
        candidates=np.flatnonzero(allowed)
        assert len(candidates)>3
        directions=delta[candidates]/dist[candidates,None]
        first=int(np.argmin(dist[candidates]))
        second=int(np.argmax(np.linalg.norm(np.cross(directions,directions[first]),axis=1)))
        normal=np.cross(directions[first],directions[second])
        third=int(np.argmax(np.abs(directions@normal)))
        selected=candidates[[first,second,third]]
        singular=np.linalg.svd(delta[selected]/dist[selected,None],compute_uv=False)
        assert len(ids)>3 and singular.min()>.05
        for face in selected:
            tri=b.faces[face];point=centroids[face]
            gaps=np.linalg.norm(a.vertices[ids]-point,axis=1)
            rows.extend(np.c_[ids,gaps*.001,np.tile(tri,(len(ids),1)),np.full((len(ids),3),1/3)])
        anchors.append(dict(source_center_mm=center.tolist(),liver_points_mm=centroids[selected].tolist(),minimum_singular_value=float(singular.min()),source_particles=len(ids)))
    rows=np.asarray(rows)
    np.savetxt(OUT/filename,rows,fmt='%d %.11g %d %d %d %.11g %.11g %.11g')
    info[filename]=dict(particle='arterial',triangle='liver',count=len(rows),stiffness=.35,weight_ratio=1.,anchors=anchors,
        gap_mm=np.percentile(rows[:,1]*1000,[0,50,100]).tolist(),assumption='Three-direction supports represent omitted proximal connective tissue; corrections act on the artery to avoid concentrated reaction loads on a few liver triangles')
    return dict(path=filename,particle_part='arterial',triangle_part='liver',stiffness=.35,weight_ratio=1.)
