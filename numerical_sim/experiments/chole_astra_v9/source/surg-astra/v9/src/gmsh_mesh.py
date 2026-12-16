"""Adaptive interior tetrahedralization of an existing closed triangular boundary."""
import gmsh
import numpy as np

def tetrahedralize(m, samples, fine, coarse):
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal',1)
        gmsh.option.setNumber('General.NumThreads',4)
        gmsh.model.add('tissue')
        tag=gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2,tag,np.arange(1,len(m.vertices)+1),np.asarray(m.vertices).ravel())
        gmsh.model.mesh.addElementsByType(tag,2,np.arange(1,len(m.faces)+1),(np.asarray(m.faces)+1).ravel())
        loop=gmsh.model.geo.addSurfaceLoop([tag])
        gmsh.model.geo.addVolume([loop])
        sites=[]
        for p in samples[::8,:3]:sites.append(gmsh.model.geo.addPoint(*p))
        gmsh.model.geo.synchronize()
        field=gmsh.model.mesh.field
        d=field.add('Distance');field.setNumbers(d,'PointsList',sites)
        t=field.add('Threshold');field.setNumber(t,'InField',d)
        for k,v in [('SizeMin',fine),('SizeMax',coarse),('DistMin',5),('DistMax',22)]:field.setNumber(t,k,v)
        field.setAsBackgroundMesh(t)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0)
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints',0)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',0)
        gmsh.option.setNumber('Mesh.Algorithm3D',1)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize('Netgen')
        tags,xyz,_=gmsh.model.mesh.getNodes()
        types,etags,elems=gmsh.model.mesh.getElements(3)
        assert len(types)==1 and types[0]==4
        q=np.asarray(xyz).reshape(-1,3)
        t=np.asarray(elems[0]).reshape(-1,4)
        order=np.argsort(tags);sorted_tags=np.asarray(tags)[order]
        t=order[np.searchsorted(sorted_tags,t)]
        used,inv=np.unique(t,return_inverse=True);q=q[used];t=inv.reshape(-1,4)
        six=np.linalg.det(q[t[:,1:]]-q[t[:,:1]])
        neg=six<0;t[neg,0],t[neg,1]=t[neg,1].copy(),t[neg,0].copy()
        return q,t.astype('i')
    finally:gmsh.finalize()
