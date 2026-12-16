"""Coarsen only fat surface regions away from the vascular and biliary channels."""
import numpy as np
import trimesh
import pymeshlab as ml
from scipy.spatial import cKDTree

def coarsen(mesh,samples):
    d,idx=cKDTree(samples[:,:3]).query(mesh.vertices,k=8,workers=4)
    distance=(d-samples[idx,3]).min(1)
    ms=ml.MeshSet();ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices),np.asarray(mesh.faces),v_scalar_array=distance))
    ms.compute_selection_by_condition_per_vertex(condselect='q > 4')
    ms.compute_selection_transfer_vertex_to_face(inclusive=False)
    ms.meshing_isotropic_explicit_remeshing(iterations=6,selectedonly=True,targetlen=ml.PureValue(1.5),
        featuredeg=175.,checksurfdist=True,maxsurfdist=ml.PureValue(.05),smoothflag=False)
    ms.compute_selection_by_self_intersections_per_face()
    assert ms.current_mesh().selected_face_number()==0
    raw=ms.current_mesh();m=trimesh.Trimesh(raw.vertex_matrix(),raw.face_matrix())
    assert m.is_volume
    return m
