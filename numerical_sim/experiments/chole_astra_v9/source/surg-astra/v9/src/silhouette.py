"""Compare projected organ silhouettes from exported V8 and V9 surfaces."""
from common import *
import ctypes as ct,subprocess,trimesh

def mask(mesh,w=1672,h=941):
    library=WORK/'surface.so'
    if not library.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'v8/src/rest_layers.cpp'),'-o',str(library)],check=True)
    draw=ct.CDLL(str(library)).surface;draw.restype=None
    ptr=lambda a:ct.c_void_p(a.ctypes.data)
    q=np.ascontiguousarray(mesh.vertices-[0,0,-40],'f');f=np.ascontiguousarray(mesh.faces,'i')
    uv=np.zeros((len(q),2),'f');normal=np.ascontiguousarray(mesh.vertex_normals,'f')
    tex=np.full((2,2,3),255,'B');depth=np.full((h,w),1e4,'f');rgba=np.zeros((h,w,4),'f')
    draw(len(f),ptr(f),ptr(q),ptr(uv),ptr(normal),w,h,ct.c_float(h/2/np.tan(np.deg2rad(47/2))),ptr(tex),2,2,ptr(depth),ptr(rgba))
    return depth<1e4

def main():
    result={}
    for name in ['liver','gallbladder']:
        before=mask(read_surface(NUM/'data'/f'choly-astra-{CASE}'/name));after=mask(read_surface(OUT/name))
        iou=float((before&after).sum()/(before|after).sum())
        result[name]=dict(iou=iou,original_pixels=int(before.sum()),new_pixels=int(after.sum()),required_iou=.99)
    result['passed']=all(a['iou']>=a['required_iou'] for a in result.values())
    result['case_yaml_sha256']=sha(SCENE)
    result['bundle_manifest_sha256']=sha(OUT/'bundle-manifest.json')
    save_json(HOME/'silhouette.json',result)
    assert result['passed'],result
    print(result)
if __name__=='__main__':main()
