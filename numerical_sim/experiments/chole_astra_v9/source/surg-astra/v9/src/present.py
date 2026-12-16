"""Offline selectable geometry, exact tet sections, label slices and solver recordings."""
from common import *
import base64,io,ctypes as ct,subprocess
import trimesh,yaml
from PIL import Image
from volume import LabelVolume
from qualification_context import valid as context_valid

COLORS=np.array([[12,21,30],[170,98,96],[234,178,89],[121,186,133],[212,190,112],[219,93,98]],dtype='B')
def pack(a,dtype='f'):return base64.b64encode(np.asarray(a,dtype=dtype).tobytes()).decode()
def main():
    data=dict(parts=[],links=[],slices=[],voxelRanges=[])
    geometry=json.loads((HOME/'geometry.json').read_text())
    meshes={}
    for name in PARTS:
        d=OUT/name;q=np.loadtxt(d/'model.vertices')*1000*AXES
        f=np.loadtxt(d/'model.tris',dtype='I');t=np.loadtxt(d/'model.tetras',dtype='I')
        meshes[name]=(q,f)
        data['parts'].append(dict(name=name,q=pack(q),f=pack(f,'I'),t=pack(t,'I')))
    for name in ('lining','floor'):
        m=read_surface(OUT/name)
        data['parts'].append(dict(name=name,q=pack(m.vertices),f=pack(m.faces,'I')))
    for name,link in geometry['connectors'].items():
        data['links'].append(dict(i=PARTS.index(link['particle']),j=PARTS.index(link['triangle']),rows=pack(np.loadtxt(OUT/name))))
    z=np.load(WORK/'routes.npz');points=np.vstack([z[k][:,:3] for k in z.files]);center=points.mean(0)
    data['center']=center.tolist();data['wide']=np.vstack([meshes[k][0] for k in PARTS[:3]]).mean(0).tolist()
    volume=LabelVolume(HOME);low=volume.local['origin_mm'];high=low+(np.array(volume.local['labels'].shape)-1)*.1
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        x=np.arange(low[other[0]],high[other[0]],.1);y=np.arange(low[other[1]],high[other[1]],.1)
        coords=np.stack(np.meshgrid(x,y,indexing='xy'),axis=-1)
        slices=[]
        for pos in np.linspace(low[axis],high[axis],41):
            pts=np.empty((len(y),len(x),3));pts[:,:,axis]=pos;pts[:,:,other]=coords
            image=COLORS[volume.sample(pts.reshape(-1,3)).reshape(len(y),len(x))]
            buffer=io.BytesIO();Image.fromarray(image).save(buffer,format='PNG')
            slices.append('data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode())
        data['slices'].append(slices);data['voxelRanges'].append([float(low[axis]),float(high[axis])])
    (HOME/'scene.js').write_text('const DATA='+json.dumps(data,separators=(',',':'))+';\n')
    status='Geometry exported. Runtime qualification is pending.'
    if (HOME/'runtime.json').exists():
        runtime=json.loads((HOME/'runtime.json').read_text())
        current=sha(OUT/'bundle-manifest.json')
        qualified=runtime['accepted'] and runtime.get('case_yaml_sha256')==sha(SCENE) and runtime.get('bundle_manifest_sha256')==current and context_valid()
        viewer=json.loads((HOME/'viewer.json').read_text()) if (HOME/'viewer.json').exists() else {}
        grasp=viewer.get('passed') and viewer.get('case_yaml_sha256')==sha(SCENE) and viewer.get('bundle_manifest_sha256')==current and context_valid()
        status=('Runtime numerical checks passed.' if qualified else 'Experimental: current runtime acceptance is incomplete or failed.')+' Standalone grasp: '+('passed.' if grasp else 'pending qualification.')
    (HOME/'Inspect.html').write_text((ROOT/'v9/src/view.html').read_text().replace('CASE',CASE).replace('STATUS',status))
    render_images(meshes,center)

def layers_for(meshes,eye,w=960,h=540):
    lib=WORK/'surface.so'
    if not lib.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'v8/src/rest_layers.cpp'),'-o',str(lib)],check=True)
    draw=ct.CDLL(str(lib)).surface;draw.restype=None
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    layers={}
    for name,(xyz,f) in meshes.items():
        root=OUT/name
        if name in ('lining','floor'):root=OUT/name
        uv=np.loadtxt(root/'model.uvs').astype('f')
        texpath=root/'projection.png'
        if name=='lining':texpath=OUT/'lining/cavity_diffuse.tga'
        tex=np.ascontiguousarray(Image.open(texpath).convert('RGB'))
        # Consistent outward normals computed on the current solver surface.
        mesh=trimesh.Trimesh(xyz,f,process=False)
        normals=np.ascontiguousarray(mesh.vertex_normals,'f')
        pos=np.ascontiguousarray(xyz-eye,'f');f=np.ascontiguousarray(f,'i');uv=np.ascontiguousarray(uv,'f')
        depth=np.full((h,w),1e4,'f');rgba=np.zeros((h,w,4),'f')
        draw(len(f),ptr(f),ptr(pos),ptr(uv),ptr(normals),w,h,ct.c_float(h/2/np.tan(np.deg2rad(47/2))),ptr(tex),tex.shape[1],tex.shape[0],ptr(depth),ptr(rgba))
        layers[name]=(depth,rgba[:,:,:3]*(.7+.3*np.sqrt(rgba[:,:,3]))[:,:,None])
    return layers

def composite(layers,opacity):
    names=list(layers);z=np.stack([layers[k][0] for k in names]);rgb=np.stack([layers[k][1] for k in names])
    order=np.argsort(-z,axis=0);h,w=z.shape[1:];out=np.full((h,w,3),[12,21,30],dtype='f');y,x=np.indices((h,w))
    for level in order:
        alpha=np.asarray([opacity.get(k,1) for k in names])[level]*(z[level,y,x]<1e4)
        out=out*(1-alpha[:,:,None])+rgb[level,y,x]*alpha[:,:,None]
    return np.clip(out+.5,0,255).astype('B')

def render_images(meshes,center):
    allmeshes=dict(meshes)
    for name in ('lining','floor'):
        m=read_surface(OUT/name)
        allmeshes[name]=(np.asarray(m.vertices),np.asarray(m.faces))
    layers=layers_for(allmeshes,np.array([0,0,-40]))
    for name,opacity in [('opaque',{}),('transparent',dict(fat=.22,floor=.22)),('anatomy',dict(fat=0,liver=.15,gallbladder=.2,lining=.25,floor=.2))]:
        Image.fromarray(composite(layers,opacity)).save(HOME/(name+'.jpg'),quality=92)
    # Existing V8.3 preview is the exact same fitted case and source camera.
    from shutil import copyfile
    src=ROOT/f'v8/cases/{CASE}/cavity/scope-full.jpg'
    copyfile(src,HOME/'v8-rest.jpg')

def films():
    import imageio_ffmpeg
    frames=np.load(HOME/'runtime-frames.npz');q=frames['q'];labels=frames['labels']
    rest={};offset=0
    order=list(json.loads((HOME/'runtime.json').read_text())['parts'])
    assert set(order)==set(PARTS)
    for name in order:
        folder=OUT/name
        points=np.loadtxt(folder/'model.vertices');f=np.loadtxt(folder/'model.tris',dtype='i')
        rest[name]=(slice(offset,offset+len(points)),f);offset+=len(points)
    for name,filterfn in [('gravity',lambda s:s.startswith('gravity')),('traction',lambda s:s.startswith(('traction-','release-')))]:
        dest=HOME/(name+'.mp4')
        indices=[i for i,s in enumerate(labels) if filterfn(str(s))]
        if not indices:continue
        writer=imageio_ffmpeg.write_frames(str(dest),(960,540),fps=6,quality=7,macro_block_size=2,output_params=['-movflags','+faststart'])
        writer.send(None)
        for i in indices:
            meshes={name:((q[i,span]-SHIFT)*1000*AXES,f) for name,(span,f) in rest.items()}
            layer=layers_for(meshes,np.array([0,0,-40]))
            rgb=composite(layer,dict(fat=.2))
            from PIL import ImageDraw
            im=Image.fromarray(rgb);ImageDraw.Draw(im).text((14,14),str(labels[i]),fill='white')
            writer.send(np.asarray(im))
        writer.close()
if __name__=='__main__':
    if '--films' in sys.argv:films()
    else:main()
