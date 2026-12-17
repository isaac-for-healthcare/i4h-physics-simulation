"""Sample V7.1 layout A as connected solid unions on a 0.1 mm local grid.

This is synthetic hidden anatomy, not scan-derived anatomy. Sphere sampling retains
centreline radii. Small wall-clearance corrections retain the original branch layout.
Fixed foreground fat receives hidden channels in a V9 copy. Local labels override the
retained V8 0.6 mm grid; zero is a real override in carved channels.
"""
from common import *
import trimesh
from scipy import ndimage as nd
from scipy.spatial.distance import cdist
from skimage.measure import marching_cubes
sys.path.insert(0,str(ROOT/'v71/src'))
from layout import Case

def balls(routes, origin, shape, spacing, extra=0):
    mask=np.zeros(shape, dtype=bool)
    for line in routes.values():
        for row in line:
            p,r=row[:3],row[3]+extra
            low=np.maximum(0,np.floor((p-r-origin)/spacing).astype(int))
            high=np.minimum(shape,np.ceil((p+r-origin)/spacing).astype(int)+1)
            if np.any(high<=low):continue
            region=tuple(slice(a,b) for a,b in zip(low,high))
            x,y,z=np.ix_(*[origin[i]+np.arange(a,b)*spacing-p[i] for i,(a,b) in enumerate(zip(low,high))])
            mask[region] |= x*x+y*y+z*z<=r*r
    return mask

def surface(mask,origin,h):
    v,f,*_=marching_cubes(nd.gaussian_filter(mask.astype('f'),.65),.5,allow_degenerate=False)
    m=trimesh.Trimesh(origin+v*h,f,process=True)
    m.fix_normals()
    assert m.is_volume and m.body_count==1, (m.is_volume,m.body_count)
    return m

def main():
    c=Case(CASE)
    duct={k:np.c_[c.world(v[:,:3]),v[:,3]] for k,v in c.duct.items()}
    artery={k:np.c_[c.world(v[:,:3]),v[:,3]] for k,v in c.routes('A').items()}
    original_routes={k:v.copy() for k,v in artery.items()}
    gallbladder=read_surface(ORGAN_SOURCE/'gallbladder')
    # Assign the existing neck to the gallbladder. The separate duct starts
    # outside it, rather than carving away the photographed gallbladder outline.
    line=duct['Cystic duct']
    near,gd,face=trimesh.proximity.closest_point(gallbladder,line[:,:3])
    signed=np.where(((line[:,:3]-near)*gallbladder.face_normals[face]).sum(1)<0,-gd,gd)
    clearance=signed-line[:,3]
    candidates=[i for i in range(len(line)-15) if (clearance[i:i+8]>.40).all()]
    if not candidates:raise ValueError('Cystic duct does not emerge from the gallbladder neck')
    neck_trim=candidates[0]
    duct['Cystic duct']=line[neck_trim:].copy()
    print('cystic duct neck ownership trim samples',neck_trim,flush=True)
    # Preserve the layout: the V9 fixed-floor copy receives hidden channels.
    carve_floor=True
    displacement={'biliary':0.}
    d=np.vstack(list(duct.values()))
    prior=np.vstack(list(original_routes.values()))
    prior_separation=cdist(prior[:,:3],prior[:,:3])-prior[:,3,None]-prior[None,:,3]
    previously_separate=prior_separation>.40
    offset=0.
    for iteration in range(160):
        a=np.vstack(list(artery.values()))
        dist=cdist(a[:,:3],d[:,:3])
        gaps=dist-a[:,3,None]-d[None,:,3]
        nearest=gaps.argmin(1);gap=gaps[np.arange(len(a)),nearest]
        correction=(a[:,:3]-d[nearest,:3])/np.maximum(dist[np.arange(len(a)),nearest,None],1e-8)
        correction*=np.maximum(0,.45-gap)[:,None]
        self_dist=cdist(a[:,:3],a[:,:3])
        self_gaps=np.where(previously_separate,self_dist-a[:,3,None]-a[None,:,3],np.inf)
        other=self_gaps.argmin(1);self_gap=self_gaps[np.arange(len(a)),other]
        delta=a[:,:3]-a[other,:3]
        norm=np.linalg.norm(delta,axis=1)
        direction=delta/np.maximum(norm[:,None],1e-8)
        correction+=direction*np.maximum(0,.30-self_gap)[:,None]*.5
        candidate=a[:,:3]+correction
        near,gd,face=trimesh.proximity.closest_point(gallbladder,candidate)
        signed=np.where(((candidate-near)*gallbladder.face_normals[face]).sum(1)<0,-gd,gd)
        gb_deficit=np.maximum(0,a[:,3]+.40-signed)
        correction+=gallbladder.face_normals[face]*gb_deficit[:,None]
        start=0
        for line in artery.values():
            line[:,:3]+=nd.gaussian_filter1d(correction[start:start+len(line)],2,axis=0)
            start+=len(line)
        if gap.min()>.40 and gb_deficit.max()<.03 and self_gap.min()>.25:break
        if iteration%10==0:print('joint fit',iteration,float(gap.min()),float(gb_deficit.max()),float(self_gap.min()),flush=True)
    else:raise ValueError('Cannot jointly separate arterial, biliary and fixed floor envelopes')
    a=np.vstack(list(artery.values()))
    gap=float((cdist(a[:,:3],d[:,:3])-a[:,3,None]-d[None,:,3]).min())
    displacement['arterial']=max(float(np.linalg.norm(artery[k][:,:3]-v[:,:3],axis=1).max()) for k,v in original_routes.items())
    allp=np.vstack([d,a]);h=.1
    lo=np.floor((allp[:,:3]-allp[:,3,None]).min(0))-2
    hi=np.ceil((allp[:,:3]+allp[:,3,None]).max(0))+2
    shape=tuple(np.ceil((hi-lo)/h).astype(int)+1)
    print('local grid',lo,shape,'arterial depth offset',offset,flush=True)
    b=balls(duct,lo,shape,h);ar=balls(artery,lo,shape,h)
    assert not np.any(b&ar)
    for name,mask in [('biliary',b),('arterial',ar)]:
        m=surface(nd.binary_fill_holes(mask),lo,h)
        assert m.euler_number==2, 'Solid tree has an unintended handle'
        m.export(WORK/(name+'-raw.ply'))
        # Dedicated channel envelope with 0.3 mm rest clearance.
        channel=surface(nd.binary_fill_holes(balls(duct if name=='biliary' else artery,lo,shape,h,.30)),lo,h)
        channel.export(WORK/(name+'-channel.ply'))
        if carve_floor:
            floor_channel=surface(nd.binary_fill_holes(balls(duct if name=='biliary' else artery,lo,shape,h,.70)),lo,h)
            floor_channel.export(WORK/(name+'-floor-channel.ply'))
        print(name,'components',m.body_count,'triangles',len(m.faces),flush=True)
    src=BUILD_DIR/'v8'/('labels.npz' if CASE=='08' else f'cases/{CASE}/labels.npz')
    z=np.load(src)
    np.savez_compressed(HOME/'labels.npz',labels=z['labels'],origin_mm=z['origin_mm'],spacing_mm=z['spacing_mm'],names=['background',*PARTS])
    local=np.empty(shape,'B')
    yz=np.indices(shape[1:],dtype='f')
    for i in range(shape[0]):
        xyz=np.array([np.full(shape[1:],lo[0]+i*h),lo[1]+yz[0]*h,lo[2]+yz[1]*h])
        coords=(xyz-z['origin_mm'][:,None,None])/z['spacing_mm']
        local[i]=nd.map_coordinates(z['labels'],coords,order=0,mode='constant')
    # Fine reconstruction owns the whole local box, including background.
    channel=nd.distance_transform_edt(~(b|ar),sampling=h)<=.30
    local[channel & (local!=3)]=0
    local[b]=4;local[ar]=5
    np.savez_compressed(HOME/'labels-local.npz',labels=local,origin_mm=lo,spacing_mm=h,
                        overrides_global=True,names=['background',*PARTS])
    np.savez_compressed(WORK/'routes.npz',**{('biliary__'+k):v for k,v in duct.items()},**{('arterial__'+k):v for k,v in artery.items()})
    save_json(HOME/'reconstruction.json',dict(case=CASE,layout='A',global_spacing_mm=.6,local_spacing_mm=h,
        local_shape=shape,local_origin_mm=lo.tolist(),cystic_neck_trim_samples=neck_trim,arterial_depth_offset_mm=offset,route_displacement_mm=displacement,
        tree_clearance_sphere_bound_mm=float(gap),arterial_nonincident_route_clearance_mm=float(self_gap.min()),source_labels_sha256=sha(src),fixed_floor_channels=carve_floor,
        assumptions=['Solid ducts and arteries; no lumens.','Hidden branches and physical scale are synthetic.',
        'Local dense patch overrides the common global label volume, including carved background.',
        'V7.1 layout A is retained; small wall-clearance corrections avoid the gallbladder and ducts.',
        'The cystic neck and arterial tips are fused to the gallbladder during low-resolution export.' if FRAME_CASE else 'The existing gallbladder owns the neck; its original surface is preserved.',
        'Fixed foreground fat is fitted around enlarged vessel channels.' if FRAME_CASE else 'Hidden channels are carved in a V9 copy of the fixed V8.3 foreground fat.']))
if __name__=='__main__':main()
