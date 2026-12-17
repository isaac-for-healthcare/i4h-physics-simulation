"""Rasterize one CMR case at one common spatial scale before assigning tissue ownership."""
from pathlib import Path
import ctypes as ct
import numpy as np
from scipy import ndimage as nd
import json, os
ROOT=Path(__file__).resolve().parents[2]
CASE=os.environ.get('CMR_CASE','08')
if CASE not in ('03','04','05','07','08','10','12'):
    raise ValueError('Unknown CMR case')
V8=Path(os.environ.get('ASTRA_BUILD_DIR',ROOT))/'v8'
HOME=V8 if CASE=='08' else V8/'cases'/CASE
W=HOME/'work'
PARTS=['liver','fat','gallbladder']
SOURCES=[f'v4/organs/{CASE}/Liver.npz',f'v71/models/{CASE}/Fat.npz',f'v7_cases/work/{CASE}/Gallbladder.npz']
def raster(z,lo,shape,h):
    faces=np.ascontiguousarray((z['v'][z['f']].astype('d')-lo)/h)
    lib=ct.CDLL(os.environ.get('ASTRA_SDF',str(ROOT/'v71/src/sdf.so')))
    a=np.zeros(shape,'B')
    lib.fill(len(faces),ct.c_void_p(faces.ctypes.data),*shape,ct.c_void_p(a.ctypes.data))
    assert not a[:,:,-1].any()
    return a
def main():
    W.mkdir(parents=True, exist_ok=True)
    sources=[np.load(ROOT/name) for name in SOURCES]
    h=.6
    v=np.vstack([z['v'] for z in sources])
    lo=np.floor(v.min(0))-7-[.00314,.00217,.00189]
    shape=tuple(np.ceil((v.max(0)-lo+7)/h).astype(int).tolist())
    print('Grid',lo,shape,flush=True)
    l,f,g=[raster(z,lo,shape,h) for z in sources]
    print('Occupied mL, overlaps LF LG FG',np.array([u.sum() for u in (l,f,g,l*f,l*g,f*g)])*h**3/1000,flush=True)
    roi=nd.find_objects((f|g))[0]
    for x,y in [(l,f),(l,g),(f,g)]:
        dist=nd.distance_transform_edt(1-x[roi])*h
        print('Distances mm',np.percentile(dist[y[roi]>0],[0,1,5,25,50,95]),flush=True)
    labels=np.where(g,3,np.where(f,2,l)).astype('B')
    for i in range(1,4):
        lab,n=nd.label(labels==i)
        print('Components',i,n,sorted(np.bincount(lab.flatten())[1:])[-5:],flush=True)
    np.savez_compressed(W/'raw.npz',raw=l+2*f+4*g,origin=lo,h=h)
if __name__=='__main__':main()
