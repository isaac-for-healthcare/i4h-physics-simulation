"""CMR rest-camera projection. Image positions are pixel edges, UV v=0 is bottom."""
from functools import lru_cache
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from labels import ROOT, CASE

RGB = f'v7_cases/work/{CASE}/source.png'
REGIONS = f'v4/assets/{CASE}_regions.png'
FOV = 69.0
MASKS = {'liver': (0, 5), 'gallbladder': (1,), 'fat': (2,)}

@lru_cache(maxsize=1)
def inputs():
    image = Image.open(ROOT / RGB).convert('RGB')
    labels = Image.open(ROOT / REGIONS).resize(image.size, Image.Resampling.NEAREST)
    return np.asarray(image), np.asarray(labels)

def pixels(v, w, h):
    """Rest vertices in the original V7 camera frame, before i4h translation."""
    assert np.all(v[:, 2] > 0)
    focal = (w / 2) / np.tan(np.radians(FOV / 2))
    return v[:, :2] * focal / v[:, 2:3] + [w/2, h/2]

def smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3-2*t)

def extend(rgb, mask):
    # Exclude uncertain border texels, then push valid colour to coarse levels.
    # Pull it back with smooth weights so distant areas avoid nearest-pixel streaks.
    inside = nd.distance_transform_edt(mask)
    alpha = smooth((inside-2)/5).astype('f')
    valid = alpha >= .999
    assert valid.any()
    def fill(color, a):
        h,w = a.shape
        if min(h,w) <= 8:
            return np.broadcast_to(np.average(color.reshape(-1,3),axis=0,weights=a.ravel()),color.shape)
        size = ((w+1)//2,(h+1)//2)
        def down(x):
            return np.asarray(Image.fromarray(x).resize(size,Image.Resampling.BOX))
        b = down(a)
        small = np.stack([down(c*a) for c in color.transpose(2,0,1)],axis=-1)
        coarse = fill(small/np.maximum(b[:,:,None],1e-9),b)
        up = np.stack([np.asarray(Image.fromarray(c).resize((w,h),Image.Resampling.BILINEAR))
                       for c in coarse.transpose(2,0,1)],axis=-1)
        return up + (color-up)*a[:,:,None]
    out = fill(rgb.astype('f'),alpha)
    # Preserve a little local detail outside the observed area using only a patch
    # fully inside this tissue. Suppress fixed highlights in the repeated detail.
    y,x = np.unravel_index(inside.argmax(),mask.shape)
    r = int(inside[y,x]*.60)
    patch = rgb[y-r:y+r,x-r:x+r].astype('f')
    assert r>10 and valid[y-r:y+r,x-r:x+r].all()
    detail = np.clip(patch - nd.gaussian_filter(patch,(6,6,0)),-19,19)
    yy,xx = np.indices(mask.shape,dtype='f')
    coords = [yy+0.23*xx+12*np.sin(xx/48),xx-0.23*yy+13*np.cos(yy/50)]
    weight = (1-alpha)*.65
    for c in range(3):
        out[:,:,c] += weight*nd.map_coordinates(detail[:,:,c],coords,order=1,mode='reflect')
    result = np.clip(out+.5,0,255).astype('uint8')
    assert np.array_equal(result[valid],rgb[valid])
    return result, valid

def bake(name, v, directory):
    rgb,labels = inputs()
    h,w = labels.shape
    xy = pixels(v,w,h)
    # Keep the complete projection inside the texture, including off-frame faces.
    lo = np.floor(xy.min(axis=0)).astype(int)-32
    hi = np.ceil(xy.max(axis=0)).astype(int)+32
    width,height = hi-lo
    x,y = lo
    u,vv = np.maximum(lo,0)
    right,bottom = np.minimum(hi,[w,h])
    window = np.s_[vv-y:bottom-y,u-x:right-x]
    colors = np.zeros((height,width,3),np.uint8)
    colors[window] = rgb[vv:bottom,u:right]
    mask = np.zeros((height,width),bool)
    mask[window] = np.isin(labels[vv:bottom,u:right],MASKS[name])
    tex,valid = extend(colors,mask)
    Image.fromarray(tex).save(directory/'projection.png')
    uv = (xy-lo)/(hi-lo)
    uv[:,1] = 1-uv[:,1]
    assert np.isfinite(uv).all() and uv.min()>0 and uv.max()<1
    return uv, dict(origin_px=lo.tolist(),size_px=[int(width),int(height)],
                    exact_source_texels=int(valid.sum()),labels=MASKS[name])
