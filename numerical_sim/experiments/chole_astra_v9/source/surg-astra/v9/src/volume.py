"""Unified five-label multiresolution volume; local background also overrides global."""
import numpy as np
from scipy.ndimage import map_coordinates

class LabelVolume:
    def __init__(self,home):
        self.coarse=np.load(home/'labels.npz')
        self.local=np.load(home/'labels-local.npz')
        self.names=self.coarse['names'].tolist()
    def sample(self,xyz):
        p=np.asarray(xyz)
        def coords(z):return (p-z['origin_mm'])/z['spacing_mm']
        c=coords(self.coarse)
        result=map_coordinates(self.coarse['labels'],c.T,order=0,mode='constant')
        u=coords(self.local)
        hit=((u>=0)&(u<=np.array(self.local['labels'].shape)-1)).all(axis=-1)
        result[hit]=map_coordinates(self.local['labels'],u[hit].T,order=0,mode='nearest')
        return result
