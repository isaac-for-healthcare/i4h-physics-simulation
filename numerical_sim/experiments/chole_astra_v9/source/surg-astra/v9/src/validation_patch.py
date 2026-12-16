"""Validation-only moving boundary, interpolated through the constraint schedule."""
from dataclasses import dataclass
import warp as wp
from i4h_physics.systems.base import System

@dataclass(eq=False)
class PrescribedPatch(System):
    body:str
    def __post_init__(self):
        self.body=self.scene.body(self.body)
        shape=(self.scene.envs,self.body.count)
        self.mask=wp.zeros(shape,dtype=wp.int32,device=self.scene.device)
        self.targets=wp.zeros(shape,dtype=wp.vec3,device=self.scene.device)
        self.start=wp.empty_like(self.targets)
        self._substep=0;self._substeps=1
    def step_start(self,scene,dt):
        wp.copy(self.start,scene.field('q',self.body))
    def substep_start(self,scene,dt,s,substeps):
        self._substep=s;self._substeps=substeps
    def iteration(self,scene,dt,k,iterations):
        alpha=float(self._substep*iterations+k+1)/float(self._substeps*iterations)
        wp.launch(prescribe,dim=self.mask.shape,inputs=[self.mask,self.start,self.targets,alpha],outputs=[scene.field('q',self.body)],device=scene.device)

@wp.kernel
def prescribe(mask:wp.array2d(dtype=wp.int32),start:wp.array2d(dtype=wp.vec3),targets:wp.array2d(dtype=wp.vec3),alpha:wp.float32,q:wp.array2d(dtype=wp.vec3)):
    e,i=wp.tid()
    if mask[e,i]!=0:q[e,i]=wp.lerp(start[e,i],targets[e,i],alpha)
