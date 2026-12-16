"""Adversarial experimental checks for the optional limiter; no production registry changes."""
from common import *
from dataclasses import dataclass
import warp as wp
from i4h_host.composition import read_case,load_case
from i4h_physics.systems.base import System
from positive_tets import PositiveTets

@wp.kernel
def displace(q:wp.array2d(dtype=wp.vec3)):
    e=wp.tid()
    if e==0:q[e,0]=q[e,0]+wp.vec3(.4,.3,-.5)

@dataclass(eq=False)
class Disturb(System):
    body:str
    def __post_init__(self):self.body=self.scene.body(self.body)
    def iteration(self,scene,dt,k,iterations):
        wp.launch(displace,dim=scene.envs,outputs=[scene.field('q',self.body)],device=scene.device)

def volumes(q,t):
    p=q[t].astype('d');return np.linalg.det(p[:,1:]-p[:,:1])/6

def check(device,graph):
    cfg=read_case('two_worlds');cfg['sim'].update(device=device,envs=2,gravity=[0,0,0],substeps=1,iterations=1,cuda_graph=graph)
    cfg['assets']={'block':cfg['assets']['block']};cfg.pop('instruments',None)
    cfg['systems']=[dict(type='particles'),dict(type='tet',body='block',volume_epsilon=1e-22),dict(type='disturb',body='block'),dict(type='positive_tets',tet='tet')]
    sim=load_case(cfg,systems={'disturb':Disturb,'positive_tets':PositiveTets})
    body=sim.scene.body('block');qfield=sim.scene.field('q',body);q0=qfield.numpy().copy();t=body.tet.tets[0]
    initial=volumes(q0[0],t)
    sim.prepare()
    for _ in range(5):
        sim.step();q=qfield.numpy()
        assert np.isfinite(q).all() and (volumes(q[0],t)>=.049*initial).all()
        assert np.array_equal(q[1],q0[1]),'Other environment changed'
    guard=sim.systems[-1]
    assert guard.limited_events.numpy()[0]>0
    before=q.copy();sim.reset([0]);q=qfield.numpy()
    assert np.array_equal(q[0],q0[0]) and np.array_equal(q[1],before[1])
    print(device,'graph',graph,'passed',flush=True)

if __name__=='__main__':
    for graph in (False,True):check('cuda:0',graph)
