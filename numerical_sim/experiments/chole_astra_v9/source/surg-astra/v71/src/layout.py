"""Local model coordinates. X medial, Y distal, Z deeper. All distances model mm."""
from pathlib import Path
import json, numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
root=Path(__file__).resolve().parents[1]
v7=root.parent/'v7_cases'
names={'A':'Right hepatic origin','B':'Left hepatic origin','C':'Gastroduodenal origin','D':'Anterior to hepatic duct','E':'Low course across bile duct','F':'Short trunk','G':'Two separate origins'}
cases='08 03 12 04 05 10'.split()
def spline(pts,r):
 p=np.asarray(pts,float)
 s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 u=np.linspace(0,s[-1],1+int(np.ceil(s[-1]/.145)))
 return np.c_[CubicSpline(s,p,bc_type='natural')(u),np.interp(u,s,r)]
def case_seed(k):
 import zlib
 return int(k) if k.isdecimal() else zlib.crc32(k.encode())
class Case:
 def __init__(self,k):
  self.k=k;self.path=v7/'work'/k;self.out=root/'models'/k; self.out.mkdir(exist_ok=True)
  self.meta=m=json.loads((self.path/'model.json').read_text())
  a=np.radians(m['angle']);self.s=m['stretch']
  self.R=np.array([[np.sin(a),np.cos(a),0],[-np.cos(a),np.sin(a),0],[0,0,1]])
  self.side=m.get("side",1);self.R[:,0]*=self.side
  self.o=np.array(m['origin'])
  self.paths={key:np.c_[self.local(np.array(v)[:,:3]),np.array(v)[:,3]] for key,v in m['routes'].items()}
  self.duct={key:self.paths[key] for key in list(self.paths)[:5]}
  self.d=np.vstack(list(self.duct.values()))
 def local(self,p):return (p-self.o)@self.R
 def world(self,p):return p@self.R.T+self.o
 def control(self,p):return np.array(p)*[self.s,1,1]
 def routes(self,variant,jitter=None):
  P={}
  def add(n,pts,r):
   P[n]=spline(self.control(pts),r)
  # Fix takeoffs on support vessels. Use natural interpolation through shared sites.
  branch=[30,8,11]; r0=[27,3,11]; r1=[18,-6,13]; r2=[14,-9,17]
  junction=[32,18,9]; l=[33,-5,7]; g=[29,21,3]
  add('Common hepatic artery',[[40,22,12],junction],[2.6,2.45])
  add('Proper hepatic artery',[junction,[30,14,11],branch],[2.21,2.1,2.09])
  add('Left hepatic artery',[branch,[33,2,9],l,[35,-10,9],[39,-19,13]],[1.47,1.51,1.47,1.36,1.13])
  add('Gastroduodenal artery',[junction,g,[30,25,0],[32,31,-2]],[1.61,1.52,1.4,1.2])
  f=[7,-3,-1]
  short=[10,-5,4.5]
  if variant=='F':
   add('Right hepatic artery',[branch,r0,r1,[12,-6,10],short,[8,-10,6],[10,-16,9],[15,-21,15]],[1.77,1.73,1.64,1.58,1.58,1.52,1.37,1.2])
  else:
   add('Right hepatic artery',[branch,r0,r1,r2,[9,-17,22]],[1.78,1.73,1.6,1.44,1.23])
  ca='Cystic artery'
  if variant=='A':pts=[r1,[15,-5,9],[13,-4,4],[11,-3.7,1],f]
  if variant=='B':pts=[l,[29,-6,4],[23,-5,1.2],[18,-5,.1],[12,-5,-1],f]
  if variant=='C':pts=[g,[26,17,-1.3],[22,11,-2.7],[17,4,-3.7],[12,.5,-3],f]
  if variant=='D':pts=[r0,[27,2,6],[24,1,1],[19,1,-1.2],[14,-1,-2.2],f]
  if variant=='E':pts=[r0,[27,10,7],[26,16,1],[21,17,-2],[15,15,-3],[9,12,-4],[4,10,-4],[1,6,-5],[2,0,-6],f]
  if variant=='F':pts=[short,[9,-4,1.8],f]
  if variant!='G':
   if jitter is not None:
    pts=np.array(pts,float);pts[1:-1]+=jitter.normal(0,1.05,(len(pts)-2,3))
   add(ca,pts,np.linspace(1.,.78,len(pts)))
   for key in ('Superficial branch','Deep branch'):P[key]=self.paths[key].copy()
  else:
   # Two independent trunks. Retain each case's separate wall attachments.
   for key,sup in [('Superficial branch',True),('Deep branch',False)]:
    suffix=self.paths[key];prefix=([r1,[15,-4,7],[13,-2,1],[10,-2,-2],[7,-3,-2.8]] if sup else [r2,[11,-9,12],[10,-8,7],[8,-6,4]])
    j=int(.28*len(suffix))
    initial=np.vstack((self.control(prefix),suffix[j,:3]))
    start=spline(initial,np.linspace(.89,suffix[j,3],len(initial)))
    P['Cystic '+('superficial' if sup else 'deep')]=np.vstack((start[:-1],suffix[j:]))
  return P
 def describe(self,A):
  length=lambda p:float(np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1).sum())
  gap=lambda x,y:float((cdist(x[:,:3],y[:,:3])-x[:,3,None]-y[None,:,3]).min())
  trunks=[k for k in A if k.startswith('Cystic')]
  result={'lengths':{k:round(length(A[k]),3) for k in trunks},'duct_gap':{},'projected_crossings':{}}
  for n,r in A.items():result['duct_gap'][n]=round(gap(r,self.d),3)
  for key in trunks:
   ca=A[key]
   for name,duct in list(self.duct.items())[:3]:
    dist=cdist(ca[:,:2],duct[:,:2]);i,j=np.unravel_index(dist.argmin(),dist.shape)
    if dist[i,j]<.21:result['projected_crossings'][key+' / '+name]=round(float(duct[j,2]-ca[i,2]),3)
  if len(trunks)==2:result['pair_gap']=round(gap(A[trunks[0]],A[trunks[1]]),3)
  return result
if __name__=='__main__':
 for k in cases:
  c=Case(k)
  for a in names:
   d=c.describe(c.routes(a))
   print(k,a,min(d['duct_gap'].values()),d.get('pair_gap',''),{i:v for i,v in d['duct_gap'].items() if v<.3},d['projected_crossings'] if k=='08' else '')
