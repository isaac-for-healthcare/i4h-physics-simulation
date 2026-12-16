"""V9 paths and coordinates. Inputs are immutable; outputs live in V9 bundles."""
from pathlib import Path
import os, sys, json, hashlib
import numpy as np
ROOT = Path(os.environ.get('ASTRA_ROOT', Path(__file__).resolve().parents[2])).resolve()
sys.path.append(str(ROOT/'v8/src'))
from physics_path import NUM, I4H
CASE = os.environ.get('CMR_CASE', '03')
if CASE not in ('03', '08', '12'):
    raise ValueError('CMR_CASE must be 03, 08 or 12')
VARIANT=os.environ.get('V9_VARIANT','')
if VARIANT and not VARIANT.replace('-','').isalnum():raise ValueError('Invalid V9_VARIANT')
HOME = ROOT/'v9/cases'/CASE if not VARIANT else ROOT/'v9/experiments'/VARIANT/CASE
WORK = HOME/'work'
BUNDLE_NAME=f'choly-astra-{CASE}-anatomy'+('-'+VARIANT if VARIANT else '')
OUT = Path(os.environ.get('V9_STAGE_PATH', NUM/'data'/BUNDLE_NAME))
BASE = NUM/'surgical/src/i4h_surgical/cases'
SCENE = BASE/(f'chole_astra_{CASE}_1x_anatomy'+('_'+VARIANT.replace('-','_') if VARIANT else '')+'.yaml')
PARTS = ['liver','fat','gallbladder','biliary','arterial']
AXES = np.array([1.,-1.,-1.])
OLD_SHIFT = np.array([.065,.194,-.415])
FRAME_MM=np.array({'03':[-6.,23.,122.],'08':[0.,31.,113.],'12':[26.,44.,124.]}[CASE])
SHIFT = -FRAME_MM*AXES*.001
for d in (HOME,WORK,OUT): d.mkdir(parents=True, exist_ok=True)
def save_json(path, data):path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x: x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read_surface(folder):
    import trimesh
    q=np.loadtxt(folder/'model.vertices')*1000*AXES
    return trimesh.Trimesh(q,np.loadtxt(folder/'model.tris',dtype=int),process=False)
