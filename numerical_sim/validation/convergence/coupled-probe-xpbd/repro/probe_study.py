# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controlled probe study; run from numerical_sim in the pinned coupled environment."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path('scripts').resolve()))
import qualify_coupling as q

parser = argparse.ArgumentParser()
parser.add_argument('--target', type=float, default=0.15)
parser.add_argument('--dt', type=float, default=1/60)
parser.add_argument('--iterations', type=int, default=32)
parser.add_argument('--substeps', type=int, default=4)
parser.add_argument('--contact-iterations', type=int, default=3)
parser.add_argument('--seconds', type=float, default=4)
parser.add_argument('--relaxation', type=float, default=4)
parser.add_argument('--mode', default='two_way')
parser.add_argument('--output', required=True)
args = parser.parse_args()
cfg = q.probe_case(args.dt)
cfg['sim'].update(iterations=args.iterations, substeps=args.substeps)
for spec in cfg['systems']:
    if spec['type'] == 'instrument_contact':
        spec['iterations'] = args.contact_iterations
    if spec['type'] == 'tet':
        spec['relaxation'] = args.relaxation
setup = q.build(cfg, -0.1, args.target, lambda scene: {'probe': {'body':'holder', 'offset':((0.01,0,0),(0,0,0,1))}}, args.mode)
systems, model, state, control, coupled = setup
tet, tool = q.by_type(systems, 'Tet'), q.by_type(systems, 'ToolForce')
group = coupled.mounts.groups[0]
bodies = group.body.numpy()[:,0]
rows = []
start = time.monotonic()
for step in range(round(args.seconds/args.dt)):
    state.body_f.zero_()
    coupled.step(state, state, control, None, args.dt)
    force = group.force.numpy()[:,0]
    torque = group.torque.numpy()[:,0]
    particles = tet.scene.field('q',tet.body).numpy()
    velocity = state.particle_qd.numpy()
    body_q = state.body_q.numpy()[bodies]
    row = dict(time=(step+1)*args.dt, force=force.tolist(), torque=torque.tolist(),
               contacts=tool.count.numpy()[:,0].tolist(), holder_z=body_q[:,2].tolist(),
               z_min=particles[:,:,2].min(axis=1).tolist(),
               tool_error=float(np.max(np.abs(force-tool.force.numpy()[:,0]))),
               max_speed=float(np.linalg.norm(velocity,axis=1).max()),
               finite=bool(np.isfinite(particles).all() and np.isfinite(velocity).all() and np.isfinite(body_q).all() and np.isfinite(force).all()))
    rows.append(row)
tail=rows[-round(1/args.dt):]
previous=rows[-round(2/args.dt):-round(1/args.dt)]
summary=dict(config=vars(args), wall_seconds=time.monotonic()-start,
             mean_force=np.mean([r['force'] for r in tail],axis=0).tolist(),
             previous_mean_force=np.mean([r['force'] for r in previous],axis=0).tolist(),
             force_std=np.std([r['force'] for r in tail],axis=0).tolist(),
             mean_holder_z=np.mean([r['holder_z'] for r in tail],axis=0).tolist(),
             mean_torque=np.mean([r['torque'] for r in tail],axis=0).tolist(),
             tail_contact_fraction=np.mean([np.array(r['contacts'])>0 for r in tail],axis=0).tolist(),
             all_finite=all(r['finite'] for r in rows), max_tool_error=max(r['tool_error'] for r in rows))
Path(args.output).write_text(json.dumps(dict(summary=summary,steps=rows),indent=2,allow_nan=False))
print(json.dumps(summary,indent=2),flush=True)
