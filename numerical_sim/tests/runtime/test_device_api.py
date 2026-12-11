# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed devices: SI analytic responses, rest shape, masked reset and capture."""

import json
import math

import numpy as np
import pytest
from device_load_helpers import EndLoad
from i4h_endoluminal import Catheter, CurvedTip, DeviceAssembly, Guidewire
from i4h_physics.rod_material import CircularSection


def definition(cls=Catheter, nodes=41, passive=False):
    section = CircularSection(.001, .0005 if cls is Catheter else 0)
    return cls(cls.__name__.lower(), .1, nodes, section,
               section.stiffness(young_modulus=1e7, poisson_ratio=.3),
               passive_tip=CurvedTip(.6, .03) if passive else None)


@pytest.mark.parametrize("nodes", [21, 41, 81])
@pytest.mark.parametrize("dt", [1/60, 1/120])
@pytest.mark.parametrize("load", ["axial", "bending", "torsion"])
def test_si_analytic(nodes, dt, load, record_property):
    d = definition(nodes=nodes)
    cfg = DeviceAssembly((d,)).case()
    cfg["sim"].update(dt=dt, substeps=16, iterations=16)
    cfg["systems"][0].update(damping=0.97, damping_at_finalize=True)
    runtime = DeviceAssembly((d,)).build(base={**cfg, "assets": {}, "systems": cfg["systems"][:1]},
                                        device="cuda:0", envs=2)
    sim = runtime.sim
    rod = runtime[d.name].control.rod
    # Same geometry and force; double every rigidity in env 1 (F12).
    for value in runtime[d.name].stiffness.values():
        value.assign(np.array([value.numpy()[0], 2 * value.numpy()[0]], dtype=np.float32))
    force = (0.03, 0, 0) if load == "axial" else (0, 3e-5, 0) if load == "bending" else (0, 0, 0)
    torque = (1e-7, 0, 0) if load == "torsion" else (0, 0, 0)
    sim.systems.append(EndLoad(sim.scene, rod, force=force, torque=torque))
    sim.prepare()
    peak = 0.
    lengths = np.diff(runtime[d.name].q.numpy(), axis=1)
    initial = np.linalg.norm(lengths, axis=-1)
    for _ in range(120):
        sim.step()
        lengths = np.linalg.norm(np.diff(runtime[d.name].q.numpy(), axis=1), axis=-1)
        peak = max(peak, float(np.max(np.abs(lengths / initial - 1))))
    q = runtime[d.name].q.numpy()
    if load == "axial":
        observed = q[:, -1, 0] - d.length
        predicted = force[0] * d.length / d.stiffness.axial
    elif load == "bending":
        observed = q[:, -1, 1]
        predicted = force[1] * (d.length**3 / (3*d.stiffness.bending) + d.length / d.stiffness.shear)
    else:
        frames = rod.frame.numpy().reshape(2, nodes, 4)
        # Relative endpoint rotation, projected onto the authored local tangent.
        from i4h_physics.quat import quat_mul
        observed = np.asarray([2 * math.atan2(abs(quat_mul(f[0]*[-1,-1,-1,1], f[-1])[2]),
                                              abs(quat_mul(f[0]*[-1,-1,-1,1], f[-1])[3])) for f in frames])
        predicted = torque[0] * d.length / d.stiffness.torsional
    record_property("metrics", json.dumps(dict(nodes=nodes, dt=dt, load=load,
                    observed=observed.tolist(), predicted=[predicted, predicted/2],
                    peak_edge_error=peak, substeps=16, iterations=16, frames=120)))
    np.testing.assert_allclose(observed, [predicted, predicted/2], rtol=.05, atol=1e-7)
    assert peak <= .01, peak


@pytest.mark.parametrize("device, captured", [("cpu", False), ("cuda:0", False), ("cuda:0", True)])
def test_passive_tip_and_masked_reset(device, captured, record_property):
    c, w = definition(passive=True), definition(Guidewire, passive=True)
    runtime = DeviceAssembly((c, w)).build(device=device, envs=2)
    sim = runtime.sim
    sim.cuda_graph = captured
    sim.prepare()
    peak = 0.

    def step(count):
        nonlocal peak
        for _ in range(count):
            sim.step()
            for d in (c,w):
                q = runtime[d.name].q.numpy()
                length = np.linalg.norm(np.diff(q,axis=1),axis=-1)
                rest = runtime[d.name].control.rod.rest_len.numpy()[0]
                peak = max(peak,float(np.max(np.abs(length/rest-1))))

    start = {d.name: runtime[d.name].q.numpy().copy() for d in (c, w)}
    step(30)
    for d in (c, w):
        np.testing.assert_allclose(runtime[d.name].q.numpy(), start[d.name], atol=2e-6)
        q = runtime[d.name].q.numpy()[0]
        # Independent circle fit on fully curved distal points.
        tail = q[q[:,0] > d.length - d.passive_tip.radius*d.passive_tip.angle + .002]
        a = np.column_stack((2*tail[:,0], 2*tail[:,1], np.ones(len(tail))))
        cx, cy, c0 = np.linalg.lstsq(a, np.sum(tail[:,:2]**2, axis=1), rcond=None)[0]
        radius = math.sqrt(c0 + cx*cx + cy*cy)
        assert abs(radius / d.passive_tip.radius - 1) <= .05
    runtime[c.name].command([[.1,.8,0],[0,0,0]])
    runtime[w.name].command([[.2,.8],[0,0]])
    step(240)
    runtime[c.name].command([[0,0,0],[0,0,0]])
    runtime[w.name].command([[0,0],[0,0]])
    step(100)
    metrics = []
    from i4h_physics.quat import quat_mul
    for d in (c,w):
        q = runtime[d.name].q.numpy()[0]
        frames = runtime[d.name].control.rod.frame.numpy().reshape(2, d.nodes, 4)[0]
        relative = quat_mul(frames[0]*[-1,-1,-1,1], frames[-1])
        # Angle between the proximal and distal local-Z directors, independent of axial twist.
        angle = math.acos(np.clip(1-2*(relative[0]**2+relative[1]**2), -1, 1))
        count = int(d.passive_tip.radius*d.passive_tip.angle / (d.length/(d.nodes-1)))
        tail = q[-count:]
        center = tail.mean(axis=0)
        _,_,axes = np.linalg.svd(tail-center, full_matrices=False)
        planar = (tail-center) @ axes[:2].T
        a = np.column_stack((2*planar, np.ones(len(planar))))
        cx,cy,c0 = np.linalg.lstsq(a,np.sum(planar**2,axis=1),rcond=None)[0]
        radius = math.sqrt(c0+cx*cx+cy*cy)
        metrics.append(dict(device=d.name,angle=angle,radius=radius))
        assert abs(angle/d.passive_tip.angle-1) <= .05
        assert abs(radius/d.passive_tip.radius-1) <= .05
    record_property("metrics",json.dumps(metrics))
    # Save the shared owner's complete state/control, then replay through recapture.
    saved = sim.model.state(), sim.model.control()
    sim.physics.save(*saved)
    step(5)
    continued = {d.name: runtime[d.name].q.numpy().copy() for d in (c,w)}
    sim.physics.restore(*saved)
    sim.prepare()
    step(5)
    for d in (c,w):
        np.testing.assert_allclose(runtime[d.name].q.numpy(),continued[d.name],atol=2e-6)
    before = {d.name: runtime[d.name].q.numpy().copy() for d in (c,w)}
    runtime.reset([0])
    for d in (c,w):
        np.testing.assert_array_equal(runtime[d.name].q.numpy()[0], start[d.name][0])
        np.testing.assert_array_equal(runtime[d.name].q.numpy()[1], before[d.name][1])
    sim.prepare()
    step(1)
    record_property("peak_edge_error",str(peak))
    assert peak <= .01, peak


def test_typed_introducer_guides_tip_while_inside():
    from dataclasses import replace

    d = replace(definition(passive=True), track_length=.2)
    runtime = DeviceAssembly((d,)).build(device="cpu", envs=2)
    assert np.abs(runtime[d.name].q.numpy()[:,-1,1]).min() > .001
    runtime.sim.prepare()
    runtime.sim.step()
    # The guide is an external load: material curvature persists but placement
    # inside it must be straight, including the distal passive tip.
    np.testing.assert_allclose(runtime[d.name].q.numpy()[:,:,1:],0,atol=2e-7)
    assert np.linalg.norm(runtime[d.name].control.rod.rest_darboux.numpy()) > 0
