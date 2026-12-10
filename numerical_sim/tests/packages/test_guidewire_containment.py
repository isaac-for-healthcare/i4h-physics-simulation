# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference sliding behavior on CPU, CUDA eager and CUDA graph execution.

Ported from i4h-cath-gdwr's test_guidewire_containment.py; app and paired-batch
checks belong to their separate owners and are not part of this port.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from i4h_endoluminal import load_case

spec = importlib.util.spec_from_file_location("catheter_guidewire", Path(__file__).parents[2] / "examples/catheter_guidewire.py")
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


@pytest.fixture(params=[("cpu", False), ("cuda:0", False), ("cuda:0", True)], ids=["cpu", "cuda-eager", "cuda-graph"])
def backend(request):
    if request.param[0].startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param

def test_projection(backend):
    device, captured = backend
    cfg = example.make_config(device, captured)
    cfg["sim"].update(substeps=1, iterations=1, gravity=[0, 0, 0])
    cfg["assets"]["catheter"].update(count=3, segment_length=1, radius=.6)
    cfg["assets"]["guidewire"].update(count=8, radius=.1)
    cfg["systems"] = [{"type": "particles", "damping": 0.0}, dict(cfg["systems"][-1], inner_radius=.5, weight_ratio=0.0, tip_fade=False)]
    sim = load_case(cfg, debug=True)
    scene = sim.scene
    wire, cath = scene.body("guidewire"), scene.body("catheter")
    cat = np.float32([[[0, 0, 0], [1, 0, 0], [1, 1, 0]]] * 2)
    points = np.float32([[[.25, .6, 0], [.25, .6, 0], [1.6, .5, 0],
                         [-.1, .6, 0], [1, 1.3, .6], [.5, .2, 0], [.25, .6, 0], [.25, 0, 0]]] * 2)
    cat[1, :, 2] += 4
    points[1, :, 2] += 4
    scene.field("q", cath).assign(cat)
    scene.field("q", wire).assign(points)
    flags = scene.field("flags", wire).numpy()
    flags[:, 6] = 0  # inactive node stays put
    scene.field("flags", wire).assign(flags)
    sim.prepare()
    sim.step()
    expected = points.copy()
    expected[:, 1, 1] = .4
    expected[:, 2, 0] = 1.4
    np.testing.assert_allclose(scene.field("q", wire).numpy(), expected, atol=2e-6)
    np.testing.assert_array_equal(scene.field("q", cath).numpy(), cat)
    # Changing env 0's lumen must not move env 1; reset touches only its selected row.
    sim.systems[-1].inner_radius.assign(np.float32([.3, .5]))
    sim.step()
    after = scene.field("q", wire).numpy()
    assert after[0, 1, 1] == pytest.approx(.2)
    np.testing.assert_allclose(after[1], expected[1], atol=2e-6)
    sim.reset([0])
    np.testing.assert_array_equal(scene.field("q", wire).numpy()[1], after[1])
    np.testing.assert_array_equal(scene.field("q", wire).numpy()[0], wire.rest.q0[0])


def test_rods_graph_replay():
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    eager = load_case(example.make_config("cuda:0", False), debug=True)
    graph = load_case(example.make_config("cuda:0", True), debug=True)
    for sim in (eager, graph):
        sim.prepare()
        wire = sim.scene.body("guidewire")
        q = sim.scene.field("q", wire).numpy()
        q[0, 8:25, 1] += .003
        sim.scene.field("q", wire).assign(q)
        for _ in range(8):
            sim.step()
    assert graph.graph is not None
    for name in ("catheter", "guidewire"):
        q = eager.scene.field("q", eager.scene.body(name)).numpy()
        other = graph.scene.field("q", graph.scene.body(name)).numpy()
        assert np.isfinite(other).all()
        np.testing.assert_allclose(other, q, atol=2e-6, rtol=1e-5)
    wire = graph.scene.body("guidewire")
    before = graph.scene.field("q", wire).numpy().copy()
    graph.reset([0])
    np.testing.assert_array_equal(graph.scene.field("q", wire).numpy()[1], before[1])
    np.testing.assert_array_equal(graph.scene.field("q", wire).numpy()[0], wire.rest.q0[0])


@pytest.mark.parametrize("change,match", [({"inner_radius": .0001}, "fit the wire"),
                                          ({"stiffness": 2}, "stiffness"),
                                          ({"catheter": "guidewire"}, "must differ")])
def test_invalid_settings(change, match):
    cfg = example.make_config()
    cfg["systems"][-1].update(change)
    with pytest.raises(ValueError, match=match):
        load_case(cfg)


@pytest.mark.parametrize("mode", ["nearest", "insertion"])
@pytest.mark.parametrize("ratio", [0.0, 0.5, 1.0])
def test_two_way_centerline(mode, ratio, backend):
    cfg = example.make_config(*backend)
    cfg["sim"].update(substeps=1, iterations=1, gravity=[0, 0, 0])
    cfg["assets"]["catheter"].update(count=3, segment_length=1, mass=10, lock_root=False)
    cfg["assets"]["guidewire"].update(start=[0, 0, 0], count=3, segment_length=.5, mass=.01, lock_root=False)
    cfg["systems"] = [{"type": "particles", "damping": 0.0},
                       {"type": "guidewire_containment", "body": "guidewire", "catheter": "catheter",
                        "centerline": True, "tip_fade": False, "mode": mode, "weight_ratio": ratio}]
    sim = load_case(cfg, debug=True)
    wire, cat = sim.scene.body("guidewire"), sim.scene.body("catheter")
    cq = np.float32([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]] * 2)
    x = .5 if mode == "nearest" else .8  # insertion association must not correct axial error
    wq = np.float32([[[0, 0, 0], [x, .3, 0], [2, 0, 0]]] * 2)
    cq[1, :, 2] += 4
    wq[1, :, 2] += 4
    sim.scene.field("q", cat).assign(cq)
    sim.scene.field("q", wire).assign(wq)
    flags = sim.scene.field("flags", wire).numpy()
    flags[:, [0, 2]] = 0
    sim.scene.field("flags", wire).assign(flags)
    sim.prepare()
    sim.step()
    w = sim.scene.field("q", wire).numpy()
    c = sim.scene.field("q", cat).numpy()
    expected = .15 * ratio / (1 - .5 * ratio)
    np.testing.assert_allclose(w[:, 1, 1], expected, atol=2e-6)
    np.testing.assert_allclose(c[:, :2, 1], expected, atol=2e-6)
    np.testing.assert_allclose(w[:, 1, 0], x, atol=2e-6)
    np.testing.assert_array_equal(w[:, [0, 2]], wq[:, [0, 2]])
    np.testing.assert_array_equal(c[:, 2], cq[:, 2])
    # Extra insertion is a live per-env offset and can take a material point outside the catheter.
    if mode == "insertion":
        sim.systems[-1].insertion.assign(np.float32([3.0, 0.0]))
        w[0, 1, 1] = .4
        sim.scene.field("q", wire).assign(w)
        sim.step()
        assert sim.scene.field("q", wire).numpy()[0, 1, 1] == pytest.approx(.4)


def test_tip_fades_at_open_exit(backend):
    cfg = example.make_config(*backend)
    cfg["sim"].update(substeps=1, iterations=1, gravity=[0, 0, 0])
    cfg["assets"]["catheter"].update(count=3, segment_length=1)
    cfg["assets"]["guidewire"].update(count=3, lock_root=False)
    cfg["systems"] = [{"type": "particles", "damping": 0.0},
                       {"type": "guidewire_containment", "body": "guidewire", "catheter": "catheter",
                        "centerline": True, "weight_ratio": 0.0, "tip_fade": True}]
    sim = load_case(cfg)
    wire = sim.scene.body("guidewire")
    q = np.float32([[[1.5, .3, 0], [2.1, .3, 0], [2, .3, 0]]] * 2)
    sim.scene.field("q", wire).assign(q)
    sim.prepare()
    sim.step()
    # Halfway along last segment: half correction; at/beyond the end: no correction.
    np.testing.assert_allclose(sim.scene.field("q", wire).numpy()[:, :, 1], [[.15, .3, .3]] * 2, atol=2e-6)


def test_continuation_restores_both_rods(backend):
    sim = load_case(example.make_config(*backend), debug=True)
    sim.prepare()
    for _ in range(3):
        sim.step()
    saved = sim.model.state(), sim.model.control()
    sim.physics.save(*saved)
    sim.step()
    expected = sim.scene.q.numpy().copy()
    sim.physics.restore(*saved)
    sim.step()
    np.testing.assert_allclose(sim.scene.q.numpy(), expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("case_name", ["aorta_static_guidewire", "aorta_centreline_guidewire"])
def test_packaged_cases_declare_separate_solvers_and_controls(case_name):
    from i4h_host.composition import read_case

    cfg = read_case(case_name)
    solvers = {s["id"]: s for s in cfg["systems"] if s["type"] == "rod_direct"}
    assert {s["body"] for s in solvers.values()} == {"catheter", "guidewire"}
    assert all(s.get("enabled", True) for s in solvers.values())
    controls = {s["id"]: s for s in cfg["systems"] if s["type"] in {"catheter_control", "rod_drive_control"}}
    sliding = next(s for s in cfg["systems"] if s["type"] == "guidewire_containment")
    assert solvers[controls[sliding["wire_control"]]["rod"]]["body"] == "guidewire"
    assert solvers[controls[sliding["catheter_control"]]["rod"]]["body"] == "catheter"
    assert sliding["centerline"] is True and sliding["weight_ratio"] == .5


@pytest.mark.parametrize("case_name", ["aorta_static_guidewire", "aorta_centreline_guidewire"])
def test_packaged_dual_device_startup_geometry(case_name):
    """Lock the retracted startup and shared entry without loading vessel assets."""
    from i4h_host.composition import read_case

    cfg = read_case(case_name)
    solvers = {s["id"]: s for s in cfg["systems"] if s["type"] == "rod_direct"}
    controls = {solvers[s["rod"]]["body"]: s for s in cfg["systems"]
                if s["type"] in {"catheter_control", "rod_drive_control"}}
    tips = {}
    for name in ("catheter", "guidewire"):
        rod = cfg["assets"][name]
        start = np.asarray(rod["start"], dtype=np.float64)
        direction = np.asarray(rod["direction"], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        tips[name] = start + (rod["count"] - 1) * rod["segment_length"] * direction
        control = controls[name]
        exit_position = start + control["track_length"] * direction
        np.testing.assert_allclose(exit_position, [6.35, 0, 1], atol=1e-12, rtol=0)
        assert control["upper"][0] == control["track_length"]
        assert control["guide_tip"] is True
    np.testing.assert_allclose(tips["catheter"], [6.35, 0, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(tips["guidewire"], [5.35, 0, 1], atol=1e-12, rtol=0)
    assert tips["guidewire"][0] < tips["catheter"][0]
