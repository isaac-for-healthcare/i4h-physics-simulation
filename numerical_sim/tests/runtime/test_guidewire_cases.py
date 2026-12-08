# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public aorta integration of the reference sliding system; needs production vessels."""

import numpy as np
import pytest
import warp as wp
from helpers import needs_vessels
from i4h_host.composition import load_case, read_case


@needs_vessels
@pytest.mark.parametrize("case_name", ["aorta_static_guidewire", "aorta_centreline_guidewire"])
@pytest.mark.parametrize("mode", ["nearest", "insertion"])
@pytest.mark.parametrize("captured", [False, True], ids=["cuda-eager", "cuda-graph"])
def test_aorta_guidewire_case(mode, case_name, captured):
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    cfg = read_case(case_name)
    cfg["sim"].update(device="cuda:0", envs=2, cuda_graph=captured)
    next(s for s in cfg["systems"] if s.get("id") == "sliding")["mode"] = mode
    sim = load_case(cfg, debug=True)
    controls = [s for s in sim.systems if s.is_control]
    assert {s.body.name for s in controls} == {"catheter", "guidewire"}
    if case_name == "aorta_centreline_guidewire":
        from i4h_physics.systems.contact.graph_containment import GraphContainment

        assert sim.scene.body("aorta").tree is not None
        assert {s.body.name for s in sim.systems if isinstance(s, GraphContainment)} == {"catheter", "guidewire"}
    controls[0].actions.assign(np.float32([[.1, .1, .2], [0, 0, 0]]))
    controls[1].actions.assign(np.float32([[.4, -.2, -.3], [0, 0, 0]]))
    sim.prepare()
    for _ in range(4):
        sim.step()
    assert (sim.graph is not None) == captured
    assert np.isfinite(sim.scene.q.numpy()).all()
    for control in controls:
        target = control.targets.numpy()
        assert target[0, 0] > 0
        np.testing.assert_array_equal(target[1], np.zeros(3))
        roots = sim.scene.field("q", control.body).numpy()[:, 0]
        np.testing.assert_allclose(roots, control.root.numpy()[:, 0], atol=2e-6)
    before = sim.scene.q.numpy().reshape(2, -1, 3)[1].copy()
    sim.reset([0])
    np.testing.assert_array_equal(sim.scene.q.numpy().reshape(2, -1, 3)[1], before)
    for control in controls:
        np.testing.assert_array_equal(control.targets.numpy()[0], np.zeros(3))
