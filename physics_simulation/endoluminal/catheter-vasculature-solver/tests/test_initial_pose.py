# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authored patient-frame placement, material frames, actuation and reset."""

import numpy as np
import pytest
import warp as wp
from catheter_vasculature_solver import CathRodSolver, XPBDRodSolver

DEVICES = ["cpu"] + ([pytest.param("cuda:0", marks=pytest.mark.gpu)] if wp.get_cuda_device_count() else [])


def make_solver(cfg, envs=1, **kwargs):
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    return XPBDRodSolver(cfg, num_envs=envs, floor_z=None, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("envs", [1, 2])
@pytest.mark.parametrize("direction", [[1, 0, 0], [0, 3, 0], [-1, 0, 0], [0, 0, -2], [1, 2, 3], [-1, 1e-8, 0]])
def test_pose_frames_and_reset(cpu_rod_config, device, envs, direction):
    cfg = cpu_rod_config
    cfg.device = device
    start = np.array([1.0, 2.0, 0.5])
    unit = np.asarray(direction, float) / np.linalg.norm(direction)
    solver = make_solver(cfg, envs, initial_start=start, initial_direction=direction)
    before = solver.positions.numpy(force=True).reshape(envs, -1, 3)
    frames = solver.orientations.numpy(force=True).reshape(envs, -1, 4)
    expected = start + np.arange(solver.num_points)[:, None] * cfg.geometry.segment_length * unit
    for env in range(envs):
        np.testing.assert_allclose(before[env], expected, atol=2e-7, rtol=0)
        for q in frames[env]:
            np.testing.assert_allclose(tuple(wp.quat_rotate(wp.quat(*q), wp.vec3(0, 0, 1))), unit, atol=3e-7, rtol=0)
    solver.set_cuda_graph_enabled(device.startswith("cuda"))
    for _ in range(3):
        solver.apply_proximal_control_gpu(np.full(envs, .05), np.zeros(envs), cfg.solver.dt)
        solver.step(cfg.solver.dt)
    moved = solver.positions.numpy(force=True).reshape(envs, -1, 3)
    np.testing.assert_allclose((moved[:, 0] - before[:, 0]) @ unit, 3 * .05 * cfg.solver.dt, atol=1e-5, rtol=0)
    assert np.isfinite(moved).all()
    solver.reset([0])
    reset = solver.positions.numpy(force=True).reshape(envs, -1, 3)
    np.testing.assert_array_equal(reset[0], before[0])
    np.testing.assert_array_equal(solver.orientations.numpy(force=True).reshape(envs, -1, 4)[0], frames[0])
    if envs == 2:
        np.testing.assert_array_equal(reset[1], moved[1])
    solver.reset()
    np.testing.assert_array_equal(solver.positions.numpy(force=True).reshape(envs, -1, 3), before)
    solver.step(cfg.solver.dt)
    after_step = solver.positions.numpy(force=True).reshape(envs, -1, 3)
    assert np.isfinite(after_step).all()
    np.testing.assert_array_equal(after_step[:, 0], before[:, 0])


def test_distinct_poses_segment_lengths_and_height_precedence(cpu_rod_config):
    starts = np.array([[1, 2, 3], [-4, 5, 6]], dtype=float)
    directions = [[0, 2, 0], [0, 0, -7]]
    lengths = [.01, .03]
    solver = make_solver(cpu_rod_config, 2, initial_start=starts, initial_direction=directions,
                         initial_height=99, env_segment_lengths=lengths)
    q = solver.positions.numpy().copy()
    for env in range(2):
        d = np.asarray(directions[env]) / np.linalg.norm(directions[env])
        np.testing.assert_allclose(q[env], starts[env] + np.arange(solver.num_points)[:, None] * lengths[env] * d,
                                   atol=3e-7, rtol=0)
    solver.apply_proximal_control_gpu([.05, -.03], [0, 0], cpu_rod_config.solver.dt)
    solver.step(cpu_rod_config.solver.dt)
    survivor = solver.positions.numpy()[1].copy()
    survivor_frames = solver.orientations.numpy()[1].copy()
    solver.reset([0])
    np.testing.assert_array_equal(solver.positions.numpy()[0], q[0])
    np.testing.assert_array_equal(solver.positions.numpy()[1], survivor)
    np.testing.assert_array_equal(solver.orientations.numpy()[1], survivor_frames)


def test_defaults_and_direction_only(cpu_rod_config):
    for kwargs, direction in [({}, [1, 0, 0]), ({"initial_direction": [0, 1, 0]}, [0, 1, 0])]:
        solver = make_solver(cpu_rod_config, initial_height=.7, **kwargs)
        expected = np.array([0, 0, .7]) + np.arange(solver.num_points)[:, None] * cpu_rod_config.geometry.segment_length * direction
        np.testing.assert_array_equal(solver.positions.numpy(), expected.astype(np.float32))
    for envs in (1, 2):
        old = make_solver(cpu_rod_config, envs)
        explicit = make_solver(cpu_rod_config, envs, initial_start=[0, 0, .5], initial_direction=[1, 0, 0])
        np.testing.assert_array_equal(old.positions.numpy(), explicit.positions.numpy())
        np.testing.assert_array_equal(old.orientations.numpy(), explicit.orientations.numpy())


@pytest.mark.parametrize("name,value", [
    ("initial_start", [1, 2]), ("initial_start", [[1, 2, 3]]),
    ("initial_start", [0, np.nan, 0]), ("initial_start", [1e100, 0, 0]), ("initial_direction", [0, 0, 0]),
    ("initial_direction", [[1, 0, 0], [0, 0, 0]]), ("initial_direction", [np.inf, 0, 0]),
    ("initial_direction", np.zeros((2, 1, 3))),
])
def test_invalid_pose_before_allocation(cpu_rod_config, monkeypatch, name, value):
    import catheter_vasculature_solver.xpbd_rod_solver as module

    def no_allocation(*args, **kwargs):
        pytest.fail("Solver allocation preceded pose validation")
    monkeypatch.setattr(module, "RodLinearSystem", no_allocation)
    with pytest.raises(ValueError, match=name):
        make_solver(cpu_rod_config, 2, **{name: value})


def test_cath_solver_inherits_pose(cpu_rod_config):
    solver = CathRodSolver(cpu_rod_config, floor_z=None, collision_mesh=None,
                           track_start=[1, 2, .5], track_dir=[0, 1, 0], track_length=.5,
                           initial_start=[1, 2, .5], initial_direction=[0, 1, 0],
                           tip_num_edges=10, particle_radius=.002,
                           segment_length=cpu_rod_config.geometry.segment_length)
    np.testing.assert_array_equal(solver.positions.numpy()[0], [1, 2, .5])


@pytest.mark.skipif(not wp.get_cuda_device_count(), reason="CUDA required")
@pytest.mark.gpu
def test_patient_frames_graph_matches_eager(cpu_rod_config):
    cfg = cpu_rod_config
    cfg.device = "cuda:0"
    results = []
    for captured in (False, True):
        rod = make_solver(cfg, 2, initial_start=[[1, 2, .5], [-1, 1, .2]],
                          initial_direction=[[0, 1, 0], [-1, 0, 0]],
                          env_segment_lengths=[.02, .03])
        rod.set_cuda_graph_enabled(captured)
        for _ in range(5):
            rod.apply_proximal_control_gpu([.05, -.02], [0, 0], cfg.solver.dt)
            rod.step(cfg.solver.dt)
        assert (rod._cuda_graph is not None) == captured
        results.append((rod.positions.numpy(force=True), rod.orientations.numpy(force=True)))
    for eager, captured in zip(results[0], results[1]):
        np.testing.assert_allclose(captured, eager, atol=1e-7, rtol=0)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_finite_direction_normalization_is_scale_independent(cpu_rod_config, scale):
    scaled = make_solver(cpu_rod_config, initial_direction=np.array([1., 2., 3.]) * scale)
    unit = make_solver(cpu_rod_config, initial_direction=[1., 2., 3.])
    np.testing.assert_array_equal(scaled.positions.numpy(), unit.positions.numpy())
    np.testing.assert_array_equal(scaled.orientations.numpy(), unit.orientations.numpy())
