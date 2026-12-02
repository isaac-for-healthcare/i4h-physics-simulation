# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A routed shaft must not leave its prescribed root on a straight insertion axis."""
import numpy as np
import pytest
import warp as wp
from i4h_host.composition import load_case
from test_catheter_port import case, system

MODES = [('cpu', False), ('cuda:0', False), ('cuda:0', True)]
PATH = [[0, 0, .5], [.1, 0, .5], [.1, .1, .5]]


def routed(device, captured, *, external=False, path=PATH, rate=False):
    cfg = case(gravity=(0, 0, 0), envs=2, tip_edges=2)
    cfg['sim'].update(device=device, cuda_graph=captured)
    cfg['assets']['catheter'].update(count=9, segment_length=.01, mass=1)
    # Authored roll is independent of the tangent and must survive the turn.
    base = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(1, 0, 0))
    rolled = base * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), .31)
    cfg['assets']['catheter']['startup_frames'] = [list(rolled)] * 9
    cfg['systems'][-1].update(track_path=path, target_mode='rate' if rate else 'absolute', max_delta=1,
                                lower=[-1, -10, -1.5], root_mode='external_pose' if external else 'track')
    return load_case(cfg)


def roots(sim, cc):
    return sim.scene.field('q', cc.body).numpy()[:, 0]


def expected_frame(tangent, twist):
    q = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*tangent))
    return np.asarray(q * wp.quat_from_axis_angle(wp.vec3(0, 0, 1), .31 + twist))


@pytest.mark.parametrize('device,captured', MODES)
@pytest.mark.parametrize('mounted', [False, True])
def test_root_follows_curved_arc_with_roll_twist_and_selected_reset(device, captured, mounted):
    sim = routed(device, captured)
    cc = system(sim, 'CatheterControl')
    if mounted:
        cc.mount()
    commands = np.float32([[.15, .4, 0], [.05, -.3, 0]])
    cc.absolute_targets.assign(commands)
    sim.prepare()
    sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[.1, .05, .5], [.05, 0, .5]], atol=2e-7)
    frames = cc.rod.frame.numpy().reshape(2, -1, 4)[:, 0]
    for i, tangent in enumerate(([0, 1, 0], [1, 0, 0])):
        assert abs(np.dot(frames[i], expected_frame(tangent, commands[i, 1]))) > 1 - 1e-6
    assert np.isfinite(sim.scene.q.numpy()).all() and np.isfinite(sim.scene.qd.numpy()).all()
    before = sim.scene.field('q', cc.body).numpy().copy()
    pointers = cc.absolute_targets.ptr, cc.root.ptr, cc.guide_path.ptr
    sim.reset([0])
    np.testing.assert_array_equal(sim.scene.field('q', cc.body).numpy()[1], before[1])
    np.testing.assert_array_equal(cc.absolute_targets.numpy()[1], commands[1])
    assert pointers == (cc.absolute_targets.ptr, cc.root.ptr, cc.guide_path.ptr)
    sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[0, 0, .5], [.05, 0, .5]], atol=2e-7)


@pytest.mark.parametrize('device,captured', MODES)
def test_moving_mount_transports_sampled_root_without_moving_shaft_path(device, captured):
    sim = routed(device, captured)
    cc = system(sim, 'CatheterControl')
    rest = cc.mount_pose.numpy().copy()
    moves = [wp.transform(wp.vec3(.02, -.03, .04), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), .7)),
             wp.transform(wp.vec3(-.03, .01, 0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), -.4))]
    poses = [g * wp.transform(wp.vec3(*p[0, :3]), wp.quat(*p[0, 3:])) for g, p in zip(moves, rest)]
    cc.mount_pose.assign(np.float32([[list(p.p) + list(p.q)] for p in poses]))
    cc.mount()
    path_before = cc.guide_path.numpy().copy()
    cc.absolute_targets.assign(np.float32([[.15, .4, 0]] * 2))
    sim.prepare()
    sim.step()
    for i, g in enumerate(moves):
        expected = wp.transform_point(g, wp.vec3(.1, .05, .5))
        np.testing.assert_allclose(roots(sim, cc)[i], list(expected), atol=3e-7)
        q = wp.transform_get_rotation(g) * wp.quat(*expected_frame([0, 1, 0], .4))
        actual = cc.rod.frame.numpy().reshape(2, -1, 4)[i, 0]
        assert abs(np.dot(actual, np.asarray(q))) > 1 - 1e-6
    np.testing.assert_array_equal(cc.guide_path.numpy(), path_before)


@pytest.mark.parametrize('device,captured', MODES)
def test_endpoints_retraction_external_ownership_and_slew(device, captured):
    sim = routed(device, captured)
    cc = system(sim, 'CatheterControl')
    cc.absolute_targets.assign(np.float32([[.25, 0, 0], [-.02, 0, 0]]))
    sim.prepare()
    sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[.1, .1, .5], [0, 0, .5]], atol=2e-7)
    cc.absolute_targets.assign(np.float32([[.025, 0, 0]] * 2))
    sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[.025, 0, .5]] * 2, atol=2e-7)
    cc.max_delta.fill_(.005)
    cc.absolute_targets.assign(np.float32([[.15, 0, 0]] * 2))
    before = roots(sim, cc).copy()
    sim.step()
    np.testing.assert_allclose(np.linalg.norm(roots(sim, cc) - before, axis=1), .005, atol=1e-7)

    external = routed(device, captured, external=True)
    ctl = system(external, 'CatheterControl')
    pos = np.float32([[.02, .03, .51], [-.01, .02, .49]])
    rot = np.float32([[0, 0, 0, 1]] * 2)
    ctl.write_root_poses(pos, rot)
    ctl.absolute_targets.assign(np.float32([[.15, .4, 0]] * 2))
    external.prepare()
    external.step()
    np.testing.assert_array_equal(roots(external, ctl), pos)
    np.testing.assert_array_equal(ctl.rod.frame.numpy().reshape(2, -1, 4)[:, 0], rot)


@pytest.mark.parametrize('device,captured', MODES)
def test_opposite_tangent_and_sustained_feed_stay_finite(device, captured):
    sim = routed(device, captured, path=[[0, 0, .5], [.05, 0, .5], [.05, 0, .3]])
    cc = system(sim, 'CatheterControl')
    sim.prepare()
    for distance in np.linspace(0, .15, 61):
        cc.absolute_targets.assign(np.float32([[distance, .2, 0]] * 2))
        sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[.05, 0, .4]] * 2, atol=2e-7)
    frames = cc.rod.frame.numpy().reshape(2, -1, 4)[:, 0]
    for q in frames:
        np.testing.assert_allclose(list(wp.quat_rotate(wp.quat(*q), wp.vec3(0, 0, 1))), [0, 0, -1], atol=2e-6)
    assert np.isfinite(sim.scene.q.numpy()).all() and np.isfinite(sim.scene.qd.numpy()).all()


@pytest.mark.parametrize('device,captured', MODES)
def test_rate_commands_advance_by_curved_arc_length(device, captured):
    sim = routed(device, captured, rate=True)
    cc = system(sim, 'CatheterControl')
    # Default feed rate is 0.5 m/s: 72 physics steps spend 0.15 and 0.075 m.
    cc.actions.assign(np.float32([[.5, 0, 0], [.25, 0, 0]]))
    sim.prepare()
    for _ in range(72):
        sim.step()
    np.testing.assert_allclose(roots(sim, cc), [[.1, .05, .5], [.075, 0, .5]], atol=3e-7)
    assert np.isfinite(sim.scene.q.numpy()).all()
