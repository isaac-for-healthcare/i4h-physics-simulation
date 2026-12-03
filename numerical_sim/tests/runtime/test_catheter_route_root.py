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
    cfg['systems'][-1].update(track_path=path, target_mode='rate' if rate else 'absolute', max_delta=1, max_angular_speed=1e6,
                                lower=[-1, -10, -1.5], root_mode='external_pose' if external else 'track')
    return load_case(cfg)


def roots(sim, cc):
    return sim.scene.field('q', cc.body).numpy()[:, 0]


def expected_frame(tangent, twist):
    # Independent material-axis oracle: carry X/Y/Z about the XY bend's Z
    # axis, starting from the authored +X frame, then twist its material axes.
    base = np.asarray(wp.quat_to_matrix(wp.quat(*[0, np.sin(np.pi/4), 0, np.cos(np.pi/4)]))).reshape(3,3)
    angle = np.arctan2(tangent[1], tangent[0])
    c, t = np.cos(angle), np.sin(angle)
    swing = np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]])
    c, t = np.cos(.31 + twist), np.sin(.31 + twist)
    return swing @ base @ np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]])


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
        np.testing.assert_allclose(np.asarray(wp.quat_to_matrix(wp.quat(*frames[i]))).reshape(3,3), expected_frame(tangent, commands[i, 1]), atol=2e-6)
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
def test_moving_mount_keeps_patient_route_and_stretch_unchanged(device, captured):
    sim = routed(device, captured)
    cc = system(sim, 'CatheterControl')
    # Matched worlds: same state/commands, only the holder is displaced.
    poses = cc.mount_pose.numpy().copy()
    poses[1, 0, 1] += .005
    rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), .2)
    poses[1, 0, 3:] = np.asarray(rotation * wp.quat(*poses[1, 0, 3:]))
    cc.mount_pose.assign(poses)
    cc.mount()
    cc.absolute_targets.assign(np.float32([[.002, .1, 0]] * 2))
    sim.prepare()
    for distance in (.002, .005):
        poses[1, 0, 1] = distance
        cc.mount_pose.assign(poses)
        sim.step()
        points = sim.scene.field('q', cc.body).numpy()
        np.testing.assert_array_equal(points[0], points[1])
        np.testing.assert_allclose(cc.mount_position_error.numpy(), [[0, 0, 0], [0, distance, 0]], atol=2e-7)
        np.testing.assert_allclose(cc.mount_rotation_error.numpy(), [[0, 0, 0], [0, 0, .2]], atol=2e-6)
        np.testing.assert_array_equal(cc.root_orientation.numpy()[0], cc.root_orientation.numpy()[1])
    before = sim.scene.field('q', cc.body).numpy()[1].copy()
    sim.reset([0])
    np.testing.assert_array_equal(sim.scene.field('q', cc.body).numpy()[1], before)
    np.testing.assert_allclose(roots(sim, cc)[0], [0, 0, .5], atol=1e-7)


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


@pytest.mark.parametrize('device,captured', MODES)
def test_corner_and_twist_speed_limit_and_selected_history(device, captured):
    sim = routed(device, captured)
    cc = system(sim, 'CatheterControl')
    cc.max_angular_speed.fill_(2*np.pi)
    sim.prepare()
    for insertion, rotation in ((.15, .8), (.05, -.6), (.15, 2.)):
        cc.absolute_targets.assign(np.float32([[insertion, rotation, 0]]*2))
        for _ in range(40):
            previous = cc.root_orientation.numpy().astype(np.float64)
            sim.step()
            current = cc.root_orientation.numpy().astype(np.float64)
            previous /= np.linalg.norm(previous, axis=1)[:,None]
            current /= np.linalg.norm(current, axis=1)[:,None]
            angle = 2*np.arccos(np.clip(np.abs(np.sum(previous*current,axis=1)), 0, 1))
            assert np.max(angle) <= 2*np.pi*sim.dt + 3e-6
    peer = cc.root_orientation.numpy()[1].copy()
    sim.reset([0])
    np.testing.assert_array_equal(cc.root_orientation.numpy()[1], peer)
    np.testing.assert_allclose(cc.root_orientation.numpy()[0], cc.root_start_rotations.numpy()[0], atol=1e-7)


@pytest.mark.parametrize('device,captured', MODES)
def test_no_insertion_windup_at_either_stop(device, captured):
    sim = routed(device, captured, rate=True)
    cc = system(sim, 'CatheterControl')
    sim.prepare()
    for sign, endpoint in ((1, .2), (-1, 0)):
        cc.actions.assign(np.float32([[sign, 0, 0]] * 2))
        for _ in range(110):
            sim.step()
        np.testing.assert_allclose(cc.targets.numpy()[:, 0], endpoint, atol=1e-7)
        cc.actions.assign(np.float32([[-sign, 0, 0]] * 2))
        sim.step()
        np.testing.assert_allclose(cc.targets.numpy()[:, 0], endpoint-sign*.5*sim.dt, atol=1e-7)


@pytest.mark.parametrize('path,match', [
    ([[.000002,0,.5],[.1,0,.5]], 'start'),
    ([[0,0,.5],[0,.1,.5]], 'first tangent'),
    ([[0,0,.5],[.1,0,.5],[0,0,.5]], 'reversals'),
])
def test_invalid_route_alignment_and_reversal(path, match):
    with pytest.raises(ValueError, match=match):
        routed('cpu', False, path=path)


def test_parallel_transport_near_negative_z_has_no_spurious_roll():
    from i4h_endoluminal.route_geometry import route_geometry

    # Material X remains -Z through a planar XY bend; this is the missing
    # ninety-degree roll in the original +Z reference convention.
    tangents = np.array([[1.,0,0],[0,1,0],[.01,0,-1],[-.01,0,-1],[0,0,-1]])
    tangents /= np.linalg.norm(tangents, axis=1)[:,None]
    path = np.vstack(([0.,0,0], np.cumsum(tangents*.1, axis=0)))
    initial = np.array([0, np.sin(np.pi/4), 0, np.cos(np.pi/4)])
    _, frames = route_geometry(path, path[0], tangents[0], initial)
    expected = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
    for i, frame in enumerate(frames):
        if i:
            a,b = tangents[i-1:i+1]
            axis = np.cross(a,b)
            angle = np.arctan2(np.linalg.norm(axis), a@b)
            x,y,z = axis/np.linalg.norm(axis)
            skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            expected = (np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)) @ expected
        np.testing.assert_allclose(np.asarray(wp.quat_to_matrix(wp.quat(*frame))).reshape(3,3), expected, atol=3e-7)
        np.testing.assert_allclose(np.asarray(wp.quat_rotate(wp.quat(*frame), wp.vec3(0,0,1))), tangents[i], atol=3e-7)


def test_live_limits_reject_empty_route_intersection_and_invalid_speed():
    sim = routed('cpu', False)
    cc = system(sim, 'CatheterControl')
    cc.lower.assign(np.float32([[.3,-10,-1.5]]*2))
    with pytest.raises(ValueError, match='intersect'):
        sim.prepare()
    cc.lower.assign(np.float32([[0,-10,-1.5]]*2))
    cc.max_angular_speed.fill_(0)
    with pytest.raises(ValueError, match='max_angular_speed'):
        sim.prepare()
