# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-event placement transforms geometry without changing commands or peers."""
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('routed', [False, True])
def test_rotated_placement_rebases_existing_rod_history_and_frames(device, routed):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA unavailable')
    old = wp.transform(wp.vec3(1., 0., 0.), wp.quat_identity())
    new = wp.transform(wp.vec3(2., 3., 1.), wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), np.pi/2))
    delta = new * wp.transform_inverse(old)
    q0 = np.float32([[[1., 0., 0.], [1., 1., 0.]], [[8., 0., 0.], [8., 1., 0.]]])
    history0 = q0 - np.float32([.1, 0., 0.])
    velocity0 = np.full((2, 2, 3), [1., 0., 0.], np.float32)
    arrays = {name: wp.array(value, dtype=wp.vec3, device=device)
              for name, value in [('q', q0), ('q_prev', history0), ('qd', velocity0)]}
    scene = SimpleNamespace(envs=2, device=wp.get_device(device), field=lambda name, body: arrays[name])
    cc = CatheterControl.__new__(CatheterControl)
    cc.track_path = [[0., 0., 0.], [0., 1., 0.]] if routed else None
    cc.P = cc.F = 2
    cc.body = object()
    cc.mounted = wp.ones(1, dtype=int, device=device)
    previous = wp.array([[old], [old]], dtype=wp.transform, device=device)
    cc.mount_pose = wp.array([[new], [new]], dtype=wp.transform, device=device)
    cc.root = wp.array(q0[:, :1], dtype=wp.vec3, device=device)
    cc.root_orientation = wp.full(2, wp.quat_identity(), dtype=wp.quat, device=device)
    cc.rod = SimpleNamespace(frame=wp.full(4, wp.quat_identity(), dtype=wp.quat, device=device),
                             frame_pred=wp.full(4, wp.quat_identity(), dtype=wp.quat, device=device))
    mask = wp.array([True, False], dtype=wp.bool, device=device)
    cc.place_after_host_reset(scene, mask, previous)
    for name, original in [('q', q0), ('q_prev', history0), ('qd', velocity0)]:
        expected = original.copy()
        if not routed:
            for i in range(2):
                point = wp.vec3(*original[0, i])
                expected[0, i] = wp.transform_vector(delta, point) if name == 'qd' else wp.transform_point(delta, point)
        np.testing.assert_allclose(arrays[name].numpy(), expected, atol=1e-6, rtol=0)
    if not routed:
        np.testing.assert_allclose(cc.root_orientation.numpy()[0], np.array(new.q), atol=1e-6)
        np.testing.assert_allclose(cc.rod.frame.numpy()[:2], np.tile(np.array(new.q), (2, 1)), atol=1e-6)
    np.testing.assert_array_equal(cc.root.numpy()[1], q0[1, :1])
