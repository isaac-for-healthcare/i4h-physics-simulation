# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Proximal proxies follow native links across articulation and masked reset."""
import numpy as np
import pytest
import warp as wp
from i4h_isaaclab.three_psm.contact_frames import place_proximal_chains


@pytest.mark.parametrize('reset', [False, True])
def test_link_frames_preserve_jaws_history_and_unselected_world(reset):
    # Component rotated 90 degrees about Z and translated in native coordinates.
    xform = wp.transform(wp.vec3(4., 5., 6.), wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), np.pi / 2))
    wrist = wp.transform_point(xform, wp.vec3(0., .01, 0.))
    shaft = wp.transform_point(xform, wp.vec3(.4, .01, 0.))
    poses = wp.array([wp.transform(wrist, wp.quat_identity()),
                      wp.transform(shaft, wp.quat_identity())], dtype=wp.transform, device='cpu')
    # One jaw, three wrist, three shaft points. Wrist bends away from shaft.
    chains = [0, 1, 1, 1, 2, 2, 2]
    previous_values = np.full((2, 7, 3), -8., np.float32)
    initial = np.full((2, 7, 3), -9., np.float32)
    points = wp.array(initial, dtype=wp.vec3, device='cpu')
    previous = wp.array(previous_values, dtype=wp.vec3, device='cpu')
    active = wp.ones((2, 7), dtype=wp.int32, device='cpu')
    mask = wp.array([True, False], dtype=wp.bool, device='cpu')
    def integers(values):
        return wp.array(values, dtype=wp.int32, device='cpu')

    wp.launch(place_proximal_chains, dim=(2, 7), inputs=[
        mask, int(reset), poses, wp.array([xform, xform], dtype=wp.transform, device='cpu'),
        integers([[0], [0]]), integers([[1], [1]]), integers([0] * 7), integers(chains),
        integers([0, 0, 1, 2, 0, 1, 2]), integers([1, 3, 3, 3, 3, 3, 3]),
        wp.array([.006], dtype=wp.float32, device='cpu'),
        wp.zeros((2, 1), dtype=wp.vec3, device='cpu'),
    ], outputs=[points, previous, active], device='cpu')

    actual = points.numpy()
    expected = [[0., 0., 0.], [0., .006, 0.], [0., .01, 0.],
                [0., .01, 0.], [.006, .01, 0.], [.012, .01, 0.]]
    np.testing.assert_allclose(actual[0, 1:], expected, atol=1e-6)
    np.testing.assert_array_equal(actual[0, 0], initial[0, 0])
    np.testing.assert_array_equal(actual[1], initial[1])
    if reset:
        np.testing.assert_array_equal(previous.numpy()[0, 1:], actual[0, 1:])
        np.testing.assert_array_equal(previous.numpy()[0, 0], previous_values[0, 0])
    else:
        np.testing.assert_array_equal(previous.numpy()[0], previous_values[0])
    np.testing.assert_array_equal(previous.numpy()[1], previous_values[1])
