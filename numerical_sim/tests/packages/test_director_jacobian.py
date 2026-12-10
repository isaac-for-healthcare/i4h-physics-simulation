# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent finite differences of the normalized-director stretch gradient."""

import numpy as np
import warp as wp
from i4h_physics.systems.rods.rod_si_kernels import director_stretch


def multiply(a, b):
    return np.r_[a[3]*b[:3] + b[3]*a[:3] + np.cross(a[:3], b[:3]),
                 a[3]*b[3] - np.dot(a[:3], b[:3])]


def tangent(q):
    v = q[:3]
    z = np.array([0., 0., 1.])
    return z + 2*q[3]*np.cross(v,z) + 2*np.cross(v,np.cross(v,z))


def test_director_stretch_jacobian_matches_world_rotation_finite_difference():
    frames = np.asarray([[.2, -.1, .3, .9], [-.3, .1, .2, .8]], dtype=np.float64)
    frames /= np.linalg.norm(frames, axis=1)[:,None]
    frames = frames.astype(np.float32)
    length = .012
    jacobian = wp.zeros(36, dtype=float, device="cpu")
    rhs = wp.zeros(6, dtype=float, device="cpu")
    wp.launch(director_stretch, dim=(1,1),
              inputs=[wp.array(frames, dtype=wp.quat, device="cpu"),
                      wp.array([[length]], dtype=float, device="cpu"),
                      wp.array([0], dtype=int, device="cpu"),
                      wp.array([[1.,1.,1.]], dtype=wp.vec3, device="cpu"), 2,1],
              outputs=[jacobian,rhs], device="cpu")
    analytic = jacobian.numpy().reshape(6,6)[:3]

    def constraint(q):
        summed = tangent(q[0]) + tangent(q[1])
        return length * summed / np.linalg.norm(summed)

    numeric = np.zeros((3,6))
    epsilon = 1e-5
    for column in range(6):
        delta = np.zeros(4)
        delta[column%3] = np.sin(epsilon/2)
        delta[3] = np.cos(epsilon/2)
        plus, minus = frames.astype(float), frames.astype(float)
        plus[column//3] = multiply(delta,plus[column//3])
        delta[:3] *= -1
        minus[column//3] = multiply(delta,minus[column//3])
        numeric[:,column] = (constraint(plus)-constraint(minus))/(2*epsilon)
    np.testing.assert_allclose(analytic,numeric,rtol=2e-5,atol=2e-8)
    original = .5*length*(tangent(frames[0])+tangent(frames[1]))
    np.testing.assert_allclose(rhs.numpy()[:3], original-constraint(frames),atol=2e-9)
