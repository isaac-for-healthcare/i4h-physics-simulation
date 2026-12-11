# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent physical end loads used by the SI rod analytic qualification."""

from dataclasses import dataclass

import warp as wp
from i4h_physics.systems.base import System


@wp.kernel
def apply_end_load(
    inverse_mass: wp.array2d(dtype=float), inertia: wp.array(dtype=wp.vec3),
    force: wp.vec3, torque: wp.vec3, nodes: int, dt: float,
    q: wp.array2d(dtype=wp.vec3), frame: wp.array(dtype=wp.quat),
):
    env = wp.tid()
    node = nodes - 1
    index = env * nodes + node
    q[env, node] = q[env, node] + force * (dt * dt * inverse_mass[env, node])
    orientation = frame[index]
    local = wp.quat_rotate_inv(orientation, torque)
    acceleration = wp.quat_rotate(orientation, wp.cw_mul(inertia[index], local))
    rotation = acceleration * (dt * dt)
    angle = wp.length(rotation)
    if angle > 0.0:
        frame[index] = wp.normalize(wp.quat_from_axis_angle(rotation / angle, angle) * orientation)


@dataclass(eq=False)
class EndLoad(System):
    rod: object
    force: tuple = (0., 0., 0.)
    torque: tuple = (0., 0., 0.)

    def substep_start(self, scene, dt, s, substeps):
        rod = self.rod
        wp.launch(apply_end_load, dim=scene.envs,
                  inputs=[scene.field("inv_mass", rod.body), rod.inertia_local,
                          wp.vec3(*self.force), wp.vec3(*self.torque), rod.P, dt],
                  outputs=[scene.field("q", rod.body), rod.frame_pred], device=scene.device)
