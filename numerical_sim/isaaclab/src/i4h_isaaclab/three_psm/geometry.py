# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU geometry transforms shared by the GL and Kit example viewers."""
import numpy as np
import warp as wp
from i4h_physics.scene import ACTIVE

try:
    from i4h_surgical.systems.instruments.instrument_control import skin_point
except ModuleNotFoundError as error:
    if error.name != "i4h_surgical":
        raise
    skin_point = None

FLUID_FACES = np.asarray([(4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
                          (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3)], np.int32)


@wp.kernel
def world_points(local: wp.array(dtype=wp.vec3), pose: wp.transform,
                 output: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    output[i] = wp.transform_point(pose, local[i])


@wp.kernel
def surface_indices(tris: wp.array(dtype=wp.vec3i), start: int, offset: int,
                    output: wp.array(dtype=wp.int32)):
    i = wp.tid()
    tri = tris[start + i]
    for j in range(3):
        output[3 * i + j] = tri[j] - offset


# Do not register a Warp kernel with an unresolved optional device function.
tool_points = None
if skin_point is not None:
    @wp.kernel
    def tool_points(local: wp.array(dtype=wp.vec3), bind: wp.mat44, role: int, sign: float, k: int,
                    root: wp.array2d(dtype=wp.vec3), shaft: wp.array2d(dtype=wp.quat),
                    wrist: wp.array2d(dtype=wp.quat), jaw: wp.array2d(dtype=wp.quat),
                    angle: wp.array2d(dtype=wp.float32), pivot: wp.array(dtype=wp.vec3),
                    anchor: wp.array(dtype=wp.vec3), pose: wp.transform, output: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        p = skin_point(local[i], sign, angle[0, k], bind, role, root[0, k], shaft[0, k],
                       wrist[0, k], jaw[0, k], pivot[k], anchor[k])
        output[i] = wp.transform_point(pose, p)


@wp.kernel
def fluid_points(points: wp.array(dtype=wp.vec3), flags: wp.array(dtype=wp.int32),
                 radius: float, pose: wp.transform, output: wp.array(dtype=wp.vec3)):
    i, corner = wp.tid()
    delta = wp.vec3(0.)
    delta[corner // 2] = radius * wp.float32(1 - 2 * (corner % 2)) * wp.float32(flags[i] & ACTIVE)
    output[6 * i + corner] = wp.transform_point(pose, points[i] + delta)
