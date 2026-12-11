# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SI compliance for the direct rod's world displacement and quaternion-vector constraints.

For C_theta = sin(theta/2), small-angle energy EI theta²/(2 L)
requires stiffness 4 EI/L. Translation uses R diag(L/GA,L/GA,L/EA) R^T.
The material tangent is frozen during each Newton projection, as is its Jacobian.
Legacy kernels keep their existing arithmetic and storage layout.
"""

import warp as wp


@wp.kernel
def prepare_si_compliance(
    lengths: wp.array2d(dtype=float), variants: wp.array(dtype=int),
    bending: wp.array(dtype=float), torsional: wp.array(dtype=float),
    edges: int, dt: float, compliance: wp.array(dtype=float),
):
    env, edge = wp.tid()
    base = (env * edges + edge) * 6
    length = lengths[variants[env], edge]
    for k in range(3):
        compliance[base + k] = 0.0
    compliance[base + 3] = length / (4.0 * bending[env] * dt * dt)
    compliance[base + 4] = length / (4.0 * bending[env] * dt * dt)
    compliance[base + 5] = length / (4.0 * torsional[env] * dt * dt)


@wp.kernel
def si_translation_rhs(
    frames: wp.array(dtype=wp.quat), lengths: wp.array2d(dtype=float),
    variants: wp.array(dtype=int), axial: wp.array(dtype=float), shear: wp.array(dtype=float),
    multipliers: wp.array(dtype=float), edge_weights: wp.array(dtype=wp.vec3), first: int, nodes: int, edges: int, dt: float,
    alpha: wp.array(dtype=wp.mat33), rhs: wp.array(dtype=float),
):
    env, edge = wp.tid()
    index = env * edges + edge
    # Average directors gives a symmetric constitutive frame for the edge.
    t0 = wp.quat_rotate(frames[env * nodes + edge], wp.vec3(0.0, 0.0, 1.0))
    t1 = wp.quat_rotate(frames[env * nodes + edge + 1], wp.vec3(0.0, 0.0, 1.0))
    tangent = wp.normalize(t0 + t1)
    scale = lengths[variants[env], edge] / (dt * dt)
    transverse = scale / shear[env]
    longitudinal = scale / axial[env]
    a = wp.identity(n=3, dtype=float) * transverse + wp.outer(tangent, tangent) * (longitudinal - transverse)
    alpha[index] = a
    if first == 0 and edge_weights[index][2] != 0.0:
        base = index * 6
        lam = wp.vec3(multipliers[base], multipliers[base + 1], multipliers[base + 2])
        correction = a * lam
        for k in range(3):
            rhs[base + k] = rhs[base + k] - correction[k]


@wp.kernel
def si_translation_matrix(alpha: wp.array(dtype=wp.mat33), edges: int, blocks: wp.array(dtype=float)):
    env, edge = wp.tid()
    index = env * edges + edge
    a = alpha[index]
    for row in range(3):
        for col in range(3):
            offset = index * 36 + row * 6 + col
            blocks[offset] = blocks[offset] + a[row, col]


@wp.func
def skew(v: wp.vec3) -> wp.mat33:
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.kernel
def director_stretch(
    frames: wp.array(dtype=wp.quat), lengths: wp.array2d(dtype=float),
    variants: wp.array(dtype=int), edge_weights: wp.array(dtype=wp.vec3), nodes: int, edges: int,
    jacobian: wp.array(dtype=float), rhs: wp.array(dtype=float),
):
    env, edge = wp.tid()
    index = env * edges + edge
    if edge_weights[index][2] == 0.0:
        return
    t0 = wp.quat_rotate(frames[env * nodes + edge], wp.vec3(0.0, 0.0, 1.0))
    t1 = wp.quat_rotate(frames[env * nodes + edge + 1], wp.vec3(0.0, 0.0, 1.0))
    summed = t0 + t1
    norm = wp.max(wp.length(summed), 1.0e-6)
    tangent = summed / norm
    length = lengths[variants[env], edge]
    # Replace midpoint C and its exact rotation Jacobians, keeping alpha*lambda.
    delta = length * tangent - 0.5 * length * summed
    derivative = (wp.identity(n=3, dtype=float) - wp.outer(tangent, tangent)) * (length / norm)
    j0 = -derivative * skew(t0)
    j1 = -derivative * skew(t1)
    for row in range(3):
        rhs[index*6 + row] = rhs[index*6 + row] - delta[row]
        for col in range(3):
            jacobian[index*36 + row*6 + col] = j0[row,col]
            jacobian[index*36 + row*6 + col+3] = j1[row,col]
