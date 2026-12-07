# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
#
# XPBD algorithm and Warp kernels adapted from:
#   Newton Physics Engine — SolverXPBDRod (PR #1981)
#   SPDX-License-Identifier: Apache-2.0
#   Copyright (c) 2025 The Newton Developers
#
# Vendored/adapted from the Isaac Lab Newton rod solver stack for
# catheter_navigation integration.

"""Warp kernels of the batched (multi-rod / multi-env) path, used when ``num_envs > 1``."""

import warp as wp

from .xpbd_rod_funcs import (
    _xr_bidx,
    _xr_invI_v,
    _xr_jdot,
    _xr_jidx,
    _xr_qconj,
    _xr_qmul,
    _xr_qnorm,
    _xr_qrot,
)

# No caller differentiates through these kernels; without adjoints Warp generates and
# compiles about a third of the code (NVBug 7066711). Same setting as rod_linear_system.py.
# CUBIN output keeps the device binary in Warp's kernel cache, so a new process does not
# wait for the driver to JIT the PTX again (Warp uses PTX where CUBIN is unsupported).
wp.set_module_options({"enable_backward": False, "cuda_output": "cubin"})


# ============================================================================
# Warp kernels — batched (multi-rod / multi-env) variants
# ----------------------------------------------------------------------------
# Each kernel below operates on concatenated state for ``E`` rods. Index
# arithmetic uses two pre-built CPU→GPU lookup arrays:
#   particle_rod_id[i]  → rod that particle i belongs to (size = total particles)
#   edge_rod_id[g_edge] → rod that global edge g_edge belongs to (size = total edges)
#   rod_offsets[r]      → starting particle index of rod r (size = E + 1)
#   edge_offsets[r]     → starting edge index of rod r (size = E + 1)
# ============================================================================


@wp.kernel
def _xr_proximal_push_kernel(
    pos: wp.array(dtype=wp.vec3),
    ori: wp.array(dtype=wp.quat),
    push_velocities: wp.array(dtype=wp.float32),
    rotate_velocities: wp.array(dtype=wp.float32),
    root_idx: wp.array(dtype=wp.int32),
    next_idx: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    dt: float,
    n_envs: int,
):
    """GPU proximal push/rotate for one or many environments.

    Applies an axial push and an axial twist to each environment's root
    particle. The axial direction is taken from ``pos[next_idx] - pos[root_idx]``,
    so the controller follows the catheter's current insertion direction.

    How far ahead ``next_idx`` sits decides whether that direction is a local
    reading or an averaged one. Adjacent, it is the first segment's tangent,
    which turns with any fold at the root -- and since the push then drives
    further into the fold, the fold deepens itself. Further along the shaft the
    same direction is insensitive to that fold. See ``proximal_feed_span``.

    Args:
        pos: Concatenated particle positions for all envs (in-place write at root).
        ori: Concatenated orientations (in-place quaternion update at root).
        push_velocities: Per-env push velocity in solver units / second.
        rotate_velocities: Per-env axial rotation velocity in rad / second.
        root_idx: Per-env global index of the root particle (size n_envs).
        next_idx: Per-env global index of the second particle (size n_envs).
        active: Per-env command mask; reset environments are skipped.
        dt: Control time step.
        n_envs: Number of environments to update.
    """
    e = wp.tid()
    if e >= n_envs or active[e] == 0:
        return

    r = root_idx[e]
    n = next_idx[e]

    p_root = pos[r]
    p_next = pos[n]
    seg = p_next - p_root
    seg_len = wp.length(seg)
    if seg_len < 1.0e-8:
        tangent = wp.vec3(1.0, 0.0, 0.0)
    else:
        tangent = seg * (1.0 / seg_len)

    push_v = push_velocities[e]
    pos[r] = p_root + tangent * (push_v * dt)

    rot_v = rotate_velocities[e]
    if wp.abs(rot_v) > 1.0e-10:
        half_angle = 0.5 * rot_v * dt
        s = wp.sin(half_angle)
        c = wp.cos(half_angle)
        dq = wp.quat(tangent.x * s, tangent.y * s, tangent.z * s, c)
        q0 = ori[r]
        ori[r] = _xr_qnorm(_xr_qmul(dq, q0))


@wp.kernel
def _xr_predict_pos_batched(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    gravity: wp.array(dtype=wp.vec3),
    particle_rod_id: wp.array(dtype=wp.int32),
    dt: float,
    damping: float,
    pred: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    w = inv_mass[i]
    if w > 0.0:
        rod = particle_rod_id[i]
        v = vel[i] + (forces[i] * w + gravity[rod]) * dt
        v = v * (1.0 - damping)
        vel[i] = v
        pred[i] = pos[i] + v * dt
    else:
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        pred[i] = pos[i]


@wp.kernel
def _xr_predict_rot_batched(
    ori: wp.array(dtype=wp.quat),
    angvel: wp.array(dtype=wp.vec3),
    torques: wp.array(dtype=wp.vec3),
    qinv: wp.array(dtype=wp.float32),
    dt: float,
    damping: float,
    pred: wp.array(dtype=wp.quat),
):
    i = wp.tid()
    w = qinv[i]
    if w > 0.0:
        hdt = 0.5 * dt
        av = angvel[i] + torques[i] * w * dt
        av = av * (1.0 - damping)
        angvel[i] = av
        q = ori[i]
        oq = wp.quat(av.x, av.y, av.z, 0.0)
        qd = _xr_qmul(oq, q)
        qp = wp.quat(q.x + qd.x * hdt, q.y + qd.y * hdt, q.z + qd.z * hdt, q.w + qd.w * hdt)
        pred[i] = _xr_qnorm(qp)
    else:
        angvel[i] = wp.vec3(0.0, 0.0, 0.0)
        pred[i] = ori[i]


@wp.kernel
def _xr_integrate_pos_batched(
    pos: wp.array(dtype=wp.vec3),
    pred: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=wp.float32),
    dt: float,
):
    i = wp.tid()
    if inv_mass[i] > 0.0:
        vel[i] = (pred[i] - pos[i]) * (1.0 / dt)
        pos[i] = pred[i]


@wp.kernel
def _xr_integrate_rot_batched(
    ori: wp.array(dtype=wp.quat),
    pred: wp.array(dtype=wp.quat),
    prev: wp.array(dtype=wp.quat),
    angvel: wp.array(dtype=wp.vec3),
    qinv: wp.array(dtype=wp.float32),
    dt: float,
):
    i = wp.tid()
    if qinv[i] > 0.0:
        q = ori[i]
        rel = _xr_qmul(pred[i], _xr_qconj(q))
        angvel[i] = wp.vec3(rel.x, rel.y, rel.z) * (2.0 / dt)
        prev[i] = q
        ori[i] = pred[i]


@wp.kernel
def _xr_prepare_compliance_batched(
    rest_lengths: wp.array(dtype=wp.float32),
    bend_stiff: wp.array(dtype=wp.vec3),
    edge_rod_id: wp.array(dtype=wp.int32),
    young_mod: wp.array(dtype=wp.float32),
    torsion_mod: wp.array(dtype=wp.float32),
    dt: float,
    compliance: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    L = rest_lengths[i]
    dt2 = dt * dt
    bs = bend_stiff[i]
    rod = edge_rod_id[i]
    E = young_mod[rod]
    G = torsion_mod[rod]
    base = i * 6
    sc = 1.0e-10
    compliance[base + 0] = sc
    compliance[base + 1] = sc
    compliance[base + 2] = sc
    compliance[base + 3] = L / wp.max(4.0 * E * bs.x * dt2, 1.0e-30)
    compliance[base + 4] = L / wp.max(4.0 * E * bs.y * dt2, 1.0e-30)
    compliance[base + 5] = L / wp.max(4.0 * G * bs.z * dt2, 1.0e-30)


@wp.kernel
def _xr_update_constraints_batched(
    pos: wp.array(dtype=wp.vec3),
    ori: wp.array(dtype=wp.quat),
    rest_len: wp.array(dtype=wp.float32),
    rest_dar: wp.array(dtype=wp.vec3),
    rod_offsets: wp.array(dtype=wp.int32),
    edge_offsets: wp.array(dtype=wp.int32),
    edge_rod_id: wp.array(dtype=wp.int32),
    cvals: wp.array(dtype=wp.float32),
):
    g_edge = wp.tid()
    rod = edge_rod_id[g_edge]
    local_edge = g_edge - edge_offsets[rod]
    p0_idx = rod_offsets[rod] + local_edge
    p1_idx = p0_idx + 1

    p0 = pos[p0_idx]
    p1 = pos[p1_idx]
    q0 = ori[p0_idx]
    q1 = ori[p1_idx]
    hL = 0.5 * rest_len[g_edge]
    r0 = _xr_qrot(q0, wp.vec3(0.0, 0.0, hL))
    r1 = _xr_qrot(q1, wp.vec3(0.0, 0.0, -hL))
    se = (p0 + r0) - (p1 + r1)
    qrel = _xr_qmul(_xr_qconj(q0), q1)
    de = wp.vec3(qrel.x, qrel.y, qrel.z) - rest_dar[g_edge]
    base = g_edge * 6
    cvals[base + 0] = se.x
    cvals[base + 1] = se.y
    cvals[base + 2] = se.z
    cvals[base + 3] = de.x
    cvals[base + 4] = de.y
    cvals[base + 5] = de.z


@wp.kernel
def _xr_compute_jacobians_batched(
    ori: wp.array(dtype=wp.quat),
    rest_len: wp.array(dtype=wp.float32),
    rod_offsets: wp.array(dtype=wp.int32),
    edge_offsets: wp.array(dtype=wp.int32),
    edge_rod_id: wp.array(dtype=wp.int32),
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
):
    g_edge = wp.tid()
    rod = edge_rod_id[g_edge]
    local_edge = g_edge - edge_offsets[rod]
    p0_idx = rod_offsets[rod] + local_edge
    p1_idx = p0_idx + 1

    q0 = ori[p0_idx]
    q1 = ori[p1_idx]
    hL = 0.5 * rest_len[g_edge]
    r0 = _xr_qrot(q0, wp.vec3(0.0, 0.0, hL))
    r1 = _xr_qrot(q1, wp.vec3(0.0, 0.0, -hL))

    i = g_edge

    for d in range(3):
        jpos[_xr_jidx(i, d, d)] = 1.0
        jpos[_xr_jidx(i, d, d + 3)] = -1.0

    jrot[_xr_jidx(i, 0, 0)] = 0.0
    jrot[_xr_jidx(i, 0, 1)] = r0.z
    jrot[_xr_jidx(i, 0, 2)] = -r0.y
    jrot[_xr_jidx(i, 1, 0)] = -r0.z
    jrot[_xr_jidx(i, 1, 1)] = 0.0
    jrot[_xr_jidx(i, 1, 2)] = r0.x
    jrot[_xr_jidx(i, 2, 0)] = r0.y
    jrot[_xr_jidx(i, 2, 1)] = -r0.x
    jrot[_xr_jidx(i, 2, 2)] = 0.0

    jrot[_xr_jidx(i, 0, 3)] = 0.0
    jrot[_xr_jidx(i, 0, 4)] = -r1.z
    jrot[_xr_jidx(i, 0, 5)] = r1.y
    jrot[_xr_jidx(i, 1, 3)] = r1.z
    jrot[_xr_jidx(i, 1, 4)] = 0.0
    jrot[_xr_jidx(i, 1, 5)] = -r1.x
    jrot[_xr_jidx(i, 2, 3)] = -r1.y
    jrot[_xr_jidx(i, 2, 4)] = r1.x
    jrot[_xr_jidx(i, 2, 5)] = 0.0

    x0 = q0.x
    y0 = q0.y
    z0 = q0.z
    w0 = q0.w
    x1 = q1.x
    y1 = q1.y
    z1 = q1.z
    w1 = q1.w

    j0r0 = wp.vec4(-w1, -z1, y1, x1)
    j0r1 = wp.vec4(z1, -w1, -x1, y1)
    j0r2 = wp.vec4(-y1, x1, -w1, z1)
    g0c0 = wp.vec4(0.5 * w0, -0.5 * z0, 0.5 * y0, -0.5 * x0)
    g0c1 = wp.vec4(0.5 * z0, 0.5 * w0, -0.5 * x0, -0.5 * y0)
    g0c2 = wp.vec4(-0.5 * y0, 0.5 * x0, 0.5 * w0, -0.5 * z0)

    j1r0 = wp.vec4(w0, z0, -y0, -x0)
    j1r1 = wp.vec4(-z0, w0, x0, -y0)
    j1r2 = wp.vec4(y0, -x0, w0, -z0)
    g1c0 = wp.vec4(0.5 * w1, -0.5 * z1, 0.5 * y1, -0.5 * x1)
    g1c1 = wp.vec4(0.5 * z1, 0.5 * w1, -0.5 * x1, -0.5 * y1)
    g1c2 = wp.vec4(-0.5 * y1, 0.5 * x1, 0.5 * w1, -0.5 * z1)

    jrot[_xr_jidx(i, 3, 0)] = wp.dot(j0r0, g0c0)
    jrot[_xr_jidx(i, 3, 1)] = wp.dot(j0r0, g0c1)
    jrot[_xr_jidx(i, 3, 2)] = wp.dot(j0r0, g0c2)
    jrot[_xr_jidx(i, 4, 0)] = wp.dot(j0r1, g0c0)
    jrot[_xr_jidx(i, 4, 1)] = wp.dot(j0r1, g0c1)
    jrot[_xr_jidx(i, 4, 2)] = wp.dot(j0r1, g0c2)
    jrot[_xr_jidx(i, 5, 0)] = wp.dot(j0r2, g0c0)
    jrot[_xr_jidx(i, 5, 1)] = wp.dot(j0r2, g0c1)
    jrot[_xr_jidx(i, 5, 2)] = wp.dot(j0r2, g0c2)

    jrot[_xr_jidx(i, 3, 3)] = wp.dot(j1r0, g1c0)
    jrot[_xr_jidx(i, 3, 4)] = wp.dot(j1r0, g1c1)
    jrot[_xr_jidx(i, 3, 5)] = wp.dot(j1r0, g1c2)
    jrot[_xr_jidx(i, 4, 3)] = wp.dot(j1r1, g1c0)
    jrot[_xr_jidx(i, 4, 4)] = wp.dot(j1r1, g1c1)
    jrot[_xr_jidx(i, 4, 5)] = wp.dot(j1r1, g1c2)
    jrot[_xr_jidx(i, 5, 3)] = wp.dot(j1r2, g1c0)
    jrot[_xr_jidx(i, 5, 4)] = wp.dot(j1r2, g1c1)
    jrot[_xr_jidx(i, 5, 5)] = wp.dot(j1r2, g1c2)


@wp.kernel
def _xr_compute_inv_inertia_batched(
    ori: wp.array(dtype=wp.quat),
    qinv: wp.array(dtype=wp.float32),
    inv_I_local: wp.array(dtype=wp.vec3),
    particle_rod_id: wp.array(dtype=wp.int32),
    inv_I_out: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    base = i * 9
    if qinv[i] <= 0.0:
        for j in range(9):
            inv_I_out[base + j] = 0.0
        return

    rod = particle_rod_id[i]
    inv_I_l = inv_I_local[rod]

    q = ori[i]
    xx = q.x * q.x
    yy = q.y * q.y
    zz = q.z * q.z
    xy = q.x * q.y
    xz = q.x * q.z
    yz = q.y * q.z
    wx = q.w * q.x
    wy = q.w * q.y
    wz = q.w * q.z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    d0 = inv_I_l.x
    d1 = inv_I_l.y
    d2 = inv_I_l.z
    inv_I_out[base + 0] = r00 * d0 * r00 + r01 * d1 * r01 + r02 * d2 * r02
    inv_I_out[base + 1] = r00 * d0 * r10 + r01 * d1 * r11 + r02 * d2 * r12
    inv_I_out[base + 2] = r00 * d0 * r20 + r01 * d1 * r21 + r02 * d2 * r22
    inv_I_out[base + 3] = r10 * d0 * r00 + r11 * d1 * r01 + r12 * d2 * r02
    inv_I_out[base + 4] = r10 * d0 * r10 + r11 * d1 * r11 + r12 * d2 * r12
    inv_I_out[base + 5] = r10 * d0 * r20 + r11 * d1 * r21 + r12 * d2 * r22
    inv_I_out[base + 6] = r20 * d0 * r00 + r21 * d1 * r01 + r22 * d2 * r02
    inv_I_out[base + 7] = r20 * d0 * r10 + r21 * d1 * r11 + r22 * d2 * r12
    inv_I_out[base + 8] = r20 * d0 * r20 + r21 * d1 * r21 + r22 * d2 * r22


@wp.kernel
def _xr_assemble_jmjt_batched(
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    rod_offsets: wp.array(dtype=wp.int32),
    edge_offsets: wp.array(dtype=wp.int32),
    edge_rod_id: wp.array(dtype=wp.int32),
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
):
    g_edge = wp.tid()
    rod = edge_rod_id[g_edge]
    local_edge = g_edge - edge_offsets[rod]
    rod_start = rod_offsets[rod]
    p0_idx = rod_start + local_edge
    p1_idx = p0_idx + 1

    reg = 1.0e-6
    i = g_edge
    im0 = inv_mass[p0_idx]
    im1 = inv_mass[p1_idx]

    for row in range(6):
        for col in range(6):
            val = float(0.0)
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k)] * im0 * jpos[_xr_jidx(i, col, k)]
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k + 3)] * im1 * jpos[_xr_jidx(i, col, k + 3)]

            jr0r = wp.vec3(jrot[_xr_jidx(i, row, 0)], jrot[_xr_jidx(i, row, 1)], jrot[_xr_jidx(i, row, 2)])
            jr0c = wp.vec3(jrot[_xr_jidx(i, col, 0)], jrot[_xr_jidx(i, col, 1)], jrot[_xr_jidx(i, col, 2)])
            val += wp.dot(jr0r, _xr_invI_v(inv_inertia, p0_idx, jr0c))

            jr1r = wp.vec3(jrot[_xr_jidx(i, row, 3)], jrot[_xr_jidx(i, row, 4)], jrot[_xr_jidx(i, row, 5)])
            jr1c = wp.vec3(jrot[_xr_jidx(i, col, 3)], jrot[_xr_jidx(i, col, 4)], jrot[_xr_jidx(i, col, 5)])
            val += wp.dot(jr1r, _xr_invI_v(inv_inertia, p1_idx, jr1c))

            if row == col:
                val += compliance[i * 6 + row] + reg
            diag[_xr_bidx(i, row, col)] = val

    if local_edge == 0:
        for row in range(6):
            for col in range(6):
                offdiag[_xr_bidx(i, row, col)] = 0.0
        return

    prev = g_edge - 1
    for row in range(6):
        for col in range(6):
            val = float(0.0)
            for k in range(3):
                val += jpos[_xr_jidx(prev, row, k + 3)] * im0 * jpos[_xr_jidx(i, col, k)]
            jp_vec = wp.vec3(jrot[_xr_jidx(prev, row, 3)], jrot[_xr_jidx(prev, row, 4)], jrot[_xr_jidx(prev, row, 5)])
            jc_vec = wp.vec3(jrot[_xr_jidx(i, col, 0)], jrot[_xr_jidx(i, col, 1)], jrot[_xr_jidx(i, col, 2)])
            val += wp.dot(jp_vec, _xr_invI_v(inv_inertia, p0_idx, jc_vec))
            offdiag[_xr_bidx(i, row, col)] = val


@wp.kernel
def _xr_compute_corrections_batched(
    inv_mass: wp.array(dtype=wp.float32),
    qinv: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    dlam: wp.array(dtype=wp.float32),
    lam_sum: wp.array(dtype=wp.float32),
    rod_offsets: wp.array(dtype=wp.int32),
    edge_offsets: wp.array(dtype=wp.int32),
    edge_rod_id: wp.array(dtype=wp.int32),
    pcorr: wp.array(dtype=wp.vec3),
    rcorr: wp.array(dtype=wp.vec3),
    max_delta_out: wp.array(dtype=wp.float32),
    max_correction: wp.array(dtype=wp.float32),
):
    g_edge = wp.tid()
    rod = edge_rod_id[g_edge]
    local_edge = g_edge - edge_offsets[rod]
    p0_idx = rod_offsets[rod] + local_edge
    p1_idx = p0_idx + 1

    base = g_edge * 6
    d0 = dlam[base + 0]
    d1 = dlam[base + 1]
    d2 = dlam[base + 2]
    d3 = dlam[base + 3]
    d4 = dlam[base + 4]
    d5 = dlam[base + 5]
    lam_sum[base + 0] = lam_sum[base + 0] + d0
    lam_sum[base + 1] = lam_sum[base + 1] + d1
    lam_sum[base + 2] = lam_sum[base + 2] + d2
    lam_sum[base + 3] = lam_sum[base + 3] + d3
    lam_sum[base + 4] = lam_sum[base + 4] + d4
    lam_sum[base + 5] = lam_sum[base + 5] + d5

    local_max = wp.max(
        wp.max(wp.max(wp.abs(d0), wp.abs(d1)), wp.max(wp.abs(d2), wp.abs(d3))),
        wp.max(wp.abs(d4), wp.abs(d5)),
    )
    # Per-env slot: a batch-wide maximum cannot say which env diverged, which is
    # what an RL trainer needs in order to drop or reset just that env.
    wp.atomic_max(max_delta_out, rod, local_max)

    local_max_corr = float(0.0)

    im0 = inv_mass[p0_idx]
    im1 = inv_mass[p1_idx]
    if im0 > 0.0:
        dp = wp.vec3(
            _xr_jdot(jpos, g_edge, 0, d0, d1, d2, d3, d4, d5) * im0,
            _xr_jdot(jpos, g_edge, 1, d0, d1, d2, d3, d4, d5) * im0,
            _xr_jdot(jpos, g_edge, 2, d0, d1, d2, d3, d4, d5) * im0,
        )
        local_max_corr = wp.max(local_max_corr, wp.length(dp))
        wp.atomic_add(pcorr, p0_idx, dp)
    if im1 > 0.0:
        dp = wp.vec3(
            _xr_jdot(jpos, g_edge, 3, d0, d1, d2, d3, d4, d5) * im1,
            _xr_jdot(jpos, g_edge, 4, d0, d1, d2, d3, d4, d5) * im1,
            _xr_jdot(jpos, g_edge, 5, d0, d1, d2, d3, d4, d5) * im1,
        )
        local_max_corr = wp.max(local_max_corr, wp.length(dp))
        wp.atomic_add(pcorr, p1_idx, dp)

    if qinv[p0_idx] > 0.0:
        jt0 = wp.vec3(
            _xr_jdot(jrot, g_edge, 0, d0, d1, d2, d3, d4, d5),
            _xr_jdot(jrot, g_edge, 1, d0, d1, d2, d3, d4, d5),
            _xr_jdot(jrot, g_edge, 2, d0, d1, d2, d3, d4, d5),
        )
        dtheta0 = _xr_invI_v(inv_inertia, p0_idx, jt0)
        local_max_corr = wp.max(local_max_corr, wp.length(dtheta0))
        wp.atomic_add(rcorr, p0_idx, dtheta0)
    if qinv[p1_idx] > 0.0:
        jt1 = wp.vec3(
            _xr_jdot(jrot, g_edge, 3, d0, d1, d2, d3, d4, d5),
            _xr_jdot(jrot, g_edge, 4, d0, d1, d2, d3, d4, d5),
            _xr_jdot(jrot, g_edge, 5, d0, d1, d2, d3, d4, d5),
        )
        dtheta1 = _xr_invI_v(inv_inertia, p1_idx, jt1)
        local_max_corr = wp.max(local_max_corr, wp.length(dtheta1))
        wp.atomic_add(rcorr, p1_idx, dtheta1)

    wp.atomic_max(max_correction, rod, local_max_corr)
