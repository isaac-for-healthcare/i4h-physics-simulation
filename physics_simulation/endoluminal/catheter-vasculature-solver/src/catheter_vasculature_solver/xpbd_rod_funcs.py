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

"""Warp ``@wp.func`` helpers and constants shared by the XPBD rod solver kernel modules.

Helpers only: this module defines no kernel, so Warp compiles nothing for it. Each kernel
module that calls a helper compiles its own copy."""

import warp as wp

_XPBD_TILE = 64  # tiled Cholesky threshold (n_dofs <= _XPBD_TILE)
_XPBD_BAND_KD = 11  # banded Cholesky half-bandwidth
_XPBD_BAND_LDAB = 34  # banded storage leading dimension (2*KD + KD + 1 = 34)
_XPBD_BLOCK_DIM = 128  # tiled launch block dimension


# ============================================================================
# Warp @wp.func helpers — quaternion operations
# ============================================================================


@wp.func
def _xr_qmul(q1: wp.quat, q2: wp.quat) -> wp.quat:
    return wp.quat(
        q1.w * q2.x + q1.x * q2.w + q1.y * q2.z - q1.z * q2.y,
        q1.w * q2.y - q1.x * q2.z + q1.y * q2.w + q1.z * q2.x,
        q1.w * q2.z + q1.x * q2.y - q1.y * q2.x + q1.z * q2.w,
        q1.w * q2.w - q1.x * q2.x - q1.y * q2.y - q1.z * q2.z,
    )


@wp.func
def _xr_qconj(q: wp.quat) -> wp.quat:
    return wp.quat(-q.x, -q.y, -q.z, q.w)


@wp.func
def _xr_qnorm(q: wp.quat) -> wp.quat:
    n = wp.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if n < 1.0e-8:
        return q
    inv = 1.0 / n
    return wp.quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)


@wp.func
def _xr_qrot(q: wp.quat, v: wp.vec3) -> wp.vec3:
    tx = 2.0 * (q.y * v.z - q.z * v.y)
    ty = 2.0 * (q.z * v.x - q.x * v.z)
    tz = 2.0 * (q.x * v.y - q.y * v.x)
    return wp.vec3(
        v.x + q.w * tx + q.y * tz - q.z * ty,
        v.y + q.w * ty + q.z * tx - q.x * tz,
        v.z + q.w * tz + q.x * ty - q.y * tx,
    )


@wp.func
def _xr_qcorr(q: wp.quat, dtheta: wp.vec3) -> wp.quat:
    nsq = dtheta.x * dtheta.x + dtheta.y * dtheta.y + dtheta.z * dtheta.z
    if nsq < 1.0e-20:
        return q
    cx = 0.5 * (q.w * dtheta.x + q.z * dtheta.y - q.y * dtheta.z)
    cy = 0.5 * (-q.z * dtheta.x + q.w * dtheta.y + q.x * dtheta.z)
    cz = 0.5 * (q.y * dtheta.x - q.x * dtheta.y + q.w * dtheta.z)
    cw = 0.5 * (-q.x * dtheta.x - q.y * dtheta.y - q.z * dtheta.z)
    return _xr_qnorm(wp.quat(q.x + cx, q.y + cy, q.z + cz, q.w + cw))


# ============================================================================
# Warp @wp.func helpers — Jacobian indexing
# ============================================================================


@wp.func
def _xr_jidx(edge: int, row: int, col: int) -> int:
    return edge * 36 + row * 6 + col


# ============================================================================
# Warp @wp.func helpers — 3×3 matrix operations
# ============================================================================


@wp.func
def _xr_m33_add(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    return wp.mat33(
        a[0, 0] + b[0, 0],
        a[0, 1] + b[0, 1],
        a[0, 2] + b[0, 2],
        a[1, 0] + b[1, 0],
        a[1, 1] + b[1, 1],
        a[1, 2] + b[1, 2],
        a[2, 0] + b[2, 0],
        a[2, 1] + b[2, 1],
        a[2, 2] + b[2, 2],
    )


@wp.func
def _xr_m33_sub(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    return wp.mat33(
        a[0, 0] - b[0, 0],
        a[0, 1] - b[0, 1],
        a[0, 2] - b[0, 2],
        a[1, 0] - b[1, 0],
        a[1, 1] - b[1, 1],
        a[1, 2] - b[1, 2],
        a[2, 0] - b[2, 0],
        a[2, 1] - b[2, 1],
        a[2, 2] - b[2, 2],
    )


@wp.func
def _xr_m33_mul(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    return wp.mat33(
        a[0, 0] * b[0, 0] + a[0, 1] * b[1, 0] + a[0, 2] * b[2, 0],
        a[0, 0] * b[0, 1] + a[0, 1] * b[1, 1] + a[0, 2] * b[2, 1],
        a[0, 0] * b[0, 2] + a[0, 1] * b[1, 2] + a[0, 2] * b[2, 2],
        a[1, 0] * b[0, 0] + a[1, 1] * b[1, 0] + a[1, 2] * b[2, 0],
        a[1, 0] * b[0, 1] + a[1, 1] * b[1, 1] + a[1, 2] * b[2, 1],
        a[1, 0] * b[0, 2] + a[1, 1] * b[1, 2] + a[1, 2] * b[2, 2],
        a[2, 0] * b[0, 0] + a[2, 1] * b[1, 0] + a[2, 2] * b[2, 0],
        a[2, 0] * b[0, 1] + a[2, 1] * b[1, 1] + a[2, 2] * b[2, 1],
        a[2, 0] * b[0, 2] + a[2, 1] * b[1, 2] + a[2, 2] * b[2, 2],
    )


@wp.func
def _xr_m33v(a: wp.mat33, v: wp.vec3) -> wp.vec3:
    return wp.vec3(
        a[0, 0] * v[0] + a[0, 1] * v[1] + a[0, 2] * v[2],
        a[1, 0] * v[0] + a[1, 1] * v[1] + a[1, 2] * v[2],
        a[2, 0] * v[0] + a[2, 1] * v[1] + a[2, 2] * v[2],
    )


@wp.func
def _xr_m33_t(a: wp.mat33) -> wp.mat33:
    return wp.mat33(
        a[0, 0],
        a[1, 0],
        a[2, 0],
        a[0, 1],
        a[1, 1],
        a[2, 1],
        a[0, 2],
        a[1, 2],
        a[2, 2],
    )


@wp.func
def _xr_chol(a: wp.mat33) -> wp.mat33:
    eps = 1.0e-9
    l00 = wp.sqrt(wp.max(a[0, 0], eps))
    l10 = a[1, 0] / l00
    l20 = a[2, 0] / l00
    l11 = wp.sqrt(wp.max(a[1, 1] - l10 * l10, eps))
    l21 = (a[2, 1] - l20 * l10) / l11
    l22 = wp.sqrt(wp.max(a[2, 2] - l20 * l20 - l21 * l21, eps))
    return wp.mat33(l00, 0.0, 0.0, l10, l11, 0.0, l20, l21, l22)


@wp.func
def _xr_solvL(L: wp.mat33, b: wp.vec3) -> wp.vec3:
    y0 = b[0] / L[0, 0]
    y1 = (b[1] - L[1, 0] * y0) / L[1, 1]
    y2 = (b[2] - L[2, 0] * y0 - L[2, 1] * y1) / L[2, 2]
    return wp.vec3(y0, y1, y2)


@wp.func
def _xr_solvU(L: wp.mat33, b: wp.vec3) -> wp.vec3:
    x2 = b[2] / L[2, 2]
    x1 = (b[1] - L[2, 1] * x2) / L[1, 1]
    x0 = (b[0] - L[1, 0] * x1 - L[2, 0] * x2) / L[0, 0]
    return wp.vec3(x0, x1, x2)


@wp.func
def _xr_cholsol(L: wp.mat33, b: wp.vec3) -> wp.vec3:
    return _xr_solvU(L, _xr_solvL(L, b))


# ============================================================================
# Warp @wp.func helpers — inverse inertia
# ============================================================================


@wp.func
def _xr_invI_v(inv_inertia: wp.array(dtype=wp.float32), idx: int, v: wp.vec3) -> wp.vec3:
    b = idx * 9
    return wp.vec3(
        inv_inertia[b + 0] * v.x + inv_inertia[b + 1] * v.y + inv_inertia[b + 2] * v.z,
        inv_inertia[b + 3] * v.x + inv_inertia[b + 4] * v.y + inv_inertia[b + 5] * v.z,
        inv_inertia[b + 6] * v.x + inv_inertia[b + 7] * v.y + inv_inertia[b + 8] * v.z,
    )


# ============================================================================
# Warp @wp.func helpers — 6×6 block operations (stored as 4 × mat33)
# ============================================================================


@wp.func
def _xr_bidx(block: int, row: int, col: int) -> int:
    return block * 36 + row * 6 + col


@wp.func
def _xr_load_blk(blks: wp.array(dtype=wp.float32), blk: int) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    base = blk * 36
    A = wp.mat33(
        blks[base + 0],
        blks[base + 1],
        blks[base + 2],
        blks[base + 6],
        blks[base + 7],
        blks[base + 8],
        blks[base + 12],
        blks[base + 13],
        blks[base + 14],
    )
    B = wp.mat33(
        blks[base + 3],
        blks[base + 4],
        blks[base + 5],
        blks[base + 9],
        blks[base + 10],
        blks[base + 11],
        blks[base + 15],
        blks[base + 16],
        blks[base + 17],
    )
    C = wp.mat33(
        blks[base + 18],
        blks[base + 19],
        blks[base + 20],
        blks[base + 24],
        blks[base + 25],
        blks[base + 26],
        blks[base + 30],
        blks[base + 31],
        blks[base + 32],
    )
    D = wp.mat33(
        blks[base + 21],
        blks[base + 22],
        blks[base + 23],
        blks[base + 27],
        blks[base + 28],
        blks[base + 29],
        blks[base + 33],
        blks[base + 34],
        blks[base + 35],
    )
    return A, B, C, D


@wp.func
def _xr_store_blk(
    blks: wp.array(dtype=wp.float32),
    blk: int,
    A: wp.mat33,
    B: wp.mat33,
    C: wp.mat33,
    D: wp.mat33,
):
    base = blk * 36
    blks[base + 0] = A[0, 0]
    blks[base + 1] = A[0, 1]
    blks[base + 2] = A[0, 2]
    blks[base + 3] = B[0, 0]
    blks[base + 4] = B[0, 1]
    blks[base + 5] = B[0, 2]
    blks[base + 6] = A[1, 0]
    blks[base + 7] = A[1, 1]
    blks[base + 8] = A[1, 2]
    blks[base + 9] = B[1, 0]
    blks[base + 10] = B[1, 1]
    blks[base + 11] = B[1, 2]
    blks[base + 12] = A[2, 0]
    blks[base + 13] = A[2, 1]
    blks[base + 14] = A[2, 2]
    blks[base + 15] = B[2, 0]
    blks[base + 16] = B[2, 1]
    blks[base + 17] = B[2, 2]
    blks[base + 18] = C[0, 0]
    blks[base + 19] = C[0, 1]
    blks[base + 20] = C[0, 2]
    blks[base + 21] = D[0, 0]
    blks[base + 22] = D[0, 1]
    blks[base + 23] = D[0, 2]
    blks[base + 24] = C[1, 0]
    blks[base + 25] = C[1, 1]
    blks[base + 26] = C[1, 2]
    blks[base + 27] = D[1, 0]
    blks[base + 28] = D[1, 1]
    blks[base + 29] = D[1, 2]
    blks[base + 30] = C[2, 0]
    blks[base + 31] = C[2, 1]
    blks[base + 32] = C[2, 2]
    blks[base + 33] = D[2, 0]
    blks[base + 34] = D[2, 1]
    blks[base + 35] = D[2, 2]


@wp.func
def _xr_load_v6(vals: wp.array(dtype=wp.float32), blk: int) -> tuple[wp.vec3, wp.vec3]:
    base = blk * 6
    return (
        wp.vec3(vals[base + 0], vals[base + 1], vals[base + 2]),
        wp.vec3(vals[base + 3], vals[base + 4], vals[base + 5]),
    )


@wp.func
def _xr_store_v6(vals: wp.array(dtype=wp.float32), blk: int, v0: wp.vec3, v1: wp.vec3):
    base = blk * 6
    vals[base + 0] = v0[0]
    vals[base + 1] = v0[1]
    vals[base + 2] = v0[2]
    vals[base + 3] = v1[0]
    vals[base + 4] = v1[1]
    vals[base + 5] = v1[2]


@wp.func
def _xr_blk_col(blks: wp.array(dtype=wp.float32), blk: int, col: int) -> tuple[wp.vec3, wp.vec3]:
    base = blk * 36
    v0 = wp.vec3(blks[base + 0 * 6 + col], blks[base + 1 * 6 + col], blks[base + 2 * 6 + col])
    v1 = wp.vec3(blks[base + 3 * 6 + col], blks[base + 4 * 6 + col], blks[base + 5 * 6 + col])
    return v0, v1


@wp.func
def _xr_blk_set_col(
    blks: wp.array(dtype=wp.float32),
    blk: int,
    col: int,
    v0: wp.vec3,
    v1: wp.vec3,
):
    base = blk * 36
    blks[base + 0 * 6 + col] = v0[0]
    blks[base + 1 * 6 + col] = v0[1]
    blks[base + 2 * 6 + col] = v0[2]
    blks[base + 3 * 6 + col] = v1[0]
    blks[base + 4 * 6 + col] = v1[1]
    blks[base + 5 * 6 + col] = v1[2]


@wp.func
def _xr_blk_mul(
    A: wp.mat33,
    B: wp.mat33,
    C: wp.mat33,
    D: wp.mat33,
    E: wp.mat33,
    F: wp.mat33,
    G: wp.mat33,
    H: wp.mat33,
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    return (
        _xr_m33_add(_xr_m33_mul(A, E), _xr_m33_mul(B, G)),
        _xr_m33_add(_xr_m33_mul(A, F), _xr_m33_mul(B, H)),
        _xr_m33_add(_xr_m33_mul(C, E), _xr_m33_mul(D, G)),
        _xr_m33_add(_xr_m33_mul(C, F), _xr_m33_mul(D, H)),
    )


@wp.func
def _xr_blk_sub(
    A: wp.mat33,
    B: wp.mat33,
    C: wp.mat33,
    D: wp.mat33,
    E: wp.mat33,
    F: wp.mat33,
    G: wp.mat33,
    H: wp.mat33,
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    return (_xr_m33_sub(A, E), _xr_m33_sub(B, F), _xr_m33_sub(C, G), _xr_m33_sub(D, H))


@wp.func
def _xr_blk_mv(
    A: wp.mat33,
    B: wp.mat33,
    C: wp.mat33,
    D: wp.mat33,
    v0: wp.vec3,
    v1: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
    top = _xr_m33v(A, v0) + _xr_m33v(B, v1)
    bot = _xr_m33v(C, v0) + _xr_m33v(D, v1)
    return top, bot


@wp.func
def _xr_blk_solve(
    A: wp.mat33,
    B: wp.mat33,
    C: wp.mat33,
    D: wp.mat33,
    b0: wp.vec3,
    b1: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
    L11 = _xr_chol(A)
    c0 = wp.vec3(C[0, 0], C[0, 1], C[0, 2])
    c1 = wp.vec3(C[1, 0], C[1, 1], C[1, 2])
    c2 = wp.vec3(C[2, 0], C[2, 1], C[2, 2])
    y0 = _xr_solvL(L11, c0)
    y1 = _xr_solvL(L11, c1)
    y2 = _xr_solvL(L11, c2)
    L21 = wp.mat33(y0[0], y0[1], y0[2], y1[0], y1[1], y1[2], y2[0], y2[1], y2[2])
    L21t = _xr_m33_t(L21)
    S = _xr_m33_sub(D, _xr_m33_mul(L21, L21t))
    L22 = _xr_chol(S)
    yb0 = _xr_solvL(L11, b0)
    tmp = b1 - _xr_m33v(L21, yb0)
    yb1 = _xr_solvL(L22, tmp)
    x1 = _xr_solvU(L22, yb1)
    x0 = _xr_solvU(L11, yb0 - _xr_m33v(L21t, x1))
    return x0, x1


# ============================================================================
# Warp @wp.func helpers — 3×3 block storage (for split-Thomas backend)
# ============================================================================


@wp.func
def _xr_bidx_3x3(block: int, row: int, col: int) -> int:
    return block * 9 + row * 3 + col


@wp.func
def _xr_load_blk_3x3(blocks: wp.array(dtype=wp.float32), block: int) -> wp.mat33:
    base = block * 9
    return wp.mat33(
        blocks[base + 0],
        blocks[base + 1],
        blocks[base + 2],
        blocks[base + 3],
        blocks[base + 4],
        blocks[base + 5],
        blocks[base + 6],
        blocks[base + 7],
        blocks[base + 8],
    )


@wp.func
def _xr_load_v3b(values: wp.array(dtype=wp.float32), block: int) -> wp.vec3:
    base = block * 3
    return wp.vec3(values[base], values[base + 1], values[base + 2])


@wp.func
def _xr_store_v3b(values: wp.array(dtype=wp.float32), block: int, v: wp.vec3):
    base = block * 3
    values[base] = v[0]
    values[base + 1] = v[1]
    values[base + 2] = v[2]


@wp.func
def _xr_blk_col_3x3(blocks: wp.array(dtype=wp.float32), block: int, col: int) -> wp.vec3:
    base = block * 9
    return wp.vec3(
        blocks[base + 0 * 3 + col],
        blocks[base + 1 * 3 + col],
        blocks[base + 2 * 3 + col],
    )


@wp.func
def _xr_blk_set_col_3x3(blocks: wp.array(dtype=wp.float32), block: int, col: int, v: wp.vec3):
    base = block * 9
    blocks[base + 0 * 3 + col] = v[0]
    blocks[base + 1 * 3 + col] = v[1]
    blocks[base + 2 * 3 + col] = v[2]


# ============================================================================
# Warp @wp.func helpers — Jacobian dot-product for corrections
# ============================================================================


@wp.func
def _xr_jdot(
    J: wp.array(dtype=wp.float32),
    edge: int,
    col: int,
    d0: float,
    d1: float,
    d2: float,
    d3: float,
    d4: float,
    d5: float,
) -> float:
    return (
        J[_xr_jidx(edge, 0, col)] * d0
        + J[_xr_jidx(edge, 1, col)] * d1
        + J[_xr_jidx(edge, 2, col)] * d2
        + J[_xr_jidx(edge, 3, col)] * d3
        + J[_xr_jidx(edge, 4, col)] * d4
        + J[_xr_jidx(edge, 5, col)] * d5
    )
