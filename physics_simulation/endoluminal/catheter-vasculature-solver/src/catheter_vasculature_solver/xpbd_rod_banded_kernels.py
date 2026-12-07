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

"""Warp kernels of the ``banded_cholesky`` backend: banded JMJT assembly and the banded Cholesky solve."""

import warp as wp

from .xpbd_rod_funcs import (
    _XPBD_BAND_KD,
    _xr_invI_v,
    _xr_jidx,
)

# No caller differentiates through these kernels; without adjoints Warp generates and
# compiles about a third of the code (NVBug 7066711). Same setting as rod_linear_system.py.
# CUBIN output keeps the device binary in Warp's kernel cache, so a new process does not
# wait for the driver to JIT the PTX again (Warp uses PTX where CUBIN is unsupported).
wp.set_module_options({"enable_backward": False, "cuda_output": "cubin"})


@wp.kernel
def _xr_zero_2d(arr: wp.array2d(dtype=wp.float32), rows: int, cols: int):
    tid = wp.tid()
    if tid < rows * cols:
        row = tid // cols
        col = tid - row * cols
        arr[row, col] = 0.0


@wp.kernel
def _xr_spbsv_u11_1rhs(
    n: int,
    ab: wp.array2d(dtype=wp.float32),
    b: wp.array(dtype=wp.float32),
):
    """Banded Cholesky solve (in-place factorization + solve, upper triangular LAPACK format)."""
    tid = wp.tid()
    if tid != 0:
        return

    REL_TOL = float(1.0e-8)
    ABS_FLOOR = float(1.0e-12)
    max_diag = float(0.0)

    for j in range(n):
        sum_val = float(0.0)
        kmax = j if j < _XPBD_BAND_KD else _XPBD_BAND_KD
        for k in range(1, kmax + 1):
            u = ab[_XPBD_BAND_KD - k, j]
            sum_val += u * u

        ajj = ab[_XPBD_BAND_KD, j] - sum_val
        orig_diag = ab[_XPBD_BAND_KD, j]
        if orig_diag > max_diag:
            max_diag = orig_diag

        tol = REL_TOL * max_diag
        if tol < ABS_FLOOR:
            tol = ABS_FLOOR
        if ajj <= tol:
            ajj = tol

        ujj = wp.sqrt(ajj)
        ab[_XPBD_BAND_KD, j] = ujj

        imax = (n - j - 1) if (n - j - 1) < _XPBD_BAND_KD else _XPBD_BAND_KD
        for i in range(1, imax + 1):
            dot = float(0.0)
            k2max = _XPBD_BAND_KD - i
            if k2max > j:
                k2max = j
            if k2max < 0:
                k2max = 0
            for k in range(1, k2max + 1):
                dot += ab[_XPBD_BAND_KD - k, j] * ab[_XPBD_BAND_KD - i - k, j + i]
            aji = ab[_XPBD_BAND_KD - i, j + i] - dot
            ab[_XPBD_BAND_KD - i, j + i] = aji / ujj

    for i in range(n):
        sum_val = float(0.0)
        k0 = 0 if i < _XPBD_BAND_KD else i - _XPBD_BAND_KD
        for k in range(k0, i):
            sum_val += ab[_XPBD_BAND_KD + k - i, i] * b[k]
        b[i] = (b[i] - sum_val) / ab[_XPBD_BAND_KD, i]

    for i in range(n - 1, -1, -1):
        sum_val = float(0.0)
        k1 = i + _XPBD_BAND_KD if i + _XPBD_BAND_KD < n else n - 1
        for k in range(i + 1, k1 + 1):
            sum_val += ab[_XPBD_BAND_KD + i - k, k] * b[k]
        b[i] = (b[i] - sum_val) / ab[_XPBD_BAND_KD, i]


@wp.kernel
def _xr_assemble_jmjt_banded(
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    n_dofs: int,
    ab: wp.array2d(dtype=wp.float32),
):
    """Banded JMJT assembly (upper triangular LAPACK banded format)."""
    i = wp.tid()
    block_start = 6 * i
    if block_start >= n_dofs:
        return
    inv_m0 = inv_mass[i]
    inv_m1 = inv_mass[i + 1]

    for row in range(6):
        for col in range(6):
            val = float(0.0)
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k)] * inv_m0 * jpos[_xr_jidx(i, col, k)]
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k + 3)] * inv_m1 * jpos[_xr_jidx(i, col, k + 3)]
            jr0r = wp.vec3(jrot[_xr_jidx(i, row, 0)], jrot[_xr_jidx(i, row, 1)], jrot[_xr_jidx(i, row, 2)])
            jr0c = wp.vec3(jrot[_xr_jidx(i, col, 0)], jrot[_xr_jidx(i, col, 1)], jrot[_xr_jidx(i, col, 2)])
            val += wp.dot(jr0r, _xr_invI_v(inv_inertia, i, jr0c))
            jr1r = wp.vec3(jrot[_xr_jidx(i, row, 3)], jrot[_xr_jidx(i, row, 4)], jrot[_xr_jidx(i, row, 5)])
            jr1c = wp.vec3(jrot[_xr_jidx(i, col, 3)], jrot[_xr_jidx(i, col, 4)], jrot[_xr_jidx(i, col, 5)])
            val += wp.dot(jr1r, _xr_invI_v(inv_inertia, i + 1, jr1c))
            if row == col:
                val += compliance[i * 6 + row] + 1.0e-6
            row_idx = block_start + row
            col_idx = block_start + col
            if row_idx <= col_idx:
                band_row = _XPBD_BAND_KD + row_idx - col_idx
                if band_row >= 0 and band_row <= _XPBD_BAND_KD:
                    ab[band_row, col_idx] = val

    if i > 0:
        prev = i - 1
        prev_block = block_start - 6
        for row in range(6):
            for col in range(6):
                val = float(0.0)
                for k in range(3):
                    val += jpos[_xr_jidx(prev, row, k + 3)] * inv_m0 * jpos[_xr_jidx(i, col, k)]
                jp_vec = wp.vec3(
                    jrot[_xr_jidx(prev, row, 3)],
                    jrot[_xr_jidx(prev, row, 4)],
                    jrot[_xr_jidx(prev, row, 5)],
                )
                jc_vec = wp.vec3(
                    jrot[_xr_jidx(i, col, 0)],
                    jrot[_xr_jidx(i, col, 1)],
                    jrot[_xr_jidx(i, col, 2)],
                )
                val += wp.dot(jp_vec, _xr_invI_v(inv_inertia, i, jc_vec))
                row_idx = prev_block + row
                col_idx = block_start + col
                band_row = _XPBD_BAND_KD + row_idx - col_idx
                if band_row >= 0 and band_row <= _XPBD_BAND_KD:
                    ab[band_row, col_idx] = val
