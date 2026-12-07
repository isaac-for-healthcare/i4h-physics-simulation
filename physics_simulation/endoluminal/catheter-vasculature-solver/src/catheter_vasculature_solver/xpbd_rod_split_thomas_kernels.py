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

"""Warp kernels of the ``split_thomas`` backend: 3×3 block Thomas solves of the stretch and Darboux systems."""

import warp as wp

from .xpbd_rod_funcs import (
    _xr_bidx_3x3,
    _xr_blk_col_3x3,
    _xr_blk_set_col_3x3,
    _xr_chol,
    _xr_cholsol,
    _xr_invI_v,
    _xr_jidx,
    _xr_load_blk_3x3,
    _xr_load_v3b,
    _xr_m33_mul,
    _xr_m33_sub,
    _xr_m33_t,
    _xr_m33v,
    _xr_store_v3b,
)

# No caller differentiates through these kernels; without adjoints Warp generates and
# compiles about a third of the code (NVBug 7066711). Same setting as rod_linear_system.py.
# CUBIN output keeps the device binary in Warp's kernel cache, so a new process does not
# wait for the driver to JIT the PTX again (Warp uses PTX where CUBIN is unsupported).
wp.set_module_options({"enable_backward": False, "cuda_output": "cubin"})


@wp.kernel
def _xr_block_thomas_3x3(
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    n_edges: int,
    c_blks: wp.array(dtype=wp.float32),
    d_prime: wp.array(dtype=wp.float32),
    x: wp.array(dtype=wp.float32),
):
    """3×3 block Thomas solve for the split-Thomas backend."""
    tid = wp.tid()
    if tid != 0:
        return
    if n_edges <= 0:
        return

    D0 = _xr_load_blk_3x3(diag, 0)
    b0 = _xr_load_v3b(rhs, 0)
    L0 = _xr_chol(D0)

    if n_edges > 1:
        for col in range(3):
            u = _xr_blk_col_3x3(offdiag, 1, col)
            v = _xr_cholsol(L0, u)
            _xr_blk_set_col_3x3(c_blks, 0, col, v)
    else:
        zero = wp.vec3(0.0, 0.0, 0.0)
        for col in range(3):
            _xr_blk_set_col_3x3(c_blks, 0, col, zero)

    d0 = _xr_cholsol(L0, b0)
    _xr_store_v3b(d_prime, 0, d0)

    for i in range(1, n_edges):
        Di = _xr_load_blk_3x3(diag, i)
        Lti = _xr_load_blk_3x3(offdiag, i)
        Cp = _xr_load_blk_3x3(c_blks, i - 1)

        Li = _xr_m33_t(Lti)
        LC = _xr_m33_mul(Li, Cp)
        Ti = _xr_m33_sub(Di, LC)
        Li_factor = _xr_chol(Ti)

        bi = _xr_load_v3b(rhs, i)
        dp = _xr_load_v3b(d_prime, i - 1)
        ld = _xr_m33v(Li, dp)
        bi = bi - ld

        if i < n_edges - 1:
            for col in range(3):
                u = _xr_blk_col_3x3(offdiag, i + 1, col)
                v = _xr_cholsol(Li_factor, u)
                _xr_blk_set_col_3x3(c_blks, i, col, v)
        else:
            zero = wp.vec3(0.0, 0.0, 0.0)
            for col in range(3):
                _xr_blk_set_col_3x3(c_blks, i, col, zero)

        di = _xr_cholsol(Li_factor, bi)
        _xr_store_v3b(d_prime, i, di)

    xn = _xr_load_v3b(d_prime, n_edges - 1)
    _xr_store_v3b(x, n_edges - 1, xn)

    for i in range(n_edges - 2, -1, -1):
        Ci = _xr_load_blk_3x3(c_blks, i)
        x_next = _xr_load_v3b(x, i + 1)
        cx = _xr_m33v(Ci, x_next)
        di = _xr_load_v3b(d_prime, i)
        _xr_store_v3b(x, i, di - cx)


@wp.kernel
def _xr_assemble_stretch_blocks(
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    n_edges: int,
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
):
    """Assemble 3×3 block-tridiagonal system for stretch constraints (split-Thomas)."""
    i = wp.tid()
    if i >= n_edges:
        return
    inv_m0 = inv_mass[i]
    inv_m1 = inv_mass[i + 1]

    for row in range(3):
        for col in range(3):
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
            diag[_xr_bidx_3x3(i, row, col)] = val

    if i == 0:
        for row in range(3):
            for col in range(3):
                offdiag[_xr_bidx_3x3(i, row, col)] = 0.0
        return

    prev = i - 1
    for row in range(3):
        for col in range(3):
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
            offdiag[_xr_bidx_3x3(i, row, col)] = val


@wp.kernel
def _xr_assemble_darboux_blocks(
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    n_edges: int,
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
):
    """Assemble 3×3 block-tridiagonal system for Darboux (bend/twist) constraints (split-Thomas)."""
    i = wp.tid()
    if i >= n_edges:
        return

    for row in range(3):
        for col in range(3):
            val = float(0.0)
            jr0r = wp.vec3(
                jrot[_xr_jidx(i, row + 3, 0)],
                jrot[_xr_jidx(i, row + 3, 1)],
                jrot[_xr_jidx(i, row + 3, 2)],
            )
            jr0c = wp.vec3(
                jrot[_xr_jidx(i, col + 3, 0)],
                jrot[_xr_jidx(i, col + 3, 1)],
                jrot[_xr_jidx(i, col + 3, 2)],
            )
            val += wp.dot(jr0r, _xr_invI_v(inv_inertia, i, jr0c))
            jr1r = wp.vec3(
                jrot[_xr_jidx(i, row + 3, 3)],
                jrot[_xr_jidx(i, row + 3, 4)],
                jrot[_xr_jidx(i, row + 3, 5)],
            )
            jr1c = wp.vec3(
                jrot[_xr_jidx(i, col + 3, 3)],
                jrot[_xr_jidx(i, col + 3, 4)],
                jrot[_xr_jidx(i, col + 3, 5)],
            )
            val += wp.dot(jr1r, _xr_invI_v(inv_inertia, i + 1, jr1c))
            if row == col:
                val += compliance[i * 6 + row + 3] + 1.0e-6
            diag[_xr_bidx_3x3(i, row, col)] = val

    if i == 0:
        for row in range(3):
            for col in range(3):
                offdiag[_xr_bidx_3x3(i, row, col)] = 0.0
        return

    prev = i - 1
    for row in range(3):
        for col in range(3):
            val = float(0.0)
            jp_vec = wp.vec3(
                jrot[_xr_jidx(prev, row + 3, 3)],
                jrot[_xr_jidx(prev, row + 3, 4)],
                jrot[_xr_jidx(prev, row + 3, 5)],
            )
            jc_vec = wp.vec3(
                jrot[_xr_jidx(i, col + 3, 0)],
                jrot[_xr_jidx(i, col + 3, 1)],
                jrot[_xr_jidx(i, col + 3, 2)],
            )
            val += wp.dot(jp_vec, _xr_invI_v(inv_inertia, i, jc_vec))
            offdiag[_xr_bidx_3x3(i, row, col)] = val


@wp.kernel
def _xr_build_rhs_stretch(
    cvals: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    lam_sum: wp.array(dtype=wp.float32),
    n_edges: int,
    rhs: wp.array(dtype=wp.float32),
):
    """Build RHS vector for stretch constraints (first 3 DOFs per edge)."""
    edge = wp.tid()
    if edge >= n_edges:
        return
    for i in range(3):
        idx = edge * 6 + i
        rhs[edge * 3 + i] = -cvals[idx] - compliance[idx] * lam_sum[idx]


@wp.kernel
def _xr_build_rhs_darboux(
    cvals: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    lam_sum: wp.array(dtype=wp.float32),
    n_edges: int,
    rhs: wp.array(dtype=wp.float32),
):
    """Build RHS vector for Darboux constraints (last 3 DOFs per edge)."""
    edge = wp.tid()
    if edge >= n_edges:
        return
    for i in range(3):
        idx = edge * 6 + i + 3
        rhs[edge * 3 + i] = -cvals[idx] - compliance[idx] * lam_sum[idx]


@wp.kernel
def _xr_merge_delta_lambda(
    stretch_dl: wp.array(dtype=wp.float32),
    darboux_dl: wp.array(dtype=wp.float32),
    combined_dl: wp.array(dtype=wp.float32),
    n_edges: int,
):
    """Merge split Δλ arrays (stretch + darboux) into combined 6-vector format."""
    edge = wp.tid()
    if edge >= n_edges:
        return
    for i in range(3):
        combined_dl[edge * 6 + i] = stretch_dl[edge * 3 + i]
    for i in range(3):
        combined_dl[edge * 6 + i + 3] = darboux_dl[edge * 3 + i]
