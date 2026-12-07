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

"""Warp kernels that no solver path launches (6×6 block Thomas, dense tiled Cholesky).

Nothing imports this module, so Warp never compiles it. Kept with their original code for
the maintainers to keep or delete."""

import warp as wp

from .xpbd_rod_funcs import (
    _XPBD_TILE,
    _xr_blk_col,
    _xr_blk_mul,
    _xr_blk_mv,
    _xr_blk_set_col,
    _xr_blk_solve,
    _xr_blk_sub,
    _xr_invI_v,
    _xr_jidx,
    _xr_load_blk,
    _xr_load_v6,
    _xr_m33_t,
    _xr_store_v6,
)

# No caller differentiates through these kernels; without adjoints Warp generates and
# compiles about a third of the code (NVBug 7066711). Same setting as rod_linear_system.py.
# CUBIN output keeps the device binary in Warp's kernel cache, so a new process does not
# wait for the driver to JIT the PTX again (Warp uses PTX where CUBIN is unsupported).
wp.set_module_options({"enable_backward": False, "cuda_output": "cubin"})


@wp.kernel
def _xr_block_thomas(
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    n_edges: int,
    c_blks: wp.array(dtype=wp.float32),
    d_prime: wp.array(dtype=wp.float32),
    x: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    if tid != 0:
        return
    if n_edges <= 0:
        return

    A0, B0, C0, D0 = _xr_load_blk(diag, 0)
    b0, b1 = _xr_load_v6(rhs, 0)

    if n_edges > 1:
        for col in range(6):
            u0, u1 = _xr_blk_col(offdiag, 1, col)
            s0, s1 = _xr_blk_solve(A0, B0, C0, D0, u0, u1)
            _xr_blk_set_col(c_blks, 0, col, s0, s1)
    else:
        z = wp.vec3(0.0, 0.0, 0.0)
        for col in range(6):
            _xr_blk_set_col(c_blks, 0, col, z, z)

    d0, d1 = _xr_blk_solve(A0, B0, C0, D0, b0, b1)
    _xr_store_v6(d_prime, 0, d0, d1)

    for i in range(1, n_edges):
        DiA, DiB, DiC, DiD = _xr_load_blk(diag, i)
        LtA, LtB, LtC, LtD = _xr_load_blk(offdiag, i)
        CpA, CpB, CpC, CpD = _xr_load_blk(c_blks, i - 1)

        LiA = _xr_m33_t(LtA)
        LiB = _xr_m33_t(LtC)
        LiC = _xr_m33_t(LtB)
        LiD = _xr_m33_t(LtD)

        LCA, LCB, LCC, LCD = _xr_blk_mul(LiA, LiB, LiC, LiD, CpA, CpB, CpC, CpD)
        TiA, TiB, TiC, TiD = _xr_blk_sub(DiA, DiB, DiC, DiD, LCA, LCB, LCC, LCD)

        bi0, bi1 = _xr_load_v6(rhs, i)
        dp0, dp1 = _xr_load_v6(d_prime, i - 1)
        ld0, ld1 = _xr_blk_mv(LiA, LiB, LiC, LiD, dp0, dp1)
        bi0 = bi0 - ld0
        bi1 = bi1 - ld1

        if i < n_edges - 1:
            for col in range(6):
                u0, u1 = _xr_blk_col(offdiag, i + 1, col)
                s0, s1 = _xr_blk_solve(TiA, TiB, TiC, TiD, u0, u1)
                _xr_blk_set_col(c_blks, i, col, s0, s1)
        else:
            z = wp.vec3(0.0, 0.0, 0.0)
            for col in range(6):
                _xr_blk_set_col(c_blks, i, col, z, z)

        di0, di1 = _xr_blk_solve(TiA, TiB, TiC, TiD, bi0, bi1)
        _xr_store_v6(d_prime, i, di0, di1)

    dn0, dn1 = _xr_load_v6(d_prime, n_edges - 1)
    _xr_store_v6(x, n_edges - 1, dn0, dn1)
    for i in range(n_edges - 2, -1, -1):
        CiA, CiB, CiC, CiD = _xr_load_blk(c_blks, i)
        xn0, xn1 = _xr_load_v6(x, i + 1)
        cx0, cx1 = _xr_blk_mv(CiA, CiB, CiC, CiD, xn0, xn1)
        di0, di1 = _xr_load_v6(d_prime, i)
        _xr_store_v6(x, i, di0 - cx0, di1 - cx1)


@wp.kernel
def _xr_cholesky_solve_tile(
    A: wp.array2d(dtype=wp.float32),
    b: wp.array(dtype=wp.float32),
    x: wp.array(dtype=wp.float32),
):
    """Tiled Cholesky solve for small dense systems (n_dofs <= _XPBD_TILE)."""
    a_tile = wp.tile_load(A, shape=(_XPBD_TILE, _XPBD_TILE))
    b_tile = wp.tile_load(b, shape=_XPBD_TILE)
    L = wp.tile_cholesky(a_tile)
    x_tile = wp.tile_cholesky_solve(L, b_tile)
    wp.tile_store(x, x_tile)


@wp.kernel
def _xr_assemble_jmjt_dense(
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    n_dofs: int,
    A: wp.array2d(dtype=wp.float32),
):
    """Dense JMJT assembly for the tiled-Cholesky path."""
    i = wp.tid()
    block_start = 6 * i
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
            if row_idx < n_dofs and col_idx < n_dofs:
                A[row_idx, col_idx] = val

    if i > 0:
        prev = i - 1
        prev_block = 6 * prev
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
                if row_idx < n_dofs and col_idx < n_dofs:
                    A[row_idx, col_idx] = val
                row_idx2 = block_start + col
                col_idx2 = prev_block + row
                if row_idx2 < n_dofs and col_idx2 < n_dofs:
                    A[row_idx2, col_idx2] = val


@wp.kernel
def _xr_pad_diagonal(
    A: wp.array2d(dtype=wp.float32),
    n_dofs: int,
    tile: int,
):
    """Pad unused DOFs on the diagonal with 1s for the tiled Cholesky solver."""
    i = wp.tid()
    if i >= n_dofs and i < tile:
        A[i, i] = 1.0


@wp.kernel
def _xr_block_thomas_batched(
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    edge_offsets: wp.array(dtype=wp.int32),
    n_envs: int,
    c_blks: wp.array(dtype=wp.float32),
    d_prime: wp.array(dtype=wp.float32),
    x: wp.array(dtype=wp.float32),
):
    """Batched block-Thomas solve: one GPU thread per rod, all rods in parallel.

    Each thread (one per rod) walks its own [edge_offsets[r], edge_offsets[r+1])
    range of edges. This is the change that turns N×rod_solve_time into
    O(rod_solve_time) when N rods are solved together.
    """
    rod = wp.tid()
    if rod >= n_envs:
        return

    e_start = edge_offsets[rod]
    e_end = edge_offsets[rod + 1]
    n_edges = e_end - e_start

    if n_edges <= 0:
        return

    # Forward sweep — first edge
    A0, B0, C0, D0 = _xr_load_blk(diag, e_start + 0)
    b0, b1 = _xr_load_v6(rhs, e_start + 0)

    if n_edges > 1:
        for col in range(6):
            u0, u1 = _xr_blk_col(offdiag, e_start + 1, col)
            s0, s1 = _xr_blk_solve(A0, B0, C0, D0, u0, u1)
            _xr_blk_set_col(c_blks, e_start + 0, col, s0, s1)
    else:
        z = wp.vec3(0.0, 0.0, 0.0)
        for col in range(6):
            _xr_blk_set_col(c_blks, e_start + 0, col, z, z)

    d0, d1 = _xr_blk_solve(A0, B0, C0, D0, b0, b1)
    _xr_store_v6(d_prime, e_start + 0, d0, d1)

    # Forward sweep — remaining edges
    for li in range(1, n_edges):
        gi = e_start + li
        DiA, DiB, DiC, DiD = _xr_load_blk(diag, gi)
        LtA, LtB, LtC, LtD = _xr_load_blk(offdiag, gi)
        CpA, CpB, CpC, CpD = _xr_load_blk(c_blks, gi - 1)

        LiA = _xr_m33_t(LtA)
        LiB = _xr_m33_t(LtC)
        LiC = _xr_m33_t(LtB)
        LiD = _xr_m33_t(LtD)

        LCA, LCB, LCC, LCD = _xr_blk_mul(LiA, LiB, LiC, LiD, CpA, CpB, CpC, CpD)
        TiA, TiB, TiC, TiD = _xr_blk_sub(DiA, DiB, DiC, DiD, LCA, LCB, LCC, LCD)

        bi0, bi1 = _xr_load_v6(rhs, gi)
        dp0, dp1 = _xr_load_v6(d_prime, gi - 1)
        ld0, ld1 = _xr_blk_mv(LiA, LiB, LiC, LiD, dp0, dp1)
        bi0 = bi0 - ld0
        bi1 = bi1 - ld1

        if li < n_edges - 1:
            for col in range(6):
                u0, u1 = _xr_blk_col(offdiag, gi + 1, col)
                s0, s1 = _xr_blk_solve(TiA, TiB, TiC, TiD, u0, u1)
                _xr_blk_set_col(c_blks, gi, col, s0, s1)
        else:
            z = wp.vec3(0.0, 0.0, 0.0)
            for col in range(6):
                _xr_blk_set_col(c_blks, gi, col, z, z)

        di0, di1 = _xr_blk_solve(TiA, TiB, TiC, TiD, bi0, bi1)
        _xr_store_v6(d_prime, gi, di0, di1)

    # Back substitution
    last = e_start + n_edges - 1
    dn0, dn1 = _xr_load_v6(d_prime, last)
    _xr_store_v6(x, last, dn0, dn1)
    for li in range(n_edges - 2, -1, -1):
        gi = e_start + li
        CiA, CiB, CiC, CiD = _xr_load_blk(c_blks, gi)
        xn0, xn1 = _xr_load_v6(x, gi + 1)
        cx0, cx1 = _xr_blk_mv(CiA, CiB, CiC, CiD, xn0, xn1)
        di0, di1 = _xr_load_v6(d_prime, gi)
        _xr_store_v6(x, gi, di0 - cx0, di1 - cx1)
