# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block cyclic reduction (CR) for the rod's SPD block-tridiagonal solve.

Same system as ``thomas``: diagonal blocks ``diag_blocks[i]`` and super-diagonal ``offdiag_blocks[i]`` coupling
edge ``i - 1`` to ``i`` (zero for local edge 0). CR is block Cholesky in odd-even order, so it keeps the backward
stability ``thomas`` has on these systems; parallel cyclic reduction (every row reduced at every level) does not,
and its float32 residual on the catheter's stretch rows stops the settling. Reduction at stride ``s`` folds rows
``i - s`` and ``i + s`` into every row ``i = 2s - 1 (mod 2s)``; back substitution then recovers the folded rows
from the coarser level, one thread per active row. ``ceil(log2(Ed))`` levels each way, against the
``Ed``-long serial recurrence of ``thomas`` on one thread per env.

The rows are Jacobi-scaled to a unit diagonal first: the stretch rows sit about six orders above the bend rows.

``cr_fused`` runs ``cr_init`` and every level for one env in one thread block. Each level launch costs a full round
trip through global memory for a handful of rows, so at 16 to 64 envs the fused solve is about twice as fast.
"""

import warp as wp
from i4h_physics.systems.rods.rod_direct_kernels import (
    block_factor,
    block_mul_vec,
    block_solve_factored,
    block_sub,
    load_block,
    load_vec,
    mat33_mul,
    store_vec,
)


@wp.func
def _block_transpose(
    A: wp.mat33, B: wp.mat33, C: wp.mat33, D: wp.mat33
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    """Transpose a 2x2 block matrix (each block is 3x3)."""
    return wp.transpose(A), wp.transpose(C), wp.transpose(B), wp.transpose(D)


@wp.func
def _block_mul4(
    A: wp.mat33, B: wp.mat33, C: wp.mat33, D: wp.mat33, E: wp.mat33, F: wp.mat33, G: wp.mat33, H: wp.mat33
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    """Multiply two 2x2 block matrices (each block is 3x3)."""
    return (
        mat33_mul(A, E) + mat33_mul(B, G),
        mat33_mul(A, F) + mat33_mul(B, H),
        mat33_mul(C, E) + mat33_mul(D, G),
        mat33_mul(C, F) + mat33_mul(D, H),
    )


@wp.func
def _store_block(blocks: wp.array(dtype=wp.float32), block: int, A: wp.mat33, B: wp.mat33, C: wp.mat33, D: wp.mat33):
    """Store four 3x3 matrices as a 6x6 block."""
    base = block * 36
    for r in range(3):
        for c in range(3):
            blocks[base + r * 6 + c] = A[r, c]
            blocks[base + r * 6 + 3 + c] = B[r, c]
            blocks[base + (r + 3) * 6 + c] = C[r, c]
            blocks[base + (r + 3) * 6 + 3 + c] = D[r, c]


@wp.func
def _block_solve_matrix(
    L11: wp.mat33, L21: wp.mat33, L22: wp.mat33, YA: wp.mat33, YB: wp.mat33, YC: wp.mat33, YD: wp.mat33
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    """Solve ``M X = Y`` column by column with the factors of ``block_factor``."""
    tA = wp.transpose(YA)
    tB = wp.transpose(YB)
    tC = wp.transpose(YC)
    tD = wp.transpose(YD)
    a0, c0 = block_solve_factored(L11, L21, L22, tA[0], tC[0])
    a1, c1 = block_solve_factored(L11, L21, L22, tA[1], tC[1])
    a2, c2 = block_solve_factored(L11, L21, L22, tA[2], tC[2])
    b0, d0 = block_solve_factored(L11, L21, L22, tB[0], tD[0])
    b1, d1 = block_solve_factored(L11, L21, L22, tB[1], tD[1])
    b2, d2 = block_solve_factored(L11, L21, L22, tB[2], tD[2])
    return (
        wp.matrix_from_cols(a0, a1, a2),
        wp.matrix_from_cols(b0, b1, b2),
        wp.matrix_from_cols(c0, c1, c2),
        wp.matrix_from_cols(d0, d1, d2),
    )


@wp.func
def _jacobi_scale(diag_blocks: wp.array(dtype=wp.float32), block: int) -> tuple[wp.vec3, wp.vec3]:
    """``1 / sqrt(M_rr)`` for the six rows of a diagonal block."""
    base = block * 36
    s0 = wp.vec3(1.0 / wp.sqrt(wp.max(diag_blocks[base + 0], 1.0e-30)),
                 1.0 / wp.sqrt(wp.max(diag_blocks[base + 7], 1.0e-30)),
                 1.0 / wp.sqrt(wp.max(diag_blocks[base + 14], 1.0e-30)))
    s1 = wp.vec3(1.0 / wp.sqrt(wp.max(diag_blocks[base + 21], 1.0e-30)),
                 1.0 / wp.sqrt(wp.max(diag_blocks[base + 28], 1.0e-30)),
                 1.0 / wp.sqrt(wp.max(diag_blocks[base + 35], 1.0e-30)))
    return s0, s1


@wp.func
def _scale_block(
    A: wp.mat33, B: wp.mat33, C: wp.mat33, D: wp.mat33, l0: wp.vec3, l1: wp.vec3, r0: wp.vec3, r1: wp.vec3
) -> tuple[wp.mat33, wp.mat33, wp.mat33, wp.mat33]:
    """``diag(l) M diag(r)`` for a 2x2 block matrix."""
    L0, L1, R0, R1 = wp.diag(l0), wp.diag(l1), wp.diag(r0), wp.diag(r1)
    return L0 @ A @ R0, L0 @ B @ R1, L1 @ C @ R0, L1 @ D @ R1


@wp.func
def _init_row(
    diag_blocks: wp.array(dtype=wp.float32),
    offdiag_blocks: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    Ed: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
    env: wp.int32,
    i: wp.int32,
):
    """Stride-1 system, scaled: ``S_i b_i S_i``, lower ``S_i offdiag_i^T S_{i-1}``, upper ``S_i offdiag_{i+1} S_{i+1}``,
    right-hand side ``S_i d_i``."""
    k = env * Ed + i
    s0, s1 = _jacobi_scale(diag_blocks, k)
    A, B, C, D = load_block(diag_blocks, k)
    A, B, C, D = _scale_block(A, B, C, D, s0, s1, s0, s1)
    _store_block(main, k, A, B, C, D)
    zero = wp.mat33(0.0)
    lA, lB, lC, lD = zero, zero, zero, zero
    if i > 0:
        p0, p1 = _jacobi_scale(diag_blocks, k - 1)
        oA, oB, oC, oD = load_block(offdiag_blocks, k)
        tA, tB, tC, tD = _block_transpose(oA, oB, oC, oD)
        lA, lB, lC, lD = _scale_block(tA, tB, tC, tD, s0, s1, p0, p1)
    _store_block(lower, k, lA, lB, lC, lD)
    uA, uB, uC, uD = zero, zero, zero, zero
    if i + 1 < Ed:
        n0, n1 = _jacobi_scale(diag_blocks, k + 1)
        oA, oB, oC, oD = load_block(offdiag_blocks, k + 1)
        uA, uB, uC, uD = _scale_block(oA, oB, oC, oD, s0, s1, n0, n1)
    _store_block(upper, k, uA, uB, uC, uD)
    v0, v1 = load_vec(rhs, k)
    store_vec(vec, k, wp.cw_mul(s0, v0), wp.cw_mul(s1, v1))


@wp.func
def _reduce_row(
    Ed: wp.int32,
    stride: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
    env: wp.int32,
    t: wp.int32,
):
    """Fold rows ``i -+ stride`` into row ``i = (t + 1) 2 stride - 1``, in place; the folded rows are only read."""
    i = (t + 1) * 2 * stride - 1
    k = env * Ed + i
    bA, bB, bC, bD = load_block(main, k)
    d0, d1 = load_vec(vec, k)
    zero = wp.mat33(0.0)
    p = k - stride
    aA, aB, aC, aD = load_block(lower, k)
    pA, pB, pC, pD = load_block(main, p)
    L11, L21, L22 = block_factor(pA, pC, pD)
    tA, tB, tC, tD = _block_transpose(aA, aB, aC, aD)
    WA, WB, WC, WD = _block_solve_matrix(L11, L21, L22, tA, tB, tC, tD)
    alA, alB, alC, alD = _block_transpose(WA, WB, WC, WD)  # a_i b_p^-1
    qA, qB, qC, qD = load_block(upper, p)
    mA, mB, mC, mD = _block_mul4(alA, alB, alC, alD, qA, qB, qC, qD)
    bA, bB, bC, bD = block_sub(bA, bB, bC, bD, mA, mB, mC, mD)
    qA, qB, qC, qD = load_block(lower, p)
    mA, mB, mC, mD = _block_mul4(alA, alB, alC, alD, qA, qB, qC, qD)
    nlA, nlB, nlC, nlD = block_sub(zero, zero, zero, zero, mA, mB, mC, mD)
    p0, p1 = load_vec(vec, p)
    w0, w1 = block_mul_vec(alA, alB, alC, alD, p0, p1)
    d0 = d0 - w0
    d1 = d1 - w1
    nuA, nuB, nuC, nuD = zero, zero, zero, zero
    if i + stride < Ed:
        q = k + stride
        cA, cB, cC, cD = load_block(upper, k)
        fA, fB, fC, fD = load_block(main, q)
        L11, L21, L22 = block_factor(fA, fC, fD)
        tA, tB, tC, tD = _block_transpose(cA, cB, cC, cD)
        WA, WB, WC, WD = _block_solve_matrix(L11, L21, L22, tA, tB, tC, tD)
        gaA, gaB, gaC, gaD = _block_transpose(WA, WB, WC, WD)  # c_i b_q^-1
        rA, rB, rC, rD = load_block(lower, q)
        mA, mB, mC, mD = _block_mul4(gaA, gaB, gaC, gaD, rA, rB, rC, rD)
        bA, bB, bC, bD = block_sub(bA, bB, bC, bD, mA, mB, mC, mD)
        rA, rB, rC, rD = load_block(upper, q)
        mA, mB, mC, mD = _block_mul4(gaA, gaB, gaC, gaD, rA, rB, rC, rD)
        nuA, nuB, nuC, nuD = block_sub(zero, zero, zero, zero, mA, mB, mC, mD)
        q0, q1 = load_vec(vec, q)
        w0, w1 = block_mul_vec(gaA, gaB, gaC, gaD, q0, q1)
        d0 = d0 - w0
        d1 = d1 - w1
    _store_block(main, k, bA, bB, bC, bD)
    _store_block(lower, k, nlA, nlB, nlC, nlD)
    _store_block(upper, k, nuA, nuB, nuC, nuD)
    store_vec(vec, k, d0, d1)


@wp.func
def _back_row(
    Ed: wp.int32,
    stride: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
    diag_blocks: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
    env: wp.int32,
    t: wp.int32,
):
    """Recover row ``j = t 2 stride + stride - 1`` from its solved neighbours ``j -+ stride``; unscale into
    ``delta_lambda``."""
    j = t * 2 * stride + stride - 1
    k = env * Ed + j
    d0, d1 = load_vec(vec, k)
    if j - stride >= 0:
        aA, aB, aC, aD = load_block(lower, k)
        x0, x1 = load_vec(y, k - stride)
        w0, w1 = block_mul_vec(aA, aB, aC, aD, x0, x1)
        d0 = d0 - w0
        d1 = d1 - w1
    if j + stride < Ed:
        cA, cB, cC, cD = load_block(upper, k)
        x0, x1 = load_vec(y, k + stride)
        w0, w1 = block_mul_vec(cA, cB, cC, cD, x0, x1)
        d0 = d0 - w0
        d1 = d1 - w1
    A, B, C, D = load_block(main, k)
    L11, L21, L22 = block_factor(A, C, D)
    x0, x1 = block_solve_factored(L11, L21, L22, d0, d1)
    store_vec(y, k, x0, x1)
    s0, s1 = _jacobi_scale(diag_blocks, k)
    store_vec(delta_lambda, k, wp.cw_mul(s0, x0), wp.cw_mul(s1, x1))


@wp.kernel
def cr_init(
    diag_blocks: wp.array(dtype=wp.float32),
    offdiag_blocks: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    Ed: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
):
    env, i = wp.tid()
    _init_row(diag_blocks, offdiag_blocks, rhs, Ed, lower, main, upper, vec, env, i)


@wp.kernel
def cr_reduce(
    Ed: wp.int32,
    stride: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
):
    env, t = wp.tid()
    _reduce_row(Ed, stride, lower, main, upper, vec, env, t)


@wp.kernel
def cr_back(
    Ed: wp.int32,
    stride: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
    diag_blocks: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
):
    env, t = wp.tid()
    _back_row(Ed, stride, lower, main, upper, vec, diag_blocks, y, delta_lambda, env, t)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def _block_sync(): ...


@wp.kernel
def cr_fused(
    diag_blocks: wp.array(dtype=wp.float32),
    offdiag_blocks: wp.array(dtype=wp.float32),
    rhs: wp.array(dtype=wp.float32),
    Ed: wp.int32,
    lower: wp.array(dtype=wp.float32),
    main: wp.array(dtype=wp.float32),
    upper: wp.array(dtype=wp.float32),
    vec: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    delta_lambda: wp.array(dtype=wp.float32),
):
    """The whole solve for one env in one thread block, the level kernels' rows strided over its lanes.

    A barrier between levels takes the place of the kernel boundary: every thread of the block reaches each one, since
    the level loops are uniform across the block.
    """
    env, lane = wp.tid()
    width = wp.block_dim()
    i = lane
    while i < Ed:
        _init_row(diag_blocks, offdiag_blocks, rhs, Ed, lower, main, upper, vec, env, i)
        i += width
    _block_sync()
    stride = wp.int32(1)
    while 2 * stride - 1 < Ed:
        t = lane
        while t < Ed // (2 * stride):
            _reduce_row(Ed, stride, lower, main, upper, vec, env, t)
            t += width
        _block_sync()
        stride *= 2
    while stride >= 1:
        t = lane
        while t < (Ed - stride) // (2 * stride) + 1:
            _back_row(Ed, stride, lower, main, upper, vec, diag_blocks, y, delta_lambda, env, t)
            t += width
        _block_sync()
        stride //= 2


def cr_schedule(Ed: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(stride, rows)`` of the reduction levels and of the back-substitution levels (coarse to fine)."""
    reduce, s = [], 1
    while 2 * s - 1 < Ed:
        reduce.append((s, Ed // (2 * s)))
        s *= 2
    back = []
    while s >= 1:
        back.append((s, (Ed - s) // (2 * s) + 1))
        s //= 2
    return reduce, back


def cr_block_dim(Ed: int) -> int:
    """Lanes for ``cr_fused``: enough for the widest reduction level (``Ed // 2`` rows), a warp at least."""
    return min(256, max(32, 1 << max(0, (Ed // 2 - 1).bit_length())))


def cr_solve(diag_blocks, offdiag_blocks, rhs, E, Ed, buffers, delta_lambda, device, fused=None):
    """Launch the CR solve; ``buffers`` is ``(lower, main, upper, vec, y)`` scratch sized like the blocks and rhs.

    With ``fused=None`` two or more envs on CUDA take one ``cr_fused`` block per env; otherwise one launch per level.
    A lone env runs its levels on one SM, where the per-level launches, spread over several, are about 5% faster.
    Both run the same row functions in the same order per row, so they agree bit for bit.
    """
    lower, main, upper, vec, y = buffers
    if fused is None:
        fused = wp.get_device(device).is_cuda and E > 1
    if fused:
        wp.launch_tiled(cr_fused, dim=[E], inputs=[diag_blocks, offdiag_blocks, rhs, Ed],
                        outputs=[lower, main, upper, vec, y, delta_lambda], block_dim=cr_block_dim(Ed), device=device)
        return
    wp.launch(cr_init, dim=(E, Ed), inputs=[diag_blocks, offdiag_blocks, rhs, Ed], outputs=[lower, main, upper, vec],
              device=device)
    reduce, back = cr_schedule(Ed)
    for stride, rows in reduce:
        wp.launch(cr_reduce, dim=(E, rows), inputs=[Ed, stride], outputs=[lower, main, upper, vec], device=device)
    for stride, rows in back:
        wp.launch(cr_back, dim=(E, rows), inputs=[Ed, stride, lower, main, upper, vec, diag_blocks],
                  outputs=[y, delta_lambda], device=device)
