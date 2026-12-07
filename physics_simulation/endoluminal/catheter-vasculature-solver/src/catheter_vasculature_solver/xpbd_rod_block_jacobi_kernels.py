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

"""Warp kernel of the ``block_jacobi`` backend and of edge-coloured local solves: 6×6 JMJT block assembly."""

import warp as wp

from .xpbd_rod_funcs import (
    _xr_bidx,
    _xr_invI_v,
    _xr_jidx,
)

# No caller differentiates through these kernels; without adjoints Warp generates and
# compiles about a third of the code (NVBug 7066711). Same setting as rod_linear_system.py.
# CUBIN output keeps the device binary in Warp's kernel cache, so a new process does not
# wait for the driver to JIT the PTX again (Warp uses PTX where CUBIN is unsupported).
wp.set_module_options({"enable_backward": False, "cuda_output": "cubin"})


@wp.kernel
def _xr_assemble_jmjt(
    jpos: wp.array(dtype=wp.float32),
    jrot: wp.array(dtype=wp.float32),
    compliance: wp.array(dtype=wp.float32),
    inv_mass: wp.array(dtype=wp.float32),
    inv_inertia: wp.array(dtype=wp.float32),
    n_edges: int,
    diag: wp.array(dtype=wp.float32),
    offdiag: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    if i >= n_edges:
        return
    reg = 1.0e-6
    im0 = inv_mass[i]
    im1 = inv_mass[i + 1]

    for row in range(6):
        for col in range(6):
            val = float(0.0)
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k)] * im0 * jpos[_xr_jidx(i, col, k)]
            for k in range(3):
                val += jpos[_xr_jidx(i, row, k + 3)] * im1 * jpos[_xr_jidx(i, col, k + 3)]

            jr0r = wp.vec3(jrot[_xr_jidx(i, row, 0)], jrot[_xr_jidx(i, row, 1)], jrot[_xr_jidx(i, row, 2)])
            jr0c = wp.vec3(jrot[_xr_jidx(i, col, 0)], jrot[_xr_jidx(i, col, 1)], jrot[_xr_jidx(i, col, 2)])
            val += wp.dot(jr0r, _xr_invI_v(inv_inertia, i, jr0c))

            jr1r = wp.vec3(jrot[_xr_jidx(i, row, 3)], jrot[_xr_jidx(i, row, 4)], jrot[_xr_jidx(i, row, 5)])
            jr1c = wp.vec3(jrot[_xr_jidx(i, col, 3)], jrot[_xr_jidx(i, col, 4)], jrot[_xr_jidx(i, col, 5)])
            val += wp.dot(jr1r, _xr_invI_v(inv_inertia, i + 1, jr1c))

            if row == col:
                val += compliance[i * 6 + row] + reg
            diag[_xr_bidx(i, row, col)] = val

    if i == 0:
        for row in range(6):
            for col in range(6):
                offdiag[_xr_bidx(i, row, col)] = 0.0
        return

    prev = i - 1
    for row in range(6):
        for col in range(6):
            val = float(0.0)
            for k in range(3):
                val += jpos[_xr_jidx(prev, row, k + 3)] * im0 * jpos[_xr_jidx(i, col, k)]
            jp_vec = wp.vec3(jrot[_xr_jidx(prev, row, 3)], jrot[_xr_jidx(prev, row, 4)], jrot[_xr_jidx(prev, row, 5)])
            jc_vec = wp.vec3(jrot[_xr_jidx(i, col, 0)], jrot[_xr_jidx(i, col, 1)], jrot[_xr_jidx(i, col, 2)])
            val += wp.dot(jp_vec, _xr_invI_v(inv_inertia, i, jc_vec))
            offdiag[_xr_bidx(i, row, col)] = val
