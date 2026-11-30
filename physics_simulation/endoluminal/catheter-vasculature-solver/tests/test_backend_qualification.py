# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unqualified global backends must fail before allocating a rod or loading kernels."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("entry", ["bare", "catheter", "wrapper", "vendored"])
def test_block_jacobi_rejected_before_model_or_config_access(entry):
    from catheter_vasculature_solver import CathRodSolver, NewtonXPBDRodSolver, XPBDRodSolver

    # None cannot supply geometry, a device or a Model. The backend error must
    # precede any such access (and therefore any allocation/JIT compilation).
    if entry == "vendored":
        pytest.importorskip("newton")
        from catheter_vasculature_solver.newton_xpbd_rod import SolverXPBDRod

        constructor = SolverXPBDRod
    else:
        constructor = {"bare": XPBDRodSolver, "catheter": CathRodSolver,
                       "wrapper": NewtonXPBDRodSolver}[entry]
    kwargs = {"solver_backend": "block_jacobi"}
    if entry == "catheter":
        kwargs.update(collision_mesh=None, track_start=None, track_dir=None,
                      track_length=0.5, tip_num_edges=0, particle_radius=0.002, segment_length=0.01)
    with pytest.raises(ValueError, match="block_jacobi is not qualified; use block_thomas"):
        constructor(None, **kwargs)


@pytest.mark.parametrize("registered", [False, True])
def test_manager_rejects_block_jacobi_even_with_registered_rod(rod_managers, registered):
    if registered:
        rod_managers.rod._rod = object()
    with pytest.raises(ValueError, match="block_jacobi is not qualified; use block_thomas"):
        rod_managers.rod._resolve_rod(None, SimpleNamespace(solver_backend="block_jacobi"))


def test_readme_default_trajectory_stays_within_rod_length(cpu_rod_config):
    import numpy as np
    from catheter_vasculature_solver import XPBDRodSolver

    cfg = cpu_rod_config
    solver = XPBDRodSolver(cfg)
    start = solver.positions.detach().cpu().numpy().copy()
    for _ in range(100):
        solver.step(cfg.solver.dt)
        q = solver.positions.detach().cpu().numpy()
        assert np.isfinite(q).all()
        # A root-locked rod cannot reach farther than its total rest length,
        # plus one segment of allowance. Finite-but-enormous states fail too.
        length = (cfg.geometry.num_segments + 1) * cfg.geometry.segment_length
        assert np.linalg.norm(q - start[0], axis=1).max() <= length
