# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interactive coupling defaults must not change scripted task qualification."""
import pytest
from i4h_isaaclab.coupled_poke.task import configuration


@pytest.mark.parametrize("robot", ["star", "psm"])
def test_teleop_default_and_explicit_feedback(robot):
    cfg, _ = configuration("block", None, robot=robot, teleop=True)
    assert cfg.one_way
    assert cfg.sim.physics.solver_cfg.coupling_mode == "two_way"
    cfg, _ = configuration("block", None, robot=robot, teleop=True, coupling="two_way")
    assert not cfg.one_way
    cfg, _ = configuration("block", None, robot=robot)
    assert not cfg.one_way
    assert cfg.sim.physics.solver_cfg.coupling_mode == "two_way"
