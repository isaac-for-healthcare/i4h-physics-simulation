# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asset selection and metadata boundaries do not need a simulator license."""

import pytest
from i4h_isaaclab.coupled_poke.qualification import check_task_metadata
from i4h_isaaclab.coupled_poke.robot import ARM_JOINTS, HOME, STAR_USD, TCP_OFFSET, robot_asset


def test_published_asset_and_explicit_local_override(monkeypatch, tmp_path):
    monkeypatch.delenv("I4H_STAR_USD", raising=False)
    assert robot_asset() == STAR_USD
    assert len(ARM_JOINTS) == 7
    assert len(HOME) == 8
    assert TCP_OFFSET == (0.0, 0.0, 0.0)
    local = tmp_path / "star.usda"
    local.write_text("#usda 1.0\n")
    monkeypatch.setenv("I4H_STAR_USD", str(local))
    assert robot_asset() == str(local.resolve())
    with pytest.raises(ValueError, match="STAR USD does not exist"):
        robot_asset(tmp_path / "missing.usd")


def test_previous_robot_gate_is_rejected_even_with_matching_task_layout():
    expected = {"schema": "i4h_coupled_poke_star_v1", "robot": "star", "profile": "block"}
    with pytest.raises(ValueError, match="metadata does not match.*robot:.*schema:"):
        check_task_metadata(expected, {**expected, "schema": "retired_robot_v1", "robot": "previous"}, "Scripted gate")
