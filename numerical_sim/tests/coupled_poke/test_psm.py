# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PSM asset selection and checkpoint separation from STAR."""

import pytest
from i4h_isaaclab.coupled_poke import psm
from i4h_isaaclab.coupled_poke.qualification import check_task_metadata
from i4h_isaaclab.coupled_poke.robot import robot_spec


def test_psm_facts_and_asset_override(monkeypatch, tmp_path):
    monkeypatch.delenv('I4H_PSM_USD', raising=False)
    monkeypatch.setenv('I4H_STAR_USD', '/unused/star.usd')
    assert robot_spec('psm') is psm
    assert robot_spec('star').NAME == 'star'
    assert psm.robot_asset() == psm.PSM_USD
    assert len(psm.ARM_JOINTS) == 6
    assert len(psm.HOME) == len(psm.ARM_JOINTS) + len(psm.TOOL_JOINTS)
    assert psm.TOOL_POSITIONS == (0., 0.)
    local = tmp_path / 'psm.usda'
    local.write_text('#usda 1.0\n')
    monkeypatch.setenv('I4H_PSM_USD', str(local))
    assert psm.robot_asset() == str(local.resolve())
    with pytest.raises(ValueError, match='PSM USD does not exist'):
        psm.robot_asset(tmp_path / 'missing.usd')
    with pytest.raises(ValueError, match='Unknown coupled-poke robot'):
        robot_spec('unknown')


def test_star_checkpoint_cannot_qualify_psm():
    psm_metadata = {'schema': 'i4h_coupled_poke_psm_v1', 'robot': 'psm', 'profile': 'chole-1x'}
    star_metadata = {**psm_metadata, 'schema': 'i4h_coupled_poke_star_v1', 'robot': 'star'}
    with pytest.raises(ValueError, match='metadata does not match.*robot:.*schema:'):
        check_task_metadata(psm_metadata, star_metadata, 'Checkpoint')
