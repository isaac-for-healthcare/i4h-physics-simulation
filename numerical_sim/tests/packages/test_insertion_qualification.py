# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic and deliberately invalid geometry must exercise the insertion gates."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("insertion_metrics", Path(__file__).parents[2] / "scripts/insertion_metrics.py")
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


@pytest.mark.parametrize("failure", [None, "root", "target", "shaft", "nan", "empty", "withdraw"])
def test_insertion_rejects_failed_motion_and_empty_guide(failure):
    q = np.zeros((1, 25, 3))
    q[0, :, 0] = np.arange(25) * 0.02 + 0.05
    target = np.array([0.05])
    expected = target.copy()
    free = 10
    if failure == "root":
        q[0, 0, 0] = 0
    elif failure == "target":
        target[:] = 0
    elif failure == "shaft":
        q[0, 1, 1] = 0.01
    elif failure == "nan":
        q[0, 0, 0] = np.nan
    elif failure == "empty":
        free = 24
    elif failure == "withdraw":
        expected[:] = 0
    row = metrics.insertion_measurement(q, np.zeros((1, 3)), np.array([[1, 0, 0]]), expected, target, 0.5, free)
    assert row["pass"] == (failure is None)


def test_free_tip_motion_is_excluded_from_guide_metric():
    q = np.zeros((1, 25, 3))
    q[0, :, 0] = np.arange(25) * 0.02
    q[0, -10:, 1] = 1.0
    row = metrics.insertion_measurement(q, np.zeros((1, 3)), np.array([[1, 0, 0]]), [0], [0], 0.5, 10)
    assert row["pass"]
