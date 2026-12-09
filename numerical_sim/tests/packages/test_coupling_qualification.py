# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A timestep comparison is valid only for a finite, continuously loaded probe."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "qualify_coupling", Path(__file__).parents[2] / "scripts/qualify_coupling.py")
qualification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualification)


def sample():
    return {"mean_force": np.array([[0.0, 0.0, -5.0], [0.0, 0.0, -4.0]]),
            "contact_fraction": np.ones(2)}


@pytest.mark.parametrize("change,passes", [(0.04, True), (0.06, False)])
def test_original_five_percent_bound(change, passes):
    original, refined = sample(), sample()
    refined["mean_force"] *= 1 + change
    normal, full, loaded = qualification.probe_refinement(original, refined)
    assert loaded
    np.testing.assert_allclose(normal, change)
    np.testing.assert_allclose(full, change)
    assert bool((normal <= 0.05).all()) is passes


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("invalid", ["intermittent", "unloaded", "upward", "nan", "inf"])
def test_unloaded_or_nonfinite_run_cannot_qualify(which, invalid):
    runs = [sample(), sample()]
    bad = runs[which]
    if invalid == "intermittent":
        bad["contact_fraction"][1] = 0.99
    else:
        bad["mean_force"][1, 2] = {"unloaded": 0.0, "upward": 1.0, "nan": np.nan, "inf": np.inf}[invalid]
    with np.errstate(divide="raise", invalid="raise"):
        normal, full, loaded = qualification.probe_refinement(*runs)
    assert not loaded
    assert np.isinf(normal).all() and np.isinf(full).all()
