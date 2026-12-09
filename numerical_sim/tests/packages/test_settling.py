# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The host-shared settling gate uses movement per completed physics step."""

import numpy as np
import pytest
from i4h_endoluminal.settling import settle


@pytest.mark.parametrize("movement", [0.0, 5e-6, 9.99e-6])
def test_steps_below_ten_micrometres_settle_after_two_eligible_windows(movement):
    point = np.zeros((1, 3))
    ticks = []

    def step():
        point[0, 0] += movement
        ticks.append(1)

    history = settle(step, lambda: point, 0.1)
    assert len(ticks) == 60
    assert history[-1][0] == pytest.approx(6)
    assert history[-1][1] == pytest.approx(movement)


@pytest.mark.parametrize("movement", [1e-5, 1.001e-5, 5e-4])
def test_motion_at_or_above_ten_micrometres_times_out(movement):
    point = np.zeros((1, 3))

    def step():
        # Alternate to keep the exact boundary displacement free of accumulated error.
        point[0, 0] = movement if point[0, 0] == 0 else 0

    with pytest.raises(RuntimeError, match="did not settle within 6s"):
        settle(step, lambda: point, 0.1, max_seconds=6)


def test_nonfinite_state_is_never_an_accepted_start():
    with pytest.raises(ValueError, match="non-finite"):
        settle(lambda: None, lambda: np.full((1, 3), np.nan), 0.1)
