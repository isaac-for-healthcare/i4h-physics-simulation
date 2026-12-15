# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for historical rod material defaults (NVBug 7247751)."""

import numpy as np
import pytest
from i4h_physics.loaders.rod import add_rod
from i4h_physics.scene import Scene


@pytest.mark.parametrize("variants", [None, [{}]])
@pytest.mark.parametrize("curved_startup", [False, True])
def test_elastrat_default_rest_lengths_preserve_float32_straight_material(variants, curved_startup):
    # NVBug 7247751: exact segment_length defaults shift five published table cells.
    count, segment_length = 192, 0.0025
    straight = np.zeros((count, 3), np.float32)
    straight[:, 0] = np.float32(-0.0175) + np.arange(count, dtype=np.float32) * segment_length
    expected = np.linalg.norm(np.diff(straight, axis=0), axis=1).astype(np.float32)
    assert np.any(expected != np.float32(segment_length))
    startup = straight.copy() if curved_startup else None
    if startup is not None:
        startup[:, 1] = 0.01 * np.sin(np.arange(count) * 0.03)
    body = add_rod(Scene("cpu", 1), "rod", (-0.0175, 0.0, 0.0), (1.0, 0.0, 0.0),
                   count, segment_length, 1e-3, variants=variants, startup_positions=startup)
    np.testing.assert_array_equal(body.rod.rest_len[0], expected)


def test_explicit_rest_lengths_remain_shared_across_translated_variants():
    expected = np.linspace(0.007, 0.008, 100, dtype=np.float32)
    body = add_rod(Scene("cpu", 2), "rod", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 101, 0.0075, 1e-3,
                   rest_lengths=expected, variants=[{}, {"start": (0.68, 0.0, 0.0)}])
    np.testing.assert_array_equal(body.rod.rest_len, np.repeat(expected[None], 2, axis=0))


@pytest.mark.parametrize("explicit", [False, True])
def test_translated_variants_share_default_material_with_independent_overrides(explicit):
    overrides = [{}, {"start": (0.68, 0.0, 0.0)}]
    if explicit:
        overrides.append({"rest_lengths": [0.004] * 191, "mass": 0.003})
    body = add_rod(Scene("cpu", len(overrides)), "rod", (-0.0175, 0, 0), (1, 0, 0),
                   192, 0.0025, 1e-3, mass=0.002, variants=overrides)
    np.testing.assert_array_equal(body.rod.rest_len[0], body.rod.rest_len[1])
    if explicit:
        np.testing.assert_array_equal(body.rod.rest_len[2], np.full(191, 0.004, np.float32))
        np.testing.assert_allclose(body.rest.inv_mass[2, 1:], 1 / 0.003)
