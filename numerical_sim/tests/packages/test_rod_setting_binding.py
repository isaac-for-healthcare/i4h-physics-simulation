# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Separately declared rod settings must bind consistently to per-variant and per-environment storage."""

import numpy as np
import pytest
from i4h_endoluminal.rod_storage import declare_catheter_control
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
from i4h_physics import Scene
from i4h_physics.loaders import add_rod
from i4h_physics.rod_storage import SI_LIVE, declare_rod_direct, declare_rod_pbd
from i4h_physics.systems.rods.rod_direct import RodDirect
from i4h_physics.systems.rods.rod_pbd import RodPbd


def declared_scene(backend=RodDirect, *, control=None, **settings):
    scene = Scene("cpu", 2, (0, 0, 0))
    add_rod(scene, "rod", [0, 0, .2], [1, 0, 0], 11, .02, .001,
            variants=[{}, {"start": [0, .1, .2]}])
    declare = declare_rod_direct if backend is RodDirect else declare_rod_pbd
    declare(scene, "rod", **settings)
    if control is not None:
        declare_catheter_control(scene, "rod_direct" if backend is RodDirect else "rod_pbd",
                                 track_length=1.0, tip_edges=8, **control)
    scene.allocate()
    return scene


@pytest.mark.parametrize("backend", [RodDirect, RodPbd])
@pytest.mark.parametrize("declared,requested", [({}, 3), ({"distal_free_nodes": [3, 4]}, [3, 5])])
def test_separate_controller_rejects_mismatched_free_nodes(backend, declared, requested):
    scene = declared_scene(backend, control=declared)
    rod = backend(scene, body="rod")
    with pytest.raises(ValueError, match="distal_free_nodes differs from declared free_nodes"):
        CatheterControl(scene, rod=rod, track_length=1.0, tip_edges=8, distal_free_nodes=requested)


@pytest.mark.parametrize("backend", [RodDirect, RodPbd])
@pytest.mark.parametrize("declared,requested", [(3, 3), (3, [3, 3]), ([3, 4], [3, 4])])
def test_separate_controller_guides_only_declared_nodes(backend, declared, requested):
    scene = declared_scene(backend, control={"distal_free_nodes": declared})
    rod = backend(scene, body="rod")
    controller = CatheterControl(scene, rod=rod, track_length=1.0, tip_edges=8, distal_free_nodes=requested)
    controller.prepare(scene)
    counts = np.broadcast_to(declared, (2,))
    np.testing.assert_array_equal(controller.free_nodes.numpy(), counts)
    q = scene.field("q", rod.body)
    displaced = q.numpy()
    displaced[:, 1:, 2] += .01
    q.assign(displaced)
    controller.iteration(scene, .01, 0, 1)
    actual = q.numpy()
    for env, count in enumerate(counts):
        np.testing.assert_allclose(actual[env, 1:-count, 2], .2, atol=1e-7)
        np.testing.assert_array_equal(actual[env, -count:], displaced[env, -count:])
        np.testing.assert_array_equal(actual[env, 0], displaced[env, 0])


@pytest.mark.parametrize("name", SI_LIVE)
def test_si_rigidity_binds_distinct_positive_rows(name):
    settings = {"stiffness_model": "si", name: {"per_env": [100.0, 120.0]}}
    scene = declared_scene(**settings)
    rod = RodDirect(scene, body="rod", **settings)
    rod.prepare(scene)
    np.testing.assert_array_equal(getattr(rod, name).numpy(), [100.0, 120.0])
    for other in set(SI_LIVE) - {name}:
        np.testing.assert_array_equal(getattr(rod, other).numpy(), [1.0, 1.0])


@pytest.mark.parametrize("name", SI_LIVE)
@pytest.mark.parametrize("invalid", [0.0, -1.0])
def test_si_rigidity_rejects_one_nonpositive_row_at_construction(name, invalid):
    settings = {"stiffness_model": "si", name: {"per_env": [100.0, invalid]}}
    scene = declared_scene(**settings)
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        RodDirect(scene, body="rod", **settings)


@pytest.mark.parametrize("name", SI_LIVE)
@pytest.mark.parametrize("invalid", [0.0, -1.0, float("nan"), float("inf")])
def test_si_rigidity_revalidates_edited_rows_during_prepare(name, invalid):
    settings = {"stiffness_model": "si", name: {"per_env": [100.0, 120.0]}}
    scene = declared_scene(**settings)
    rod = RodDirect(scene, body="rod", **settings)
    getattr(rod, name).assign(np.float32([100.0, invalid]))
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        rod.prepare(scene)


@pytest.mark.parametrize("name,rows", [("rates", [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]),
                                       ("lower", [[0.0, -1.0, -1.0], [0.1, -2.0, -2.0]]),
                                       ("upper", [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])])
def test_catheter_control_accepts_per_env_vector_rows(name, rows):
    scene = declared_scene(control={name: {"per_env": rows}})
    rod = RodDirect(scene, body="rod")
    controller = CatheterControl(scene, rod=rod, track_length=1.0, tip_edges=8, **{name: {"per_env": rows}})
    controller.prepare(scene)
    np.testing.assert_allclose(getattr(controller, name).numpy(), np.float32(rows))


def test_catheter_control_per_env_rows_are_still_validated():
    with pytest.raises(ValueError, match="per_env values must have one finite row per environment"):
        declared_scene(control={"rates": {"per_env": [[1.0, 2.0, 3.0]]}})
    with pytest.raises(ValueError, match="catheter_control.rates must have 3 entries"):
        declared_scene(control={"rates": {"per_env": [[1.0, 2.0], [1.0, 2.0]]}})
    with pytest.raises(ValueError, match="catheter_control.rates must have 3 entries"):
        declared_scene(control={"rates": [1.0, 2.0]})


# Variant 0 has a 0.3 route and variant 1 a 1.0 route; environment i uses variant i.
MIXED_ROUTES = [[[0, 0, .2], [.3, 0, .2]], [[0, .1, .2], [1.0, .1, .2]]]


def test_per_env_insertion_limits_are_checked_against_own_route():
    lower = {"per_env": [[0.0, -1.0, -1.0], [0.6, -1.0, -1.0]]}
    scene = declared_scene(control={"track_path": MIXED_ROUTES, "lower": lower})
    np.testing.assert_array_equal(scene.body("rod").variant_of_env, [0, 1])
    rod = RodDirect(scene, body="rod")
    controller = CatheterControl(scene, rod=rod, track_length=1.0, tip_edges=8, track_path=MIXED_ROUTES, lower=lower)
    controller.prepare(scene)
    np.testing.assert_allclose(controller.lower.numpy(), np.float32(lower["per_env"]))


@pytest.mark.parametrize("lower", [{"per_env": [[0.6, -1.0, -1.0], [0.0, -1.0, -1.0]]}, [0.6, -1.0, -1.0]])
def test_insertion_limits_outside_own_route_are_rejected(lower):
    with pytest.raises(ValueError, match="insertion limits do not intersect track_path"):
        declared_scene(control={"track_path": MIXED_ROUTES, "lower": lower})
