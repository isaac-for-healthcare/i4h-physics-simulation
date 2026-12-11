# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tet.model: xpbd (opt-in): compliance-based edge and volume constraints, so a converged tissue's stiffness does not
depend on the time step, substeps or iterations (the default pbd stiffness factors do). The F2 coupled-probe
qualification uses it for its refinement row."""

import copy

import numpy as np
import pytest
from i4h_host.composition import load_case, read_case


def settled_bottom(model, dt, substeps, iterations, spring=500.0, volume=1.0e9, seconds=3.0):
    """two_worlds' block hanging from its pinned top under gravity: its lowest point after ``seconds``."""
    cfg = copy.deepcopy(read_case("two_worlds"))
    cfg["sim"].update(dt=dt, substeps=substeps, iterations=iterations, cuda_graph=False)
    cfg["assets"] = {"block": dict(cfg["assets"]["block"], parts={"block": {"spring": spring, "volume": volume}})}
    cfg["systems"] = [{"type": "particles", "damping": 0.99}, {"type": "tet", "body": "block", "model": model}]
    sim = load_case(cfg)
    for _ in range(int(round(seconds / dt))):
        sim.step()
    return float(sim.scene.field("q", sim.scene.body("block")).numpy()[0][:, 2].min())


SCHEDULES = ((1 / 60, 4, 8), (1 / 120, 4, 8), (1 / 60, 8, 8), (1 / 60, 4, 16))


# Offline minimum of the identical edge/volume energy under 0.99 g, in metres.
STATIC_SAG_M = 0.0062404
CONVERGED = ((1 / 60, 8, 64), (1 / 120, 8, 64), (1 / 60, 16, 64), (1 / 60, 8, 128))


def test_xpbd_converges_to_the_static_equilibrium_on_every_schedule():
    sag = [0.05 - settled_bottom("xpbd", *s) for s in CONVERGED]
    assert all(abs(x - STATIC_SAG_M) / STATIC_SAG_M < 0.03 for x in sag), sag
    pbd = [0.05 - settled_bottom("pbd", *s, spring=1.0, volume=1.0) for s in SCHEDULES]
    assert (max(pbd) - min(pbd)) / np.mean(pbd) > 0.2


def test_model_is_validated_and_structural():
    with pytest.raises(ValueError, match="'pbd' or 'xpbd'"):
        settled_bottom("fem", 1 / 60, 1, 1, seconds=0.0)
    cfg = copy.deepcopy(read_case("two_worlds"))
    cfg["sim"]["cuda_graph"] = False
    sim = load_case(cfg)
    tet = next(s for s in sim.systems if type(s).__name__ == "Tet")
    assert tet.model == "pbd" and tet.edge_lambda.shape == (1, 1)
    tet.model = "xpbd"
    with pytest.raises(ValueError, match="fixed at construction"):
        sim.prepare()


@pytest.mark.parametrize("epsilon", [0.0, -1.0, True, float("inf"), float("nan"), "small"])
def test_volume_cutoff_is_positive_finite_and_structural(epsilon):
    cfg=copy.deepcopy(read_case("two_worlds"))
    cfg["sim"]["cuda_graph"]=False
    cfg["assets"]={"block":cfg["assets"]["block"]}
    cfg["systems"]=[{"type":"particles"},{"type":"tet","body":"block","volume_epsilon":epsilon}]
    with pytest.raises(ValueError,match="volume_epsilon"):
        load_case(cfg)


def test_volume_cutoff_change_requires_prepare():
    cfg=copy.deepcopy(read_case("two_worlds"))
    cfg["assets"]={"block":cfg["assets"]["block"]}
    cfg["systems"]=[{"type":"particles"},{"type":"tet","body":"block"}]
    sim=load_case(cfg)
    sim.step()
    tet=sim.systems[1]
    tet.volume_epsilon=1e-8/7**4
    with pytest.raises(RuntimeError,match="prepare"):
        sim.step()
    sim.prepare()
    sim.step()


@pytest.mark.parametrize("value", [0.0, -1.0, True, float("inf"), float("nan"), "fast"])
def test_xpbd_relaxation_is_positive_finite(value):
    cfg = copy.deepcopy(read_case("two_worlds"))
    cfg["assets"] = {"block": cfg["assets"]["block"]}
    cfg["systems"] = [{"type": "particles"}, {"type": "tet", "body": "block", "model": "xpbd", "relaxation": value}]
    with pytest.raises(ValueError, match="relaxation"):
        load_case(cfg)
