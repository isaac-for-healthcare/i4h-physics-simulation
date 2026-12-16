# SPDX-License-Identifier: Apache-2.0

"""Adversarial checks for the opt-in limiter, including CUDA capture and masked reset."""

import numpy as np
import pytest
from dataclasses import dataclass
import warp as wp
from i4h_host.composition import read_case, load_case
from i4h_physics.systems.base import System
from i4h_physics.systems.mechanics.positive_tets import PositiveTets


@wp.kernel
def displace(q: wp.array2d(dtype=wp.vec3)):
    e = wp.tid()
    if e == 0:
        q[e, 0] = q[e, 0] + wp.vec3(0.4, 0.3, -0.5)


@dataclass(eq=False)
class Disturb(System):
    body: str

    def __post_init__(self):
        self.body = self.scene.body(self.body)

    def iteration(self, scene, dt, k, iterations):
        wp.launch(
            displace,
            dim=scene.envs,
            outputs=[scene.field("q", self.body)],
            device=scene.device,
        )


def volumes(q, t):
    p = q[t].astype("d")
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6


def check(device, graph):
    cfg = read_case("two_worlds")
    cfg["sim"].update(
        device=device,
        envs=2,
        gravity=[0, 0, 0],
        substeps=1,
        iterations=1,
        cuda_graph=graph,
    )
    cfg["assets"] = {"block": cfg["assets"]["block"]}
    cfg.pop("instruments", None)
    cfg["systems"] = [
        dict(type="particles"),
        dict(type="tet", body="block", volume_epsilon=1e-22),
        dict(type="disturb", body="block"),
        dict(type="positive_tets", tet="tet"),
    ]
    sim = load_case(cfg, systems={"disturb": Disturb, "positive_tets": PositiveTets})
    body = sim.scene.body("block")
    qfield = sim.scene.field("q", body)
    q0 = qfield.numpy().copy()
    t = body.tet.tets[0]
    initial = volumes(q0[0], t)
    sim.prepare()
    for _ in range(5):
        sim.step()
        q = qfield.numpy()
        assert np.isfinite(q).all() and (volumes(q[0], t) >= 0.049 * initial).all()
        assert np.array_equal(q[1], q0[1]), "Other environment changed"
    guard = sim.systems[-1]
    assert guard.limited_events.numpy()[0] > 0
    before = q.copy()
    sim.reset([0])
    q = qfield.numpy()
    assert np.array_equal(q[0], q0[0]) and np.array_equal(q[1], before[1])
    print(device, "graph", graph, "passed", flush=True)


@pytest.mark.parametrize("captured", [False, True])
def test_local_limiter_preserves_positive_cells_and_masked_reset(captured):
    check("cuda:0", captured)


@wp.kernel
def prescribe_fixed_corner(
    q: wp.array2d(dtype=wp.vec3), target: wp.array(dtype=wp.vec3)
):
    e = wp.tid()
    if e == 0:
        q[e, 0] = target[0]


@dataclass(eq=False)
class FixedCorner(System):
    body: str

    def __post_init__(self):
        self.body = self.scene.body(self.body)
        self.target = wp.array(
            self.body.rest.q0[:, 0], dtype=wp.vec3, device=self.scene.device
        )

    def iteration(self, scene, dt, k, iterations):
        wp.launch(
            prescribe_fixed_corner,
            dim=scene.envs,
            inputs=[scene.field("q", self.body), self.target],
            device=scene.device,
        )


@pytest.mark.parametrize("captured", [False, True])
def test_limiter_repairs_free_nodes_without_moving_a_prescribed_corner(captured):
    cfg = read_case("two_worlds")
    cfg["sim"].update(
        device="cuda:0",
        envs=2,
        gravity=[0, 0, 0],
        substeps=1,
        iterations=1,
        cuda_graph=captured,
    )
    cfg["assets"] = {"block": cfg["assets"]["block"]}
    cfg.pop("instruments", None)
    cfg["systems"] = [
        dict(type="particles"),
        dict(type="tet", body="block", volume_epsilon=1e-22),
        dict(type="fixed_corner", body="block"),
        dict(type="positive_tets", tet="tet"),
    ]
    sim = load_case(
        cfg, systems={"fixed_corner": FixedCorner, "positive_tets": PositiveTets}
    )
    body = sim.scene.body("block")
    qfield = sim.scene.field("q", body)
    q0 = qfield.numpy().copy()
    initial = volumes(q0[0], body.tet.tets[0])
    target = q0[0, 0] + np.float32(0.024)
    # This corner position inverts cells before the guard repairs its free neighbours.
    distorted = q0[0].copy()
    distorted[0] = target
    assert (volumes(distorted, body.tet.tets[0]) <= 0).any()
    sim.prepare()
    sim.reset()
    weights = sim.scene.field("inv_mass", body).numpy()
    weights[0, 0] = 0
    sim.scene.field("inv_mass", body).assign(weights)
    # Continuous prescribed motion reaches the same displaced corner without
    # asking a local guard to untangle an instantaneous multi-cell teleport.
    for step in range(24):
        prescribed = q0[:, 0].copy()
        prescribed[0] += np.float32(0.001 * (step + 1))
        sim.systems[2].target.assign(prescribed)
        sim.step()
        q = qfield.numpy()
        assert np.array_equal(q[0, 0], prescribed[0])
        assert (volumes(q[0], body.tet.tets[0]) >= 0.049 * initial).all()
        assert np.array_equal(q[1], q0[1])
        assert sim.systems[-1].fallbacks.numpy().sum() == 0
    assert np.allclose(q[0, 0], target, atol=1e-8)
