# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shell compliance against force balance, independently of XPBD multipliers."""

import numpy as np
import pytest
from i4h_physics import Stepper
from i4h_physics.systems.mechanics.particles import Particles
from i4h_physics.systems.mechanics.shell import Shell
from test_shell import PIN_TOP, QUAD_POINTS, QUAD_TRIS, shell_scene


def test_shell_live_stiffness_switches_under_capture():
    scene, body = shell_scene(QUAD_POINTS, QUAD_TRIS, envs=2, pins=PIN_TOP)
    shell = Shell(scene, body="wall", stretch=100.0, bend=0.0)
    sim = Stepper.create(scene, [Particles(scene), shell], dt=1 / 60, substeps=2,
                         iterations=1, cuda_graph=True)
    sim.prepare()
    sim.step()
    graph = sim.graph
    # Switch constraint families independently in each environment, then turn
    # everything off; neither case may require recapturing or retain old counts.
    shell.stretch.assign(np.float32([0.0, 100.0]))
    shell.bend.assign(np.float32([1.0, 0.0]))
    sim.step()
    assert sim.graph is graph
    np.testing.assert_array_equal(scene.field("q", body).numpy()[0], QUAD_POINTS)
    np.testing.assert_array_equal(shell.node_count.numpy().reshape(2, 4), [[1, 1, 1, 1], [2, 3, 3, 2]])
    shell.stretch.zero_()
    shell.bend.zero_()
    sim.step()
    assert sim.graph is graph
    assert not shell.node_count.numpy().any()


@pytest.mark.parametrize("dt,substeps,iterations,relaxation,capture", [
    (1 / 60, 1, 16, 1.0, False),
    (1 / 120, 1, 16, 1.0, True),
    (1 / 60, 2, 16, 1.0, True),
    (1 / 60, 1, 32, 0.5, True),
])
@pytest.mark.parametrize("bend", [0.0, 1.0])
def test_shell_settles_at_elastic_energy_minimum(dt, substeps, iterations, relaxation, capture, bend):
    # Three pinned vertices leave vertex 3 free. Gravity loads both stretching and
    # (when enabled) bending out of the rest plane. Compare against the gradient
    # of the actual elastic energy, not another solver or a saved trajectory.
    pins = PIN_TOP + [{"type": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.1}]
    scene, body = shell_scene(QUAD_POINTS, QUAD_TRIS, pins=pins, gravity=(0.0, -1.0, 0.0))
    shell = Shell(scene, body="wall", stretch=100.0, bend=bend, relaxation=relaxation, iterations=iterations)
    # Damping after projection leaves the applied gravity unchanged.
    sim = Stepper.create(scene, [Particles(scene, damping=0.98, damping_at_finalize=True), shell], dt=dt,
                         substeps=substeps, iterations=1, cuda_graph=capture)
    sim.prepare()
    for _ in range(round(16.0 / dt)):
        sim.step()
    q = scene.field("q", body).numpy()[0].astype(np.float64)
    assert np.isfinite(q).all()
    np.testing.assert_array_equal(q[:3], QUAD_POINTS[:3])
    mesh = body.shell
    mass = 1.0 / scene.field("inv_mass", body).numpy()[0, 3]

    def energy(x):
        positions = q.copy()
        positions[3] = x
        edges = mesh.edges[0]
        lengths = np.linalg.norm(positions[edges[:, 1]] - positions[edges[:, 0]], axis=1)
        result = 0.5 * 100.0 * np.sum((lengths - mesh.edge_rest[0]) ** 2) + mass * x[1]
        for hinge, rest, length in zip(mesh.dihedrals[0], mesh.dihedral_rest[0], mesh.dihedral_edge_len[0]):
            a, b, c, d = positions[hinge]
            n0, n1 = np.cross(c - a, d - a), np.cross(d - b, c - b)
            n0, n1 = n0 / np.linalg.norm(n0), n1 / np.linalg.norm(n1)
            edge = (d - c) / np.linalg.norm(d - c)
            angle = np.arctan2(np.dot(np.cross(n0, n1), edge), np.dot(n0, n1))
            difference = (angle - rest + np.pi) % (2 * np.pi) - np.pi
            result += 0.5 * bend * length * difference ** 2
        return result

    epsilon = 1.0e-5
    offsets = np.eye(3) * epsilon
    residual = np.array([(energy(q[3] + offset) - energy(q[3] - offset)) / (2 * epsilon)
                         for offset in offsets])
    # Static force balance within 3% of the applied gravitational force.
    assert np.linalg.norm(residual) < 0.03 * mass, (q[3], residual, mass)
