# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Insertion/hold/withdrawal acceptance for legacy and numerical catheter controls.

Requires the legacy catheter package on PYTHONPATH. Samples every completed
frame, with the approved limits in endoluminal/catheter-control-qualification.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from insertion_metrics import INSERTION_LIMITS, insertion_measurement


def legacy_fixture(envs, device, graph, rotated):
    import torch
    import warp as wp
    from catheter_vasculature_solver import CathRodSolver, RodConfig

    cfg = RodConfig()
    cfg.device = device
    cfg.geometry.num_segments = 24
    cfg.solver.newton_iterations = 4
    cfg.solver.gravity = (0.0, 0.0, 0.0)
    start = np.array([1.0, 2.0, 0.5] if rotated else [0.0, 0.0, 0.0], np.float32)
    direction = np.array([0.0, 1.0, 0.0] if rotated else [1.0, 0.0, 0.0], np.float32)
    solver = CathRodSolver(cfg, num_envs=envs, floor_z=None, initial_height=0.0,
                           collision_mesh=None, track_start=start, track_dir=direction,
                           track_length=0.5, tip_num_edges=10, particle_radius=0.002,
                           segment_length=cfg.geometry.segment_length, collision_enabled=False)
    if rotated:
        positions = wp.to_torch(solver.position_array).reshape(envs, -1, 3)
        distance = positions[:, :, 0].clone()
        positions.copy_(torch.as_tensor(start, device=positions.device)
                        + distance[:, :, None] * torch.as_tensor(direction, device=positions.device))
        for env in range(envs):
            solver.set_root_orientation(env, [-0.5, 0.5, 0.5, 0.5])
    solver.set_cuda_graph_enabled(graph)

    def step(speeds):
        solver.apply_proximal_control_gpu(speeds, np.zeros(envs), cfg.solver.dt)
        solver.step(cfg.solver.dt)
        return solver.positions.detach().cpu().numpy().reshape(envs, -1, 3), None

    return step, cfg.solver.dt, start, direction


def numerical_fixture(envs, device, graph, rotated):
    from i4h_endoluminal.rod_storage import declare_catheter_control
    from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
    from i4h_physics import Scene, Stepper
    from i4h_physics.loaders import add_rod
    from i4h_physics.rod_storage import declare_rod_direct
    from i4h_physics.systems.mechanics.particles import Particles
    from i4h_physics.systems.rods.rod_direct import RodDirect

    start = np.array([1.0, 2.0, 0.5] if rotated else [0.0, 0.0, 0.0], np.float32)
    direction = np.array([0.0, 1.0, 0.0] if rotated else [1.0, 0.0, 0.0], np.float32)
    scene = Scene(device, envs, (0.0, 0.0, 0.0))
    body = add_rod(scene, "rod", start, direction, 25, 0.02, 0.002, mass=0.01)
    declare_rod_direct(scene, "rod", torsion=1e9, bend=0.1)
    declare_catheter_control(scene, "rod_direct", track_length=0.5, tip_edges=10)
    scene.allocate()
    rod = RodDirect(scene, body="rod", torsion=1e9, bend=0.1)
    control = CatheterControl(scene, rod=rod, track_length=0.5, tip_edges=10)
    sim = Stepper.create(scene, [Particles(scene, damping=0.99), rod, control],
                         dt=1 / 60, substeps=8, iterations=1)
    sim.cuda_graph = graph
    sim.prepare()
    assert (sim.graph is not None) == graph

    def step(speeds):
        actions = np.zeros((envs, 3), np.float32)
        actions[:, 0] = speeds / 0.5
        control.actions.assign(actions)
        sim.step()
        return scene.field("q", body).numpy(), control.targets.numpy()[:, 0]

    return step, sim.dt, start, direction


def measure(backend, envs, device, graph, rotated):
    fixture = legacy_fixture if backend == "legacy" else numerical_fixture
    step, dt, start, direction = fixture(envs, device, graph, rotated)
    starts = np.tile(start, (envs, 1))
    directions = np.tile(direction, (envs, 1))
    expected = np.zeros(envs)
    rows = []
    for phase, rate in (("insert", 0.05), ("hold", 0.0), ("withdraw", -0.05)):
        row = {"phase": phase, "pass": True, "root_error": 0.0, "shaft_distance": 0.0,
               "target_error": None if backend == "legacy" else 0.0, "eligible_min": 25, "first_failed_frame": None}
        for frame in range(60):
            speeds = np.linspace(rate, rate * 0.5, envs) if envs > 1 else np.array([rate])
            expected += speeds * dt
            q, targets = step(speeds)
            sample = insertion_measurement(q, starts, directions, expected, targets, 0.5, 10)
            if not sample["pass"] and row["first_failed_frame"] is None:
                row["first_failed_frame"] = frame + 1
            row["pass"] = row["pass"] and sample["pass"]
            row["eligible_min"] = min(row["eligible_min"], sample["eligible_min"])
            for key in INSERTION_LIMITS:
                if sample[key] is not None:
                    row[key] = max(row[key], sample[key])
        rows.append(row)
    return {"backend": backend, "envs": envs, "device": device, "graph_requested": graph,
            "rotated_translated_guide": rotated, "dt": dt, "frames_per_phase": 60,
            "target_integration": "not_exposed_by_legacy_api" if backend == "legacy" else "measured",
            "limits": dict(INSERTION_LIMITS), "phases": rows, "pass": all(row["pass"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for backend in ("legacy", "numerical"):
        for envs in (1, 2):
            for rotated in (False, True):
                for graph in ((False, True) if args.device.startswith("cuda") else (False,)):
                    row = measure(backend, envs, args.device, graph, rotated)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    return int(not all(row["pass"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
