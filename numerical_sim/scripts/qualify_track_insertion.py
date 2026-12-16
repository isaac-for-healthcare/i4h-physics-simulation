# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Insertion/hold/withdrawal acceptance for numerical catheter controls.

Samples every completed frame with the approved limits defined in this script.
Use the compatible historical release for legacy control qualification.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from insertion_metrics import INSERTION_LIMITS, insertion_measurement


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


def measure(envs, device, graph, rotated):
    step, dt, start, direction = numerical_fixture(envs, device, graph, rotated)
    starts = np.tile(start, (envs, 1))
    directions = np.tile(direction, (envs, 1))
    expected = np.zeros(envs)
    rows = []
    for phase, rate in (("insert", 0.05), ("hold", 0.0), ("withdraw", -0.05)):
        row = {"phase": phase, "pass": True, "root_error": 0.0, "shaft_distance": 0.0,
               "target_error": 0.0, "eligible_min": 25, "first_failed_frame": None}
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
    return {"backend": "numerical", "envs": envs, "device": device, "graph_requested": graph,
            "rotated_translated_guide": rotated, "dt": dt, "frames_per_phase": 60,
            "target_integration": "measured",
            "limits": dict(INSERTION_LIMITS), "phases": rows, "pass": all(row["pass"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for envs in (1, 2):
        for rotated in (False, True):
            for graph in ((False, True) if args.device.startswith("cuda") else (False,)):
                row = measure(envs, args.device, graph, rotated)
                rows.append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(json.dumps(rows, indent=2) + "\n")
    return int(not all(row["pass"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
