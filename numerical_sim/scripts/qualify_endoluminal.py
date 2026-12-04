# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""600-step anatomy regression; controls only, pins/reset/diagnostics in every representation.

Run each case/mode in a fresh process (CUDA resources are released at exit).
Captured/eager long-horizon drift is reported, never used to widen parity tolerances.
Depth is the last substep's projection diagnostic, not post-step geometric clearance.
"""

import argparse
import json
import subprocess
import sys

import numpy as np
from i4h_endoluminal.systems.rods.catheter_control import CatheterControl
from i4h_host.composition import load_case

# NVBug 7048543: user-approved 2026-12-04 revision from 0.002 to 0.01 scene units.
# Fixed engineering budgets, 50% of each case's authored 0.02 radius.
# Scene units, not metres or a calibrated safety limit. Never fit these to observed maxima.
CASES = {"aorta_shell": ("shell_containment", 0.01), "aorta_centreline": ("lumen_containment", 0.01)}


def qualify(case, graph, steps=600):
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    expected, budget = CASES[case]
    sim = load_case(case, envs=2, debug=True)
    sim.cuda_graph = graph
    sim.prepare()
    if (sim.graph is not None) != graph:
        raise RuntimeError("requested CUDA graph mode was not prepared")
    scene = sim.scene
    control = next(s for s in sim.systems if isinstance(s, CatheterControl))
    initial = {b.name: scene.field("q", b).numpy().copy() for b in scene.bodies}
    contacts = {s.id: s for s in sim.systems if hasattr(s, "contact_depth")}
    if expected not in contacts:
        raise RuntimeError(f"missing expected containment system: {expected}")
    max_depth = {name: 0.0 for name in contacts}
    total_count = {s: 0 for s in max_depth}
    peaks = {name: None for name in contacts}
    first_failure = None
    for i in range(steps):
        actions = np.zeros((scene.envs, 3), np.float32)
        actions[:, 0] = np.linspace(0.4, 0.7, scene.envs)
        if i < 120:
            actions[:, 1] = 0.15
            actions[:, 2] = 0.1 * (1 if i < 60 else -1)
        control.actions.assign(actions)
        sim.step()
        if not (np.isfinite(scene.q.numpy()).all() and np.isfinite(scene.qd.numpy()).all()):
            raise RuntimeError(f"non-finite state at frame {i+1}")
        for name, system in contacts.items():
            depths, counts = system.contact_depth.numpy(), system.contact_count.numpy()
            if depths.shape != (scene.envs,) or counts.shape != (scene.envs,):
                raise ValueError(f"{name}: expected per-environment diagnostics at frame {i+1}")
            invalid = ~np.isfinite(depths) | (depths < 0) | ~np.isfinite(counts) | (counts < 0)
            if invalid.any():
                env = int(np.flatnonzero(invalid)[0])
                raise ValueError(f"{name}: invalid depth/count at frame {i+1}, env {env}")
            env = int(np.argmax(depths))
            depth = float(depths[env])
            if peaks[name] is None or depth > max_depth[name]:
                peaks[name] = {"frame": i+1, "env": env, "depth": depth}
            max_depth[name] = max(max_depth[name], depth)
            total_count[name] += int(counts.sum())
            exceeded = np.flatnonzero(depths > budget)
            if exceeded.size and first_failure is None:
                env = int(exceeded[0])
                first_failure = {"system": name, "frame": i+1, "env": env,
                                 "depth": float(depths[env]), "budget": budget}
    deformation = {}
    for b in scene.bodies:
        q = scene.field("q", b).numpy()
        pinned = (b.rest.inv_mass == 0) & (b is not control.body)
        np.testing.assert_array_equal(q[pinned], initial[b.name][pinned])
        deformation[b.name] = float(np.max(np.abs(q-initial[b.name])))
    keep = {b.name: scene.field("q", b).numpy()[1:].copy() for b in scene.bodies}
    sim.reset([0])
    for b in scene.bodies:
        q = scene.field("q", b).numpy()
        np.testing.assert_array_equal(q[1:], keep[b.name])
        np.testing.assert_array_equal(q[0], initial[b.name][0])
    for s in sim.systems:
        if s.id in max_depth:
            if s.contact_count.numpy()[0] != 0 or s.contact_depth.numpy()[0] != 0:
                raise RuntimeError(f"{s.id}: reset did not clear selected environment diagnostics")
    return {"case": case, "graph": graph, "steps": steps, "envs": scene.envs,
            "deformation": deformation, "depth_sample_max": max_depth,
            "count_sample_sum": total_count, "pins_reset_finite": "passed",
            "units": "scene_units", "depth_semantics": "last_substep_projection",
            "depth_budget": budget, "depth_peak": peaks,
            "first_depth_failure": first_failure, "pass": first_failure is None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.case:
        try:
            result = qualify(args.case, not args.no_cuda_graph, args.steps)
        except Exception as error:
            result = {"case": args.case, "graph": not args.no_cuda_graph, "steps": args.steps,
                      "units": "scene_units", "depth_budget": CASES[args.case][1], "pass": False,
                      "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, allow_nan=False), flush=True)
        return 0 if result["pass"] else 1
    else:
        failed = False
        for case in CASES:
            for eager in (False, True):
                cmd = [sys.executable, __file__, "--case", case, "--steps", str(args.steps)]
                if eager:
                    cmd.append("--no-cuda-graph")
                # Preserve all four results even when an earlier case violates its budget.
                failed |= subprocess.run(cmd, check=False).returncode != 0
        return int(failed)


if __name__ == "__main__":
    sys.exit(main())
