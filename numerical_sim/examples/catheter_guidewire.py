# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asset-free reference guidewire sliding; the second environment holds its root."""

import argparse

import numpy as np
from i4h_endoluminal import load_case


def make_config(device="cpu", captured=False):
    return {
        "sim": {"device": device, "envs": 2, "dt": 1 / 120, "substeps": 4,
                "iterations": 8, "gravity": [0, 0, -0.2], "cuda_graph": captured},
        "assets": {
            "catheter": {"type": "rod", "start": [0, 0, 0], "direction": [1, 0, 0],
                         "count": 33, "segment_length": .005, "radius": .003, "mass": .01},
            "guidewire": {"type": "rod", "start": [-.02, 0, 0], "direction": [1, 0, 0],
                          "count": 49, "segment_length": .005, "radius": .0005, "mass": .001},
        },
        "systems": [
            {"type": "particles", "damping": .98},
            {"type": "rod_pbd", "id": "catheter_rod", "body": "catheter"},
            {"type": "rod_pbd", "id": "wire_rod", "body": "guidewire", "bend": .2},
            {"type": "guidewire_containment", "body": "guidewire", "catheter": "catheter",
             "inner_radius": .002},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    sim = load_case(make_config(args.device, args.cuda_graph))
    scene = sim.scene
    wire = scene.body("guidewire")
    root = scene.field("q", wire)[:, :1]
    root_start = root.numpy().copy()
    sim.prepare()
    for frame in range(args.steps):
        target = root_start.copy()
        target[0, 0, 0] += .012 * (1 - np.cos(2 * np.pi * frame / 240))
        root.assign(target)
        sim.step()
    for body in scene.bodies:
        if not np.isfinite(scene.field("q", body).numpy()).all():
            raise ArithmeticError(f"nonfinite positions: {body.name}")
    print(f"catheter + guidewire: finite state; device={args.device}, graph={sim.graph is not None}")


if __name__ == "__main__":
    main()
