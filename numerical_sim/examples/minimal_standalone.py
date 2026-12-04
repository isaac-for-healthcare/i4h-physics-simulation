# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construct, step and render Python-authored i4h cases in the Newton example style."""

import argparse
from pathlib import Path

import newton
import numpy as np
from i4h_host.composition import maps, sim_settings
from i4h_host.controls import controls
from i4h_physics import Stepper, author_case
from minimal_cases import CASES, create_case


class Example:
    def __init__(self, case, *, device=None, envs=None, captured=True,
                 render="noop", offscreen=False):
        cfg, loaders, systems = maps(case)
        authored = author_case(cfg, loaders, systems, device=device, envs=envs)

        # Declare i4h storage and add each world's particles before finalizing Newton.
        builder = newton.ModelBuilder()
        for world in range(authored.scene.envs):
            builder.begin_world(gravity=authored.scene.gravity_vector)
            authored.add_world(builder, world)
            builder.end_world()
        authored.complete(builder)
        self.model = builder.finalize(device=authored.scene.device)
        self.model.particle_grid = None  # i4h owns its particle contact structures
        self.state, self.control = self.model.state(), self.model.control()
        scene, systems = authored.bind(self.model, self.state, self.control)
        self.sim = Stepper.create(scene, systems, control=self.control, **sim_settings(cfg))
        self.sim.cuda_graph = captured
        self.sim.prepare()

        self.time = 0.0
        self.driver = controls(self.sim)[0]
        self.actions = self.driver.actions.numpy().copy()
        # Rendering stays outside the captured physics step and is optional.
        self.viewer = None
        if render == "slang":
            from i4h_standalone.render import make_renderer

            self.viewer = make_renderer({**cfg["render"], "backend": "slang",
                                         "window": not offscreen}, self.sim)

    def step(self):
        if self.actions.ndim == 2:  # catheter: normalized insertion, rotation, bend rates
            self.actions[:, 0] = 0.1
        else:  # grasper: keep its initial pose; close then open the jaws
            self.actions[:, 0, 7] = float(1.0 <= self.time < 2.0)
        self.driver.actions.assign(self.actions)
        self.sim.step()
        self.time += self.sim.dt

    def render(self):
        if self.viewer is not None:
            self.viewer.publish()  # completed state on this thread's Warp stream
            self.viewer.draw()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
        self.sim.physics.invalidate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=240, help="0 runs until the Slang window closes")
    parser.add_argument("--render", choices=("noop", "slang"), default="noop")
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph capture")
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--save-frame", type=Path)
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 0:
        parser.error("--envs must be positive and --steps nonnegative")
    if args.steps == 0 and (args.render != "slang" or args.offscreen):
        parser.error("--steps 0 requires a Slang window")
    if args.save_frame and (args.render != "slang" or args.steps == 0):
        parser.error("--save-frame requires Slang and a bounded run")
    example = Example(create_case(args.case, args.data), device=args.device,
                      envs=args.envs, captured=not args.eager,
                      render=args.render, offscreen=args.offscreen)
    try:
        steps = 0
        while (args.steps == 0 or steps < args.steps) and (example.viewer is None or example.viewer.is_running()):
            example.step()
            example.render()
            steps += 1
        for body in example.sim.scene.bodies:
            assert np.isfinite(example.sim.scene.field("q", body).numpy()).all(), body.name
        if args.save_frame:
            from PIL import Image

            frame = example.viewer.read_frame()
            if frame is None:
                raise RuntimeError("no frame was rendered")
            Image.fromarray((np.clip(frame[..., :3], 0, 1) * 255).astype(np.uint8)).save(args.save_frame)
        print(f"{args.case}: {steps} steps, {args.envs} worlds, finite positions")
    finally:
        example.close()


if __name__ == "__main__":
    main()
