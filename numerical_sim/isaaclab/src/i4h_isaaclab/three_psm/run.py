# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run three PSM arms headlessly, in Isaac Lab, or with a standalone viewer."""
import argparse
import json
import os
from pathlib import Path


def main(argv=None, *, view_loop=None, input_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='scene YAML (base anatomy case and catalog tool IDs)')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--catalog', type=Path, help='dVRK instruments.yaml (default: I4H_DATA/instruments/dvrk)')
    parser.add_argument('--usd', help='local PSM USD override (otherwise I4H_PSM_USD or the published asset)')
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--graph', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--one-way', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--render', choices=('none', 'lab', 'kit', 'slang'), default='slang' if view_loop else 'none',
                        help='lab: Newton GL; kit: Isaac Sim RTX viewport; slang: optional standalone bridge')
    parser.add_argument('--headless', action='store_true', help='offscreen Slang')
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--realtime', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--save-frame', type=Path)
    from i4h_isaaclab.interactive import add_arguments, validate_fps

    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        validate_fps(args.render_fps)
    except ValueError as error:
        parser.error(str(error))
    if args.num_envs < 1 or args.steps < 0:
        parser.error('num-envs must be positive and steps nonnegative')
    if args.render == 'slang' and view_loop is None:
        parser.error('Slang viewing requires i4h-lab-three-psm from the standalone bridge')
    if (args.render == 'none' or args.headless) and not args.steps:
        parser.error('headless execution requires --steps > 0')
    if args.render in ('lab', 'kit') and args.headless:
        parser.error('--render lab/kit is interactive; use --render none for headless execution')
    if input_factory is not None and (args.render == 'none' or args.headless or args.num_envs != 1):
        parser.error('device input requires an interactive viewer and one environment')
    if args.data:
        os.environ['I4H_DATA'] = str(args.data.expanduser().resolve())
    if args.render == 'kit':
        # Start Kit before loading anatomy: its USD libraries must be loaded
        # before any pip-installed USD package can enter the process.
        from isaaclab.app.sim_launcher import launch_simulation
        with launch_simulation({}, {'visualizer':['kit'], 'device':args.device}):
            return execute(args, view_loop=view_loop, input_factory=input_factory)
    return execute(args, view_loop=view_loop, input_factory=input_factory)


def execute(args, *, view_loop=None, input_factory=None):
    import torch
    import warp as wp
    from isaaclab.app.sim_launcher import launch_simulation

    from .config import configuration, settings
    from .env import ThreePSMEnv

    wp.config.enable_backward = False
    cfg, case = configuration(settings(args.config), catalog=args.catalog, usd=args.usd,
                              envs=args.num_envs, graph=args.graph, device=args.device)
    cfg.one_way = args.one_way
    if args.render == 'lab':
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
        cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(window_width=1280, window_height=800,
                                                        max_visible_envs=1, randomly_sample_visible_envs=False,
                                                        class_type='i4h_isaaclab.three_psm.lab_visualizer:ThreePSMGLVisualizer')]
    elif args.render == 'kit':
        from isaaclab_visualizers.kit import KitVisualizerCfg
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(max_visible_envs=1, randomly_sample_visible_envs=False,
                                                   background_color=(0., 0., 0.))]
    visualizer = {'lab': 'newton_gl', 'kit': 'kit'}.get(args.render, 'none')
    with launch_simulation(cfg, {'visualizer':[visualizer],
                                 'device':args.device}):
        env = ThreePSMEnv(cfg)
        controller = None
        try:
            env.reset()
            if input_factory is not None:
                controller = input_factory(env)
            if args.render == 'kit':
                from .kit_viewer import view_loop as kit_view_loop
                result = kit_view_loop(env, args, controller=controller)
            elif args.render == 'lab':
                from .lab_viewer import view_loop as lab_view_loop
                result = lab_view_loop(env, args, controller=controller)
            elif args.render == 'slang':
                if controller is None:
                    result = view_loop(env, args, case)
                else:
                    result = view_loop(env, args, case, controller=controller)
            else:
                for _ in range(args.steps):
                    env.step(torch.zeros((env.num_envs, 24), device=env.device))
                    env.assert_finite()
                env.verify_mounts()
                result = dict(steps=args.steps, finite=True, mounts_aligned=True, one_way=env.one_way)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2) + '\n')
            print('THREE_PSM_RESULT', json.dumps(result), flush=True)
            return result
        finally:
            from i4h_isaaclab.interactive import require_stopped

            require_stopped(env)
            try:
                if controller is not None:
                    controller.close()
            finally:
                env.close()


if __name__ == '__main__':
    main()
