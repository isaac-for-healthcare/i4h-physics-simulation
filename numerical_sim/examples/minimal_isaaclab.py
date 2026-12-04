# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pass a Python-authored case to Isaac Lab; Lab owns model allocation and stepping."""

import argparse
from pathlib import Path

from minimal_cases import CASES, create_case


def main():
    from i4h_isaaclab.env import I4hEnv, I4hEnvCfg
    from isaaclab.app.sim_launcher import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=120)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num-envs and --steps must be positive")

    # A Python mapping enters the same authoring path as a YAML case.
    cfg = I4hEnvCfg(case=create_case(args.case, args.data))
    cfg.observe = "liver" if args.case == "liver" else "catheter"
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.stagger_episodes = False
    cfg.decimation = 2

    with launch_simulation(cfg, args):
        import torch
        from isaaclab.sim import SimulationContext

        env = I4hEnv(cfg)
        try:
            env.reset()
            actions = torch.zeros((env.num_envs, env.single_action_space.shape[0]), device=env.device)
            if args.case != "liver":
                actions[:, 0] = 0.1  # normalized insertion rate; zero rotation and bend
            with torch.inference_mode():
                for _ in range(args.steps):
                    obs, reward, terminated, truncated, info = env.step(actions)
            assert torch.isfinite(obs["policy"]).all()
            print(f"{args.case}: {args.steps} Lab policy steps, finite observations")
        finally:
            env.close()
            SimulationContext.clear_instance()


if __name__ == "__main__":
    main()
