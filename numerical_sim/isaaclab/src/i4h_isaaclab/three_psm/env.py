# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Three native PSM articulations and mounted surgical tools in one Newton scene."""
import torch
import warp as wp
from i4h_isaaclab.coupled_poke import psm
from i4h_isaaclab.manager import I4H_ROOT, I4hHostMixin
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTerm, ActionTermCfg, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_angle_axis, quat_mul
from isaaclab_newton.physics import NewtonCfg

from .config import AXES, MOUNT_OFFSET, NAMES, TRANSLATION_SPEED


class ToolAction(ActionTerm):
    @property
    def action_dim(self):
        return 24  # per arm: world XYZ velocity, angular velocity, grip, energy

    @property
    def raw_actions(self):
        return self._env.command_action

    @property
    def processed_actions(self):
        return self._env.target_tcp.reshape(self._env.num_envs, -1)

    def process_actions(self, actions):
        env = self._env
        if not torch.isfinite(actions).all():
            raise ValueError('Nonfinite three-PSM action')
        env.command_action[:] = actions.clamp(-1, 1)
        rows = env.command_action.reshape(env.num_envs, 3, 8)
        velocity = rows[..., :3]
        env.target_tcp += velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1.) * (TRANSLATION_SPEED * env.step_dt)
        env.target_tcp[:] = env.target_tcp.clamp(env.home_tcp - .20, env.home_tcp + .20)
        angular = rows[..., 3:6]
        speed = angular.norm(dim=-1)
        delta = quat_from_angle_axis(speed * (.6 * env.step_dt), angular / speed[..., None].clamp_min(1e-8))
        env.orientation[:] = quat_mul(delta.reshape(-1, 4), env.orientation.reshape(-1, 4)).reshape_as(env.orientation)
        env.grip[:] = rows[..., 6].clamp(0, 1)
        env.energy[:] = 0
        env.energy[:, 2] = rows[:, 2, 7].clamp(0, 1)  # only the diathermy hook is energised

    def apply_actions(self):
        self._env.apply_tools()

    def reset(self, env_ids=None):
        if self._env.ready:
            self._env.command_action[slice(None) if env_ids is None else env_ids] = 0


@configclass
class ToolActionCfg(ActionTermCfg):
    class_type: type = ToolAction
    asset_name: str = "left"


@configclass
class ActionsCfg:
    tools: ToolActionCfg = ToolActionCfg()


def observations(env):
    return torch.cat((env.tcp_positions().reshape(env.num_envs, -1),
                      env.grip, env.energy), dim=-1)


def never_done(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


@configclass
class PolicyCfg(ObservationGroupCfg):
    state: ObservationTermCfg = ObservationTermCfg(func=observations)
    enable_corruption: bool = False
    concatenate_terms: bool = True


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    pass


@configclass
class TerminationsCfg:
    # Interactive scene: reset explicitly. This is not a qualified RL task.
    done: TerminationTermCfg = TerminationTermCfg(func=never_done)


@configclass
class SceneCfg(InteractiveSceneCfg):
    i4h: AssetBaseCfg = I4H_ROOT
    left: ArticulationCfg = None
    right: ArticulationCfg = None
    hook: ArticulationCfg = None


@configclass
class ThreePSMCfg(ManagerBasedRLEnvCfg):
    seed: int = 42
    decimation: int = 2
    episode_length_s: float = 3600.
    compute_final_obs: bool = True
    ui_window_class_type = None
    one_way: bool = True
    tool_orientations: list = None
    component_pose: tuple = None
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=4.)
    sim: SimulationCfg = SimulationCfg(dt=1/60, render_interval=2, device='cuda:0', physics=NewtonCfg())
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


class ThreePSMEnv(I4hHostMixin, ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        self.ready = False
        super().__init__(cfg, **kwargs)

    @property
    def one_way(self):
        return self.cfg.one_way

    def set_one_way(self, enabled):
        if not isinstance(enabled, bool):
            raise TypeError('one_way must be bool')
        wp.synchronize_device(self.i4h.scene.device)
        self.i4h.sim.coupled.mounts.set_feedback(not enabled)
        self.cfg.one_way = enabled

    def world_points(self):
        points = self.i4h.positions('tissue').reshape(self.num_envs, -1, 3)
        return points @ self.rotation.T + self.translation + self.scene.env_origins[:, None]

    def focus(self):
        points = wp.to_torch(self.centreline.positions).mean(1)
        return points @ self.rotation.T + self.translation + self.scene.env_origins

    def tcp_positions(self):
        return torch.stack([robot.data.body_pos_w.torch[:, ee] for robot, ee in zip(self.robots, self.ee_ids)], dim=1)

    def joint_target(self, k):
        robot, ee, ids, controller = self.robots[k], self.ee_ids[k], self.joint_ids[k], self.controllers[k]
        pos, quat = robot.data.body_pos_w.torch[:, ee], robot.data.body_quat_w.torch[:, ee]
        jac = robot.data.body_link_jacobian_w.torch[:, ee - int(robot.is_fixed_base), :, ids].clone()
        controller.set_command(torch.cat((self.target_tcp[:, k], self.orientation[:, k]), dim=-1), pos, quat)
        limits = robot.data.soft_joint_pos_limits.torch[:, ids]
        return controller.compute(pos, quat, jac, robot.data.joint_pos.torch[:, ids]).clamp(limits[..., 0], limits[..., 1])

    def apply_tools(self):
        for k, robot in enumerate(self.robots):
            robot.actuators.target_command.set_position_index(value=self.joint_target(k), joint_ids=self.joint_ids[k])
            robot.actuators.target_command.set_position_index(value=self.tool_hold[k], joint_ids=self.tool_ids[k])
        # Mounts own all poses. Hook energy drives native local cutting and heat.
        self.tool_actions[..., 7] = self.grip[:, self.instrument_order]
        self.tool_actions[..., 8] = self.energy[:, self.instrument_order]
        self.tool_actions[..., 9] = self.energy[:, self.instrument_order]

    def load_managers(self):
        self.initialize()
        super().load_managers()

    def initialize(self):
        self.ready = False
        self.set_one_way(self.cfg.one_way)
        self.robots = [self.scene[name] for name in NAMES]
        self.ee_ids = [r.find_bodies(psm.TCP_BODY)[0][0] for r in self.robots]
        self.joint_ids = [r.find_joints(list(psm.ARM_JOINTS), preserve_order=True)[0] for r in self.robots]
        self.tool_ids = [r.find_joints(list(psm.TOOL_JOINTS), preserve_order=True)[0] for r in self.robots]
        self.tool_hold = [torch.zeros((self.num_envs, len(ids)), device=self.device) for ids in self.tool_ids]
        self.controllers = [DifferentialIKController(DifferentialIKControllerCfg(command_type='pose', use_relative_mode=False,
                             ik_method='dls', ik_params={'lambda_val':.05}), self.num_envs, self.device) for _ in NAMES]
        pos, xyzw = self.cfg.component_pose
        self.rotation = matrix_from_quat(torch.tensor(xyzw, device=self.device))
        self.translation = torch.tensor(pos, device=self.device, dtype=torch.float32)
        self.initial_orientation = torch.tensor(self.cfg.tool_orientations, device=self.device).repeat(self.num_envs, 1, 1)
        self.orientation = self.initial_orientation.clone()
        self.axes = torch.tensor(AXES, device=self.device)
        self.control = next(s for s in self.i4h.systems if type(s).__name__ == 'InstrumentControl')
        self.centreline = next(s for s in self.i4h.systems if type(s).__name__ == 'Centreline')
        self.instrument_order = [NAMES.index(name) for name in self.control.names]
        self.tool_actions = wp.to_torch(self.control.actions)
        self.grip = torch.zeros((self.num_envs, 3), device=self.device)
        self.energy = torch.zeros_like(self.grip)
        self.command_action = torch.zeros((self.num_envs, 24), device=self.device)
        # A clear, open-jaw approach along each robot's own insertion axis.
        self.target_tcp = self.focus()[:, None] + self.axes[None] * .12
        for _ in range(100):
            for k, robot in enumerate(self.robots):
                q = robot.data.joint_pos.torch.clone()
                q[:, self.joint_ids[k]] += (self.joint_target(k) - q[:, self.joint_ids[k]]).clamp(-.1, .1)
                robot.write_joint_position_to_sim_index(position=q)
                robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        for _ in range(240):
            self.apply_tools()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
        self.assert_finite()
        if self.i4h.state()['tool_force.count'].any():
            raise RuntimeError('Tool contact during contact-free initialization')
        error = (self.tcp_positions() - self.target_tcp).norm(dim=-1)
        if error.max() > .005:
            raise RuntimeError(f'Unreachable three-PSM approach: {error.tolist()}')
        self.verify_mounts()
        self.home_tcp = self.tcp_positions().clone()
        self.target_tcp[:] = self.home_tcp
        self.home_joints = [r.data.joint_pos.torch.clone() for r in self.robots]
        model = self.i4h.sim.model
        self.saved_state, self.saved_control = model.state(), model.control()
        self.i4h.save(self.saved_state, self.saved_control)
        self.ready = True
        print('THREE_PSM_READY', self.home_tcp.tolist(), flush=True)

    def verify_mounts(self):
        local = wp.to_torch(self.control.root)[:, [self.control.names.index(n) for n in NAMES]]
        roots = local @ self.rotation.T + self.translation + self.scene.env_origins[:, None]
        expected = []
        for robot, ee in zip(self.robots, self.ee_ids):
            offset = torch.tensor(MOUNT_OFFSET, device=self.device).repeat(self.num_envs, 1)
            expected.append(robot.data.body_pos_w.torch[:, ee] + quat_apply(robot.data.body_quat_w.torch[:, ee], offset))
        torch.testing.assert_close(roots, torch.stack(expected, dim=1), atol=1e-5, rtol=0)

    def assert_finite(self):
        values = [self.world_points()]
        values += [v for r in self.robots for v in (r.data.joint_pos.torch, r.data.joint_vel.torch)]
        values += [wp.to_torch(self.i4h.scene.field(key, pool))
                   for pool in self.i4h.scene.pools for key in ('q', 'qd')]
        if not torch.stack([torch.isfinite(v).all() for v in values]).all():
            raise RuntimeError('Nonfinite tissue, fluid or robot state; reset required')

    def _reset_idx(self, env_ids):
        if not self.ready:
            return super()._reset_idx(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids
        super()._reset_idx(ids)
        for robot, home in zip(self.robots, self.home_joints):
            robot.write_joint_position_to_sim_index(position=home[ids], env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home[ids]), env_ids=ids)
            robot.set_joint_position_target_index(target=home[ids], env_ids=ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.i4h.restore(self.saved_state, self.saved_control, ids)
        self.i4h.sync_views()
        self.target_tcp[ids] = self.home_tcp[ids]
        self.orientation[ids] = self.initial_orientation[ids]
        self.grip[ids] = self.energy[ids] = 0
        self.command_action[ids] = 0
        for controller in self.controllers:
            controller.reset(ids)
