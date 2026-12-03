# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Coupled poke articulation and manager terms beside an i4h component."""

import isaaclab.sim as sim_utils
import torch
from i4h_isaaclab.component import I4hComponent, I4hComponentCfg
from i4h_isaaclab.manager import I4H_ROOT, I4hHostMixin
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import (
    ActionTerm,
    ActionTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from . import terms
from .profiles import profile
from .robot import PROBE_RADIUS, robot_spec


class CartesianVelocity(ActionTerm):
    @property
    def action_dim(self):
        return 3

    @property
    def raw_actions(self):
        return self._env.actions

    @property
    def processed_actions(self):
        return self._env.target_tcp

    def process_actions(self, actions):
        env = self._env
        if not torch.isfinite(actions).all():
            raise ValueError("nonfinite Cartesian action")
        env.previous_patch[:] = terms.measurements(env)[0]
        env.previous_actions[:] = env.actions
        env.actions[:] = actions.clamp(-1, 1)
        # Norm cap also bounds diagonal XYZ movement.
        velocity = env.actions / env.actions.norm(dim=1, keepdim=True).clamp_min(1.0)
        env.target_tcp += velocity * (0.04 * env.step_dt)
        env.target_tcp[:] = env.target_tcp.clamp(
            env.home_tcp - env.workspace_lower, env.home_tcp + env.workspace_upper
        )

    def apply_actions(self):
        self._env.apply_ik()

    def reset(self, env_ids=None):
        if hasattr(self._env, "actions"):
            self._env.actions[slice(None) if env_ids is None else env_ids] = 0


@configclass
class CartesianVelocityCfg(ActionTermCfg):
    class_type: type = CartesianVelocity
    asset_name: str = "robot"


@configclass
class SceneCfg(InteractiveSceneCfg):
    i4h: AssetBaseCfg = I4H_ROOT
    robot: ArticulationCfg = None
    probe_visual: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/endo360_needle/PokeProbe",
        spawn=sim_utils.SphereCfg(
            radius=PROBE_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.3, 0.1)),
        ),
    )


@configclass
class ActionsCfg:
    cartesian: CartesianVelocityCfg = CartesianVelocityCfg()


@configclass
class PolicyCfg(ObservationGroupCfg):
    state: ObservationTermCfg = ObservationTermCfg(func=terms.observations)
    enable_corruption: bool = False
    concatenate_terms: bool = True


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    poke: RewardTermCfg = RewardTermCfg(func=terms.reward, weight=1.0)


@configclass
class TerminationsCfg:
    success: TerminationTermCfg = TerminationTermCfg(func=terms.success)
    failure: TerminationTermCfg = TerminationTermCfg(func=terms.failure)
    timeout: TerminationTermCfg = TerminationTermCfg(func=terms.timeout, time_out=True)


@configclass
class PokeCfg(ManagerBasedRLEnvCfg):
    seed: int = 42
    robot_model: str = "star"
    profile: str = "block"
    teleop: bool = False
    one_way: bool = False
    decimation: int = 2
    episode_length_s: float = 5.0
    target_depth: float = 0.003
    depth_tolerance: float = 0.0015
    max_depth: float = 0.012
    max_tool_depth: float = 0.018
    compute_final_obs: bool = True
    ui_window_class_type = None
    scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=8.0)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 60, render_interval=2, device="cuda:0", physics=NewtonCfg()
    )
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


def configuration(name, usd, *, envs=1, graph=True, coupling=None, teleop=False, robot="star"):
    coupling = coupling or ("one_way" if teleop else "two_way")
    physical = profile(name)
    spec = robot_spec(robot)
    cfg = PokeCfg(profile=name, teleop=teleop, robot_model=robot, one_way=coupling == "one_way")
    cfg.scene.num_envs = envs
    cfg.scene.robot = spec.robot_configuration(usd)
    cfg.scene.probe_visual.prim_path = "{ENV_REGEX_NS}/Robot/" + spec.TCP_BODY + "/PokeProbe"
    cfg.scene.probe_visual.init_state.pos = spec.TCP_OFFSET
    if robot == "psm":
        # Place the PSM's remote centre above the selected rest patch.
        import numpy as np
        import warp as wp
        point = wp.transform_point(wp.transform(*physical.pose), wp.vec3(*physical.target))
        cfg.scene.robot.init_state.pos = tuple(np.asarray(point) + (0., 0., 0.15))
    cfg.sim.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(integrator="implicitfast"),
        load_visual_shapes=True,
        num_substeps=5,
        use_cuda_graph=graph,
    )
    # Gravity is rotated with the entire component, while its systems retain authored coordinates.
    cfg.sim.gravity = (0.0, 0.0, -9.81) if name != "block" else (0.0, 0.0, 9.81)
    component_cfg = I4hComponentCfg.from_case(
        physical.case,
        pose=physical.pose,
        mounts={
            "probe": {
                "body": spec.TCP_BODY,
                "offset": (spec.TCP_OFFSET, (0.0, 0.0, 0.0, 1.0)),
            }
        },
        # Interactive scenes retain feedback capability for the live toggle.
        coupling_mode="two_way" if teleop else coupling,
    )
    # Case gravity is a world-frame declaration; rotate it with this fixture.
    component_cfg.sim["gravity"] = cfg.sim.gravity
    component = I4hComponent(component_cfg)
    component.configure(cfg.sim, gravity_from_case=False)
    return cfg, physical


class PokeRuntimeMixin:
    """Task lifecycle shared with the Arena environment; owns no runner."""
    def __init__(self, cfg=None, physical=None, profile_name="block", robot_model="star", **kwargs):
        if cfg is None:
            cfg, physical = configuration(profile_name, None, robot=robot_model)
        self.physical = physical or profile(cfg.profile)
        self.robot_spec = robot_spec(cfg.robot_model)
        import hashlib
        import json

        from .terms import OBSERVATION_LAYOUT

        spec = self.physical
        solver_cfg = cfg.sim.physics.solver_cfg
        self.task_metadata = {
            "schema": f"i4h_coupled_poke_{cfg.robot_model}_v1",
            "robot": cfg.robot_model,
            "robot_asset": cfg.scene.robot.spawn.usd_path,
            "robot_home": cfg.scene.robot.init_state.joint_pos,
            "tcp_body": self.robot_spec.TCP_BODY,
            "tcp_offset": self.robot_spec.TCP_OFFSET,
            "tcp_orientation_xyzw": self.robot_spec.TCP_ORIENTATION,
            "profile": cfg.profile,
            "observation_layout": OBSERVATION_LAYOUT,
            "pose": spec.pose,
            "patch_ids": spec.patch_ids,
            "component_sha256": hashlib.sha256(
                json.dumps(solver_cfg.case, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "coupling": "one_way" if cfg.one_way else solver_cfg.coupling_mode,
            "dt": cfg.sim.dt,
            "decimation": cfg.decimation,
            "rigid_substeps": solver_cfg.rigid_substeps,
            "speed": 0.04,
            "success": {
                "depth": cfg.target_depth,
                "tolerance": cfg.depth_tolerance,
                "lateral": 0.006,
                "distance": 0.012,
                "hold": 0.5,
            },
        }
        if cfg.robot_model != "star":
            self.task_metadata["robot_base"] = cfg.scene.robot.init_state.pos
        # JSON round-trip makes tuple/list representations stable in checkpoint sidecars.
        self.task_metadata = json.loads(json.dumps(self.task_metadata, default=float))
        self.ready = False
        self.graph_seen = False
        super().__init__(cfg, **kwargs)

    def step(self, actions):
        result = super().step(actions)
        self.graph_seen |= self.graph_present()
        return result

    def graph_present(self):
        """The pinned Lab manager owns its captured simulation graph."""
        return self.sim.physics_manager._graph is not None

    def _bind_i4h(self, component):
        self.ready = False
        super()._bind_i4h(component)

    def hard_rebuild(self):
        self.ready = False
        self.sim.reset(soft=False)
        self.initialize()
        self.reset()

    def load_managers(self):
        self.initialize()
        super().load_managers()

    def world_points(self):
        local = self.i4h.positions(self.physical.body).reshape(self.num_envs, -1, 3)
        return (
            local @ self.rotation.T
            + self.translation
            + self.scene.env_origins[:, None, :]
        )

    def world_velocities(self):
        import warp as wp

        scene = self.i4h.scene
        local = wp.to_torch(scene.field("qd", scene.body(self.physical.body)))
        return local @ self.rotation.T

    def tcp_position(self):
        return self.robot.data.body_pos_w.torch[:, self.ee_id] + quat_apply(
            self.robot.data.body_quat_w.torch[:, self.ee_id], self.offset
        )

    def joint_targets(self):
        tcp = self.tcp_position()
        quat = self.robot.data.body_quat_w.torch[:, self.ee_id]
        jac = self.robot.data.body_link_jacobian_w.torch[
            :, self.jacobian_row, :, self.joint_ids
        ].clone()
        lever = quat_apply(quat, self.offset)
        jac[:, :3] += torch.linalg.cross(jac[:, 3:], lever[:, :, None], dim=1)
        q = self.robot.data.joint_pos.torch[:, self.joint_ids]
        self.controller.set_command(
            torch.cat((self.target_tcp, self.orientation), dim=-1), tcp, quat
        )
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self.joint_ids]
        return self.controller.compute(tcp, quat, jac, q).clamp(
            limits[..., 0], limits[..., 1]
        )

    def apply_ik(self):
        self.robot.actuators.target_command.set_position_index(
            value=self.tool_positions,
            joint_ids=self.tool_ids,
        )
        self.robot.actuators.target_command.set_position_index(
            value=self.joint_targets(), joint_ids=self.joint_ids
        )

    @property
    def one_way(self):
        return self.cfg.one_way

    def set_one_way(self, enabled):
        """Switch arm feedback between control steps; tissue/force estimation continue."""
        import warp as wp

        if not isinstance(enabled, bool):
            raise TypeError("one_way must be bool")
        wp.synchronize_device(self.i4h.scene.device)
        self.i4h.sim.coupled.mounts.set_feedback(not enabled)
        self.cfg.one_way = enabled
        self.task_metadata["coupling"] = "one_way" if enabled else "two_way"

    def initialize(self):
        from isaaclab.utils.math import matrix_from_quat

        self.set_one_way(self.cfg.one_way)
        self.robot = self.scene["robot"]
        spec = self.robot_spec
        self.ee_id = self.robot.find_bodies(spec.TCP_BODY)[0][0]
        self.joint_ids = self.robot.find_joints(list(spec.ARM_JOINTS), preserve_order=True)[0]
        self.tool_ids = self.robot.find_joints(list(spec.TOOL_JOINTS), preserve_order=True)[0]
        self.tool_positions = torch.tensor(spec.TOOL_POSITIONS, device=self.device).repeat(self.num_envs, 1)
        self.jacobian_row = self.ee_id - int(self.robot.is_fixed_base)
        self.offset = torch.tensor(spec.TCP_OFFSET, device=self.device).repeat(
            self.num_envs, 1
        )
        pos, xyzw = self.physical.pose
        self.rotation = matrix_from_quat(torch.tensor(xyzw, device=self.device))
        self.translation = torch.tensor(pos, device=self.device, dtype=torch.float32)
        self.patch_ids = list(self.physical.patch_ids)
        self.controller = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": 0.05},
            ),
            self.num_envs,
            self.device,
        )
        self.orientation = torch.tensor(
            spec.TCP_ORIENTATION, device=self.device
        ).repeat(self.num_envs, 1)
        self.robot.write_joint_position_to_sim_index(
            position=self.robot.data.default_joint_pos.torch
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(self.robot.data.default_joint_pos.torch)
        )
        self.target_tcp = self.world_points()[:, self.patch_ids].mean(1).clone()
        self.target_tcp[:, 2] += 0.08
        for _ in range(100):
            q = self.robot.data.joint_pos.torch.clone()
            q[:, self.joint_ids] += (self.joint_targets() - q[:, self.joint_ids]).clamp(
                -0.1, 0.1
            )
            self.robot.write_joint_position_to_sim_index(position=q)
        error = (self.tcp_position() - self.target_tcp).norm(dim=1)
        if error.max() > 0.005:
            raise RuntimeError(f"Unreachable clear approach: {error.tolist()}")
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.robot.set_joint_position_target_index(target=q)
        for _ in range(240):
            self.apply_ik()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            if self.i4h.state()["tool_force.count"].any():
                raise RuntimeError("Tool contact during contact-free settling")
        if not torch.isfinite(self.world_points()).all():
            raise RuntimeError("Nonfinite tissue during settling")
        self.reference_patch = self.world_points()[:, self.patch_ids].mean(1).clone()
        self.target_tcp[:] = self.reference_patch
        self.target_tcp[:, 2] += 0.025
        for _ in range(120):
            self.apply_ik()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            if self.i4h.state()["tool_force.count"].any():
                raise RuntimeError("Tool contact during contact-free settling")
        error = (self.tcp_position() - self.target_tcp).norm(dim=1)
        if error.max() > 0.005:
            raise RuntimeError(f"Unreachable settled approach: {error.tolist()}, patch={self.reference_patch.tolist()}, tcp={self.tcp_position().tolist()}")
        self.verify_probe_alignment()
        self.home_joint_pos = self.robot.data.joint_pos.torch.clone()
        self.home_tcp = self.tcp_position().clone()
        self.target_tcp[:] = self.home_tcp
        self.reference_patch = self.world_points()[:, self.patch_ids].mean(1).clone()
        self.previous_patch = self.reference_patch.clone()
        self.workspace_lower = torch.tensor((0.06, 0.06, 0.08), device=self.device)
        self.workspace_upper = torch.tensor((0.06, 0.06, 0.04), device=self.device)
        self.actions = torch.zeros((self.num_envs, 3), device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.hold_time = torch.zeros(self.num_envs, device=self.device)
        self.peak_depth = torch.zeros_like(self.hold_time)
        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.failure = torch.zeros_like(self.success)
        self.progress_step = torch.full(
            (self.num_envs,),
            self.common_step_counter,
            device=self.device,
            dtype=torch.long,
        )
        model = self.sim.physics_manager.backend.model
        self.saved_state, self.saved_control = model.state(), model.control()
        self.i4h.save(self.saved_state, self.saved_control)
        self.ready = True
        print(
            "COUPLED_POKE_READY",
            self.physical.name,
            "TCP",
            self.home_tcp.tolist(),
            "patch",
            self.reference_patch.tolist(),
            flush=True,
        )

    def verify_probe_alignment(self):
        """The visible sphere is at TCP; check the mounted contact sphere agrees."""
        import warp as wp

        driver = next(system for system in self.i4h.systems if getattr(system, "is_control", False))
        local = wp.to_torch(driver.sphere_q).reshape(self.num_envs, -1, 3)[:, 0]
        world = local @ self.rotation.T + self.translation + self.scene.env_origins
        torch.testing.assert_close(world, self.tcp_position(), atol=1e-4, rtol=0,
                                   msg=lambda message: f"{message}\nprobe={world.tolist()} tcp={self.tcp_position().tolist()} "
                                   f"frame={self.i4h.scene.env_xforms} ee={self.ee_id}")

    def _reset_idx(self, env_ids):
        if not self.ready:
            return super()._reset_idx(env_ids)
        ids = (
            torch.arange(self.num_envs, device=self.device)[env_ids]
            if isinstance(env_ids, slice)
            else env_ids
        )
        self.last_episode = {
            "success": self.success[ids].clone(),
            "failure": self.failure[ids].clone(),
            "depth": terms.measurements(self)[2][ids].clone(),
            "ids": ids.clone(),
        }
        super()._reset_idx(ids)
        self.robot.write_joint_position_to_sim_index(
            position=self.home_joint_pos[ids], env_ids=ids
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(self.home_joint_pos[ids]), env_ids=ids
        )
        self.robot.set_joint_position_target_index(
            target=self.home_joint_pos[ids], env_ids=ids
        )
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.i4h.restore(self.saved_state, self.saved_control, ids)
        self.i4h.sync_views()
        self.target_tcp[ids] = self.home_tcp[ids]
        self.previous_patch[ids] = self.reference_patch[ids]
        self.controller.reset(ids)
        self.controller.ee_pos_des[ids] = self.home_tcp[ids]
        self.controller.ee_quat_des[ids] = self.orientation[ids]
        for name in (
            "actions",
            "previous_actions",
            "hold_time",
            "peak_depth",
            "success",
            "failure",
        ):
            getattr(self, name)[ids] = 0
        self.progress_step[ids] = self.common_step_counter


class PokeEnv(PokeRuntimeMixin, I4hHostMixin, ManagerBasedRLEnv):
    """Native Isaac Lab entry point."""


def block_cfg():
    return configuration("block", None)[0]


def chole_cfg():
    return configuration("chole", None)[0]


def chole_1x_cfg():
    return configuration("chole-1x", None)[0]


def psm_block_cfg():
    return configuration("block", None, robot="psm")[0]


def psm_chole_1x_cfg():
    return configuration("chole-1x", None, robot="psm")[0]
