# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STAR robot facts shared by the native task and Arena adapter."""

import os
from pathlib import Path

STAR_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/Healthcare/v0.9.0/7cf86a1/Robots/STAR/star.usd"
)
ARM_JOINTS = tuple(f"star_joint_{i}" for i in range(1, 8))
TOOL_JOINT = "endo360_joint_1"
TOOL_POSITION = 0.04
HOME = (0.0, -0.569, 0.0, -2.0, 0.0, 2.037, 0.741, TOOL_POSITION)
TCP_BODY = "endo360_needle"
TCP_OFFSET = (0.0, 0.0, 0.0)
# The pinned Isaac Lab uses xyzw, as does the STAR reach workflow.
TCP_ORIENTATION = (0.0, 3**0.5 / 2, 0.0, 0.5)
PROBE_RADIUS = 0.006
NAME = "star"
LABEL = "STAR"
TOOL_JOINTS = (TOOL_JOINT,)
TOOL_POSITIONS = (TOOL_POSITION,)


def robot_spec(name):
    """Robot facts stay separate; the task and tissue mechanics are shared."""
    if name == "star":
        from . import robot
        return robot
    if name == "psm":
        from . import psm
        return psm
    raise ValueError(f"Unknown coupled-poke robot: {name}")


def robot_asset(override=None):
    """Use the published asset unless a local STAR USD was explicitly selected."""
    selected = override or os.environ.get("I4H_STAR_USD")
    if selected is None:
        return STAR_USD
    path = Path(selected).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"STAR USD does not exist: {path}")
    return str(path)


def robot_configuration(override=None):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=robot_asset(override),
            activate_contact_sensors=False,
            rigid_props={"/.*": [PhysxRigidBodyCfg(disable_gravity=True), MujocoRigidBodyCfg(gravcomp=1.0)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(zip((*ARM_JOINTS, TOOL_JOINT), HOME, strict=True)),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["star_joint_[1-7]"], stiffness=400.0, damping=80.0,
                joint_effort_limit=87.0, joint_velocity_limit=2.175, armature=0.1,
            ),
            "tool": ImplicitActuatorCfg(
                joint_names_expr=[TOOL_JOINT], stiffness=2000.0, damping=100.0,
                joint_effort_limit=200.0, joint_velocity_limit=0.2,
            ),
        },
    )
