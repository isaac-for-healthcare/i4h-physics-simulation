# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published dVRK PSM with Newton drives and a closed-jaw poke probe.

Joint selection and drive tuning follow the Workflows PSM embodiment. The
physics package has no runtime dependency on Workflows.
"""

import os
from pathlib import Path

NAME = "psm"
LABEL = "dVRK PSM"
PSM_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/Healthcare/v0.9.0/7cf86a1/Robots/dVRK/PSM/psm.usd"
)
ARM_JOINTS = (
    "psm_yaw_joint", "psm_pitch_end_joint", "psm_main_insertion_joint",
    "psm_tool_roll_joint", "psm_tool_pitch_joint", "psm_tool_yaw_joint",
)
TOOL_JOINTS = ("psm_tool_gripper1_joint", "psm_tool_gripper2_joint")
TOOL_POSITIONS = (0.0, 0.0)
HOME = (0.01, 0.01, 0.15, 0.01, 0.01, 0.01, *TOOL_POSITIONS)
TCP_BODY = "psm_tool_tip_link"
TCP_OFFSET = (0.0, 0.0, 0.0)
TCP_ORIENTATION = (0.0, 0.0, 0.0, 1.0)
PROBE_RADIUS = 0.006


def robot_asset(override=None):
    selected = override or os.environ.get("I4H_PSM_USD")
    if selected is None:
        return PSM_USD
    path = Path(selected).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"PSM USD does not exist: {path}")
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
            usd_path=robot_asset(override), activate_contact_sensors=False,
            rigid_props={"/.*": [PhysxRigidBodyCfg(disable_gravity=True), MujocoRigidBodyCfg(gravcomp=1.0)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(zip((*ARM_JOINTS, *TOOL_JOINTS), HOME, strict=True)),
        ),
        soft_joint_pos_limit_factor=1.0,
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINTS), stiffness=800.0, damping=40.0,
                joint_effort_limit=12.0, armature=0.01,
            ),
            "tool": ImplicitActuatorCfg(
                joint_names_expr=list(TOOL_JOINTS), stiffness=2.0, damping=0.12,
                joint_effort_limit=0.5, armature=0.002,
            ),
        },
    )
