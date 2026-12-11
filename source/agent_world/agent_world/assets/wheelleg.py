# =============================================================================
# Copyright (c) 2026 SCUTRobotLab
# SPDX-License-Identifier: MIT
#
# Part of the wheeled-legged_RL project.
# See LICENSE for full license terms.
# =============================================================================

"""Articulation configuration for the user's parallel-linkage wheel-legged robot.

USD source:
    usd_files/wheelparallel/wheelleg_SLDASM_fixed.usd

The ``_fixed`` wrapper is a copy of ``wheelleg_SLDASM.usd`` with the right leg
``leg_end`` authoring repaired (the original export had wrong xform / joint
frame values on the right leg).  The original file is left untouched.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from agent_world import AssetPath

# DM8009 rotor armature estimate used by the V14 asset; tune from motor specs.
DM8009_ARMATURE = 1.95e-04 * 9.0 * 9.0

# Actuated hip joints (2 per leg).
LEGS_ACT_JOINT_NAMES = [
    "joint_l_up_front",
    "joint_r_up_front",
    "joint_l_up_rear",
    "joint_r_up_rear",
]

# Passive revolute joints of the parallel linkage (2 per leg).
LEGS_INACT_JOINT_NAMES = [
    "joint_l_down_front",
    "joint_r_down_front",
    "joint_l_down_rear",
    "joint_r_down_rear",
]

WHEEL_JOINT_NAMES = ["joint_l_wheel", "joint_r_wheel"]

Wheelleg_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{AssetPath}/usd_files/wheelparallel/wheelleg_SLDASM_fixed.usd",
        activate_contact_sensors=True,
        copy_from_source=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False,
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=6,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Standing pose from closed-loop kinematics at up_front=-0.74 rad,
        # up_rear=+0.74 rad.  down_front/down_rear are solved so the wheel and
        # leg_end loop anchors coincide.
        pos=(0.0, 0.0, 0.1693),
        joint_pos={
            "joint_l_up_front": -0.74,
            "joint_r_up_front": -0.74,
            "joint_l_up_rear": 0.74,
            "joint_r_up_rear": 0.74,
            "joint_l_down_front": 0.7153,
            "joint_r_down_front": 0.7143,
            "joint_l_down_rear": -0.7167,
            "joint_r_down_rear": -0.7157,
            "joint_l_wheel": 0.0,
            "joint_r_wheel": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs_act": IdealPDActuatorCfg(
            joint_names_expr=LEGS_ACT_JOINT_NAMES,
            stiffness=60.0,
            damping=2.0,
            effort_limit=30.0,
            velocity_limit=17.0,
            armature=DM8009_ARMATURE,
        ),
        "legs_inact": IdealPDActuatorCfg(
            joint_names_expr=LEGS_INACT_JOINT_NAMES,
            stiffness=0.0,
            damping=0.01,
            effort_limit=50.0,
            velocity_limit=300.0,
            armature=1.0e-4,
        ),
        "wheel": IdealPDActuatorCfg(
            joint_names_expr=WHEEL_JOINT_NAMES,
            stiffness=0.0,
            damping=0.5,
            effort_limit=10.0,
            velocity_limit=100.0,
            armature=0.0,
        ),
    },
)
