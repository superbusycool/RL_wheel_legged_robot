# =============================================================================
# Copyright (c) 2026 SCUTRobotLab
# SPDX-License-Identifier: MIT
#
# Part of the wheeled-legged_RL project.
# See LICENSE for full license terms.
# =============================================================================

"""Constants and small helpers for the parallel-linkage wheel-legged task.

This module is intentionally self-contained: it does not import from the
Wheelbipe V13/V14/25-v3 task packages.
"""

# Actuated hip joints (2 per leg).
WHEELLEG_ACT_JOINT_NAMES = (
    "joint_l_up_front",
    "joint_r_up_front",
    "joint_l_up_rear",
    "joint_r_up_rear",
)

# Passive revolute joints of the parallel linkage.
WHEELLEG_INACT_JOINT_NAMES = (
    "joint_l_down_front",
    "joint_r_down_front",
    "joint_l_down_rear",
    "joint_r_down_rear",
)

WHEELLEG_WHEEL_JOINT_NAMES = ("joint_l_wheel", "joint_r_wheel")

# Ordered leg joints/bodies used by reset and symmetry helpers.
WHEELLEG_ORDERED_LEG_JOINT_NAMES = (
    "joint_l_up_front",
    "joint_r_up_front",
    "joint_l_up_rear",
    "joint_r_up_rear",
    "joint_l_down_front",
    "joint_r_down_front",
    "joint_l_down_rear",
    "joint_r_down_rear",
)

WHEELLEG_ORDERED_LEG_BODY_NAMES = (
    "l_up_front_Link",
    "r_up_front_Link",
    "l_down_front_Link",
    "r_down_front_Link",
    "l_up_rear_Link",
    "r_up_rear_Link",
    "l_down_rear_Link",
    "r_down_rear_Link",
    "l_leg_end_Link",
    "r_leg_end_Link",
)

# Name patterns for the generic index derivation in the environment.
WHEELLEG_LEGS_FRONT_NAME = ("joint_.*_up_front",)
WHEELLEG_LEGS_REAR_NAME = ("joint_.*_up_rear",)
WHEELLEG_FRONT1_NAME = ("joint_.*_up_front",)
WHEELLEG_REAR1_NAME = ("joint_.*_up_rear",)
WHEELLEG_FRONT2_NAME = ("joint_.*_down_front",)
WHEELLEG_REAR2_NAME = ("joint_.*_down_rear",)
WHEELLEG_WHEEL_LINK_NAME = (".*_wheel_Link",)
WHEELLEG_LEFT_WHEEL_LINK_NAME = ("l_wheel_Link",)
WHEELLEG_RIGHT_WHEEL_LINK_NAME = ("r_wheel_Link",)

WHEELLEG_UNDESIRED_CONTACT_LINK_NAMES = (
    "base_link",
    ".*_up_front_Link",
    ".*_down_front_Link",
    ".*_up_rear_Link",
    ".*_down_rear_Link",
    ".*_leg_end_Link",
)
WHEELLEG_DESIRED_CONTACT_LINK_NAMES = (".*_wheel_Link",)
WHEELLEG_RESET_CONTACT_LINK_NAMES = ("base_link",)

# Standing pose / height command, expressed as the VMC virtual leg length L0
# (hip midpoint -> wheel center) at up=-0.74/+0.74.  Left/right average ~0.209 m.
WHEELLEG_DEFAULT_HEIGHT_CMD = 0.200
WHEELLEG_HEIGHT_RANGE = (0.12, 0.30)
WHEELLEG_KEYBOARD_HEIGHT_RANGE = (0.12, 0.30)

__all__ = [
    "WHEELLEG_ACT_JOINT_NAMES",
    "WHEELLEG_INACT_JOINT_NAMES",
    "WHEELLEG_WHEEL_JOINT_NAMES",
    "WHEELLEG_ORDERED_LEG_JOINT_NAMES",
    "WHEELLEG_ORDERED_LEG_BODY_NAMES",
    "WHEELLEG_LEGS_FRONT_NAME",
    "WHEELLEG_LEGS_REAR_NAME",
    "WHEELLEG_FRONT1_NAME",
    "WHEELLEG_REAR1_NAME",
    "WHEELLEG_FRONT2_NAME",
    "WHEELLEG_REAR2_NAME",
    "WHEELLEG_WHEEL_LINK_NAME",
    "WHEELLEG_LEFT_WHEEL_LINK_NAME",
    "WHEELLEG_RIGHT_WHEEL_LINK_NAME",
    "WHEELLEG_UNDESIRED_CONTACT_LINK_NAMES",
    "WHEELLEG_DESIRED_CONTACT_LINK_NAMES",
    "WHEELLEG_RESET_CONTACT_LINK_NAMES",
    "WHEELLEG_DEFAULT_HEIGHT_CMD",
    "WHEELLEG_HEIGHT_RANGE",
    "WHEELLEG_KEYBOARD_HEIGHT_RANGE",
]
