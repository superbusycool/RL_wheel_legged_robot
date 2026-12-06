# =============================================================================
# Copyright (c) 2026 SCUTRobotLab
# SPDX-License-Identifier: MIT
#
# Part of the wheeled-legged_RL project.
# See LICENSE for full license terms.
# =============================================================================

"""Task registration for the user's parallel-linkage wheel-legged robot."""

import gymnasium as gym

gym.register(
    id="Robotics-Wheelleg-Flat-v0",
    entry_point=f"{__name__}.env:WheellegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheellegFlatEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg:WheellegFlatPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Robotics-Wheelleg-Flat-Play-v0",
    entry_point=f"{__name__}.env:WheellegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheellegFlatPlayEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg:WheellegFlatPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Robotics-Wheelleg-MultiSkill-v0",
    entry_point=f"{__name__}.env:WheellegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheellegMultiSkillEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg:WheellegFlatPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Robotics-Wheelleg-MultiSkill-Play-v0",
    entry_point=f"{__name__}.env:WheellegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:WheellegMultiSkillPlayEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg:WheellegFlatPPORunnerCfg"
        ),
    },
)
