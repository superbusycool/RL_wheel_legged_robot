"""Composable wheelleg state-machine stack (local, V14-decoupled)."""

from __future__ import annotations

import torch

from agent_tasks.manager.mdp.state_machine import StateMachineManager

from .jump_takeoff import JumpTakeoffStateMachine
from .spin import SpinStateMachine
from .step_up import StepUpStateMachine


class WheellegStateMachineManager(StateMachineManager):
    """Runtime stack for spin + jump (+ step-up if scan enabled)."""

    def __init__(self, machines):
        super().__init__(machines)
        self.spin_machine = next(
            (m for m in machines if isinstance(m, SpinStateMachine)), None
        )

    @classmethod
    def from_env(cls, env):
        if not bool(getattr(env.cfg, "enable_state_machines", False)):
            return cls([])
        machines = []
        if bool(getattr(env.cfg, "spin_state_machine_cfg", {}).get("enabled", False)):
            machines.append(SpinStateMachine())
        if bool(getattr(env.cfg, "jump_takeoff_state_machine_cfg", {}).get("enabled", False)):
            machines.append(JumpTakeoffStateMachine())
        if bool(getattr(env.cfg, "wheel_forward_scan_cfg", {}).get("enabled", False)):
            machines.append(StepUpStateMachine())
        return cls(machines)

    def get_ctrl_mode_obs(self, env) -> torch.Tensor:
        n = env.num_envs
        dev = env.device
        spin = (
            self.spin_machine.spin_active
            if self.spin_machine is not None
            and self.spin_machine.spin_active is not None
            else torch.zeros(n, dtype=torch.bool, device=dev)
        )
        # "jump" is the reward-driven jump command (active during a jump).
        jump = getattr(env, "jump_active", None)
        if jump is None:
            jump = torch.zeros(n, dtype=torch.bool, device=dev)
        normal = ~(spin | jump)

        one_hot = torch.zeros(n, 3, dtype=torch.float, device=dev)
        one_hot[:, 0] = normal.float()
        one_hot[:, 1] = spin.float()
        one_hot[:, 2] = jump.float()

        # During a jump, the height target is the phase-specific VMC leg length
        # (crouch/push/tuck/land), consistent with the height_cmd observation
        # channel and the track_height_exp reward.
        get_eff = getattr(env, "_get_effective_height_cmd", None)
        if callable(get_eff):
            effective_h = get_eff()
        else:
            effective_h = torch.zeros(n, device=dev)
        target_h = torch.where(
            jump,
            effective_h,
            torch.zeros(n, device=dev),
        )
        return torch.cat(
            [one_hot, target_h.unsqueeze(-1)], dim=-1
        )

    def setup_visual_marker(self, env) -> None:
        return

    def update_visual_marker(self, env) -> None:
        return

    def apply_visual_marker_states(self, env, marker_indices, priorities, state_name_to_index):
        return marker_indices, priorities
