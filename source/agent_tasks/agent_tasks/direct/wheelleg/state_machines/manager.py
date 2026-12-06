"""Composable wheelleg state-machine stack (local, V14-decoupled)."""

from __future__ import annotations

import torch

from agent_tasks.manager.mdp.state_machine import StateMachineManager

from .airborne import AirborneStateMachine
from .jump_takeoff import JumpTakeoffStateMachine, WheellegJumpTakeoffStateMachine
from .spin import SpinStateMachine
from .step_up import StepUpStateMachine


class WheellegStateMachineManager(StateMachineManager):
    """Runtime stack for spin + airborne + jump (+ step-up if scan enabled)."""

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
        if bool(getattr(env.cfg, "airborne_state_machine_cfg", {}).get("enabled", False)):
            machines.append(AirborneStateMachine())
        if bool(getattr(env.cfg, "jump_takeoff_state_machine_cfg", {}).get("enabled", False)):
            machines.append(WheellegJumpTakeoffStateMachine())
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
        phase = getattr(env, "jump_takeoff_phase", None)
        jump = (
            phase != 0
            if phase is not None
            else torch.zeros(n, dtype=torch.bool, device=dev)
        )
        air = getattr(
            env,
            "height_reward_airborne_state",
            torch.zeros(n, dtype=torch.bool, device=dev),
        )
        recover = torch.zeros(n, dtype=torch.bool, device=dev)
        normal = ~(spin | jump | air | recover)

        one_hot = torch.zeros(n, 5, dtype=torch.float, device=dev)
        one_hot[:, 0] = normal.float()
        one_hot[:, 1] = spin.float()
        one_hot[:, 2] = jump.float()
        one_hot[:, 3] = air.float()
        one_hot[:, 4] = recover.float()

        target_h = torch.where(
            jump,
            env._get_effective_height_cmd(),
            torch.zeros(n, device=dev),
        )
        phase_time = getattr(
            env,
            "jump_takeoff_phase_time",
            torch.zeros(n, device=dev),
        )
        phase_time = torch.where(jump, phase_time, torch.zeros_like(phase_time))
        return torch.cat(
            [one_hot, target_h.unsqueeze(-1), phase_time.unsqueeze(-1)], dim=-1
        )

    def setup_visual_marker(self, env) -> None:
        return

    def update_visual_marker(self, env) -> None:
        return

    def apply_visual_marker_states(self, env, marker_indices, priorities, state_name_to_index):
        return marker_indices, priorities
