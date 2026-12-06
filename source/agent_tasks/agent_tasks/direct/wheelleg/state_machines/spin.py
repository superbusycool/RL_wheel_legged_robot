"""In-place high-yaw spin mode for the wheelleg task."""

from __future__ import annotations

import torch

from .base import WheellegStateMachineBase


class SpinStateMachine(WheellegStateMachineBase):
    """Sample a fraction of environments into an in-place spin command."""

    name = "spin"

    def __init__(self):
        self.spin_active = None
        self.spin_speed = None

    def _cfg(self, env) -> dict:
        return getattr(env.cfg, "spin_state_machine_cfg", {}) or {}

    def _ensure(self, env) -> None:
        if self.spin_active is None or self.spin_active.shape[0] != env.num_envs:
            self.spin_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            self.spin_speed = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)

    def on_reset(self, env, env_ids: torch.Tensor) -> None:
        self._ensure(env)
        cfg = self._cfg(env)
        n = env_ids.numel()
        self.spin_active[env_ids] = False
        self.spin_speed[env_ids] = 0.0
        if not bool(cfg.get("enabled", False)) or n == 0:
            return
        prob = float(cfg.get("prob", 0.0))
        low, high = cfg.get("speed_range", (2.5 * torch.pi, 3.5 * torch.pi))
        active = torch.rand(n, device=env.device) < prob
        speed = torch.empty(n, device=env.device).uniform_(float(low), float(high))
        sign = torch.where(
            torch.rand(n, device=env.device) < 0.5,
            torch.ones(n, device=env.device),
            -torch.ones(n, device=env.device),
        )
        self.spin_active[env_ids] = active
        self.spin_speed[env_ids] = speed * sign * active.float()

    def on_command_updated(self, env) -> None:
        self._ensure(env)
        mask = self.spin_active
        if torch.any(mask):
            env.command[mask, 0] = 0.0
            env.command[mask, 1] = 0.0
            env.command[mask, 2] = self.spin_speed[mask]
