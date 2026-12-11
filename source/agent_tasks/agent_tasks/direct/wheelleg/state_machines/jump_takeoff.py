"""Reward-driven jump training (Fudan template).

There is no trigger or phase machine here.  Jump behaviour emerges from
rewards: wheel contact forces detect flight, and the policy is rewarded for
air time, upward velocity, flight height, leg tuck / push-off extension and
leg symmetry.
"""

from __future__ import annotations

import torch

from .base import WheellegStateMachineBase


class JumpTakeoffStateMachine(WheellegStateMachineBase):
    """Flight detection + jump rewards (Fudan-style)."""

    name = "jump_takeoff"

    PHASE_IDLE = 0
    PHASE_CROUCH = 1
    PHASE_PUSH = 2
    PHASE_TUCK = 3
    PHASE_LAND = 4

    def _cfg(self, env) -> dict:
        return getattr(env.cfg, "jump_takeoff_state_machine_cfg", {})

    def _zero_state(self, env, env_ids: torch.Tensor | None = None) -> None:
        tensor_names = (
            "jump_was_in_flight",
            "jump_last_contacts",
            "jump_air_time",
            "jump_max_height",
            "jump_max_air_time",
            "jump_active",
            "jump_active_time",
            "jump_active_seen_flight",
            "jump_cooldown_time",
            "jump_episode_trigger_count",
            "jump_phase",
            "jump_phase_time",
        )
        for name in tensor_names:
            value = getattr(env, name, None)
            if value is None:
                continue
            if env_ids is None:
                value.zero_()
            else:
                value[env_ids] = False if value.dtype == torch.bool else 0

    def _ensure_reward_state(self, env) -> None:
        if hasattr(env, "jump_was_in_flight"):
            return
        env.jump_was_in_flight = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.jump_last_contacts = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
        env.jump_air_time = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_max_height = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_max_air_time = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.jump_active_time = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_active_seen_flight = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.jump_cooldown_time = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_episode_trigger_count = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
        env.jump_phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.jump_phase_time = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)

    def _apply_reward_mode(
        self, env, reward_terms: dict[str, torch.Tensor], cfg: dict
    ) -> dict[str, torch.Tensor]:
        self._ensure_reward_state(env)
        # Refresh VMC leg state for the current physics step.
        env.leg_post_physics_step()

        wheel_contact_idx = getattr(env, "_desired_contact_link_idx", None)
        if wheel_contact_idx:
            force_z = env.contact_sensor.data.net_forces_w[:, wheel_contact_idx, 2]
            contact = force_z > float(cfg.get("contact_force_threshold", 1.0))
        else:
            contact = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
        # Same one-step contact filter as the Fudan template.
        contact_filt = contact | env.jump_last_contacts
        was_in_flight = torch.all(~contact_filt, dim=1)
        first_contact = env.jump_was_in_flight & (~was_in_flight)

        dt = env.step_dt
        env.jump_cooldown_time = torch.clamp(env.jump_cooldown_time - dt, min=0.0)

        # ---- jump activation (training random / play flag) ----
        trigger_cfg = cfg.get("trigger", {})
        min_episode_time_s = max(float(trigger_cfg.get("min_episode_time_s", 0.0)), 0.0)
        stable = env.episode_length_buf.to(dtype=torch.float) * dt >= min_episode_time_s#训练开始后多久可以触发跳跃
        if bool(trigger_cfg.get("require_ground", True)):
            # "on the ground" = was not in flight on the previous step, which
            # is far more robust than requiring both wheels in contact.
            stable = stable & (~was_in_flight)#当前在地面且触发了跳跃
        can_trigger = (~env.jump_active) & (env.jump_cooldown_time <= 0.0) & stable
        mode = str(trigger_cfg.get("mode", "random"))
        if mode == "random":
            probability = trigger_cfg.get("probability_per_step", None)
            if probability is None:
                probability = float(trigger_cfg.get("rate_per_s", 0.0)) * dt
            request = torch.rand(env.num_envs, device=env.device) < float(probability)#进行跳跃训练的概率
        elif mode == "flag":
            request = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        else:
            raise ValueError(f"Unsupported jump trigger mode: {mode}")
        auto_start = can_trigger & request#张量
        if torch.any(auto_start):
            env.jump_active[auto_start] = True
            env.jump_active_time[auto_start] = 0.0
            env.jump_active_seen_flight[auto_start] = False
            env.jump_episode_trigger_count[auto_start] += 1.0
            env.jump_phase[auto_start] = self.PHASE_CROUCH
            env.jump_phase_time[auto_start] = 0.0

        active_before = env.jump_active.clone()  # bool snapshot for masks
        active_f = active_before.float()         # float gate for multiplication

        # ---- jump rewards (only while the jump is active) ----
        root_z = env.robot.data.root_pos_w[:, 2]#2 column of all envs
        vz = env.robot.data.root_lin_vel_w[:, 2]
        pos_vz = torch.clamp(vz, min=0.0)# > 0m/s
        flight_f = was_in_flight.float()#两个轮子都离开地面

        height_target = float(cfg.get("jump_height_target", 0.38))
        tuck_l = float(cfg.get("leg_length_tuck", 0.16))
        extend_l = float(cfg.get("leg_length_extend", 0.30))
        crouch_l = float(cfg.get("leg_length_crouch", cfg.get("leg_length_tuck", 0.12)))
        land_l = float(cfg.get("leg_length_land", 0.28))
        crouch_vz = float(cfg.get("crouch_vz_threshold", -0.05))
        land_vz = float(cfg.get("land_vz_threshold", -0.2))
        height_sigma = max(float(cfg.get("jump_height_sigma", 0.16)), 1.0e-6)
        tuck_air_sigma = max(float(cfg.get("leg_air_tuck_sigma", 0.25)), 1.0e-6)
        leg_land_tuck_sigma = max(float(cfg.get("leg_land_tuck_sigma", 0.25)), 1.0e-6)
        extend_sigma = max(float(cfg.get("leg_extend_sigma", 0.25)), 1.0e-6)
        crouch_sigma = max(float(cfg.get("leg_crouch_sigma", 0.25)), 1.0e-6)
        land_sigma = max(float(cfg.get("leg_land_extend_sigma", 0.25)), 1.0e-6)
        theta0_vertical = float(cfg.get("theta0_vertical", -torch.pi / 2))

        l0 = env.L0
        theta0 = env.theta0

        # Air-time bonus is accumulated only while jumping.
        env.jump_air_time += torch.where(
            was_in_flight & active_before,#条件
            torch.full_like(env.jump_air_time, dt),# True  → 加 dt
            torch.zeros_like(env.jump_air_time),# False → 加 0
        )
        air_time_bonus = torch.where(
            first_contact & active_before, env.jump_air_time, torch.zeros_like(env.jump_air_time)
        )#落地瞬间得到滞空时间，落地时去累加的jump_air_time，没落地就是0，仍然为张量
        env.jump_max_air_time.copy_(torch.maximum(env.jump_max_air_time, air_time_bonus))#至今所有episode的最大值

        # ---- jump phase machine: CROUCH -> PUSH -> TUCK -> LAND ----
        phase = env.jump_phase
        env.jump_phase_time += torch.where(
            active_before,
            torch.full_like(env.jump_phase_time, dt),
            torch.zeros_like(env.jump_phase_time),
        )
        crouch_tol = max(float(cfg.get("crouch_tolerance", 0.02)), 0.0)
        crouch_timeout = max(float(cfg.get("crouch_timeout_s", 0.4)), dt)
        push_timeout = max(float(cfg.get("push_timeout_s", 0.5)), dt)
        tuck_timeout = max(float(cfg.get("tuck_timeout_s", 0.8)), dt)

        # Crouch must be completed on the ground; a tuck in the air does not
        # count.  The timeout is only a safety fallback.
        crouch_done = (phase == self.PHASE_CROUCH) & (
            (torch.all(l0 <= crouch_l + crouch_tol, dim=1) & (~was_in_flight))
            | (env.jump_phase_time >= crouch_timeout)
        )
        push_done = (phase == self.PHASE_PUSH) & (
            was_in_flight | (env.jump_phase_time >= push_timeout)
        )
        tuck_done = (phase == self.PHASE_TUCK) & (
            (was_in_flight & (vz < -land_vz)) | (env.jump_phase_time >= tuck_timeout)
        )
        new_phase = phase.clone()
        new_phase[crouch_done] = self.PHASE_PUSH
        new_phase[push_done] = self.PHASE_TUCK
        new_phase[tuck_done] = self.PHASE_LAND
        phase_changed = new_phase != phase
        env.jump_phase.copy_(new_phase)
        env.jump_phase_time[phase_changed] = 0.0

        phase_crouch = (env.jump_phase == self.PHASE_CROUCH).float()
        phase_push = (env.jump_phase == self.PHASE_PUSH).float()
        phase_tuck = (env.jump_phase == self.PHASE_TUCK).float()
        phase_land = (env.jump_phase == self.PHASE_LAND).float()
        phase_after_crouch = (env.jump_phase >= self.PHASE_PUSH).float()
        

        terms = {
            "jump_flight": flight_f * phase_after_crouch,
            "jump_line_z": pos_vz * flight_f * phase_after_crouch,
            # Pre-jump crouch: on the ground, moving down, before leaving ground.
            "jump_leg_crouch": torch.exp(-torch.sum(torch.abs(l0 - crouch_l), dim=1) / crouch_sigma)
            * phase_crouch,
            # Landing preparation: airborne, descending, extend the legs again.
            "jump_leg_land_extend": torch.exp(-torch.sum(torch.abs(l0 - land_l), dim=1) / land_sigma)
            * (phase_land * flight_f * (vz < land_vz).float()),#跳到最高点后，腿伸直，机体向下速度
            "jump_height": torch.exp(-torch.abs(root_z - height_target) / height_sigma)
            * (flight_f * phase_after_crouch),
            "jump_leg_air_tuck": torch.exp(-torch.sum(torch.abs(l0 - tuck_l), dim=1) / tuck_air_sigma)
            * (phase_tuck * flight_f),#学的是空中收腿
            "jump_takeoff_extend": torch.exp(-torch.sum(torch.abs(l0 - extend_l), dim=1) / extend_sigma)
            * (phase_push * torch.any(contact, dim=1).float() * (vz > 0.05).float()),#蹬腿：腿长接近0.3；轮子还在地面；机体向上速度
            "jump_air_time_bonus": air_time_bonus * 0.15,
            "jump_vel_z_bonus": pos_vz * 0.15 * phase_push,
            # Do not reward upward motion while still crouching.
            "jump_crouch_vel_penalty": pos_vz * phase_crouch,
            # Leg symmetry (left vs right): always active, so the policy turns
            # with wheel differential instead of asymmetric leg extension, and
            # keeps both legs at the same length while walking/jumping.
            "leg_symmetry": torch.square(theta0[:, 0] - theta0[:, 1])
            + 15.0 * torch.square(l0[:, 0] - l0[:, 1]),
            "jump_theta_zero": torch.sum(torch.square(theta0 - theta0_vertical), dim=1),#左右腿同步惩罚
            # Fudan `orientation` / `tracking_lin_vel_enhance` (always active).
            "fudan_orientation": torch.sum(
                torch.square(env.robot.data.projected_gravity_b[:, :2]), dim=1
            ),
            "lin_vel_enhance": 2.0
            * (
                torch.exp(
                    -torch.square(env.command[:, 0] - env.robot.data.root_lin_vel_b[:, 0]) / 2.5
                )
                - 1.0
            ),
        }
        zero = torch.zeros(env.num_envs, device=env.device)
        for name, value in terms.items():
            gate = active_f if name.startswith("jump_") else 1.0
            reward_terms[name] = reward_terms.get(name, zero) + value * gate

        # While jumping, relax the flat-task reward terms that fight it.缩放奖励
        for name, scale in cfg.get("flat_reward_scale_during_jump", {}).items():
            if name in reward_terms:
                factor = 1.0 - active_f + active_f * float(scale)
                reward_terms[name] = reward_terms[name] * factor

        # ---- landing / timeout -> deactivate + cooldown ----
        env.jump_active_seen_flight |= env.jump_active & was_in_flight
        max_active_s = max(float(trigger_cfg.get("max_active_s", 1.0)), dt)
        env.jump_active_time += torch.where(
            env.jump_active,
            torch.full_like(env.jump_active_time, dt),
            torch.zeros_like(env.jump_active_time),
        )
        stop = active_before & (
            (env.jump_active_seen_flight & first_contact)
            | (env.jump_active_time >= max_active_s)
        )
        if torch.any(stop):
            env.jump_active[stop] = False
            env.jump_active_time[stop] = 0.0
            env.jump_active_seen_flight[stop] = False
            env.jump_phase[stop] = self.PHASE_IDLE
            env.jump_phase_time[stop] = 0.0
            env.jump_cooldown_time[stop] = max(
                float(trigger_cfg.get("cooldown_s", 1.0)), 0.0
            )

        # Reset air timer on landing.
        env.jump_air_time = torch.where(
            first_contact & active_before, torch.zeros_like(env.jump_air_time), env.jump_air_time
        )

        env.jump_was_in_flight.copy_(was_in_flight)
        env.jump_last_contacts.copy_(contact)
        env.jump_max_height.copy_(
            torch.maximum(env.jump_max_height, root_z * active_f * flight_f)
        )
        return reward_terms

    def get_effective_height_cmd(self, env, height_cmd: torch.Tensor) -> torch.Tensor:
        """Command the VMC leg length (L0) directly for each jump phase.

        This reuses the policy's already-trained height tracking: the flat
        ``track_height_exp`` reward pulls L0 toward ``height_cmd``.  Overriding
        the command per phase therefore drives the canonical
        crouch -> push -> tuck -> land sequence positionally, instead of
        relying on reward shaping alone.
        """
        cfg = self._cfg(env)
        if not bool(cfg.get("enabled", False)):
            return height_cmd
        if not hasattr(env, "jump_phase"):
            return height_cmd
        out = height_cmd.clone()
        phase = env.jump_phase
        crouch_l = float(cfg.get("leg_length_crouch", 0.15))
        extend_l = float(cfg.get("leg_length_extend", 0.30))
        tuck_l = float(cfg.get("leg_length_tuck", 0.15))
        land_l = float(cfg.get("leg_length_land", 0.28))
        out[phase == self.PHASE_CROUCH] = crouch_l
        out[phase == self.PHASE_PUSH] = extend_l
        out[phase == self.PHASE_TUCK] = tuck_l
        out[phase == self.PHASE_LAND] = land_l
        return out

    def activate_manual(self, env, env_ids=None) -> tuple[bool, int]:
        """Activate a jump for selected envs (used by the keyboard Q key)."""
        if not bool(self._cfg(env).get("enabled", False)):
            return False, 0
        self._ensure_reward_state(env)
        if env_ids is None:
            ids = torch.arange(env.num_envs, device=env.device)
        elif isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=env.device, dtype=torch.long)
        else:
            ids = torch.tensor(env_ids, device=env.device, dtype=torch.long)
        env.jump_active[ids] = True
        env.jump_active_time[ids] = 0.0
        env.jump_active_seen_flight[ids] = False
        env.jump_episode_trigger_count[ids] += 1.0
        env.jump_phase[ids] = self.PHASE_CROUCH
        env.jump_phase_time[ids] = 0.0
        return True, 1

    def apply_reward_term_scales(
        self, env, reward_terms: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        cfg = self._cfg(env)
        if not bool(cfg.get("enabled", False)):
            return reward_terms
        return self._apply_reward_mode(env, reward_terms, cfg)

    def append_reset_logs(
        self, env, extras: dict[str, float], env_ids: torch.Tensor
    ) -> None:
        if not bool(self._cfg(env).get("enabled", False)):
            return
        if not hasattr(env, "jump_was_in_flight"):
            return
        extras["Episode/JumpReward/FlightRatio"] = (
            env.jump_was_in_flight[env_ids].float().mean().item()
        )
        extras["Episode/JumpReward/MaxHeightMean"] = (
            env.jump_max_height[env_ids].mean().item()
        )
        extras["Episode/JumpReward/MaxAirTimeMean"] = (
            env.jump_max_air_time[env_ids].mean().item()
        )
        triggered = env.jump_episode_trigger_count[env_ids] > 0.0
        extras["Episode/JumpReward/TriggeredRatio"] = triggered.float().mean().item()
        extras["Episode/JumpReward/TriggerCountMean"] = (
            env.jump_episode_trigger_count[env_ids].mean().item()
        )
        extras["Episode/JumpReward/ActiveRatio"] = (
            env.jump_active[env_ids].float().mean().item()
        )
        if hasattr(env, "jump_phase"):
            phase = env.jump_phase[env_ids]
            extras["Episode/JumpReward/CrouchRatio"] = (phase == self.PHASE_CROUCH).float().mean().item()
            extras["Episode/JumpReward/PushRatio"] = (phase == self.PHASE_PUSH).float().mean().item()
            extras["Episode/JumpReward/TuckRatio"] = (phase == self.PHASE_TUCK).float().mean().item()
            extras["Episode/JumpReward/LandRatio"] = (phase == self.PHASE_LAND).float().mean().item()

    def on_command_updated(self, env) -> None:
        if not bool(self._cfg(env).get("enabled", False)):
            self._zero_state(env)

    def on_reset(self, env, env_ids: torch.Tensor) -> None:
        self._zero_state(env, env_ids)
