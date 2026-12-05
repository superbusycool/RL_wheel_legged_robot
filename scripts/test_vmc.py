# =============================================================================
# Copyright (c) 2026 SCUTRobotLab
# SPDX-License-Identifier: MIT
#
# Part of the wheeled-legged_RL project.
# See LICENSE for full license terms.
# =============================================================================

"""Minimal VMC accuracy viewer with joint-angle sliders.

The base is fixed in the air.  The four active hip angles are set directly
from a small UI slider panel every physics step; the four passive down joints
are free and follow the closed-loop constraints.  No actuator stiffness or
damping is used.

The terminal prints the active/passive joint angles, VMC intermediate link
angles, VMC (L0, theta0), the (L0, theta0) computed from the actual wheel
positions, and the errors.
"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VMC accuracy viewer with sliders.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=0, help="0 = run until window closes")
parser.add_argument("--self_test", action="store_true", help="sweep the active joints automatically")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb
import gymnasium as gym
import torch
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils import parse_env_cfg

import agent_world  # noqa: F401
import agent_tasks  # noqa: F401

HIP_MID_X = (-0.012490, 0.005469)  # [left, right]
HIP_MID_Z = 0.134
TASK = "Robotics-Wheelleg-Flat-Play-v0"


def main():
    cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    cfg.play = True
    cfg.events = None
    cfg.curriculum = None
    cfg.use_vmc_random_start = False
    cfg.use_joint_vel_random_start = False
    cfg.sim.gravity = (0.0, 0.0, -9.81)
    # Fix the articulation root in the air instead of teleporting it every step.
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
    cfg.robot_cfg.spawn.articulation_props.fix_root_link = True

    env = gym.make(TASK, cfg=cfg)
    env.reset()
    u = env.unwrapped

    joint_names = list(u.robot.joint_names)
    active_ids = list(u._legs_act_idx)
    active_names = [joint_names[i] for i in active_ids]
    wheel_ids = list(u._wheel_idx)
    left_wheel_body = int(u._left_wheel_link_idx[0])
    right_wheel_body = int(u._right_wheel_link_idx[0])
    num_joints = len(joint_names)

    # Soft position control: low stiffness/damping keeps the closed loop stable
    # while the sliders move the active hips.  Passive down joints stay soft.
    for name, actuator in u.robot.actuators.items():
        if name == "legs_act":
            actuator.stiffness = 30.0
            actuator.damping = 2.0
        elif name == "legs_inact":
            actuator.stiffness = 0.0
            actuator.damping = 0.05
        elif name == "wheel":
            actuator.stiffness = 0.0
            actuator.damping = 1.0

    stiffness = torch.zeros(1, len(joint_names), device=u.device)
    damping = torch.zeros(1, len(joint_names), device=u.device)
    stiffness[0, active_ids] = 30.0
    damping[0, active_ids] = 2.0
    stiffness[0, u._legs_inact_idx] = 0.0
    damping[0, u._legs_inact_idx] = 0.05
    stiffness[0, wheel_ids] = 0.0
    damping[0, wheel_ids] = 1.0
    u.robot.write_joint_stiffness_to_sim(stiffness)
    u.robot.write_joint_damping_to_sim(damping)

    targets = u.robot.data.default_joint_pos[0, active_ids].clone()
    state = {"targets": targets}

    # Simple mouse sliders for the four active hip angles.
    try:
        import omni.ui as ui

        slider_window = ui.Window("VMC Joint Sliders", width=420, height=340)
        with slider_window.frame:
            with ui.VStack(spacing=4):
                ui.Label("Directly set active hip angles [rad]")
                for i, name in enumerate(active_names):
                    ui.Label(name)
                    model = ui.SimpleFloatModel(float(targets[i]))
                    model.add_value_changed_fn(
                        lambda m, i=i: state["targets"].__setitem__(
                            i, m.get_value_as_float()
                        )
                    )
                    ui.FloatSlider(
                        model=model,
                        min=-3.1,
                        max=3.1,
                        step=0.01,
                    )
        print("Slider window created: VMC Joint Sliders", flush=True)
    except Exception as exc:
        print(f"Slider UI unavailable: {exc}", flush=True)

    print(
        "gravity:", tuple(u.cfg.sim.gravity),
        "actuator gains:", {k: (a.stiffness, a.damping) for k, a in u.robot.actuators.items()},
        "sim gains:", u.robot.data.joint_stiffness[0].tolist(),
        flush=True,
    )
    print("VMC viewer started: active hips are slider-driven; passive down joints are free.",
          flush=True)

    dt = u.cfg.sim.dt
    decimation = u.cfg.decimation
    last_print = 0.0
    step_count = 0

    while simulation_app.is_running():
        if args_cli.self_test:
            t = step_count * dt
            state["targets"][0] = -0.74 + 0.35 * torch.sin(torch.tensor(0.8 * t))
            state["targets"][1] = 0.74 + 0.35 * torch.sin(torch.tensor(0.8 * t + 1.0))

        for _ in range(decimation):
            # Soft position target for the active hips; passive joints are free.
            u.robot.set_joint_position_target(
                state["targets"].unsqueeze(0), joint_ids=active_ids
            )
            u.robot.set_joint_velocity_target(
                torch.zeros(1, len(wheel_ids), device=u.device), joint_ids=wheel_ids
            )
            u.scene.write_data_to_sim()
            u.sim.step(render=True)
            u.scene.update(dt=dt)

        step_count += 1
        now = time.time()
        if now - last_print < 0.2:
            continue
        last_print = now

        q = u.robot.data.joint_pos[0]
        u.leg_post_physics_step()
        L0 = u.L0[0]
        theta0 = u.theta0[0]

        root_pos = u.robot.data.root_pos_w[0]
        root_quat = u.robot.data.root_quat_w[0]
        wheel_pos_b = quat_apply_inverse(
            root_quat.unsqueeze(0),
            u.robot.data.body_pos_w[0, [left_wheel_body, right_wheel_body]]
            - root_pos.unsqueeze(0),
        )
        actual = []
        for side in range(2):
            rel = wheel_pos_b[side, [0, 2]] - torch.tensor(
                [HIP_MID_X[side], HIP_MID_Z], device=u.device
            )
            actual_L = torch.linalg.norm(rel)
            actual_th = torch.atan2(rel[1], rel[0])
            actual.append((actual_L, actual_th))

        print(
            f"\n[{step_count}] targets: "
            + " ".join(f"{n}={state['targets'][i].item():+.4f}" for i, n in enumerate(active_names))
            + "\n  active q: "
            + " ".join(f"{n}={q[i].item():+.4f}" for n, i in zip(active_names, active_ids))
            + "\n  passive down q: "
            + " ".join(
                f"{name}={q[joint_names.index(name)].item():+.4f}"
                for name in (
                    "joint_l_down_front",
                    "joint_r_down_front",
                    "joint_l_down_rear",
                    "joint_r_down_rear",
                )
            )
            + "\n  phi1=%+.4f %+.4f  phi4=%+.4f %+.4f  phi2=%+.4f %+.4f"
            % (
                u.phi1[0, 0].item(), u.phi1[0, 1].item(),
                u.phi4[0, 0].item(), u.phi4[0, 1].item(),
                u.phi2[0, 0].item(), u.phi2[0, 1].item(),
            )
            + "\n  VMC   L0=[%.5f, %.5f] theta0=[%+.4f, %+.4f]"
            % (L0[0].item(), L0[1].item(), theta0[0].item(), theta0[1].item())
            + "\n  actual L0=[%.5f, %.5f] theta0=[%+.4f, %+.4f]"
            % (actual[0][0].item(), actual[1][0].item(), actual[0][1].item(), actual[1][1].item())
            + "\n  error  dL=[%+.2f, %+.2f] mm  dtheta=[%+.3f, %+.3f] deg"
            % (
                (L0[0] - actual[0][0]).item() * 1000.0,
                (L0[1] - actual[1][0]).item() * 1000.0,
                (theta0[0] - actual[0][1]).item() * 180.0 / torch.pi,
                (theta0[1] - actual[1][1]).item() * 180.0 / torch.pi,
            ),
            flush=True,
        )

        if args_cli.max_steps > 0 and step_count >= args_cli.max_steps:
            break

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
