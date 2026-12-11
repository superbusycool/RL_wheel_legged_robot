
import agent_tasks.manager.mdp.isaaclab as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelCfg, ConstantNoiseCfg, UniformNoiseCfg, GaussianNoiseCfg
from dataclasses import MISSING, field
from collections import OrderedDict
import copy
import os
import torch


from agent_world.assets.wheelleg import Wheelleg_CFG
from agent_tasks.direct.wheelleg.cfg_utils import (
    WHEELLEG_DEFAULT_HEIGHT_CMD,
    WHEELLEG_DESIRED_CONTACT_LINK_NAMES,
    WHEELLEG_FRONT1_NAME,
    WHEELLEG_FRONT2_NAME,
    WHEELLEG_HEIGHT_RANGE,
    WHEELLEG_KEYBOARD_HEIGHT_RANGE,
    WHEELLEG_LEGS_FRONT_NAME,
    WHEELLEG_LEGS_REAR_NAME,
    WHEELLEG_LEFT_WHEEL_LINK_NAME,
    WHEELLEG_ORDERED_LEG_BODY_NAMES,
    WHEELLEG_ORDERED_LEG_JOINT_NAMES,
    WHEELLEG_REAR1_NAME,
    WHEELLEG_REAR2_NAME,
    WHEELLEG_RESET_CONTACT_LINK_NAMES,
    WHEELLEG_RIGHT_WHEEL_LINK_NAME,
    WHEELLEG_UNDESIRED_CONTACT_LINK_NAMES,
    WHEELLEG_WHEEL_LINK_NAME,
)

@configclass
class WheellegEventCfg:
    # on start up body_mass randomlization
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (1.1, 1.5),#kg
            "operation": "scale",
        },
    )
    add_leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[
                ".*_up_front_Link", ".*_down_front_Link",
                ".*_up_rear_Link", ".*_down_rear_Link", ".*_leg_end_Link",
            ]),
            "mass_distribution_params": (1.0, 1.2),
            "operation": "scale",
        },
    )
    add_wheel_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_Link"),
            "mass_distribution_params": (1.0, 1.3),
            "operation": "scale",
        },
    )
    base_com = EventTerm(#域随机化机体质心偏置
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
        },
    )
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_Link"),
            "static_friction_range": (0.5, 1.0),#静态摩擦系数
            "dynamic_friction_range": (0.4, 0.8),#动态摩擦系数
            "restitution_range": (0.0, 0.2),#弹性恢复系数
            "num_buckets": 64,#用于离散化物理材料属性的桶数
            "make_consistent": True,
        },
    )
    # on reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_vel_b,
        mode="reset",
        params={
            "pose_range": {
                # "x": (-0.5, 0.5), 
                # "y": (-0.5, 0.5),
                "z": (0.0, 0.1),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                # "z": (-0.25, 0.5),
                # "roll": (-0.25, 0.25),
                # "pitch": (-0.25, 0.25),
                # "yaw": (-0.25, 0.25),
            },
        },
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # on interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={
            # "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "velocity_range": {"x": (-0.25, 0.25), "y": (-0.25, 0.25)}
            },
    )
    # base_external_force_torque = EventTerm(
    #     func=mdp.apply_external_force_torque,
    #     mode="interval",
    #     interval_range_s=(5.0, 10.0),
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
    #         "force_range": (-25.0, 25.0),
    #         "torque_range": (-2.5, 2.5),
    #     },
    # )
    base_external_force_torque_xyz = EventTerm(
        func=mdp.apply_external_force_torque_xyz,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "force_range": ((-10.,10.),(-10.0, 10.0),(-10.,10.)),
            "torque_range": ((-1., 1.),(-1.,1.),(-1.,1.)),
        },
    )

@configclass
class WheellegBaseEnvCfg(DirectRLEnvCfg):
    ''' env configs '''
    # env
    decimation = 4 # 1/200 -> 4    1/500 -> 5
    episode_length_s = 20.0
    termination_roll_deg = 40.0   # 终止条件：|roll| 超过该角度则 reset
    termination_pitch_deg = 40.0  # 终止条件：|pitch| 超过该角度则 reset
    termination_duration_enabled: bool = False
    termination_duration_steps: int = 1
    action_space = 6
    observation_space = 32
    state_space = 32
    value_space = 1
    reset_heading_axis_aligned_only: bool = False
    reset_heading_axis_aligned_candidates_deg: tuple[float, ...] = (0.0, 90.0, 180.0, -90.0)
    reset_heading_target_terminate_enabled: bool = False
    reset_heading_target_terminate_threshold_deg: float = 2.0
    # frame stack 仅观测当前的一帧
    num_obs_hist = 1
    num_privileged_obs_hist = 1
    num_single_obs = 28
    num_single_privileged_obs = 32
    # Joint / body name patterns used to derive reward and observation indices.
    legs_front_name: tuple[str, ...] = WHEELLEG_LEGS_FRONT_NAME
    legs_rear_name: tuple[str, ...] = WHEELLEG_LEGS_REAR_NAME
    front1_name: tuple[str, ...] = WHEELLEG_FRONT1_NAME
    rear1_name: tuple[str, ...] = WHEELLEG_REAR1_NAME
    front2_name: tuple[str, ...] = WHEELLEG_FRONT2_NAME
    rear2_name: tuple[str, ...] = WHEELLEG_REAR2_NAME
    wheel_link_name: tuple[str, ...] = WHEELLEG_WHEEL_LINK_NAME
    left_wheel_link_name: tuple[str, ...] = WHEELLEG_LEFT_WHEEL_LINK_NAME
    right_wheel_link_name: tuple[str, ...] = WHEELLEG_RIGHT_WHEEL_LINK_NAME
    undesired_contact_link_names: tuple[str, ...] = WHEELLEG_UNDESIRED_CONTACT_LINK_NAMES
    desired_contact_link_names: tuple[str, ...] = WHEELLEG_DESIRED_CONTACT_LINK_NAMES
    reset_contact_link_names: tuple[str, ...] = WHEELLEG_RESET_CONTACT_LINK_NAMES
    task_flag_obs_enabled: bool = False
    task_flag_obs_dim: int = 0
    play_height_scanner_debug_vis: bool = False
    play_terrain_debug_vis: bool = False
    play_ang_vel_z_debug_vis: bool = True
    play: bool = False
    play_keep_done_reset: bool = False
    reset_heading_axis_aligned_only: bool = False
    reset_heading_axis_aligned_candidates_deg: tuple[float, ...] = (0.0, 90.0, 180.0, -90.0)
    reset_heading_target_terminate_enabled: bool = False
    reset_heading_target_terminate_threshold_deg: float = 2.0
    enable_state_machines: bool = True#是否开启状态机
    #射线扫描配置，用于检测前方障碍物和台阶
    wheel_forward_scan_cfg: dict = field(default_factory=lambda: {
        "enabled": False,
        "scan": {
            "forward_offset": 0.10,
        },
        "detect": {
            "step_height_min": 0.15,
            "step_height_max": 0.25,
            "wall_height": 0.25,
        },
        "height_cmd": {#高度命令增加
            "bias": 0.05,
            "hold_s": 2.0,
            "max": None,
        },
    })
    undesired_contact_force_threshold: float = 5.0
    desired_contact_force_threshold: float = 1.0
    # 概率帧遮蔽：[p_keep_1, p_keep_2, ..., p_keep_M]
    # 训练时每步对每个环境独立采样保留帧数，剩余历史帧置零
    # 例：[0.4, 0.1] 表示 40% 只保留最新1帧，10% 保留最新2帧，50% 保留全部帧
    # None 表示关闭（默认）
    frame_mask_probs: list | None = None

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,  # inner simulation time step 1/200-1/500
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # height scanner for body height estimation
    height_scanner: RayCasterCfg = RayCasterCfg(#挂载位置
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
        ray_alignment = "yaw",#射线只跟随yaw
        pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.015, 0.015)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],#只对地面扫描
    )
    dot_scanner: RayCasterCfg = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=32, env_spacing=4.0, replicate_physics=True
    )

    # robot
    robot_cfg: ArticulationCfg = MISSING

    # data delays
    obs_delay_cfg = {
        # IMU：两类一起延迟
        'root_ang_vel_b': [1, 3],
        'projected_gravity_b': [1, 3],

        # motor/encoder：两类一起延迟
        'joint_pos': [1, 3],
        'joint_vel': [1, 3],
    }
    obs_history_len = 4
    obs_default_time_lag = 3
    use_obs_delay = True
    
    act_delay_cfg = {
        'leg_actions': [1, 5],
        'wheel_actions': [1, 5],
    }
    use_act_delay = True


@configclass
class WheellegFlatBaseEnvCfg(WheellegBaseEnvCfg):
    ''' basic configs '''
    # play 模式下低频打印 undesired link 接触情况；<=0 关闭
    #日志配置
    undesired_contact_debug_interval: int = 0
    undesired_contact_debug_force_threshold: float = 1.0
    undesired_contact_debug_max_envs: int = 4
    undesired_contact_debug_max_links: int = 6

    # robot
    robot_cfg: ArticulationCfg = Wheelleg_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    # five-bar VMC parameters (Zhihu p/613007726, leg_func_calc.m).
    # Values below are the sagittal-plane (x-z) projections measured from the
    # USD at the zero pose; replace with real-robot measurements if needed.
    # l1/l4: front/rear upper link, l2/l3: front/rear lower link,
    # l5: distance between the front/rear hip pivots.
    l1 = 0.15
    l2 = 0.25
    l3 = 0.25
    l4 = 0.15
    l5 = 0.11
    # Map USD joint angles to five-bar link angles: phi = sign * q + offset.
    phi1_sign = 1.0
    phi1_offset = 0.4101
    phi4_sign = 1.0
    phi4_offset = 2.7382
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    # legs joints that should be controlled
    legs_act_name = robot_cfg.actuators["legs_act"].joint_names_expr
    # legs joints that have no effort
    legs_inact_name = robot_cfg.actuators["legs_inact"].joint_names_expr
    # wheels joints
    wheel_name = robot_cfg.actuators["wheel"].joint_names_expr
    # action scale
    leg_action_scale = 0.5
    wheel_action_scale = 1.0
    # obs scale
    lin_vel_scale = 1.0
    height_scale = 1.0
    ang_vel_scale = 1.0
    joint_pos_scale = 1.0
    joint_vel_scale = 1.0
    wheel_vel_scale = 1.0
    joint_torque_scale = 1.0

    ''' commands '''
    # motion commands
    commands = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0, 8.0),
        rel_standing_envs=0.1,
        rel_heading_envs=0.5,
        heading_command=True,
        heading_control_stiffness=1.0,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-3.0, 3.0),
            lin_vel_y=(0., 0.),
            ang_vel_z=(0, 0),
            heading=(0, 0)
        ),
    )
    # height commands
    default_height_cmd = 0.20
    height_range = [0.14,0.30]
    use_leg_length_as_height = False
    # 高度来源:
    # 1) use_leg_length_as_height=True  -> 使用腿长
    # 2) use_leg_length_as_height=False 且 use_absolute_height=False -> 使用 raycast 估计地面后的相对高度
    # 3) use_absolute_height=True -> 直接使用世界坐标绝对高度，并关闭 raycast height_scanner
    use_absolute_height = False
    # Optional clamp on the observed height signal before obs/reward/trace consumers use it.
    height_obs_clip_enabled = False
    height_obs_clip_range = [None, None]
    # extra commands
    # use_lin_vel_x_constrain = True # constrain lin vel x between tar and cur
    # lin_vel_x_constrain = 1.

    ''' dof limits '''
    leg_front_rear_range = [0.,1.4] # rad
    soft_range_scale = 1. # [0,1]
    foot_bound_dist = 0.15 # m, 脚端边界距离，超过则进入惩罚区域
    no_fork_distance = 0.05 # m
    no_fork_z_distance = 0.05 # m
    upper_joint_limit = 3.14 # rad
    lower_joint_limit = -3.14 # rad
    max_wheel_torque = 10. # N/m
    mute_wheel_pos_obs = False

    ''' wheel control mode '''
    # True: 轮速控制（policy 输出目标角速度，对目标位置做 damping）
    # False: 力矩控制（policy 输出目标力矩，默认行为）
    use_wheel_vel_control: bool = True
    wheel_vel_action_scale: float = 10.0  # 轮速模式的 action scale（rad/s per unit）
    max_wheel_vel: float = 100.0           # 轮速模式最大轮速限制（rad/s）

    ''' action filter '''
    use_action_low_pass_filter: bool = False
    action_low_pass_prev_weight: float = 0.2
    action_low_pass_curr_weight: float = 0.8

    ''' reset and randomizations '''
    events: WheellegEventCfg = WheellegEventCfg()

    # randomly spesify leg and wheel wheels while reseting
    use_joint_vel_random_start = True
    leg_joint_vel_range = [-0.3,0.3]
    wheel_joint_vel_range = [-5.,5.]
    
    # random obs and act time lag
    # obs_delay_cfg = {
    #     'root_ang_vel_b':[0,4],
    #     'projected_gravity_b':[0,4],
    #     'joint_pos':[0,4],
    #     'joint_vel':[0,4],
    # }
    # act_delay_cfg = {
    #     'leg_actions':[0,6],
    #     'wheel_actions':[0,6],
    # }

    ''' rewards '''
    lin_vel_err_constraint = None
    lin_vel_xy_sigma = 0.25
    lin_vel_xy_soft_sigma = 1.0
    lin_vel_xy_tight_sigma = 0.01
    lin_vel_xy_torlarance_gap = 0.5
    lin_vel_xy_square_sigma = 1.0
    high_speed_pen_sigma = 1.0
    ang_vel_err_constraint = None
    ang_vel_z_sigma = 0.25
    amg_vel_z_soft_sigma = 1.0
    ang_vel_z_torlarance_gap = 1.0
    ang_vel_z_square_sigma = 0.25
    high_angVel_pen_sigma = 1.0
    height_err_constraint = None
    height_sigma = 0.01
    height_soft_sigma = 0.1
    height_tight_sigma = 0.003
    height_square_sigma = 5.
    height_l1_sigma = 2.
    height_tanh_sigma = 0.02
    height_torlarance_gap = 0.02
    base_height_bound = 0.2
    pen_base_too_low_sigma = 5.
    wheel_motor_z_axis_align_ref_y_offset = 0.217
    wheel_motor_z_axis_align_tolerance = 0.0
    wheel_motor_z_axis_align_sigma = 0.01
    wheel_motor_z_axis_align_tight_sigma = 0.001
    lin_vel_z_sigma = 0.25
    orientation_x_bias = 2.
    orientation_x_sigma = 1.
    orientation_x_A = 2.
    orientation_y_bias = 2.
    orientation_y_sigma = 1.
    orientation_y_A = 2.
    orientation_x_square_sigma = 4.
    orientation_y_square_sigma = 2.
    orientation_y_exp_sigma = 0.01
    orientation_x_exp_sigma = 0.01
    flat_pitch_l1_sigma = 1.0
    flat_roll_l1_sigma = 1.0
    flat_pitch_tanh_sigma = 0.05
    flat_roll_tanh_sigma = 0.05
    foot_bound_square_sigma = 2.
    foot_bound_exp_pen_sigma = 0.2
    foot_bound_exp_sigma = 0.02
    foot_bound_ssquare_sigma = 8.
    no_fork_square_sigma = 2.
    no_fork_exp_sigma = 0.0001
    no_fork_z_square_sigma = 2.
    no_fork_z_exp_sigma = 0.0001
    l_leg_ang_exp_sigma = 0.1
    r_leg_ang_exp_sigma = 0.1

    # 速度/角速度奖励门控：只有接近水平时 tracking 奖励才能高
    # gate = exp(- upright_err / vel_upright_gate_sigma), 其中 upright_err = sum(pgb_xy^2)
    vel_upright_gate_enabled: bool = True
    vel_upright_gate_sigma: float = 0.5
    # 速度/角速度高度门控：直接使用 height tracker 形式 gate=exp(-height_err/sigma)
    # vel_height_gate_tracker_sigma=None 时复用 height_sigma；
    # 参考：0.005(非常严格，稍低就大幅降速奖励) / 0.01(平衡) / 0.02(更宽松)
    vel_height_gate_enabled: bool = True
    vel_height_gate_tracker_sigma: float = 0.02
    # 高度跟随奖励门控：只有接近水平时高度 tracking 奖励才高
    height_upright_gate_enabled: bool = True
    height_upright_gate_sigma: float = 0.8
    stand_still_deadzone_enabled: bool = True
    stand_still_deadzone_threshold: float = 0.2
    rewards = OrderedDict(
        ### alive
        # termination = 0.,
        # epi_len = 0.,

        ### regularization
        # joint_acc = -2.5e-8,
        # leg_joint_acc = -2.5e-8,
        # wheel_acc = -2.5e-9,
        # joint_vel = -5.0e-7,
        # leg_joint_vel = -5.0e-7,
        # wheel_vel = -5.0e-7,
        joint_torque = -1e-5,
        wheel_power = -1e-4,
        lin_vel_z = -0.1,
        # lin_vel_z_exp = 0.5,
        ang_vel_xy = -0.05,
        action_rate = -0.01,
        action_smoothness = -0.05,

        ### tasks
        # flat_orientation = -1.,
        flat_orientation_y = -1.,
        flat_orientation_y_v = -1.,
        # flat_orientation_x = -5.,
        flat_orientation_x_v = -1.,

        track_lin_vel_xy = 1.0,
        track_lin_vel_xy_tight = 0.2,
        track_lin_vel_xy_huge_gap = -1.0,
        track_lin_vel_xy_square = -1.0,
        # penalty_high_speed = -1.0,

        track_ang_vel_z = 0.5,
        # track_ang_vel_z_soft = 0.3,
        # track_ang_vel_z_huge_gap = -1.0,
        track_ang_vel_z_square = -1.0,

        # track_height_square = -1.0,
        track_height_exp = 0.7,
        track_height_exp_soft = 0.0,
        track_height_exp_tight = 0.3,
        track_height_exp_both_wheels_contact = 0.3,
        wheel_motor_z_axis_align_exp = 0.1,
        wheel_motor_z_axis_align_exp_tight = 0.1,

        # stand_nice = -0.0,
        no_fork = -1.0,
        no_fork_z = -2.0,
        # no_fork_exp = -0.5,
        # no_fork_z_exp = -0.5,
        # no_fork_square = -1.0,
        # no_fork_z_square = -1.0,
        # undesired_contact = -10.,
        # desired_contact = -0.0,

        ### limits
        # actions_joint_limits = -0.0,
        # current_joint_limits = -1.0,

        ### standup (仅 enable_standup_training 时生效)
        # standup_height = 0.0,
        # standup_vel_z = -1.0,
        # standup_smoothness = -0.1,
        # standup_joint_torque = -1e-3,
        # standup_wheel_power = -1e-2,
        # standup_leg_joint_acc = -1e-8,
        # standup_wheel_vel = -1e-4,

    )


@configclass
class WheellegCurriculumCfg:
    """Automatic command-range curriculum for the wheelleg task.

    The velocity command range starts narrow and is widened once the recent
    ``track_lin_vel_xy`` return reaches the stage threshold.
    """

    command_velocity = CurrTerm(
        func=mdp.CommandVelocityProgression,
        params={
            "reward_key": "track_lin_vel_xy",
            "num_steps_per_env": 24,
            "window_size": 64,
            "min_stage_episodes": 64,
            "normalize_by_episode_length": True,
            "initial_stage": 0,
            "stages": [
                {
                    "lin_vel_x": (-1.0, 1.0),
                    "ang_vel_z": (-1.0, 1.0),
                    "threshold": 0.040,
                    "min_episodes": 64,
                },
                {
                    "lin_vel_x": (-1.5, 1.5),
                    "ang_vel_z": (-1.5, 1.5),
                    "threshold": 0.045,
                    "min_episodes": 64,
                },
                {
                    "lin_vel_x": (-2.0, 2.0),
                    "ang_vel_z": (-2.0, 2.0),
                },
            ],
        },
    )


@configclass
class WheellegFlatEnvCfg(WheellegFlatBaseEnvCfg):
    """Flat PPO task for the parallel-linkage wheel-legged robot.

    The robot has 4 actuated hip joints (2 per leg) and 2 wheels, so the action
    and observation dimensions match the base ``WheellegEnv`` (6 actions,
    28 policy observations).  This robot has no spring or gimbal; V14-specific
    state-machine features are disabled.
    """

    # -- asset ---------------------------------------------------------------
    robot_cfg = Wheelleg_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    legs_act_name = robot_cfg.actuators["legs_act"].joint_names_expr
    legs_inact_name = robot_cfg.actuators["legs_inact"].joint_names_expr
    wheel_name = robot_cfg.actuators["wheel"].joint_names_expr

    # -- name mapping (user's USD) ------------------------------------------
    legs_front_name = WHEELLEG_LEGS_FRONT_NAME
    legs_rear_name = WHEELLEG_LEGS_REAR_NAME
    front1_name = WHEELLEG_FRONT1_NAME
    rear1_name = WHEELLEG_REAR1_NAME
    front2_name = WHEELLEG_FRONT2_NAME
    rear2_name = WHEELLEG_REAR2_NAME
    wheel_link_name = WHEELLEG_WHEEL_LINK_NAME
    left_wheel_link_name = WHEELLEG_LEFT_WHEEL_LINK_NAME
    right_wheel_link_name = WHEELLEG_RIGHT_WHEEL_LINK_NAME
    undesired_contact_link_names = WHEELLEG_UNDESIRED_CONTACT_LINK_NAMES
    desired_contact_link_names = WHEELLEG_DESIRED_CONTACT_LINK_NAMES
    reset_contact_link_names = WHEELLEG_RESET_CONTACT_LINK_NAMES

    # Ordered list used by reset/symmetry helpers.  Only revolute leg joints
    # exist; the fixed/spherical loop constraints are not articulation DOFs.
    ordered_leg_joint_names = WHEELLEG_ORDERED_LEG_JOINT_NAMES
    ordered_leg_body_names = WHEELLEG_ORDERED_LEG_BODY_NAMES

    # -- disable V14-specific mechanics -------------------------------------
    enable_state_machines = False
    # V14 five-bar IK random start is intentionally disabled for this robot.
    use_joint_vel_random_start = True

    # VMC-based random posture reset: sample the virtual leg length L0 and
    # swing angle theta0 per side, then solve the five-bar inverse kinematics
    # for the four active hip angles.  The passive down joints stay at their
    # default values and the closed-loop constraint settles them.
    use_vmc_random_start = True
    vmc_leg_length_range = (0.14, 0.30)
    vmc_leg_angle_range = (-1.65, -1.50)
    vmc_wheel_angle_range = (-torch.pi, torch.pi)
    # Base-frame z of the hip midpoint.  Used to set the root height so the
    # lowest wheel just touches the ground for the sampled L0/theta0.
    vmc_hip_mid_z = 0.134
    vmc_wheel_radius = 0.1
    vmc_spawn_clearance = 0.01
    # Map the five-bar knee bend angles to the passive down-joint angles:
    # q_down = delta + offset.  Calibrated at the default standing pose.
    vmc_down_front_offset = 2.84958
    vmc_down_rear_offset = -2.85038

    # -- height / leg length ------------------------------------------------
    # Compute the height signal from the five-bar VMC leg lengths (L0) instead
    # of the simulated wheel-link positions, so the same signal is available on
    # the real robot from joint encoders only.
    use_leg_length_as_height = True
    use_vmc_height = True
    # Standing pose gives VMC L0 ~= 0.206 m (hip midpoint -> wheel center).
    default_height_cmd = WHEELLEG_DEFAULT_HEIGHT_CMD
    height_range = list(WHEELLEG_HEIGHT_RANGE)
    keyboard_height_range = list(WHEELLEG_KEYBOARD_HEIGHT_RANGE)
    mute_wheel_pos_obs = True

    # -- dimensions ----------------------------------------------------------
    num_single_obs = 28
    num_single_privileged_obs = 32
    state_space = 32
    privileged_extra_obs_enabled = False
    task_flag_obs_enabled = False
    num_obs_hist = 1
    num_privileged_obs_hist = 1

    # -- actions -------------------------------------------------------------
    leg_action_scale = 0.5
    wheel_action_scale = 1.0
    use_wheel_vel_control = True
    max_wheel_torque = 5.8
    upper_joint_limit = 2.1
    lower_joint_limit = -1.92

    # -- commands ------------------------------------------------------------
    commands = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 2.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-2.0, 2.0),
            heading=(0.0, 0.0),
        ),
    )

    # -- rewards -------------------------------------------------------------
    # Curated subset of the tuned base flat rewards.  V14-specific geometry
    # terms (fork distance, leg-axis alignment) are disabled for the first
    # iteration; the generic velocity/height/orientation/regularization terms
    # are kept.
    rewards = OrderedDict(
        # regularization
        joint_torque=-1e-5,
        wheel_power=-1e-4,
        lin_vel_z=-0.2,
        ang_vel_xy=-0.05,
        action_rate=-0.02,
        action_smoothness=-0.1,
        # orientation
        flat_orientation_y=-1.0,
        flat_orientation_y_v=-1.0,
        flat_orientation_x_v=-1.0,
        # velocity tracking
        track_lin_vel_xy=1.0,
        track_lin_vel_xy_tight=0.05,
        track_lin_vel_xy_huge_gap=-1.0,
        track_lin_vel_xy_square=-1.0,
        track_ang_vel_z=1.0,
        track_ang_vel_z_square=-1.0,
        # height / leg length
        track_height_exp=1.0,
        track_height_exp_soft=0.0,#误差严格程度
        track_height_exp_tight=0.1,
        track_height_exp_both_wheels_contact=0.0,
        wheel_motor_z_axis_align_exp=0.1,
        wheel_motor_z_axis_align_exp_tight=0.02,
        no_fork=-1.0,
        no_fork_z=-2.5,
        # contact safety
        undesired_contact=-10.0,
    )

    # -- randomization -------------------------------------------------------
    events = WheellegEventCfg()
    curriculum = WheellegCurriculumCfg()

@configclass
class wheellegjumpEnvCfg(WheellegFlatEnvCfg):
    """Reward-driven jump task (Fudan template, no phase machine).

    Jump behaviour is learned purely from rewards: flight detection comes from
    wheel contact forces, and the policy is rewarded for air time, upward
    velocity, flight height, leg tuck / push-off extension and leg symmetry.
    """

    enable_state_machines = True
    ctrl_mode_obs_enabled = True
    ctrl_mode_obs_dim = 4
    ctrl_mode_obs_layout = (
        "normal",
        "spin",
        "jump",
        "height_target",
    )
    num_single_obs = 32
    num_single_privileged_obs = 36
    state_space = 36

    # Jumping needs more tilt tolerance than plain walking.
    termination_roll_deg = 60.0
    termination_pitch_deg = 60.0
    # Fudan template resets from the default standing pose on the ground.
    use_vmc_random_start = False
    use_joint_vel_random_start = False

    jump_takeoff_state_machine_cfg = dict(
        enabled=True,
        mode="reward",
        # Target body height reward (reachable for this robot).
        jump_height_target=0.45,
        # VMC virtual leg length targets.
        leg_length_tuck=0.12,
        leg_length_extend=0.30,
        leg_length_crouch=0.15,
        leg_length_land=0.28,
        crouch_vz_threshold=-0.05,
        land_vz_threshold=-0.1,
        # Wheel contact force threshold for flight detection [N].
        contact_force_threshold=1.0,
        jump_height_sigma=0.15,
        leg_air_tuck_sigma=0.10,
        leg_land_tuck_sigma=0.10,
        leg_extend_sigma=0.10,
        leg_crouch_sigma=0.10,
        leg_land_extend_sigma=0.10,
        # theta0 is ~ -pi/2 when the virtual leg points straight down.
        theta0_vertical=-torch.pi/2,
    )

    rewards = OrderedDict(
        # velocity / yaw tracking
        track_lin_vel_xy=1.0,
        track_ang_vel_z=1.0,
        # orientation and regularization
        flat_orientation_y=-1.0,
        flat_orientation_y_v=-1.0,
        flat_orientation_x_v=-1.0,
        ang_vel_xy=-0.1,
        action_rate=-0.04,
        joint_torque=-5e-5,
        undesired_contact=-1.0,
        # reward-driven jump shaping (weights follow the Fudan template)
        jump_flight=0.30,
        jump_line_z=8.0,
        jump_height=6.0,
        jump_leg_crouch=2.0,
        jump_leg_air_tuck=1.7,
        jump_leg_land_extend=1.5,
        jump_takeoff_extend=1.5,
        jump_air_time_bonus=1.0,
        jump_vel_z_bonus=4.0,
        leg_symmetry=-8.0,
        jump_theta_zero=-2.0,
    )


@configclass
class WheellegMultiSkillEnvCfg(WheellegFlatEnvCfg):
    """Superset task: flat walking + reward-driven jump.

    The policy sees a ``jump`` flag in the ctrl-mode observation.  Jump rewards
    are gated by that flag, while height / vertical-velocity rewards are relaxed
    during the jump so they do not fight the takeoff and tuck motion.
    """

    enable_state_machines = True
    ctrl_mode_obs_enabled = True
    ctrl_mode_obs_dim = 4
    ctrl_mode_obs_layout = (
        "normal",
        "spin",
        "jump",
        "height_target",
    )
    num_single_obs = 32
    num_single_privileged_obs = 36
    state_space = 36

    termination_roll_deg = 80.0
    termination_pitch_deg = 80.0
    # Fudan template resets from the default standing pose on the ground.
    use_vmc_random_start = False
    use_joint_vel_random_start = False

    jump_takeoff_state_machine_cfg = dict(
        enabled=True,
        mode="reward",
        trigger=dict(
            mode="random",
            rate_per_s=0.5,
            min_episode_time_s=0.1,
            cooldown_s=2.0,#冷却时间
            max_active_s=2.5,
            require_ground=True,
        ),
        jump_height_target=0.45,
        leg_length_tuck=0.12,
        leg_length_extend=0.30,
        leg_length_crouch=0.15,
        leg_length_land=0.28,
        crouch_vz_threshold=-0.05,
        land_vz_threshold=-0.2,
        crouch_tolerance=0.02,
        crouch_timeout_s=1.0,
        push_timeout_s=0.6,
        tuck_timeout_s=0.8,
        contact_force_threshold=1.0,
        jump_height_sigma=0.15,
        leg_air_tuck_sigma=0.10,
        leg_land_tuck_sigma=0.10,
        leg_extend_sigma=0.10,
        leg_crouch_sigma=0.10,
        leg_land_extend_sigma=0.10,
        theta0_vertical=-torch.pi/2,
        # During a jump, keep track_height_exp at full strength: it now tracks
        # the phase-specific leg-length command (crouch/push/tuck/land), which
        # is exactly what drives the canonical jump sequence.  Only the
        # vertical-velocity penalty is relaxed so the body is allowed to rise.
        flat_reward_scale_during_jump=dict(
            track_height_exp=1.0,
            track_height_exp_tight=0.0,
            track_height_exp_both_wheels_contact=0.0,
            lin_vel_z=0.1,
        ),
    )

    def __post_init__(self):
        super().__post_init__()
        self.rewards = OrderedDict(self.rewards)
        # Align the always-on terms with the Fudan jump task.
        self.rewards.update(
            OrderedDict(
                track_lin_vel_xy=2.0,
                track_ang_vel_z=1.0,
                ang_vel_xy=-0.1,
                action_rate=-0.04,
                action_smoothness=-0.03,
                joint_torque=-5e-5,
                wheel_power=0.0,
                undesired_contact=-1.0,
                flat_orientation_y=0.0,
                flat_orientation_y_v=0.0,
                flat_orientation_x_v=0.0,
                track_lin_vel_xy_tight=0.0,
                track_lin_vel_xy_huge_gap=0.0,
                track_lin_vel_xy_square=0.0,
                track_ang_vel_z_square=-1.0,
                no_fork=0.0,
                no_fork_z=0.0,
                wheel_motor_z_axis_align_exp=0.0,
                wheel_motor_z_axis_align_exp_tight=0.0,
                # Fudan orientation / tracking-enhance terms (always active).
                fudan_orientation=-25.0,
                lin_vel_enhance=1.0,
            )
        )
        self.rewards.update(
            OrderedDict(
                jump_flight=0.30,
                jump_line_z=8.0,
                jump_height=6.0,
                jump_leg_crouch=1.0,#起跳前下蹲
                jump_leg_air_tuck=1.7,#空中收腿
                jump_leg_land_extend=1.5,#下落时伸腿
                jump_takeoff_extend=1.5,
                jump_air_time_bonus=1.0,
                jump_vel_z_bonus=4.0,
                leg_symmetry=-8.0,
                jump_theta_zero=-2.0,
                jump_crouch_vel_penalty=-5.0,
            )
        )


@configclass
class WheellegMultiSkillPlayEnvCfg(WheellegMultiSkillEnvCfg):
    """Play/evaluation config: keyboard walking, Q to trigger a jump."""

    play = True
    episode_length_s = 20.0
    play_keep_done_reset = True
    events = None
    curriculum = None
    use_vmc_random_start = False
    use_joint_vel_random_start = False

    jump_takeoff_state_machine_cfg = dict(
        enabled=True,
        mode="reward",
        trigger=dict(
            mode="flag",
            min_episode_time_s=0.0,
            cooldown_s=0.0,
            max_active_s=3.0,
            require_ground=True,
        ),
        jump_height_target=0.45,
        leg_length_tuck=0.12,
        leg_length_extend=0.30,
        leg_length_crouch=0.15,
        leg_length_land=0.28,
        crouch_vz_threshold=-0.05,
        land_vz_threshold=-0.2,
        crouch_tolerance=0.02,
        crouch_timeout_s=1.0,
        push_timeout_s=0.6,
        tuck_timeout_s=0.8,
        contact_force_threshold=1.0,
        jump_height_sigma=0.15,
        leg_air_tuck_sigma=0.10,
        leg_land_tuck_sigma=0.10,
        leg_extend_sigma=0.10,
        leg_crouch_sigma=0.10,
        leg_land_extend_sigma=0.10,
        theta0_vertical=-torch.pi/2,
        flat_reward_scale_during_jump=dict(
            track_height_exp=0.1,
            track_height_exp_tight=0.0,
            track_height_exp_both_wheels_contact=0.0,
            lin_vel_z=0.1,
        ),
    )


@configclass
class WheellegFlatPlayEnvCfg(WheellegFlatEnvCfg):
    """Play/evaluation config for the same flat task."""

    play = True
    episode_length_s = 20.0
    play_keep_done_reset = True
    events = None
    curriculum = None
    use_vmc_random_start = False
    use_joint_vel_random_start = False
