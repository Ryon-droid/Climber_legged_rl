"""Configuration for Climber wheel-legged RL (Fudan ActorCriticSequence + Route A)."""
from __future__ import annotations

from wheel_legged_gym.envs.base.legged_robot_config import (
    LeggedRobotCfg,
    LeggedRobotCfgPPO,
)
from wheel_legged_gym.envs.climber.climber_physics import (
    Q1_NOMINAL,
    Q2_NOMINAL,
    Q4_NOMINAL,
)


class ClimberCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_observations = 25
        num_privileged_obs = 141  # 3 + 25 + 6*5 + 77 + 1 + 3 + 1 + 1
        obs_history_length = 5
        obs_history_dec = 1
        num_actions = 6
        env_spacing = 3.0
        send_timeouts = True
        episode_length_s = 20
        dof_vel_use_pos_diff = False
        fail_to_terminal_time_s = 1.0

    class terrain(LeggedRobotCfg.terrain):
        # Stage 2: trimesh multi-terrain curriculum (flat, slopes, rough, stairs, discrete).
        mesh_type = "trimesh"
        curriculum = True
        static_friction = 0.8
        dynamic_friction = 0.8
        restitution = 0.0
        measure_heights = True
        max_init_terrain_level = 3
        num_rows = 10
        num_cols = 20
        terrain_proportions = [0.2, 0.2, 0.2, 0.1, 0.2, 0.1]
        max_slope = 0.40
        rough_height_range = (0.015, 0.050)
        stair_height_range = (0.020, 0.090)
        discrete_height_range = (0.020, 0.080)

    class commands(LeggedRobotCfg.commands):
        curriculum = True
        basic_max_curriculum = 2.2
        advanced_max_curriculum = 1.2
        curriculum_threshold = 0.7
        num_commands = 3
        resampling_time = 5.0
        heading_command = False

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.5, 1.5]
            ang_vel_yaw = [-2.0, 2.0]
            height = [0.13, 0.22]
            heading = [-3.14, 3.14]

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.16]
        rot = [0.0, 0.0, 0.0, 1.0]  # xyzw identity (chassis already aligned)
        # PhysX 2R proxy initial angles
        default_joint_angles = {
            "left_link1_joint": Q1_NOMINAL,
            "left_link2_joint": Q2_NOMINAL,
            "left_link_3_joint": 0.0,
            "right_link1_joint": Q1_NOMINAL,
            "right_link2_joint": Q2_NOMINAL,
            "right_link_3_joint": 0.0,
        }
        # Real coaxial motor nominal angles in policy order:
        # [left_q1, left_q4, left_wheel, right_q1, right_q4, right_wheel]
        default_motor_angles = [
            Q1_NOMINAL,
            Q4_NOMINAL,
            0.0,
            Q1_NOMINAL,
            Q4_NOMINAL,
            0.0,
        ]

    class control(LeggedRobotCfg.control):
        control_type = "P"
        pos_action_scale = 0.5
        vel_action_scale = 12.0

        # Real coaxial motor PD gains (8009P legs, 3508 wheels)
        leg_kp = 40.0
        leg_kd = 1.8
        wheel_kv = 0.25

        # Base-class dict compatibility
        stiffness = {"link1": 40.0, "link2": 40.0, "link_3": 0.0}
        damping = {"link1": 1.8, "link2": 1.8, "link_3": 0.25}

        # 8009P rated 20 Nm with brief burst up to 40 Nm peak; 3508 wheel 4.9 Nm
        leg_rated_torque = 20.0
        leg_peak_torque = 40.0
        leg_peak_window_s = 0.6
        leg_cool_time_s = 2.4
        leg_speed_limit = 15.0
        enable_peak_burst = True

        wheel_torque_limit = 4.9
        wheel_speed_limit = 45.0

        spring_force_N = 450.0
        # Aligned URDF already matches closed-chain qfrc_bias within ~0.002 Nm (hip) / 0.12 Nm (knee);
        # enabling proxy_gravity_comp adds a phantom -3.31 Nm/leg bias causing ~-0.31 m/s Sim2Sim drift.
        use_gravity_comp = False
        decimation = 2  # 200 Hz sim (dt=0.005) -> 100 Hz policy

    class asset(LeggedRobotCfg.asset):
        file = "{WHEEL_LEGGED_GYM_ROOT_DIR}/resources/robots/climber/urdf/climber_proxy_aligned.urdf"
        closure_map_file = "{WHEEL_LEGGED_GYM_ROOT_DIR}/resources/robots/climber/proxy_data/closure_map.json"
        gravity_comp_file = "{WHEEL_LEGGED_GYM_ROOT_DIR}/resources/robots/climber/proxy_data/proxy_gravity_comp.json"

        name = "Climber"
        foot_name = "link_3"
        offset = 0.0
        penalize_contacts_on = ["base", "link1", "link2"]
        terminate_after_contacts_on = []
        self_collisions = 1
        flip_visual_attachments = False
        collapse_fixed_joints = True
        replace_cylinder_with_capsule = False

        dof_armature = {
            "link1": 0.004,
            "link2": 0.0062,
            "link_3": 0.002,
        }
        dof_damping = {
            "link1": 0.05,
            "link2": 0.1,
            "link_3": 0.005,
        }

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.35, 1.4]
        randomize_restitution = True
        restitution_range = [0.0, 0.4]
        randomize_base_mass = True
        added_mass_range = [-1.0, 2.5]
        randomize_inertia = True
        randomize_inertia_range = [0.9, 1.1]
        randomize_base_com = True
        rand_com_vec = [0.04, 0.02, 0.02]
        push_robots = True
        push_interval_s = 7
        max_push_vel_xy = 1.2
        randomize_Kp = True
        randomize_Kp_range = [0.9, 1.1]
        randomize_Kd = True
        randomize_Kd_range = [0.9, 1.1]
        randomize_motor_torque = True
        randomize_motor_torque_range = [0.9, 1.1]
        randomize_default_dof_pos = True
        randomize_default_dof_pos_range = [-0.03, 0.03]
        randomize_gas_spring = True
        gas_spring_range = [0.9, 1.1]
        randomize_action_delay = True
        delay_ms_range = [0, 15]
        randomize_wheel_damping = True
        wheel_damping_range = [0.005, 0.05]

    class rewards(LeggedRobotCfg.rewards):
        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 1.5
            tracking_lin_vel_enhance = 1.0
            tracking_ang_vel = 1.2
            tracking_ang_vel_enhance = 0.8

            base_height = 1.5
            nominal_state = -0.8
            theta0_equ_0 = 0.3
            lin_vel_z = -2.0
            ang_vel_xy = -0.35
            orientation = -30.0

            no_fly = -0.6
            stand_still = -1.8
            stumble = -0.2
            feet_contact_forces = -0.005

            dof_vel = -3e-4
            dof_acc = -5e-7
            torques = -0.0001
            torque_limits = -0.05
            action_rate = -0.03
            action_smooth = -0.03

            collision = -1.0
            dof_pos_limits = -1.0

        only_positive_rewards = False
        clip_single_reward = 3.0
        tracking_sigma = 0.25
        soft_dof_pos_limit = 0.95
        soft_dof_vel_limit = 1.0
        soft_torque_limit = 1.0
        base_height_target = 0.155
        max_contact_force = 150.0

    class normalization(LeggedRobotCfg.normalization):
        class obs_scales(LeggedRobotCfg.normalization.obs_scales):
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            dof_acc = 0.0025
            height_measurements = 5.0
            torque = 0.05

        clip_observations = 100.0
        clip_actions = 100.0

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            dof_pos = 0.01
            dof_vel = 0.3
            lin_vel = 0.1
            ang_vel = 0.08
            gravity = 0.03
            height_measurements = 0.1

    class sim(LeggedRobotCfg.sim):
        dt = 0.005
        substeps = 1
        gravity = [0.0, 0.0, -9.81]
        up_axis = 1


class ClimberCfgPPO(LeggedRobotCfgPPO):
    seed = 1

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.5
        actor_hidden_dims = [128, 64, 32]
        critic_hidden_dims = [256, 128, 64]
        activation = "elu"
        num_encoder_obs = (
            ClimberCfg.env.obs_history_length * ClimberCfg.env.num_observations
        )
        latent_dim = 3
        encoder_hidden_dims = [128, 64]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.004
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.0e-3
        schedule = "adaptive"
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.005
        max_grad_norm = 1.0
        extra_learning_rate = 1e-3

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "ActorCriticSequence"
        algorithm_class_name = "PPO"
        num_steps_per_env = 48
        max_iterations = 6000
        save_interval = 100
        experiment_name = "climber"
        run_name = ""
