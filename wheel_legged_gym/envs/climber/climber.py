"""Climber Isaac Gym environment using Fudan ActorCriticSequence and Route A virtual work."""
from __future__ import annotations

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_rotate_inverse, torch_rand_float
import numpy as np
import torch

from wheel_legged_gym import WHEEL_LEGGED_GYM_ROOT_DIR
from wheel_legged_gym.envs.base.legged_robot import LeggedRobot
from wheel_legged_gym.envs.climber.climber_config import ClimberCfg
from wheel_legged_gym.envs.climber.climber_physics import (
    ClosureMapTorch,
    GravityCompTorch,
    ThermalPeakTorqueLimiterTorch,
    leg_kinematics_torch,
)


class ClimberRobot(LeggedRobot):
    """Climber 6-DOF closed-chain-equivalent environment in Isaac Gym.

    PhysX simulates the chassis-aligned 2R proxy URDF (q1, q2, wheel), while
    the RL policy observes and commands real coaxial motor states (q1, q4, wheel)
    in canonical order:
      [left_q1, left_q4, left_wheel, right_q1, right_q4, right_wheel].
    """

    cfg: ClimberCfg

    def _process_dof_props(self, props, env_id):
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(
                self.num_dof,
                2,
                dtype=torch.float,
                device=self.device,
                requires_grad=False,
            )
            self.dof_vel_limits = torch.zeros(
                self.num_dof,
                dtype=torch.float,
                device=self.device,
                requires_grad=False,
            )
            self.torque_limits = torch.zeros(
                self.num_dof,
                dtype=torch.float,
                device=self.device,
                requires_grad=False,
            )
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()

                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2.0
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = (
                    m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                )
                self.dof_pos_limits[i, 1] = (
                    m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                )

        armature_map = getattr(self.cfg.asset, "dof_armature", {})
        damping_map = getattr(self.cfg.asset, "dof_damping", {})
        for i in range(len(props)):
            name = self.dof_names[i]
            props["driveMode"][i] = gymapi.DOF_MODE_EFFORT
            props["stiffness"][i] = 0.0
            props["friction"][i] = 0.0
            props["armature"][i] = 0.0
            for key, val in armature_map.items():
                if key in name:
                    props["armature"][i] = val
                    break
            for key, val in damping_map.items():
                if key in name:
                    props["damping"][i] = val
                    break
            if "link_3" in name and getattr(
                self.cfg.domain_rand, "randomize_wheel_damping", False
            ):
                wmin, wmax = self.cfg.domain_rand.wheel_damping_range
                props["damping"][i] = float(np.random.uniform(wmin, wmax))
        return props

    def _get_noise_scale_vec(self, cfg):
        noise_vec = torch.zeros(
            self.cfg.env.num_observations,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:9] = 0.0
        noise_vec[9:13] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        noise_vec[13:19] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[19:25] = 0.0
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()

        # Ensure action_fifo holds delay_max + 1 slots so index == delay_max is valid
        delay_max = int(
            torch.ceil(
                torch.tensor(
                    self.cfg.domain_rand.delay_ms_range[1] / 1000.0 / self.sim_params.dt
                )
            ).item()
        )
        self.action_fifo = torch.zeros(
            (self.num_envs, delay_max + 1, self.cfg.env.num_actions),
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        if self.cfg.domain_rand.randomize_action_delay:
            self.action_delay_idx = torch.clamp(self.action_delay_idx, 0, delay_max)

        # Resolve PhysX DOF indices dynamically by name (never assume 0..5).
        name_to_idx = {name: i for i, name in enumerate(self.dof_names)}
        self.idx_l_hip = name_to_idx["left_link1_joint"]
        self.idx_l_knee = name_to_idx["left_link2_joint"]
        self.idx_l_wheel = name_to_idx["left_link_3_joint"]
        self.idx_r_hip = name_to_idx["right_link1_joint"]
        self.idx_r_knee = name_to_idx["right_link2_joint"]
        self.idx_r_wheel = name_to_idx["right_link_3_joint"]

        self.hip_dof_indices = torch.tensor(
            [self.idx_l_hip, self.idx_r_hip], dtype=torch.long, device=self.device
        )
        self.knee_dof_indices = torch.tensor(
            [self.idx_l_knee, self.idx_r_knee], dtype=torch.long, device=self.device
        )
        self.wheel_dof_indices = torch.tensor(
            [self.idx_l_wheel, self.idx_r_wheel], dtype=torch.long, device=self.device
        )
        self.leg_urdf_dof_indices = torch.tensor(
            [self.idx_l_hip, self.idx_l_knee, self.idx_r_hip, self.idx_r_knee],
            dtype=torch.long,
            device=self.device,
        )

        # Load closure map, gravity compensation, and thermal limiter
        closure_path = self.cfg.asset.closure_map_file.format(
            WHEEL_LEGGED_GYM_ROOT_DIR=WHEEL_LEGGED_GYM_ROOT_DIR
        )
        grav_path = self.cfg.asset.gravity_comp_file.format(
            WHEEL_LEGGED_GYM_ROOT_DIR=WHEEL_LEGGED_GYM_ROOT_DIR
        )
        self.closure_map = ClosureMapTorch(closure_path, device=self.device)
        self.gravity_comp = GravityCompTorch(grav_path, device=self.device)
        self.thermal_limiter = ThermalPeakTorqueLimiterTorch(
            num_envs=self.num_envs,
            num_leg_joints=4,
            rated_torque=self.cfg.control.leg_rated_torque,
            peak_torque=self.cfg.control.leg_peak_torque,
            peak_window_s=self.cfg.control.leg_peak_window_s,
            cool_time_s=self.cfg.control.leg_cool_time_s,
            speed_limit=self.cfg.control.leg_speed_limit,
            enable_peak_burst=self.cfg.control.enable_peak_burst,
            device=self.device,
        )

        # Real coaxial motor nominal & randomized buffers (canonical policy order)
        self.raw_default_motor_pos = torch.tensor(
            self.cfg.init_state.default_motor_angles,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.default_motor_pos = self.raw_default_motor_pos.unsqueeze(0).repeat(
            self.num_envs, 1
        )
        if self.cfg.domain_rand.randomize_default_dof_pos:
            low, high = self.cfg.domain_rand.randomize_default_dof_pos_range
            noise = torch_rand_float(
                low, high, (self.num_envs, 4), device=self.device
            )
            self.default_motor_pos[:, [0, 1, 3, 4]] += noise

        self.motor_p_gains = torch.zeros(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.motor_d_gains = torch.zeros(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        for col in (0, 1, 3, 4):
            self.motor_p_gains[:, col] = self.cfg.control.leg_kp
            self.motor_d_gains[:, col] = self.cfg.control.leg_kd
        for col in (2, 5):
            self.motor_p_gains[:, col] = 0.0
            self.motor_d_gains[:, col] = self.cfg.control.wheel_kv

        if self.cfg.domain_rand.randomize_Kp:
            kmin, kmax = self.cfg.domain_rand.randomize_Kp_range
            self.motor_p_gains *= torch_rand_float(
                kmin, kmax, self.motor_p_gains.shape, device=self.device
            )
        if self.cfg.domain_rand.randomize_Kd:
            dmin, dmax = self.cfg.domain_rand.randomize_Kd_range
            self.motor_d_gains *= torch_rand_float(
                dmin, dmax, self.motor_d_gains.shape, device=self.device
            )

        self.motor_torque_scale = torch.ones(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        if self.cfg.domain_rand.randomize_motor_torque:
            tmin, tmax = self.cfg.domain_rand.randomize_motor_torque_range
            self.motor_torque_scale *= torch_rand_float(
                tmin, tmax, self.motor_torque_scale.shape, device=self.device
            )

        self.spring_force_n = torch.full(
            (self.num_envs, 1),
            self.cfg.control.spring_force_N,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        if getattr(self.cfg.domain_rand, "randomize_gas_spring", False):
            smin, smax = self.cfg.domain_rand.gas_spring_range
            self.spring_force_n *= torch_rand_float(
                smin, smax, (self.num_envs, 1), device=self.device
            )

        self.motor_pos = torch.zeros(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.motor_vel = torch.zeros(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_motor_vel = torch.zeros_like(self.motor_vel)
        self.motor_acc = torch.zeros_like(self.motor_vel)
        self.motor_torques = torch.zeros(
            self.num_envs, 6, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.physx_torques = torch.zeros(
            self.num_envs,
            self.num_dof,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.rated_motor_torque_limits = torch.tensor(
            [
                self.cfg.control.leg_rated_torque,
                self.cfg.control.leg_rated_torque,
                self.cfg.control.wheel_torque_limit,
                self.cfg.control.leg_rated_torque,
                self.cfg.control.leg_rated_torque,
                self.cfg.control.wheel_torque_limit,
            ],
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )

        self._update_motor_states()

    def _update_motor_states(self):
        """Reconstruct real coaxial motor (q1, q4, wheel) states from PhysX 2R DOFs."""
        q1 = self.dof_pos[:, self.hip_dof_indices]
        q2 = self.dof_pos[:, self.knee_dof_indices]
        v1 = self.dof_vel[:, self.hip_dof_indices]
        v2 = self.dof_vel[:, self.knee_dof_indices]
        vw = self.dof_vel[:, self.wheel_dof_indices]

        diff = self.closure_map.diff(q2)
        ddiff_dq2 = self.closure_map.ddiff_dq2(q2)
        q4 = q1 - diff
        v4 = v1 - ddiff_dq2 * v2

        self.motor_pos[:, 0] = q1[:, 0]
        self.motor_pos[:, 1] = q4[:, 0]
        self.motor_pos[:, 2] = 0.0
        self.motor_pos[:, 3] = q1[:, 1]
        self.motor_pos[:, 4] = q4[:, 1]
        self.motor_pos[:, 5] = 0.0

        self.motor_vel[:, 0] = v1[:, 0]
        self.motor_vel[:, 1] = v4[:, 0]
        self.motor_vel[:, 2] = vw[:, 0]
        self.motor_vel[:, 3] = v1[:, 1]
        self.motor_vel[:, 4] = v4[:, 1]
        self.motor_vel[:, 5] = vw[:, 1]

        return q1, q2, q4, v1, v4, vw

    def _compute_torques(self, actions):
        """Compute motor PD torques + thermal burst limit -> virtual-work 2R forces."""
        q1, q2, q4, v1, v4, vw = self._update_motor_states()

        pos_ref = actions * self.cfg.control.pos_action_scale
        pos_ref[:, 2] = 0.0
        pos_ref[:, 5] = 0.0

        vel_ref = actions * self.cfg.control.vel_action_scale
        vel_ref[:, :2] = 0.0
        vel_ref[:, 3:5] = 0.0

        raw_torques = self.motor_p_gains * (
            pos_ref + self.default_motor_pos - self.motor_pos
        ) + self.motor_d_gains * (vel_ref - self.motor_vel)
        raw_torques *= self.motor_torque_scale

        # Apply stateful thermal/I^2*t peak limiter on the 4 leg 8009P motors
        leg_raw = raw_torques[:, [0, 1, 3, 4]]
        leg_vel = self.motor_vel[:, [0, 1, 3, 4]]
        leg_tau = self.thermal_limiter.apply(
            leg_raw, leg_vel, dt=self.sim_params.dt
        )

        # Wheel 3508 limit & speed envelope
        wheel_raw = raw_torques[:, [2, 5]]
        w_lim = self.cfg.control.wheel_torque_limit
        wheel_tau = torch.clamp(wheel_raw, -w_lim, w_lim)
        wheel_overspeed = (vw.abs() > self.cfg.control.wheel_speed_limit) & (
            wheel_tau * vw > 0.0
        )
        wheel_tau = torch.where(wheel_overspeed, torch.zeros_like(wheel_tau), wheel_tau)

        self.motor_torques[:, 0] = leg_tau[:, 0]
        self.motor_torques[:, 1] = leg_tau[:, 1]
        self.motor_torques[:, 2] = wheel_tau[:, 0]
        self.motor_torques[:, 3] = leg_tau[:, 2]
        self.motor_torques[:, 4] = leg_tau[:, 3]
        self.motor_torques[:, 5] = wheel_tau[:, 1]

        # Keep base-class self.torques in sync for logging
        self.torques[:] = self.motor_torques[:]

        # Virtual-work mapping onto PhysX 2R joints + 450 N gas spring + gravity comp
        tau1 = torch.stack((leg_tau[:, 0], leg_tau[:, 2]), dim=1)
        tau4 = torch.stack((leg_tau[:, 1], leg_tau[:, 3]), dim=1)

        diff = q1 - q4
        slope = self.closure_map.dq2_ddiff(diff)
        tau_spring = self.closure_map.spring_torque(q2, self.spring_force_n)

        if getattr(self.cfg.control, "use_gravity_comp", False):
            self.gym.refresh_actor_root_state_tensor(self.sim)
            base_quat = self.root_states[:, 3:7]
            proj_g = quat_rotate_inverse(base_quat, self.gravity_vec)
            g_cad = self.gravity_comp.chassis_gravity_to_cad(proj_g)
            comp_hip, comp_knee = self.gravity_comp.evaluate(q1, q2, g_cad)
        else:
            comp_hip = 0.0
            comp_knee = 0.0

        q_hip = tau1 + tau4 + comp_hip
        q_knee = tau_spring - tau4 / slope + comp_knee

        self.physx_torques[:, self.idx_l_hip] = q_hip[:, 0]
        self.physx_torques[:, self.idx_l_knee] = q_knee[:, 0]
        self.physx_torques[:, self.idx_l_wheel] = wheel_tau[:, 0]
        self.physx_torques[:, self.idx_r_hip] = q_hip[:, 1]
        self.physx_torques[:, self.idx_r_knee] = q_knee[:, 1]
        self.physx_torques[:, self.idx_r_wheel] = wheel_tau[:, 1]
        return self.physx_torques

    def step(self, actions):
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        self.render()
        self.pre_physics_step()
        for _ in range(self.cfg.control.decimation):
            self.envs_steps_buf += 1
            self.action_fifo = torch.cat(
                (self.actions.unsqueeze(1), self.action_fifo[:, :-1, :]), dim=1
            )
            torques = self._compute_torques(
                self.action_fifo[torch.arange(self.num_envs), self.action_delay_idx, :]
            ).view(self.physx_torques.shape)
            self.gym.set_dof_actuation_force_tensor(
                self.sim, gymtorch.unwrap_tensor(torques)
            )
            if self.cfg.domain_rand.push_robots:
                self._push_robots()
            self.gym.simulate(self.sim)
            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.compute_dof_vel()
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(
                self.privileged_obs_buf, -clip_obs, clip_obs
            )
        return (
            self.obs_buf,
            self.privileged_obs_buf,
            self.rew_buf,
            self.reset_buf,
            self.extras,
            self.obs_history,
        )

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel = (self.base_position - self.last_base_position) / self.dt
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        self.base_ang_vel[:] = quat_rotate_inverse(
            self.base_quat, self.root_states[:, 10:13]
        )
        self.projected_gravity[:] = quat_rotate_inverse(
            self.base_quat, self.gravity_vec
        )
        self.dof_acc = (self.last_dof_vel - self.dof_vel) / self.dt

        q1, q2, _, _, _, _ = self._update_motor_states()
        self.motor_acc = (self.last_motor_vel - self.motor_vel) / self.dt
        self.L0, self.theta0 = leg_kinematics_torch(q1, q2)

        self._post_physics_step_callback()
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations()

        self.last_actions[:, :, 1] = self.last_actions[:, :, 0]
        self.last_actions[:, :, 0] = self.actions[:]
        self.last_base_position[:] = self.base_position[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_motor_vel[:] = self.motor_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def _reset_root_states(self, env_ids):
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(
                -1.0, 1.0, (len(env_ids), 2), device=self.device
            )
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        self.root_states[env_ids, 7:13] = torch_rand_float(
            -0.2, 0.2, (len(env_ids), 6), device=self.device
        )
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _resample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        super()._resample_commands(env_ids)
        u = torch.rand(len(env_ids), device=self.device)
        # 15% exact standstill (random height), 15% pure straight, 15% pure spin, 55% combined
        stand_ids = env_ids[u < 0.15]
        straight_ids = env_ids[(u >= 0.15) & (u < 0.30)]
        spin_ids = env_ids[(u >= 0.30) & (u < 0.45)]
        if len(stand_ids) > 0:
            self.commands[stand_ids, 0] = 0.0
            self.commands[stand_ids, 1] = 0.0
        if len(straight_ids) > 0:
            self.commands[straight_ids, 1] = 0.0
        if len(spin_ids) > 0:
            self.commands[spin_ids, 0] = 0.0
        # Deadband tiny near-zero commands to exact zero
        self.commands[env_ids, 0] *= (torch.abs(self.commands[env_ids, 0]) >= 0.05).float()
        self.commands[env_ids, 1] *= (torch.abs(self.commands[env_ids, 1]) >= 0.05).float()

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
            if self.cfg.commands.curriculum:
                time_out_env_ids = self.time_out_buf.nonzero(as_tuple=False).flatten()
                self.update_command_curriculum(time_out_env_ids)
        if self.cfg.commands.curriculum and (
            self.common_step_counter % self.max_episode_length == 0
        ):
            self.update_command_curriculum(env_ids)

        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        self.thermal_limiter.reset(env_ids)
        self._update_motor_states()

        self.last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.last_motor_vel[env_ids] = 0.0
        self.motor_torques[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.fail_buf[env_ids] = 0
        self.envs_steps_buf[env_ids] = 0
        self.last_dof_pos[env_ids] = self.dof_pos[env_ids]
        self.last_base_position[env_ids] = self.base_position[env_ids]
        self.obs_history[env_ids] = 0
        obs_buf = self.compute_proprioception_observations()
        self.obs_history[env_ids] = obs_buf[env_ids].repeat(1, self.obs_history_length)

        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            )
            self.episode_sums[key][env_ids] = 0.0
        self.extras["episode"]["thermal_mean_heat"] = torch.mean(
            self.thermal_limiter.heat
        )
        self.extras["episode"]["max_leg_torque_nm"] = torch.max(
            self.motor_torques[:, [0, 1, 3, 4]].abs()
        )
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(
                self.terrain_levels.float()
            )
        if self.cfg.commands.curriculum:
            self.extras["episode"]["a_flat_max_command_x"] = torch.mean(
                self.command_ranges["lin_vel_x"][self.flat_idx, 1].float()
            )
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        self.last_dof_pos_reward[env_ids] = self.dof_pos[env_ids]
        self.last_base_pos_reward[env_ids] = self.root_states[env_ids, :2]

    def compute_proprioception_observations(self):
        return torch.cat(
            (
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                (
                    self.motor_pos[:, [0, 1, 3, 4]]
                    - self.default_motor_pos[:, [0, 1, 3, 4]]
                )
                * self.obs_scales.dof_pos,
                self.motor_vel * self.obs_scales.dof_vel,
                self.actions,
            ),
            dim=-1,
        )

    def compute_observations(self):
        self.obs_buf = self.compute_proprioception_observations()

        if self.cfg.env.num_privileged_obs is not None:
            heights = (
                torch.clip(
                    self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                    -1.0,
                    1.0,
                )
                * self.obs_scales.height_measurements
            )
            self.privileged_obs_buf = torch.cat(
                (
                    self.base_lin_vel * self.obs_scales.lin_vel,
                    self.obs_buf,
                    self.last_actions[:, :, 0],
                    self.last_actions[:, :, 1],
                    self.motor_acc * self.obs_scales.dof_acc,
                    heights,
                    self.motor_torques * self.obs_scales.torque,
                    (self.base_mass - self.base_mass.mean()).view(self.num_envs, 1),
                    self.base_com,
                    self.default_motor_pos - self.raw_default_motor_pos,
                    self.friction_coef.view(self.num_envs, 1),
                    self.restitution_coef.view(self.num_envs, 1),
                ),
                dim=-1,
            )

        if self.add_noise:
            self.obs_buf += (
                2.0 * torch.rand_like(self.obs_buf) - 1.0
            ) * self.noise_scale_vec

        update_idx = (
            (self.envs_steps_buf / self.cfg.control.decimation)
            % self.cfg.env.obs_history_dec
        ) == 0
        self.obs_history[update_idx, :] = torch.cat(
            (self.obs_history[update_idx, self.num_obs :], self.obs_buf[update_idx, :]),
            dim=-1,
        )

    # ------------ Climber-specific reward overrides ----------------
    def _reward_torques(self):
        return torch.sum(torch.square(self.motor_torques), dim=1)

    def _reward_torque_limits(self):
        return torch.sum(
            (
                torch.abs(self.motor_torques)
                - self.rated_motor_torque_limits * self.cfg.rewards.soft_torque_limit
            ).clip(min=0.0),
            dim=1,
        )

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.motor_vel[:, [0, 1, 3, 4]]), dim=1)

    def _reward_dof_acc(self):
        return torch.sum(torch.square(self.motor_acc), dim=1)

    def _reward_dof_pos_limits(self):
        q = self.dof_pos[:, self.leg_urdf_dof_indices]
        lim = self.dof_pos_limits[self.leg_urdf_dof_indices]
        out_of_limits = -(q - lim[:, 0]).clip(max=0.0)
        out_of_limits += (q - lim[:, 1]).clip(min=0.0)
        return torch.sum(out_of_limits, dim=1)

    def _reward_action_smooth(self):
        diff2 = (
            self.actions
            - 2.0 * self.last_actions[:, :, 0]
            + self.last_actions[:, :, 1]
        )
        leg_term = torch.sum(torch.square(diff2[:, [0, 1, 3, 4]]), dim=1)
        wheel_term = 0.5 * torch.sum(torch.square(diff2[:, [2, 5]]), dim=1)
        return leg_term + wheel_term

    def _reward_no_fly(self):
        # Penalize wheels losing ground contact (prevents hopping on flat ground)
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        return (~contact).float().sum(dim=1)

    def _reward_stand_still(self):
        # Strongly damp base rocking, wheel oscillation, and action chatter at zero velocity command
        still_mask = (
            (torch.abs(self.commands[:, 0]) < 0.05)
            & (torch.abs(self.commands[:, 1]) < 0.05)
        ).float()
        base_vel_err = (
            2.0 * torch.square(self.base_lin_vel[:, 0])
            + torch.square(self.base_lin_vel[:, 1])
            + 2.0 * torch.square(self.base_lin_vel[:, 2])
            + 1.5 * torch.sum(torch.square(self.base_ang_vel), dim=1)
        )
        joint_vel_err = (
            0.2 * torch.sum(torch.square(self.motor_vel[:, [0, 1, 3, 4]]), dim=1)
            + 0.15 * torch.sum(torch.square(self.motor_vel[:, [2, 5]]), dim=1)
        )
        action_jitter = 2.0 * torch.sum(
            torch.square(self.actions - self.last_actions[:, :, 0]), dim=1
        )
        return (base_vel_err + joint_vel_err + action_jitter) * still_mask
