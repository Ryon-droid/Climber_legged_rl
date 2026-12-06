"""Climber MJCF standing task for CAD dynamics and historical experiments."""
from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .mujoco_model import DEFAULT_CONFIG, load_config, closure_error


def geom_lowest_z(model, data, geom_id):
    """World-frame lowest point of a geom.

    For mesh geoms geom_size holds AABB half-extents, not the shape radius, so
    the lowest point has to come from the transformed mesh vertices.
    """
    mesh_id = int(model.geom_dataid[geom_id])
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH and mesh_id >= 0:
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        vertices = model.mesh_vert[start:start + count]
        world = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
        return float(world[:, 2].min())
    return float(data.geom_xpos[geom_id][2] - model.geom_size[geom_id][0])


class ClimberMujocoEnv(gym.Env):
    extra_observation_dimensions = 0
    metadata = {"render_modes": ["rgb_array"], "render_fps": 100}

    def __init__(self, model_path, config_path=DEFAULT_CONFIG, render_mode=None):
        super().__init__()
        self.config = load_config(config_path)
        self.stationary_hold = self.config['task'].get('stationary_hold', False)
        from .balance_rewards import BalanceRecoveryReward
        self.balance_recovery = BalanceRecoveryReward(self.config.get('balance_recovery', {}))
        if self.balance_recovery.enabled and not self.stationary_hold:
            raise ValueError('Balance recovery rewards require stationary hold')
        if self.stationary_hold:
            task = self.config['task']
            for key in ('position_sigma_m', 'heading_sigma_rad', 'linear_tracking_sigma_m_s', 'yaw_tracking_sigma_rad_s',
                        'stationary_max_displacement_m', 'stationary_max_heading_rad'):
                if not np.isfinite(task.get(key, 0)) or task.get(key, 0) <= 0:
                    raise ValueError(key + ' must be finite and positive for stationary hold')
            if any(value != 0 for key in ('command_forward_m_s', 'command_yaw_rad_s') for value in task[key]):
                raise ValueError('Stationary hold requires zero movement commands')
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.renderer = None
        self.control = self.config["control"]
        self.wheel_action_sign = np.asarray(self.control.get("wheel_action_sign", [1.0, -1.0]), dtype=np.float64)
        if self.wheel_action_sign.shape != (2,) or not np.isin(self.wheel_action_sign, (-1.0, 1.0)).all():
            raise ValueError("wheel_action_sign must be two entries, each +1 or -1")
        # 'left_right' keeps the historical per-wheel action channels. 'v_yaw' makes the
        # policy emit a forward channel and a differential channel, mixed into wheel
        # commands here, so a yaw command has a direct action path instead of relying on
        # reward shaping to discover the split.
        self.wheel_command_layout = self.config.get('task', {}).get('wheel_command_layout', 'left_right')
        if self.wheel_command_layout not in ('left_right', 'v_yaw'):
            raise ValueError('Unknown wheel command layout: ' + str(self.wheel_command_layout))
        # Optional slew-rate limit on the applied (left, right) wheel commands. A 100 Hz
        # discrete wheel servo oscillates near 12 Hz, so bounding the command change per
        # step damps that limit cycle. Deployment must mirror this exact limiter.
        slew_limit = self.control.get('wheel_command_slew_limit')
        if slew_limit is not None:
            slew_limit = float(slew_limit)
            if not np.isfinite(slew_limit) or slew_limit <= 0:
                raise ValueError('wheel_command_slew_limit must be finite and positive')
        self.wheel_command_slew_limit = slew_limit
        names = self.control["leg_joints"] + self.control["wheel_joints"]
        if self.model.nu != 6 or any(self.model.actuator(i).trnid[0] != self.model.joint(n).id for i, n in enumerate(names)):
            raise ValueError("Model motor ordering must match four leg joints and two wheels")
        self.q_indices = np.array([int(self.model.joint(n).qposadr[0]) for n in names])
        self.v_indices = np.array([int(self.model.joint(n).dofadr[0]) for n in names])
        self.base_id = self.model.body("base").id
        # Nominal base inertial properties, restored on every reset and then
        # perturbed by the configured robustness ranges.
        self._nominal_base_mass = float(self.model.body_mass[self.base_id])
        self._nominal_base_inertia = self.model.body_inertia[self.base_id].copy()
        self._nominal_base_ipos = self.model.body_ipos[self.base_id].copy()
        robustness = self.config.get('robustness', {})
        self._base_mass_delta_kg = robustness.get('base_mass_delta_kg')
        self._base_com_delta_xyz_m = robustness.get('base_com_delta_xyz_m')
        self.hip_ids = [self.model.body(f"{s}_link1").id for s in ("left", "right")]
        self.wheel_ids = [self.model.body(f"{s}_link 3").id for s in ("left", "right")]
        self.wheel_geoms = [self.model.geom(f"{s}_wheel_collision").id for s in ("left", "right")]
        self.ground_id = self.model.geom("ground").id
        self.base_geom_id = self.model.geom("base_collision").id
        self.cad_dynamics = self.config['experiment'].get('model_route') == 'cad_dynamics'
        reference_mesh = self.config['physics'].get('chassis_reference_mesh')
        if reference_mesh:
            from .chassis_frame import frame_from_mounting_plate
            try:
                self.chassis_axes = frame_from_mounting_plate(self.model, reference_mesh)
            except ValueError:
                self.chassis_axes = np.eye(3)
            # Always use the physical mounting plate, even when the CAD root
            # quaternion is identity; root z is not necessarily the plate normal.
        else:
            # Preserve the observation contract of historical checkpoints.
            self.chassis_axes = np.diag([-1.0, -1.0, 1.0])
        self.use_motor_midpoint = self.config['physics'].get('standing_distance_definition') == 'motor_midpoint_to_wheel_center_side_view'
        if self.use_motor_midpoint:
            from .stance_geometry import motor_midpoints_in_base, wheel_centers_in_wheel_bodies
            self.motor_midpoints,_ = motor_midpoints_in_base(self.model,self.config['physics'])
            self.wheel_centers = wheel_centers_in_wheel_bodies(self.model,self.config['physics'])
            self.target_virtual_leg_length = self.config['physics']['rest_motor_midpoint_to_wheel_center_m']
            sigma_length = self.config['task'].get('virtual_leg_length_sigma_m',.02)
            if not np.isfinite(sigma_length) or sigma_length <= 0:
                raise ValueError('virtual_leg_length_sigma_m must be finite and positive')
        sigma = self.config['task'].get('upright_sigma_rad')
        if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
            raise ValueError('upright_sigma_rad must be finite and positive')
        self.base_geom_ids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.base_id}
        self.wheel_geom_ids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in self.wheel_ids}
        self.spring_dofs = ([int(self.model.joint(s+'_gas_slide_joint').dofadr[0]) for s in ('left','right')]
                            if self.cad_dynamics else [])
        self.dt = self.model.opt.timestep * self.control["decimation"]
        from .push_disturbance import PushDisturbance
        self.push = PushDisturbance(self.config.get('push', {}), self.dt)
        if (self.push.enabled and not self.stationary_hold
                and not self.config.get("task", {}).get("velocity_tracking", False)):
            raise ValueError('Push recovery currently requires stationary hold observations')
        self.max_steps = math.ceil(self.config["task"]["episode_seconds"] / self.dt)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        dimensions = (30 if self.stationary_hold else 24) + self.extra_observation_dimensions
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(dimensions,), dtype=np.float32)
        self.nominal_qpos = self.model.key_qpos[0].copy()
        self.nominal_legs = self.nominal_qpos[self.q_indices[:4]].copy()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self._set_hold_reference()
        self.target_hip_height = float(np.mean(self.data.xpos[self.hip_ids, 2]))
        self.torque_limits = np.array([self.control["leg_torque_limit_Nm"]] * 4 + [self.control["wheel_torque_limit_Nm"]] * 2)
        self.speed_limits = np.array([self.control["leg_speed_limit_rad_s"]] * 4 + [self.control["wheel_speed_limit_rad_s"]] * 2)
        self.leg_low = np.array([self.model.joint(n).range[0] for n in names[:4]])
        self.leg_high = np.array([self.model.joint(n).range[1] for n in names[:4]])
        self.action = np.zeros(6, dtype=np.float64)
        # Wheel commands as actually applied. The v_yaw layout keeps the observation
        # in the historical (left, right) form so a warm start from a left_right policy
        # sees the same feedback it was trained with.
        self.observed_wheel_actions = np.zeros(2, dtype=np.float64)
        # Pre-slew applied (left, right) wheel commands, kept for the optional
        # wheel_action_rate smoothness penalty.
        self.wheel_commands = np.zeros(2, dtype=np.float64)
        self.commands = np.zeros(2)
        self.steps = 0
        self._total_reward = 0.0
        self._last_warning_counts = np.array(self.data.warning.number).copy()

    def _extra_observation(self):
        return np.empty(0)

    def _leg_reference(self):
        return self.nominal_legs

    def _leg_targets(self, action):
        return np.clip(self._leg_reference() + action[:4] * self.control["leg_action_scale_rad"],
                       self.leg_low, self.leg_high)

    def _push_force(self):
        return self.push.force(self.steps, self.max_steps)

    def _observe_motor_torque(self, torque):
        """Optional instrumentation after output torque and speed limiting."""
        pass

    def _termination_reason(self, base_contact, upright, max_closure):
        task = self.config['task']
        if base_contact:
            return 'base_contact'
        if self.data.xpos[self.base_id, 2] < task['terminate_base_height_m']:
            return 'low_base'
        if upright < np.cos(task['terminate_tilt_rad']):
            return 'tilt'
        if max_closure > task['terminate_max_closure_error_m']:
            return 'closure'
        return None

    def _rotation(self):
        return self.data.xmat[self.base_id].reshape(3, 3) @ self.chassis_axes

    def _kinematics(self):
        rotation = self._rotation()
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base_id, velocity, 0)
        angular = rotation.T @ velocity[:3]
        linear = rotation.T @ velocity[3:]
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        return angular, linear, gravity

    def _set_hold_reference(self):
        self.hold_position = self.data.xpos[self.base_id, :2].copy()
        rotation = self._rotation()
        self.hold_heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        self.hold_max_displacement = 0.
        self.hold_max_heading = 0.
        self.hold_speed_squared = 0.
        self.hold_yaw_squared = 0.

    def _hold_errors(self):
        displacement = self.data.xpos[self.base_id, :2] - self.hold_position
        rotation = self._rotation()
        heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        heading_error = float(np.arctan2(np.sin(heading-self.hold_heading), np.cos(heading-self.hold_heading)))
        return displacement, heading_error

    def stationary_success(self, reached_horizon, max_displacement_m, max_heading_error_rad,
                           planar_speed_rmse_m_s, yaw_rate_rmse_rad_s):
        task = self.config['task']
        return bool(reached_horizon
                    and max_displacement_m <= task.get('stationary_max_displacement_m', .05)
                    and max_heading_error_rad <= task.get('stationary_max_heading_rad', np.deg2rad(5))
                    and planar_speed_rmse_m_s <= task.get('linear_tracking_sigma_m_s', .05)
                    and yaw_rate_rmse_rad_s <= task.get('yaw_tracking_sigma_rad_s', .05))

    def _observation(self):
        angular, linear, gravity = self._kinematics()
        obs = np.concatenate((angular * 0.25, gravity, self.commands * [2.0, 0.25],
                              self.data.qpos[self.q_indices[:4]] - self.nominal_legs,
                              self.data.qvel[self.v_indices] * 0.05,
                              self.action[:4], self.observed_wheel_actions))
        if self.stationary_hold:
            displacement, heading_error = self._hold_errors()
            local_displacement = self._rotation().T @ np.r_[displacement, 0.]
            obs = np.r_[obs, local_displacement[:2] * 5., np.sin(heading_error),
                        np.cos(heading_error)-1., linear[:2] * 2.]
        obs = np.r_[obs, self._extra_observation()]
        if obs.shape != self.observation_space.shape or not np.isfinite(obs).all():
            raise RuntimeError("Invalid observation: numerical instability or wrong dimensions")
        return np.clip(obs, -10, 10).astype(np.float32)

    def _randomize_base_inertial(self):
        """Perturb base mass and COM once per episode, then rebuild constants."""
        if self._base_mass_delta_kg is None and self._base_com_delta_xyz_m is None:
            return
        mass = self._nominal_base_mass
        if self._base_mass_delta_kg is not None:
            mass += float(self.np_random.uniform(*self._base_mass_delta_kg))
            if mass <= 0.0:
                raise ValueError('Randomized base mass must remain positive')
        self.model.body_mass[self.base_id] = mass
        self.model.body_inertia[self.base_id] = self._nominal_base_inertia * (mass / self._nominal_base_mass)
        if self._base_com_delta_xyz_m is not None:
            delta = np.asarray(self._base_com_delta_xyz_m, dtype=np.float64)
            if delta.ndim == 0:
                delta = np.full(3, float(delta))
            if delta.shape != (3,) or not np.isfinite(delta).all() or np.any(delta < 0.0):
                raise ValueError('base_com_delta_xyz_m must be a nonnegative scalar or three entries')
            self.model.body_ipos[self.base_id] = self._nominal_base_ipos + self.np_random.uniform(-delta, delta)
        mujoco.mj_setConst(self.model, self.data)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._randomize_base_inertial()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        tilt = self.np_random.normal(0.0, self.config["task"]["reset_tilt_std_rad"], 2)
        # A rigid-base rotation preserves every internal closed-chain relation.
        cr, sr = np.cos(tilt[0] / 2), np.sin(tilt[0] / 2)
        cp, sp = np.cos(tilt[1] / 2), np.sin(tilt[1] / 2)
        delta = np.array([cr * cp, sr * cp, cr * sp, -sr * sp])
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, delta, self.nominal_qpos[3:7])
        self.data.qpos[3:7] = quat
        self.data.qvel[:6] = self.np_random.normal(0, self.config["task"]["reset_velocity_std"], 6)
        self.action[:] = 0.0
        self.observed_wheel_actions[:] = 0.0
        self.wheel_commands[:] = 0.0
        self.commands[:] = [self.np_random.uniform(*self.config["task"]["command_forward_m_s"]),
                            self.np_random.uniform(*self.config["task"]["command_yaw_rad_s"])]
        self.steps = 0
        self._total_reward = 0.0
        mujoco.mj_forward(self.model, self.data)
        # Lift the entire reset to the configured clearance.  Mesh geoms store
        # their AABB half-extents in geom_size, not a radius, so the true
        # lowest point has to come from the world-frame mesh vertices.
        min_wheel_geom_bottom = min(
            geom_lowest_z(self.model, self.data, g) for g in self.wheel_geoms
        )
        self.data.qpos[2] += max(
            0.0, self.config['physics']['reset_clearance_m'] - min_wheel_geom_bottom
        )
        mujoco.mj_forward(self.model, self.data)
        self._set_hold_reference()
        self._last_warning_counts = np.array(self.data.warning.number).copy()
        if self.push.enabled:
            self.push.reset(np.random.default_rng(self.np_random.integers(0, 2**63)))
            self.data.xfrc_applied[self.base_id, :] = 0.
        return self._observation(), {"simulation_only": True}

    def _advance_physics(self, target_legs, target_wheels):
        """CPU reference integration; optional batched backends implement this contract."""
        torque = np.zeros(6)
        saturated = np.zeros(6)
        with np.errstate(over="raise", invalid="raise"):
            for _ in range(self.control["decimation"]):
                speed = self.data.qvel[self.v_indices]
                torque[:4] = self.control["leg_kp"] * (target_legs - self.data.qpos[self.q_indices[:4]]) - self.control["leg_kd"] * speed[:4]
                torque[4:] = self.control["wheel_kv"] * (target_wheels - speed[4:])
                if hasattr(self, 'motor_strength'):
                    torque *= self.motor_strength
                saturated += np.abs(torque) >= self.torque_limits
                torque = np.clip(torque, -self.torque_limits, self.torque_limits)
                torque[(np.abs(speed) > self.speed_limits) & (torque * speed > 0)] = 0
                self.data.ctrl[:] = torque
                self._observe_motor_torque(torque)
                if self.spring_dofs:
                    self.data.qfrc_applied[:] = 0.0
                    self.data.qfrc_applied[self.spring_dofs] = self.config['spring']['force_N']
                mujoco.mj_step(self.model, self.data)
        return torque, saturated

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("Expected six finite policy actions")
        action = np.clip(action, -1, 1)
        # Structured yaw feed-forward: a warm-started actor never grows a usable
        # (yaw command -> wheel split) path, so compose the split directly from the
        # tracked command. Gain attenuates with commanded speed because the wheel
        # differential has much more turning authority while moving than in place.
        ff = self.config.get('task', {}).get('yaw_feedforward', {})
        if self.wheel_command_layout == 'v_yaw' and ff.get('enabled', False):
            gain = float(ff.get('gain', 0.6))
            attenuation = float(ff.get('speed_attenuation', 1.6))
            action = action.copy()
            action[5] = np.clip(gain / (1.0 + attenuation * abs(float(self.commands[0])))
                                * float(self.commands[1]), -1., 1.)
        previous = self.action.copy()
        self.action[:] = action
        target_legs = self._leg_targets(action)
        if self.wheel_command_layout == 'v_yaw':
            # Measured on this model: a positive yaw channel must slow the left wheel
            # and speed the right wheel to produce positive yaw rate
            # (+0.227 channel gave -0.48 rad/s with the opposite mixing).
            wheel_actions = np.clip([action[4] - action[5], action[4] + action[5]], -1., 1.)
        else:
            wheel_actions = action[4:]
        previous_wheel_commands = self.wheel_commands.copy()
        self.wheel_commands[:] = wheel_actions
        if self.wheel_command_slew_limit is not None:
            # Limit only the common (forward) component so the differential used for
            # turning stays free; a symmetric wheel limit was measured to erode yaw
            # tracking and, with the evaluation action delay, could destabilize.
            previous_wheels = self.observed_wheel_actions.copy()
            common = float(np.mean(wheel_actions))
            previous_common = float(np.mean(previous_wheels))
            limited_common = previous_common + float(np.clip(
                common - previous_common, -self.wheel_command_slew_limit,
                self.wheel_command_slew_limit))
            differential = 0.5 * float(wheel_actions[1] - wheel_actions[0])
            wheel_actions = np.clip([limited_common - differential,
                                     limited_common + differential], -1., 1.)
        self.observed_wheel_actions[:] = wheel_actions
        wheel_scale = float(self.control["wheel_action_scale_rad_s"])
        scale_start = self.control.get("wheel_action_scale_start_rad_s")
        scale_ramp = float(self.control.get("wheel_action_scale_ramp_env_steps", 0.0) or 0.0)
        if scale_start is not None and scale_ramp > 0.0 and getattr(self, 'training_curriculum', False):
            # Anneal the wheel action scale from the parent stage's value up to the
            # target: warm-start stays continuous yet the speed ceiling opens up as
            # training proceeds (avoids a permanent cap that saturates and tips over).
            frac = min(1.0, max(0.0, float(getattr(self, 'curriculum_steps', 0)) / scale_ramp))
            wheel_scale = float(scale_start) + (wheel_scale - float(scale_start)) * frac
        target_wheels = wheel_actions * wheel_scale * self.wheel_action_sign
        if self.push.enabled:
            self.data.xfrc_applied[self.base_id, :] = 0.
            self.data.xfrc_applied[self.base_id, :3] = self._push_force()
        stepper = getattr(self, 'physics_stepper', None)
        torque, saturated = (self._advance_physics(target_legs, target_wheels) if stepper is None
                             else stepper(self, target_legs, target_wheels))
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all() or np.max(np.abs(self.data.qvel)) > 10000:
            raise RuntimeError("MuJoCo diverged; aborting rather than training on corrupted transitions")
        if abs(self.data.time - self.steps * self.dt) > getattr(self, 'physics_time_tolerance', 1e-6):
            raise RuntimeError("Simulator reset time after instability; stop and inspect model")
        if np.any(np.array(self.data.warning.number) > self._last_warning_counts):
            raise RuntimeError('MuJoCo issued a dynamics warning; inspect the model before continuing')
        angular, linear, gravity = self._kinematics()
        upright = float(np.clip(-gravity[2], -1, 1))
        tilt = float(np.arccos(upright))
        height = float(np.mean(self.data.xpos[self.hip_ids, 2]))
        target_height = (self.target_hip_height if self.cad_dynamics else
                         self.config["physics"]["wheel_radius_m"] + self.config["physics"]["rest_height_hip_above_wheel_m"])
        closure = closure_error(self.model, self.data)
        # The 2R proxy has no equality constraints, so an empty array is a valid
        # "no closure" result rather than a failure.
        max_closure = float(np.linalg.norm(closure, axis=1).max()) if closure.size else 0.0
        base_contact = False
        wheel_contacts = set()
        for contact in self.data.contact:
            pair = {contact.geom1, contact.geom2}
            if self.ground_id in pair:
                base_contact |= bool(pair.intersection(self.base_geom_ids))
                if self.cad_dynamics:
                    wheel_contacts.update(self.model.geom_bodyid[g] for g in pair.intersection(self.wheel_geom_ids))
                else:
                    wheel_contacts.update(pair.intersection(self.wheel_geoms))
        task = self.config["task"]
        sharp_sigma = task.get('linear_tracking_sharp_sigma_m_s')
        if sharp_sigma is not None and (not np.isfinite(sharp_sigma) or sharp_sigma <= 0):
            raise ValueError('linear_tracking_sharp_sigma_m_s must be finite and positive')
        reason = self._termination_reason(base_contact, upright, max_closure)
        terminated = reason is not None
        truncated = self.steps >= self.max_steps and not terminated
        weights = self.config["reward"]
        sigma = task.get('upright_sigma_rad')
        posture_reward = upright if sigma is None else np.exp(-(tilt/sigma)**2)
        # Asymmetric pitch penalty: a wheel-legged biped can recover from a
        # forward lean by accelerating, but a backward lean tips over the rear
        # support line. Penalise the backward pitch component more heavily so
        # the policy learns to keep the CoM forward of the wheels when driving
        # in reverse. The sign selects which gravity[0] polarity is "backward"
        # because the chassis frame may flip axes across model variants.
        backward_sign = float(task.get('backward_pitch_gravity_sign', 1.0))
        backward_pitch = max(0.0, -backward_sign * float(gravity[0]))
        terms = {
            "upright": posture_reward * weights["upright"],
            "backward_pitch_penalty": -float(weights.get('backward_pitch_penalty', 0.0)) * backward_pitch,
            "hip_height": np.exp(-((height-target_height)/0.04)**2) * weights.get("hip_height",0.),
            "linear_tracking": np.exp(-((linear[0]-self.commands[0])**2 + linear[1]**2)/0.1) * weights["linear_tracking"],
            "linear_tracking_sharp": ((np.exp(-((linear[0]-self.commands[0])**2 + linear[1]**2)/sharp_sigma**2) - 1.)
                                      * weights.get("linear_tracking_sharp", 0.)) if sharp_sigma else 0.,
            "yaw_tracking": np.exp(-(angular[2]-self.commands[1])**2/0.25) * weights["yaw_tracking"],
            "action_rate": -weights["action_rate"] * float(np.mean((action-previous)**2)),
            # Common-mode only: the 12 Hz jitter is a forward-channel limit cycle, and
            # penalizing the differential too would tax turn initiation. Same split as
            # the deployment slew limiter.
            "wheel_action_rate": -weights.get("wheel_action_rate", 0.) * float((float(np.mean(self.wheel_commands))-float(np.mean(previous_wheel_commands)))**2),
            "normalized_effort": -weights["normalized_effort"] * float(np.mean((torque/self.torque_limits)**2)),
            "joint_speed": -weights["joint_speed"] * float(np.mean(self.data.qvel[self.v_indices]**2)),
        }
        displacement, heading_error = self._hold_errors()
        if self.stationary_hold:
            terms['linear_tracking'] = float(np.exp(-np.sum(linear[:2]**2)/task['linear_tracking_sigma_m_s']**2)) * weights['linear_tracking']
            if sharp_sigma:
                terms['linear_tracking_sharp'] = (float(np.exp(-np.sum(linear[:2]**2)/sharp_sigma**2)) - 1.) * weights.get('linear_tracking_sharp', 0.)
            terms['yaw_tracking'] = float(np.exp(-(angular[2]/task['yaw_tracking_sigma_rad_s'])**2)) * weights['yaw_tracking']
            terms['position_hold'] = float(np.exp(-np.sum(displacement**2)/task['position_sigma_m']**2)) * weights['position_hold']
            terms['heading_hold'] = float(np.exp(-(heading_error/task['heading_sigma_rad'])**2)) * weights['heading_hold']
            if getattr(self, 'acquired', True):
                terms.update(self.balance_recovery.terms(displacement, linear[:2], heading_error, angular[2],
                    tilt=tilt, tilt_rate=float(np.linalg.norm(angular[:2]))))
        if 'alive' in weights:
            terms['alive'] = weights['alive'] if not terminated else 0.
        if 'angular_velocity' in weights:
            terms['angular_velocity'] = -weights['angular_velocity'] * float(np.sum(angular[:2]**2))
        leg_geometry = None
        if self.use_motor_midpoint:
            from .stance_geometry import virtual_leg_geometry
            leg_geometry = virtual_leg_geometry(self.model,self.data,self.motor_midpoints,self.wheel_centers,self.chassis_axes)
            sigma_length = task.get('virtual_leg_length_sigma_m',.02)
            terms['virtual_leg_length'] = float(np.mean(np.exp(-((leg_geometry['side_view_distance_m']-self.target_virtual_leg_length)/sigma_length)**2))) * weights['virtual_leg_length']
        reward = float(sum(terms.values()) - (weights["fall_penalty"] if terminated else 0))
        self._total_reward += reward
        info = {"simulation_only": True, "upright": upright, "hip_height_m": height,
                'tilt_rad':tilt,
                "closure_error_m": max_closure, "wheel_contacts": len(wheel_contacts),
                "forward_velocity_m_s": float(linear[0]), "yaw_rate_rad_s": float(angular[2]),
                "planar_displacement_m": float(np.linalg.norm(displacement)),
                "heading_error_rad": heading_error, "planar_speed_m_s": float(np.linalg.norm(linear[:2])),
                "termination_reason": reason, "reward_terms": terms}
        info['motor_torque_Nm'] = torque.tolist()
        info['motor_saturation_fraction'] = (saturated / self.control['decimation']).tolist()
        if terminated or truncated:
            info["episode_metrics"] = {"reward": self._total_reward, "seconds": self.steps*self.dt, "reason": reason or "timeout"}
        if self.stationary_hold:
            self.hold_max_displacement = max(self.hold_max_displacement, info['planar_displacement_m'])
            self.hold_max_heading = max(self.hold_max_heading, abs(heading_error))
            self.hold_speed_squared += info['planar_speed_m_s']**2
            self.hold_yaw_squared += float(angular[2])**2
            if self.push.enabled:
                self.push.observe(self.steps, info['planar_displacement_m'], heading_error,
                                  info['planar_speed_m_s'], float(angular[2]), tilt, task)
                info['push_force_world_N'] = self.data.xfrc_applied[self.base_id, :3].tolist()
            if terminated or truncated:
                info['is_success'] = self.stationary_success(
                    truncated, self.hold_max_displacement, self.hold_max_heading,
                    np.sqrt(self.hold_speed_squared/self.steps), np.sqrt(self.hold_yaw_squared/self.steps))
                if self.push.enabled:
                    info['push_metrics'] = self.push.metrics()
                    info['push_recovery_success'] = self.push.success(
                        truncated, info['is_success'], self.hold_max_displacement, self.hold_max_heading,
                        info['planar_displacement_m'], heading_error, info['planar_speed_m_s'],
                        float(angular[2]), tilt, task)
                    info['is_success'] = info['push_recovery_success']
        if leg_geometry is not None:
            info['virtual_leg_lengths_m'] = leg_geometry['side_view_distance_m'].tolist()
            info['virtual_leg_length_error_m'] = float(np.mean(leg_geometry['side_view_distance_m']-self.target_virtual_leg_length))
            info['motor_midpoint_height_m'] = float(leg_geometry['motor_midpoints_world_m'][:,2].mean())
        return self._observation(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model,height=480,width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.data.xpos[self.base_id]
        camera.distance = 1.1
        camera.azimuth = 135
        camera.elevation = -20
        option = mujoco.MjvOption()
        option.geomgroup[1] = int(self.cad_dynamics)
        self.renderer.update_scene(self.data,camera=camera,scene_option=option)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _make_task_env(model_path, config_path=DEFAULT_CONFIG, render_mode=None):
    """Select the combined task explicitly; historical configs retain their behavior."""
    config = load_config(config_path)
    if config.get('experiment', {}).get('model_route') == 'proxy_2r':
        from .proxy_env import ClimberProxyVelocityEnv
        return ClimberProxyVelocityEnv(model_path, config_path, render_mode=render_mode)
    if config.get('task', {}).get('velocity_tracking', False):
        from .velocity_env import ClimberVelocityEnv
        return ClimberVelocityEnv(model_path,config_path,render_mode=render_mode)
    if load_config(config_path).get('getup', {}).get('enabled', False):
        if load_config(config_path)['getup'].get('policy_control',{}).get('enabled'):
            if load_config(config_path)['getup'].get('folded_reset_noise', {}).get('enabled'):
                from .robust_getup import ClimberRobustGetupEnv
                return ClimberRobustGetupEnv(model_path, config_path, render_mode=render_mode)
            from .policy_getup import ClimberPolicyGetupEnv
            return ClimberPolicyGetupEnv(model_path,config_path,render_mode=render_mode)
        if load_config(config_path)['getup'].get('support_control',{}).get('enabled'):
            from .supported_getup import ClimberSupportedGetupEnv
            return ClimberSupportedGetupEnv(model_path,config_path,render_mode=render_mode)
        if load_config(config_path)['getup'].get('dynamic_control',{}).get('enabled'):
            from .dynamic_getup import ClimberDynamicGetupEnv
            return ClimberDynamicGetupEnv(model_path,config_path,render_mode=render_mode)
        if load_config(config_path)['getup'].get('reset_curriculum',{}).get('enabled'):
            from .getup_curriculum import ClimberGetupCurriculumEnv
            return ClimberGetupCurriculumEnv(model_path,config_path,render_mode=render_mode)
        from .getup import ClimberGetupEnv
        return ClimberGetupEnv(model_path, config_path, render_mode=render_mode)
    return ClimberMujocoEnv(model_path, config_path, render_mode=render_mode)


def make_mujoco_env(model_path, config_path=DEFAULT_CONFIG, render_mode=None):
    from .observation_history import wrap_observations
    return wrap_observations(_make_task_env(model_path, config_path, render_mode), load_config(config_path))
