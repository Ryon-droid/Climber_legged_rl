"""Commanded low-speed motion and stop-hold, starting from a standing reset."""
import numpy as np

from .mujoco_env import ClimberMujocoEnv
from .mujoco_model import load_config


class ClimberVelocityEnv(ClimberMujocoEnv):
    # Preserve the standing policy's 30-input layout, including body velocity.
    extra_observation_dimensions = 6

    def __init__(self, model_path, config_path, render_mode=None):
        layout = load_config(config_path).get('task', {}).get('velocity_observation_layout')
        if layout not in (None, 'getup_standing'):
            raise ValueError('Unknown velocity observation layout: ' + str(layout))
        self.getup_standing_layout = layout == 'getup_standing'
        if self.getup_standing_layout:
            # Keep the 36-input single-actor layout used by the get-up policy:
            # stationary feedback plus the standing branch's get-up context.
            self.extra_observation_dimensions = 12
        super().__init__(model_path, config_path, render_mode)
        if self.stationary_hold or self.config.get('getup', {}).get('enabled'):
            raise ValueError('Velocity task requires standing resets with stationary_hold=false')
        self.schedule = self.config['task']['velocity_commands']
        for key in ('resample_seconds', 'initial_stand_seconds', 'ramp_seconds'):
            if not np.isfinite(self.schedule[key]) or self.schedule[key] <= 0:
                raise ValueError('Invalid velocity command duration: ' + key)
        if self.schedule['ramp_seconds'] >= self.schedule['resample_seconds']:
            raise ValueError('Command ramp must be shorter than resampling interval')
        if not 0 <= self.schedule['idle_probability'] <= 1:
            raise ValueError('Invalid idle probability')
        if not 0 <= self.schedule.get('axis_probability',0.) <= 1:
            raise ValueError('Invalid single-axis command probability')
        self.idle_hold = True
        self.training_curriculum = False
        self.curriculum_steps = 0

    def enable_training_curriculum(self):
        """Enable training-only motion bootstrap; evaluation never calls this."""
        self.training_curriculum = True

    def _bootstrap_scale(self):
        decay = float(self.config['task'].get('velocity_bootstrap', {}).get('decay_env_steps', 0))
        if decay <= 0:
            return 1.
        return max(0., 1. - self.curriculum_steps / decay)

    def _yaw_bootstrap_scale(self):
        decay = float(self.config['task'].get('yaw_bootstrap', {}).get('decay_env_steps', 0))
        if decay <= 0:
            return 1.
        return max(0., 1. - self.curriculum_steps / decay)

    def _bootstrap_action(self, action):
        bootstrap = self.config['task'].get('velocity_bootstrap', {})
        if not self.training_curriculum or not bootstrap.get('enabled', False) or self.idle_hold:
            return action
        scale = self._bootstrap_scale()
        seconds = float(bootstrap.get('seconds', 1.2))
        age = self.steps * self.dt - self.command_changed_seconds
        if scale <= 0 or age < 0 or age > seconds:
            return action
        fade = min(1., age / 0.15) * min(1., max(0., (seconds - age) / 0.3))
        gain = float(bootstrap.get('action_per_m_s', 2.5)) * fade * scale
        applied = action.copy()
        # Positive wheel action drives the robot forward (verified by constant-action
        # rollout), so a forward command must ADD a positive feed-forward term.
        if self.wheel_command_layout == 'v_yaw':
            applied[4] += gain * self.command_target[0]
        else:
            applied[4:] += gain * self.command_target[0]
        # Yaw differential feed-forward: a decaying kick that physically initiates the
        # turn so yaw_tracking has a gradient (mirrors the forward kick). Empirically,
        # L=+0.1 R=-0.1 gives +0.103 rad/s positive yaw, while L=-0.1 R=+0.1 gives
        # -0.148 rad/s negative yaw. Positive yaw (right turn) requires a4 - a5 > 0,
        # so we ADD to the left wheel action and SUBTRACT from the right. Training only;
        # evaluation never calls this, so the policy must emit the split itself.
        yaw_bootstrap = self.config['task'].get('yaw_bootstrap', {})
        if yaw_bootstrap.get('enabled', False) and abs(self.command_target[1]) > 1e-6:
            yaw_scale = self._yaw_bootstrap_scale()
            if yaw_scale > 0:
                yaw_gain = float(yaw_bootstrap.get('action_per_rad_s', 0.3)) * fade * yaw_scale
                if self.wheel_command_layout == 'v_yaw':
                    applied[5] += yaw_gain * self.command_target[1]
                else:
                    applied[4] += yaw_gain * self.command_target[1]
                    applied[5] -= yaw_gain * self.command_target[1]
        return np.clip(applied, -1., 1.)

    def _extra_observation(self):
        _, linear, _ = self._kinematics()
        if getattr(self, 'idle_hold', True):
            displacement, heading = self._hold_errors()
            local = self._rotation().T @ np.r_[displacement, 0.]
            feedback = [* (local[:2] * 5.), np.sin(heading), np.cos(heading)-1.]
        else:
            feedback = [0., 0., 0., 0.]
        extra = np.r_[feedback, linear[:2] * 2.]
        if self.getup_standing_layout:
            # Standing values of the get-up branch: zero joint reference offsets,
            # hip-height error and a phase of one.
            extra = np.r_[extra, np.zeros(4),
                          (self.data.xpos[self.hip_ids, 2].mean() - self.target_hip_height) * 5., 1.]
        return extra

    def _new_command(self, command):
        self.ramp_start = self.commands.copy()
        self.command_target = np.asarray(command, dtype=float).copy()
        self.command_changed_seconds = self.steps * self.dt
        # Straight-line heading anchor: a zero-yaw motion command should keep the
        # current heading, so record it at command start for the heading stabiliser
        # (a turn command deliberately changes heading and must not be corrected).
        rotation = self._rotation()
        self.straight_heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def _update_commands(self):
        seconds = self.steps * self.dt
        if seconds + 1e-9 >= self.next_command_seconds:
            if self.fixed_command is not None:
                target = self.fixed_command if not self.fixed_started else np.zeros(2)
                self.fixed_started = True
                self.next_command_seconds = self.stop_after_seconds
                if seconds + 1e-9 >= self.stop_after_seconds:
                    target = np.zeros(2)
                    self.next_command_seconds = float('inf')
            else:
                task = self.config['task']
                yaw_phase = (self.training_curriculum and
                             self.curriculum_steps < float(self.schedule.get('yaw_curriculum_steps', 0)))
                if self.np_random.random() < self.schedule['idle_probability']:
                    target = np.zeros(2)
                elif yaw_phase and self.np_random.random() < float(self.schedule.get('yaw_curriculum_mix', 0.7)):
                    # Yaw curriculum: isolate turning (no forward command) so the
                    # yaw command signal is the only command input and the policy
                    # must learn to map it to a wheel split. Warm-started policies
                    # otherwise keep near-zero weights on the yaw channel and never
                    # turn. A fraction of full commands is retained to avoid
                    # forgetting forward tracking.
                    target = np.array([0.0, self.np_random.uniform(*task['command_yaw_rad_s'])])
                else:
                    target = np.array([
                        self.np_random.uniform(*task['command_forward_m_s']),
                        self.np_random.uniform(*task['command_yaw_rad_s'])])
                    axis_probability=self.schedule.get('axis_probability',0.)
                    if np.any(target) and axis_probability and self.np_random.random()<axis_probability:
                        target[int(self.np_random.integers(2))]=0.
                # Diagonal safety cap: translating fast AND turning fast tips this
                # robot (measured boundary: >0.9 m/s forward with >=0.6 rad/s yaw).
                # Limit the forward component of combined commands to the stable envelope.
                diag_cap = float(task.get('diagonal_forward_cap_m_s', 0.0) or 0.0)
                if diag_cap > 0.0 and abs(target[0]) > 1e-6 and abs(target[1]) > 1e-6:
                    target[0] = float(np.clip(target[0], -diag_cap, diag_cap))
                # Diagonal curriculum: start with a reduced yaw component while
                # moving, then ramp to the full command.  Pure yaw commands keep
                # the full range so turning-in-place is still trained.
                combined_start = float(self.schedule.get('combined_yaw_start_scale', 1.0))
                combined_ramp = float(self.schedule.get('combined_yaw_ramp_env_steps', 0.0) or 0.0)
                if (self.training_curriculum and 0.0 <= combined_start < 1.0
                        and combined_ramp > 0.0 and abs(target[0]) > 1e-6 and abs(target[1]) > 1e-6):
                    fraction = min(1.0, max(0.0, self.curriculum_steps / combined_ramp))
                    target[1] *= combined_start + (1.0 - combined_start) * fraction
                # Forward-speed curriculum: start below the previous stage's command
                # so a warm start is never instantly asked for out-of-distribution
                # speeds that pin the wheel command at saturation (which removes the
                # balance reserve and tips the robot). Ramps to the full range.
                forward_start = float(self.schedule.get('forward_start_scale', 1.0))
                forward_ramp = float(self.schedule.get('forward_ramp_env_steps', 0.0) or 0.0)
                if self.training_curriculum and 0.0 <= forward_start < 1.0 and forward_ramp > 0.0:
                    fraction = min(1.0, max(0.0, self.curriculum_steps / forward_ramp))
                    target[0] *= forward_start + (1.0 - forward_start) * fraction
                self.next_command_seconds = seconds + self.schedule['resample_seconds']
            self._new_command(target)
        fraction = np.clip((seconds-self.command_changed_seconds)/self.schedule['ramp_seconds'], 0., 1.)
        self.commands[:] = self.ramp_start + fraction * (self.command_target-self.ramp_start)
        idle = bool(np.max(np.abs(self.commands)) < 1e-8 and np.max(np.abs(self.command_target)) < 1e-8)
        if idle and not self.idle_hold:
            self._set_hold_reference()
            self._stop_rate_damping = abs(float(self.ramp_start[1])) > 1e-6
        self.idle_hold = idle

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        options = options or {}
        command = options.get('velocity_command')
        self.fixed_command = None if command is None else np.asarray(command, dtype=float)
        if self.fixed_command is not None:
            if self.fixed_command.shape != (2,) or not np.isfinite(self.fixed_command).all():
                raise ValueError('Expected finite forward/yaw command pair')
            for value, key in zip(self.fixed_command, ('command_forward_m_s', 'command_yaw_rad_s')):
                if not self.config['task'][key][0] <= value <= self.config['task'][key][1]:
                    raise ValueError('Evaluation command exceeds training range')
        self.stop_after_seconds = float(options.get('stop_after_seconds', float('inf')))
        if self.stop_after_seconds <= self.schedule['initial_stand_seconds']:
            raise ValueError('Stop time must follow initial stand phase')
        self.fixed_started = False
        self.commands[:] = 0.
        self.ramp_start = self.commands.copy()
        self.command_target = self.commands.copy()
        self.command_changed_seconds = 0.
        self.next_command_seconds = self.schedule['initial_stand_seconds']
        self.idle_hold = True
        self._set_hold_reference()
        self.straight_heading = self.hold_heading
        self._stop_rate_damping = False
        self._creep_velocity = 0.
        return self._observation(), dict(simulation_only=True, reset_mode='standing', task='velocity_tracking')

    def step(self, action):
        executed_command = self.commands.copy()
        executed_idle = self.idle_hold
        changed = self.command_changed_seconds
        # Stop-phase heading stabiliser: while idle, inject a proportional yaw
        # correction from the measured heading error into the yaw action channel.
        # The policy alone cannot null the slow heading drift that an unavoidable
        # balancing asymmetry produces (same policy + tiny seed change -> radians
        # of drift), but the robot does have in-place yaw authority, so a closed
        # loop on heading_error removes the drift deterministically.
        feedback = self.config['task'].get('stop_heading_feedback', {})
        if executed_idle and feedback.get('enabled', False) and self.wheel_command_layout == 'v_yaw':
            _, heading_error = self._hold_errors()
            gain = float(feedback.get('gain', 0.6))
            limit = float(feedback.get('limit', 0.4))
            correction = -gain * heading_error
            # Derivative (yaw-rate) term: after stopping from a turn the heading
            # error can already be small while the body still rotates, which the
            # proportional term does not oppose (stop-window yaw rate ~0.24 rad/s
            # vs the 0.2 limit). Damping the measured yaw rate nulls that residual.
            # Only enable it when the stop follows a turn: the damping term injects
            # wheel corrections that add a tiny creep to an otherwise clean idle,
            # which pushed the idle-displacement metric over its limit.
            rate_gain = float(feedback.get('rate_gain', 0.0))
            if rate_gain > 0.0 and getattr(self, '_stop_rate_damping', False):
                angular, _, _ = self._kinematics()
                rate_limit = float(feedback.get('rate_limit', 0.1))
                correction += float(np.clip(-rate_gain * float(angular[2]),
                                            -rate_limit, rate_limit))
            correction = float(np.clip(correction, -limit, limit))
            action = np.asarray(action, dtype=np.float64).copy()
            action[5] = float(np.clip(action[5] + correction, -1.0, 1.0))
        # Commanded-turn yaw-rate stabiliser: the residual branch under-tracks the
        # full 2 rad/s command on some initial states (yaw RMSE ~0.3 vs the 0.2
        # limit). A bounded proportional correction on the measured body yaw rate
        # closes the steady-state gap without touching straight/idle handling.
        yaw_rate = self.config['task'].get('yaw_rate_feedback', {})
        if (yaw_rate.get('enabled', False) and self.wheel_command_layout == 'v_yaw'
                and abs(float(executed_command[1])) > 1e-6
                and abs(float(executed_command[0])) <= float(yaw_rate.get('max_forward_m_s', 3.0))):
            angular, _, _ = self._kinematics()
            gain = float(yaw_rate.get('gain', 0.1))
            limit = float(yaw_rate.get('limit', 0.05))
            correction = float(np.clip(gain * (float(executed_command[1]) - float(angular[2])),
                                       -limit, limit))
            action = np.asarray(action, dtype=np.float64).copy()
            action[5] = float(np.clip(action[5] + correction, -1.0, 1.0))
        # In-place turn controller: the residual branch saturates for small yaw
        # commands (measured a5 ~= constant for 0.5..2 rad/s), so low-speed turns
        # over-rotate. For near-zero forward commands replace the yaw channel with
        # a calibrated feed-forward plus rate feedback loop.
        turn = self.config['task'].get('yaw_turn_controller', {})
        if (turn.get('enabled', False) and self.wheel_command_layout == 'v_yaw'
                and abs(float(executed_command[1])) > 0.05
                and abs(float(executed_command[0])) <= float(turn.get('max_forward_m_s', 0.2))):
            angular, _, _ = self._kinematics()
            feedforward = float(turn.get('feedforward', 0.09)) * float(executed_command[1])
            gain = float(turn.get('gain', 0.3))
            limit = float(turn.get('limit', 0.15))
            feedback = float(np.clip(gain * (float(executed_command[1]) - float(angular[2])),
                                     -limit, limit))
            maximum = float(turn.get('max_action', 0.25))
            action = np.asarray(action, dtype=np.float64).copy()
            action[5] = float(np.clip(feedforward + feedback, -maximum, maximum))
        # Stop-phase station keeping: a proportional term on body-frame longitudinal
        # displacement and a (filtered) damping term on body-forward speed. The balancing
        # controller leaves a 1-2 cm/s creep after stopping, which integrates past the
        # 0.1 m hold limit; these loops try to null it without fighting the pitch
        # controller.
        if executed_idle and self.wheel_command_layout == 'v_yaw':
            position = self.config['task'].get('stop_position_feedback', {})
            if position.get('enabled', False):
                displacement, _ = self._hold_errors()
                local = self._rotation().T @ np.r_[displacement, 0.]
                gain = float(position.get('gain', 0.1))
                limit = float(position.get('limit', 0.01))
                correction = float(np.clip(-gain * float(local[0]), -limit, limit))
                action = np.asarray(action, dtype=np.float64).copy()
                action[4] = float(np.clip(action[4] + correction, -1.0, 1.0))
            velocity = self.config['task'].get('stop_velocity_feedback', {})
            if velocity.get('enabled', False):
                _, linear, _ = self._kinematics()
                alpha = float(velocity.get('filter', 0.05))
                self._creep_velocity = ((1.0 - alpha) * self._creep_velocity
                                        + alpha * float(linear[0]))
                gain = float(velocity.get('gain', 0.4))
                limit = float(velocity.get('limit', 0.01))
                correction = float(np.clip(-gain * self._creep_velocity, -limit, limit))
                action = np.asarray(action, dtype=np.float64).copy()
                action[4] = float(np.clip(action[4] + correction, -1.0, 1.0))
        # Straight-line heading stabiliser: with a zero-yaw motion command the
        # robot must keep its heading, but the frozen parent actor carries a small
        # turning bias at speed (measured ~0.2 rad/s while driving straight), which
        # is above the yaw acceptance margin. Same deterministic closed loop as the
        # stop hold, anchored at the heading when the straight command started.
        straight = self.config['task'].get('straight_heading_feedback', {})
        if (not executed_idle and straight.get('enabled', False)
                and self.wheel_command_layout == 'v_yaw'
                and abs(float(executed_command[1])) <= 1e-6
                and abs(float(executed_command[0])) > 1e-6):
            rotation = self._rotation()
            heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
            heading_error = float(np.arctan2(np.sin(heading - self.straight_heading),
                                             np.cos(heading - self.straight_heading)))
            gain = float(straight.get('gain', 0.5))
            limit = float(straight.get('limit', 0.15))
            correction = float(np.clip(-gain * heading_error, -limit, limit))
            action = np.asarray(action, dtype=np.float64).copy()
            action[5] = float(np.clip(action[5] + correction, -1.0, 1.0))
        _, reward, done, truncated, info = super().step(self._bootstrap_action(action))
        angular, linear, _ = self._kinematics()
        task, weights = self.config['task'], self.config['reward']
        terms = info['reward_terms']
        previous_sum = sum(terms.values())
        terms['linear_tracking'] = float(np.exp(-((linear[0]-executed_command[0])**2+linear[1]**2)
            / task['linear_tracking_sigma_m_s']**2)) * weights['linear_tracking']
        command_forward = float(executed_command[0])
        if abs(command_forward) > 1e-6:
            progress = float(linear[0]) * np.sign(command_forward)
            terms['progress'] = float(np.clip(progress, 0.0, abs(command_forward))
                / abs(command_forward)) * weights.get('progress', 0.0)
        # Anneal the yaw kernel from a broad value to the final one.  With the
        # final sigma (0.15 rad/s) a standing policy that does not turn has
        # exp(-(2.0/0.15)^2) ~ 0 reward and no gradient, which is the documented
        # yaw local optimum.  The broad start gives a usable gradient and then
        # tightens for accuracy.
        yaw_sigma = float(task['yaw_tracking_sigma_rad_s'])
        yaw_sigma_start = task.get('yaw_tracking_sigma_start_rad_s')
        yaw_anneal = float(task.get('yaw_tracking_anneal_env_steps', 0.0) or 0.0)
        # Only broaden the kernel for commands that actually ask for yaw.
        # Zero-yaw commands (idle/forward/backward) keep the tight hold so a
        # warm-started policy does not learn to drift sideways while driving
        # straight; otherwise the broad early kernel rewards that drift.
        if (self.training_curriculum and yaw_sigma_start is not None and yaw_anneal > 0.0
                and abs(float(executed_command[1])) > 1e-6):
            fraction = min(1.0, max(0.0, self.curriculum_steps / yaw_anneal))
            yaw_sigma = float(yaw_sigma_start) + (yaw_sigma - float(yaw_sigma_start)) * fraction
        terms['yaw_tracking'] = float(np.exp(-((angular[2]-executed_command[1])
            / yaw_sigma)**2)) * weights['yaw_tracking']
        # Linear yaw tracking penalty on top of the exponential kernel. The
        # kernel goes to ~0 (and has no gradient) once the error exceeds a few
        # sigma, which traps a warm-started policy that drifts far off the yaw
        # command (e.g. forward_left cases drifting >0.5 rad/s). A linear term
        # keeps a constant recovery gradient regardless of error magnitude.
        terms['yaw_linear'] = -float(weights.get('yaw_linear', 0.0)) * abs(
            float(angular[2]) - float(executed_command[1]))
        if (abs(float(executed_command[1])) <= 1e-6
                and weights.get('yaw_hold', 0.0) > 0.0):
            # The tight exponential kernel has no gradient once a warm-started
            # policy drifts far (e.g. >1 rad/s).  A linear hold keeps a constant
            # recovery gradient for idle/straight commands without teaching the
            # policy to turn in place.
            terms['yaw_hold'] = -float(weights['yaw_hold']) * abs(float(angular[2]))
        # Action-space shaping for turning. With the v_yaw layout the yaw channel is
        # action[5] itself; with the historical layout the split a4 - a5 is the
        # differential. Positive differential produces positive yaw (left turn).
        if abs(executed_command[1]) > 1e-6 and weights.get('yaw_action_shaping', 0.0) > 0:
            wheel_split = (float(action[5]) if self.wheel_command_layout == 'v_yaw'
                           else float(action[4]) - float(action[5]))
            # The yaw channel is bounded to [-1, 1]; clip the shaping target so
            # large commands still reward the maximum achievable differential.
            target_split = float(np.clip(
                task.get('yaw_action_per_rad_s', 0.7) * float(executed_command[1]), -1.0, 1.0))
            terms['yaw_action_shaping'] = float(np.exp(-((wheel_split - target_split)
                / task.get('yaw_action_sigma', 0.20))**2)) * weights['yaw_action_shaping']
        if executed_idle:
            displacement, heading = self._hold_errors()
            terms['position_hold'] = float(np.exp(-np.sum(displacement**2)/task['position_sigma_m']**2)) * weights['position_hold']
            terms['heading_hold'] = float(np.exp(-(heading/task['heading_sigma_rad'])**2)) * weights['heading_hold']
            # Linear stop-phase heading penalty. The exponential heading_hold
            # kernel collapses to ~0 (no gradient) once the heading drifts past
            # a few sigma, so a stop-phase heading that has swung tens of
            # degrees gets no pull-back signal. A linear term keeps a constant
            # recovery gradient, the same fix as yaw_linear for the motion phase.
            terms['heading_linear'] = -float(weights.get('heading_linear', 0.0)) * abs(heading)
            # Stop-phase planar speed penalty: the robot was "stopping" by
            # oscillating forward/back (equal same-sign wheel commands), which
            # left position ~unchanged but let the heading drift tens of degrees.
            # Penalizing planar speed forces a true standstill instead of jitter,
            # attacking the root cause of the stop-phase heading drift.
            terms['velocity_hold'] = -float(weights.get('velocity_hold', 0.0)) * float(np.linalg.norm(linear[:2]))
        adjustment = sum(terms.values()) - previous_sum
        reward += adjustment
        self._total_reward += adjustment
        info.update(command_forward_m_s=float(executed_command[0]), command_yaw_rad_s=float(executed_command[1]),
            lateral_velocity_m_s=float(linear[1]), idle_hold=executed_idle,
            command_age_seconds=self.steps*self.dt-changed, task='velocity_tracking')
        if done or truncated:
            info['episode_metrics']['reward'] = self._total_reward
        self._update_commands()
        self.curriculum_steps += 1
        return self._observation(), reward, done, truncated, info
