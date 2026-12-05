"""Velocity task on the 2R serial proxy of the closed-chain Climber.

The policy action keeps its deployed meaning: ``[q1, q4, wheel_L, wheel_R]``.
Inside physics the proxy only has (q1, q2), so q4 is reconstructed from the
offline closure map and the two coaxial motors plus the 450 N gas spring are
mapped onto (q1, q2) by exact virtual work:

    q4        = q1 - diff(q2)
    Q_hip     = tau1 + tau4
    Q_knee    = tau_spring(q2) - tau4 / diff'(q2)

A fitted ``Q_comp(q1,q2) = C(q1,q2) @ g_base`` cancels the residual gravity
difference between the closed and proxy chains.  Observations, rewards,
termination and the 36-input layout are inherited unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from .mujoco_model import ROOT, load_config
from .velocity_env import ClimberVelocityEnv

SPRING_REFERENCE_N = 450.0


def _poly_eval(x, coefficients, powers):
    return sum(c * np.power(x, p) for c, p in zip(coefficients, powers))


def _poly_derivative(x, coefficients, powers, scale):
    return sum(c * p * np.power(x, p - 1)
               for c, p in zip(coefficients, powers) if p > 0) / scale


class ClosureMap:
    """q2 <-> (q1-q4) and gas-spring torque, read from the fitted JSON."""

    def __init__(self, path: Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.data = payload["sides"]["left"]  # mirror difference is 4.7e-7 rad
        self.q1_nominal, self.q4_nominal = payload["nominal_q1_q4"]["left"]
        self.q2_nominal = self.q2(self.q1_nominal - self.q4_nominal)

    def q2(self, diff):
        item = self.data["map_1d"]
        x = (diff - item["center"]) / item["scale"]
        return float(_poly_eval(x, item["coef"], item["powers"]))

    def dq2_ddiff(self, diff):
        item = self.data["map_1d"]
        x = (diff - item["center"]) / item["scale"]
        return float(_poly_derivative(x, item["coef"], item["powers"], item["scale"]))

    def diff(self, q2):
        item = self.data["inverse_map"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return float(_poly_eval(x, item["coef"], item["powers"]))

    def ddiff_dq2(self, q2):
        item = self.data["inverse_map"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return float(_poly_derivative(x, item["coef"], item["powers"], item["q2_scale"]))

    def spring_torque(self, q2):
        item = self.data["gas_spring"]["length_poly_q2"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return SPRING_REFERENCE_N * float(
            _poly_derivative(x, item["coef"], item["powers"], item["q2_scale"])
        )


class GravityComp:
    """Q_comp = C(q1,q2) @ g_base, with g_base the world gravity in the base frame."""

    def __init__(self, path: Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.payload = payload
        self.hip = [np.asarray(axis["hip_coef"]) for axis in payload["axes"]]
        self.knee = [np.asarray(axis["knee_coef"]) for axis in payload["axes"]]

    def evaluate(self, q1, q2, g_base):
        item = self.payload
        x = (q1 - item["q1_center"]) / item["q1_scale"]
        y = (q2 - item["q2_center"]) / item["q2_scale"]
        basis = np.array([x ** i * y ** j for i, j in item["powers"]])
        hip = float(sum(np.dot(self.hip[k], basis) * g_base[k] for k in range(3)))
        knee = float(sum(np.dot(self.knee[k], basis) * g_base[k] for k in range(3)))
        return hip, knee


def _clamp_motor(torque, speed, limit, speed_limit):
    torque = float(np.clip(torque, -limit, limit))
    if abs(speed) > speed_limit and torque * speed > 0.0:
        return 0.0
    return torque


class ClimberProxyVelocityEnv(ClimberVelocityEnv):
    def __init__(self, model_path, config_path, render_mode=None):
        config = load_config(config_path)
        proxy = config["proxy"]
        self.closure = ClosureMap(ROOT / proxy["closure_map"])
        self.gravity_comp = GravityComp(ROOT / proxy["gravity_comp"])
        self.spring_scale = float(config["spring"]["force_N"]) / SPRING_REFERENCE_N
        self.q2_map_low, self.q2_map_high = (float(v) for v in proxy["q2_map_range_rad"])
        super().__init__(model_path, config_path, render_mode)
        self.chassis_axes = np.asarray(proxy["chassis_axes"], dtype=np.float64)
        self.motor_midpoints = np.asarray(proxy["motor_midpoints_in_base_m"], dtype=np.float64)
        self.wheel_centers = np.asarray(proxy["wheel_centers_in_wheel_body_m"], dtype=np.float64)
        self.target_virtual_leg_length = float(
            self.config["physics"]["rest_motor_midpoint_to_wheel_center_m"])
        self.use_motor_midpoint = True
        # The keyframe stores (q1, q2); the policy and observations stay in the
        # deployed (q1, q4) coordinates.
        self.nominal_legs = np.array([
            self.closure.q1_nominal, self.closure.q4_nominal,
            self.closure.q1_nominal, self.closure.q4_nominal,
        ])
        self.hip_q = self.q_indices[[0, 2]]
        self.knee_q = self.q_indices[[1, 3]]
        self.hip_v = self.v_indices[[0, 2]]
        self.knee_v = self.v_indices[[1, 3]]
        self.wheel_v = self.v_indices[[4, 5]]
        low, high = (float(v) for v in proxy["leg_target_range_rad"])
        self.leg_target_low = np.full(4, low)
        self.leg_target_high = np.full(4, high)

    def _leg_targets(self, action):
        targets = self.nominal_legs + np.asarray(action[:4], dtype=np.float64) * \
            self.control["leg_action_scale_rad"]
        return np.clip(targets, self.leg_target_low, self.leg_target_high)

    def _clipped_q2(self, q2):
        return float(np.clip(q2, self.q2_map_low, self.q2_map_high))

    def _proxy_leg_state(self):
        q1 = self.data.qpos[self.hip_q]
        q2 = self.data.qpos[self.knee_q]
        q2_clipped = np.clip(q2, self.q2_map_low, self.q2_map_high)
        q4 = np.array([q1[i] - self.closure.diff(q2_clipped[i]) for i in range(2)])
        v1 = self.data.qvel[self.hip_v]
        v2 = self.data.qvel[self.knee_v]
        v4 = np.array([
            v1[i] - self.closure.ddiff_dq2(q2_clipped[i]) * v2[i] for i in range(2)
        ])
        legs = np.array([q1[0], q4[0], q1[1], q4[1]])
        velocities = np.array([v1[0], v4[0], v1[1], v4[1],
                               self.data.qvel[self.wheel_v[0]],
                               self.data.qvel[self.wheel_v[1]]])
        return legs, velocities

    def _observation(self):
        angular, linear, gravity = self._kinematics()
        legs, velocities = self._proxy_leg_state()
        obs = np.concatenate((
            angular * 0.25, gravity, self.commands * [2.0, 0.25],
            legs - self.nominal_legs, velocities * 0.05,
            self.action[:4], self.observed_wheel_actions,
        ))
        if self.stationary_hold:
            displacement, heading_error = self._hold_errors()
            local_displacement = self._rotation().T @ np.r_[displacement, 0.]
            obs = np.r_[obs, local_displacement[:2] * 5., np.sin(heading_error),
                        np.cos(heading_error) - 1., linear[:2] * 2.]
        obs = np.r_[obs, self._extra_observation()]
        if obs.shape != self.observation_space.shape or not np.isfinite(obs).all():
            raise RuntimeError("Invalid observation: numerical instability or wrong dimensions")
        return np.clip(obs, -10, 10).astype(np.float32)

    def _advance_physics(self, target_legs, target_wheels):
        control = self.control
        kp, kd = control["leg_kp"], control["leg_kd"]
        torque = np.zeros(6)
        saturated = np.zeros(6)
        strength = getattr(self, "motor_strength", None)
        with np.errstate(over="raise", invalid="raise"):
            for _ in range(control["decimation"]):
                self.data.qfrc_applied[:] = 0.0
                self.data.ctrl[:] = 0.0
                g_base = self.data.xmat[self.base_id].reshape(3, 3).T @ np.array([0.0, 0.0, -9.81])
                for i in range(2):
                    q1 = float(self.data.qpos[self.hip_q[i]])
                    q2 = float(self.data.qpos[self.knee_q[i]])
                    v1 = float(self.data.qvel[self.hip_v[i]])
                    v2 = float(self.data.qvel[self.knee_v[i]])
                    q2c = self._clipped_q2(q2)
                    diff = self.closure.diff(q2c)
                    q4 = q1 - diff
                    v4 = v1 - self.closure.ddiff_dq2(q2c) * v2
                    tau1 = kp * (target_legs[2 * i] - q1) - kd * v1
                    tau4 = kp * (target_legs[2 * i + 1] - q4) - kd * v4
                    if strength is not None:
                        tau1 *= strength[2 * i]
                        tau4 *= strength[2 * i + 1]
                    saturated[2 * i] += abs(tau1) >= self.torque_limits[2 * i]
                    saturated[2 * i + 1] += abs(tau4) >= self.torque_limits[2 * i + 1]
                    tau1 = _clamp_motor(tau1, v1, self.torque_limits[2 * i],
                                        self.speed_limits[2 * i])
                    tau4 = _clamp_motor(tau4, v4, self.torque_limits[2 * i + 1],
                                        self.speed_limits[2 * i + 1])
                    comp_hip, comp_knee = self.gravity_comp.evaluate(q1, q2, g_base)
                    slope = self.closure.dq2_ddiff(diff)
                    hip_force = tau1 + tau4 + comp_hip
                    knee_force = (self.spring_scale * self.closure.spring_torque(q2c)
                                  - tau4 / slope + comp_knee)
                    self.data.qfrc_applied[self.hip_v[i]] = hip_force
                    self.data.qfrc_applied[self.knee_v[i]] = knee_force
                    torque[2 * i] = tau1
                    torque[2 * i + 1] = tau4
                for i in range(2):
                    speed = float(self.data.qvel[self.wheel_v[i]])
                    tau = control["wheel_kv"] * (target_wheels[i] - speed)
                    if strength is not None:
                        tau *= strength[4 + i]
                    saturated[4 + i] += abs(tau) >= self.torque_limits[4 + i]
                    tau = _clamp_motor(tau, speed, self.torque_limits[4 + i],
                                       self.speed_limits[4 + i])
                    self.data.qfrc_applied[self.wheel_v[i]] = tau
                    torque[4 + i] = tau
                self._observe_motor_torque(torque)
                mujoco.mj_step(self.model, self.data)
        return torque, saturated
