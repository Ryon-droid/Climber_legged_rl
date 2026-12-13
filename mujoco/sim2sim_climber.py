#!/usr/bin/env python3
"""Closed-chain MuJoCo sim2sim runner for Climber ONNX policies.

Runs directly on the full 23-body closed-chain CAD model (`climber_closed.xml`)
with 6 equality constraints and 2 built-in 450 N affine gas springs.
Because Route A trains the policy directly in real coaxial motor space
(q1, q4, wheel), no online Jacobian or gas-spring compensation is needed here.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_climber_physics():
    mod_path = (
        PROJECT_ROOT
        / "wheel_legged_gym"
        / "envs"
        / "climber"
        / "climber_physics.py"
    )
    spec = importlib.util.spec_from_file_location("climber_physics_standalone", mod_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_cp = _load_climber_physics()
MUJOCO_CLOSED_ACTUATOR_MAP = _cp.MUJOCO_CLOSED_ACTUATOR_MAP
MUJOCO_CLOSED_JOINT_NAMES = _cp.MUJOCO_CLOSED_JOINT_NAMES
MUJOCO_CLOSED_JOINT_SIGNS = _cp.MUJOCO_CLOSED_JOINT_SIGNS
NOMINAL_MOTOR_ANGLES = _cp.NOMINAL_MOTOR_ANGLES
R_CAD_FROM_CHASSIS = _cp.R_CAD_FROM_CHASSIS
ThermalPeakTorqueLimiterScalar = _cp.ThermalPeakTorqueLimiterScalar

DEFAULT_XML_PATH = PROJECT_ROOT / "mujoco" / "assets" / "climber_closed.xml"

NUM_OBS = 25
HISTORY_LEN = 5
NUM_ACTIONS = 6
OBS_LEG_IDXS = np.array([0, 1, 3, 4], dtype=np.int64)

OBS_SCALE_ANG_VEL = 0.25
OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05
CMD_SCALES = np.array([2.0, 0.25, 5.0], dtype=np.float32)

POS_ACTION_SCALE = 0.5
VEL_ACTION_SCALE = 12.0
CLIP_OBS = 100.0
CLIP_ACTIONS = 100.0

LEG_KP = 40.0
LEG_KD = 1.8
WHEEL_KV = 0.25
WHEEL_TORQUE_LIMIT = 4.9
WHEEL_SPEED_LIMIT = 45.0

HEIGHT_MIN = 0.13
HEIGHT_MAX = 0.22
DEFAULT_HEIGHT = 0.16


@dataclass
class CommandState:
    running: bool = True
    cmd_vx: float = 0.0
    cmd_yaw: float = 0.0
    cmd_height: float = DEFAULT_HEIGHT
    torque_enabled: bool = True
    turn_left: bool = False
    turn_right: bool = False
    max_vx: float = 2.0
    max_yaw: float = 2.0
    height_step: float = 0.01
    _listener: object = field(default=None, init=False, repr=False)

    def start_keyboard(self) -> None:
        from pynput import keyboard

        def update_yaw() -> None:
            if self.turn_left and not self.turn_right:
                self.cmd_yaw = self.max_yaw
            elif self.turn_right and not self.turn_left:
                self.cmd_yaw = -self.max_yaw
            else:
                self.cmd_yaw = 0.0

        def on_press(key):
            if key == keyboard.Key.esc:
                self.running = False
                return False
            k = getattr(key, "char", None)
            if not isinstance(k, str):
                return None
            k = k.lower()
            if k == "q":
                self.running = False
                return False
            if k == "w":
                self.cmd_vx = self.max_vx
            elif k == "s":
                self.cmd_vx = -self.max_vx
            elif k == "a":
                self.turn_left = True
                update_yaw()
            elif k == "d":
                self.turn_right = True
                update_yaw()
            elif k == "e":
                self.cmd_vx = 0.0
                self.turn_left = False
                self.turn_right = False
                update_yaw()
            elif k == "x":
                self.cmd_height = float(
                    np.clip(self.cmd_height + self.height_step, HEIGHT_MIN, HEIGHT_MAX)
                )
            elif k == "c":
                self.cmd_height = float(
                    np.clip(self.cmd_height - self.height_step, HEIGHT_MIN, HEIGHT_MAX)
                )
            elif k == "b":
                self.torque_enabled = not self.torque_enabled
                print(f"[TORQUE] {'ON' if self.torque_enabled else 'OFF'}")
            return None

        def on_release(key):
            k = getattr(key, "char", None)
            if not isinstance(k, str):
                return
            k = k.lower()
            if k == "a":
                self.turn_left = False
                update_yaw()
            elif k == "d":
                self.turn_right = False
                update_yaw()

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()

    def stop_keyboard(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass


class ClimberClosedSim2Sim:
    def __init__(
        self,
        xml_path: Path,
        onnx_path: Optional[Path],
        zero_policy: bool = False,
        enable_peak_burst: bool = True,
        policy_dt: float = 0.01,
    ) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)

        key_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_KEY, "standing")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.m, self.d, key_id)
        else:
            mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)

        self.base_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        if self.base_bid < 0:
            raise RuntimeError("Body 'base' not found in MJCF")
        base_jid = int(self.m.body_jntadr[self.base_bid])
        self.base_dof_adr = int(self.m.jnt_dofadr[base_jid])

        self.joint_qpos_adr = []
        self.joint_dof_adr = []
        for jname in MUJOCO_CLOSED_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"Joint '{jname}' not found in MJCF")
            self.joint_qpos_adr.append(int(self.m.jnt_qposadr[jid]))
            self.joint_dof_adr.append(int(self.m.jnt_dofadr[jid]))

        self.actuator_ids = []
        for _, act_name in MUJOCO_CLOSED_ACTUATOR_MAP:
            aid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            if aid < 0:
                raise RuntimeError(f"Actuator '{act_name}' not found in MJCF")
            self.actuator_ids.append(aid)

        self.r_cad_from_chassis = np.asarray(R_CAD_FROM_CHASSIS, dtype=np.float64)
        self.r_chassis_from_cad = self.r_cad_from_chassis.T
        self.g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        self.nominal_motor = np.asarray(NOMINAL_MOTOR_ANGLES, dtype=np.float32)
        self.nominal_leg = self.nominal_motor[OBS_LEG_IDXS]
        self.joint_signs = np.asarray(MUJOCO_CLOSED_JOINT_SIGNS, dtype=np.float32)

        self.limiter = ThermalPeakTorqueLimiterScalar(
            num_joints=4,
            rated_torque=20.0,
            peak_torque=40.0,
            peak_window_s=0.6,
            cool_time_s=2.4,
            speed_limit=15.0,
            enable_peak_burst=enable_peak_burst,
        )

        self.sim_dt = float(self.m.opt.timestep)
        self.substeps = max(1, int(round(policy_dt / self.sim_dt)))
        self.policy_dt = self.substeps * self.sim_dt

        self.last_actions = np.zeros((NUM_ACTIONS,), dtype=np.float32)
        self.history: Optional[np.ndarray] = None

        self.zero_policy = zero_policy or (onnx_path is None)
        self.sess = None
        self.obs_name = "obs"
        self.hist_name = "obs_history"
        if not self.zero_policy:
            import onnxruntime as ort

            self.sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            inputs = self.sess.get_inputs()
            self.obs_name = inputs[0].name
            self.hist_name = inputs[1].name if len(inputs) > 1 else None

    def read_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_world_cad = np.asarray(self.d.xmat[self.base_bid], dtype=np.float64).reshape(
            3, 3
        )
        r_world_chassis = r_world_cad @ self.r_cad_from_chassis
        proj_g = (r_world_chassis.T @ self.g_world).astype(np.float32)

        ang_vel_cad = np.asarray(
            self.d.qvel[self.base_dof_adr + 3 : self.base_dof_adr + 6],
            dtype=np.float64,
        )
        ang_vel_chassis = (self.r_chassis_from_cad @ ang_vel_cad).astype(np.float32)

        q = (
            np.array(
                [self.d.qpos[adr] for adr in self.joint_qpos_adr], dtype=np.float32
            )
            * self.joint_signs
        )
        qd = (
            np.array(
                [self.d.qvel[adr] for adr in self.joint_dof_adr], dtype=np.float32
            )
            * self.joint_signs
        )
        return ang_vel_chassis, proj_g, q, qd

    def build_obs(
        self,
        ang_vel: np.ndarray,
        proj_g: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        cmd_state: CommandState,
    ) -> np.ndarray:
        cmd = np.array(
            [cmd_state.cmd_vx, cmd_state.cmd_yaw, cmd_state.cmd_height],
            dtype=np.float32,
        )
        obs = np.concatenate(
            [
                ang_vel * OBS_SCALE_ANG_VEL,
                proj_g,
                cmd * CMD_SCALES,
                (q[OBS_LEG_IDXS] - self.nominal_leg) * OBS_SCALE_DOF_POS,
                qd * OBS_SCALE_DOF_VEL,
                self.last_actions,
            ],
            axis=0,
        ).astype(np.float32)
        return np.clip(obs, -CLIP_OBS, CLIP_OBS)

    def update_history(self, obs: np.ndarray) -> np.ndarray:
        if self.history is None:
            self.history = np.repeat(obs.reshape(1, -1), HISTORY_LEN, axis=0)
        else:
            self.history[:-1, :] = self.history[1:, :]
            self.history[-1, :] = obs
        return self.history.reshape(1, -1).astype(np.float32)

    def infer_action(self, obs: np.ndarray, obs_hist: np.ndarray) -> np.ndarray:
        if self.zero_policy or self.sess is None:
            act = np.zeros((NUM_ACTIONS,), dtype=np.float32)
        else:
            feed = {self.obs_name: obs.reshape(1, -1).astype(np.float32)}
            if self.hist_name is not None:
                feed[self.hist_name] = obs_hist
            raw = np.asarray(self.sess.run(None, feed)[0], dtype=np.float32).reshape(-1)
            act = np.clip(raw, -CLIP_ACTIONS, CLIP_ACTIONS).astype(np.float32)
        self.last_actions[:] = act
        return act

    def step_substeps(self, actions: np.ndarray, torque_enabled: bool) -> np.ndarray:
        pos_ref = actions * POS_ACTION_SCALE
        vel_ref = actions * VEL_ACTION_SCALE
        last_tau = np.zeros((NUM_ACTIONS,), dtype=np.float32)

        for _ in range(self.substeps):
            self.d.ctrl[:] = 0.0
            if torque_enabled:
                q = (
                    np.array(
                        [self.d.qpos[adr] for adr in self.joint_qpos_adr],
                        dtype=np.float32,
                    )
                    * self.joint_signs
                )
                qd = (
                    np.array(
                        [self.d.qvel[adr] for adr in self.joint_dof_adr],
                        dtype=np.float32,
                    )
                    * self.joint_signs
                )

                raw_leg = [
                    LEG_KP * (pos_ref[idx] + self.nominal_motor[idx] - q[idx])
                    - LEG_KD * qd[idx]
                    for idx in (0, 1, 3, 4)
                ]
                leg_vel = [float(qd[idx]) for idx in (0, 1, 3, 4)]
                leg_tau = self.limiter.apply(raw_leg, leg_vel, self.sim_dt)

                tau = np.zeros((NUM_ACTIONS,), dtype=np.float32)
                tau[0], tau[1], tau[3], tau[4] = leg_tau
                for idx in (2, 5):
                    tw = float(WHEEL_KV * (vel_ref[idx] - qd[idx]))
                    tw = float(np.clip(tw, -WHEEL_TORQUE_LIMIT, WHEEL_TORQUE_LIMIT))
                    if abs(qd[idx]) > WHEEL_SPEED_LIMIT and tw * qd[idx] > 0.0:
                        tw = 0.0
                    tau[idx] = tw

                for aid, val, sgn in zip(self.actuator_ids, tau, self.joint_signs):
                    self.d.ctrl[aid] = float(val * sgn)
                last_tau = tau

            mujoco.mj_step(self.m, self.d)
        return last_tau


def main() -> None:
    parser = argparse.ArgumentParser("Climber closed-chain MuJoCo sim2sim")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--zero-policy", action="store_true", help="Run zero-action PD standing hold")
    parser.add_argument("--no-peak-burst", action="store_true", help="Clamp legs strictly to 20 Nm rated")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=500, help="Policy steps in headless mode")
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT)
    args = parser.parse_args()

    if not args.zero_policy and args.onnx is None:
        raise SystemExit("Provide --onnx <path> or --zero-policy")

    cmd_state = CommandState(
        cmd_vx=args.vx,
        cmd_yaw=args.yaw,
        cmd_height=float(np.clip(args.height, HEIGHT_MIN, HEIGHT_MAX)),
    )
    sim = ClimberClosedSim2Sim(
        xml_path=args.xml,
        onnx_path=args.onnx,
        zero_policy=args.zero_policy,
        enable_peak_burst=not args.no_peak_burst,
    )

    if args.headless:
        for step_idx in range(args.steps):
            ang_vel, proj_g, q, qd = sim.read_state()
            obs = sim.build_obs(ang_vel, proj_g, q, qd, cmd_state)
            obs_hist = sim.update_history(obs)
            act = sim.infer_action(obs, obs_hist)
            tau = sim.step_substeps(act, cmd_state.torque_enabled)
            if step_idx % 50 == 0:
                bz = float(sim.d.xpos[sim.base_bid][2])
                print(
                    f"[{step_idx:04d}] t={sim.d.time:5.2f}s z={bz:.4f}m "
                    f"grav={np.round(proj_g, 3).tolist()} max_tau={np.max(np.abs(tau)):.2f}Nm"
                )
        return

    import mujoco.viewer

    print("=== Climber Closed-Chain Sim2Sim ===")
    print("w/s: forward/backward | a/d: turn | x/c: height | e: stop | b: torque | q/ESC: quit")
    cmd_state.start_keyboard()
    try:
        with mujoco.viewer.launch_passive(sim.m, sim.d) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.distance = 1.6
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            while viewer.is_running() and cmd_state.running:
                t0 = time.perf_counter()
                ang_vel, proj_g, q, qd = sim.read_state()
                obs = sim.build_obs(ang_vel, proj_g, q, qd, cmd_state)
                obs_hist = sim.update_history(obs)
                act = sim.infer_action(obs, obs_hist)
                sim.step_substeps(act, cmd_state.torque_enabled)

                viewer.cam.lookat[:] = sim.d.xpos[sim.base_bid]
                viewer.cam.lookat[2] += 0.05
                viewer.sync()

                elapsed = time.perf_counter() - t0
                if elapsed < sim.policy_dt:
                    time.sleep(sim.policy_dt - elapsed)
    finally:
        cmd_state.stop_keyboard()


if __name__ == "__main__":
    main()
