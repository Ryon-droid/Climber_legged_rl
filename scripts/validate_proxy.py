#!/usr/bin/env python3
"""Fixed-base validation of the 2R proxy against the closed CAD model.

Both models get the same PD targets on the two coaxial hip motors.  The closed
model keeps its four-bar closures and its 450 N gas spring; the proxy keeps the
serial chain base -> link1(q1) -> link2(q2=f(diff)) -> wheel and receives the
same generalized forces written in (q1, q2) coordinates:

    q4       = q1 - diff(q2)
    Q_hip    = tau1 + tau4
    Q_knee   = tau_spring(q2) - tau4 / f'(diff)

which is the exact virtual-work transform of the two coaxial motors and the
spring onto the proxy coordinates.  The base is held fixed and all contacts are
disabled so the comparison isolates the mechanism, not balance.

Pass gate: RMS and max wheel-centre error <= 1 cm over the test trajectory.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLOSED = ROOT / "assets/climber/climber_closed.xml"
DEFAULT_PROXY = ROOT / "assets/climber/climber_proxy.urdf"
DEFAULT_MAP = ROOT / "outputs/proxy/closure_map.json"
DEFAULT_OUT = ROOT / "outputs/proxy/proxy_validation.json"

LEG_JOINTS = [
    "left_link1_joint", "left_link_rear_1_joint",
    "right_link1_joint", "right_rear_link1_joint",
]
WHEEL_JOINTS = ["left_link 3_joint", "right_link 3_joint"]
PROXY_JOINTS = [
    "left_link1_joint", "left_link2_joint",
    "right_link1_joint", "right_link2_joint",
]
SIDES = dict(
    left=dict(hip="left_link1_joint", rear="left_link_rear_1_joint",
              wheel_closed="left_link 3", wheel_proxy="left_link_3"),
    right=dict(hip="right_link1_joint", rear="right_rear_link1_joint",
               wheel_closed="right_link 3", wheel_proxy="right_link_3"),
)
KP, KD = 80.0, 2.0
LEG_TORQUE_LIMIT = 40.0
LEG_SPEED_LIMIT = 15.0
WHEEL_KV = 0.5
WHEEL_TORQUE_LIMIT = 4.9
WHEEL_SPEED_LIMIT = 45.0
SPRING_FORCE_N = 450.0


def poly_eval(x, coef, powers):
    return sum(c * np.power(x, p) for c, p in zip(coef, powers))


def poly_derivative(x, coef, powers, scale):
    return sum(c * p * np.power(x, p - 1) for c, p in zip(coef, powers) if p > 0) / scale


class ClosureMap:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.data = data["sides"]["left"]  # both sides are mirror-identical
        self.q1_nominal, self.q4_nominal = data["nominal_q1_q4"]["left"]

    def q2(self, diff):
        item = self.data["map_1d"]
        x = (diff - item["center"]) / item["scale"]
        return float(poly_eval(x, item["coef"], item["powers"]))

    def dq2_ddiff(self, diff):
        item = self.data["map_1d"]
        x = (diff - item["center"]) / item["scale"]
        return float(poly_derivative(x, item["coef"], item["powers"], item["scale"]))

    def diff(self, q2):
        item = self.data["inverse_map"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return float(poly_eval(x, item["coef"], item["powers"]))

    def ddiff_dq2(self, q2):
        item = self.data["inverse_map"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return float(poly_derivative(x, item["coef"], item["powers"], item["q2_scale"]))

    def spring_torque(self, q2):
        item = self.data["gas_spring"]["length_poly_q2"]
        x = (q2 - item["q2_center"]) / item["q2_scale"]
        return SPRING_FORCE_N * float(
            poly_derivative(x, item["coef"], item["powers"], item["q2_scale"])
        )


class GravityComp:
    """Q_comp(q1,q2) = C(q1,q2) @ g_base, fitted offline for the proxy."""

    def __init__(self, path: Path):
        self.payload = json.loads(path.read_text(encoding="utf-8"))
        self.hip = [np.array(axis["hip_coef"]) for axis in self.payload["axes"]]
        self.knee = [np.array(axis["knee_coef"]) for axis in self.payload["axes"]]

    def evaluate(self, q1, q2, g_base):
        item = self.payload
        x = (q1 - item["q1_center"]) / item["q1_scale"]
        y = (q2 - item["q2_center"]) / item["q2_scale"]
        basis = np.array([x ** i * y ** j for i, j in item["powers"]])
        hip = float(sum(np.dot(self.hip[k], basis) * g_base[k] for k in range(3)))
        knee = float(sum(np.dot(self.knee[k], basis) * g_base[k] for k in range(3)))
        return hip, knee


def clamp_motor(torque, speed, limit, speed_limit):
    torque = float(np.clip(torque, -limit, limit))
    if abs(speed) > speed_limit and torque * speed > 0.0:
        return 0.0
    return torque


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", type=Path, default=DEFAULT_CLOSED)
    parser.add_argument("--proxy", type=Path, default=DEFAULT_PROXY)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--hip-amplitude", type=float, default=0.08)
    parser.add_argument("--diff-amplitude", type=float, default=0.12)
    parser.add_argument("--hip-frequency", type=float, default=0.25)
    parser.add_argument("--diff-frequency", type=float, default=0.40)
    parser.add_argument("--spring-scale", type=float, default=1.0,
                        help="scale both the closed gas actuators and the proxy spring torque")
    parser.add_argument("--gravity-comp", type=Path,
                        default=ROOT / "outputs/proxy/proxy_gravity_comp.json")
    args = parser.parse_args()

    closure = ClosureMap(args.map)
    gravity_comp = (
        GravityComp(args.gravity_comp) if args.gravity_comp.is_file() else None
    )
    closed = mujoco.MjModel.from_xml_path(str(args.closed))
    closed.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    closed.actuator_biasprm[6:8, 0] = SPRING_FORCE_N * args.spring_scale
    data = mujoco.MjData(closed)
    mujoco.mj_resetDataKeyframe(closed, data, 0)
    data.qvel[:] = 0.0
    mujoco.mj_forward(closed, data)

    proxy = mujoco.MjModel.from_xml_path(str(args.proxy))
    proxy.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    # Project the closed-chain motor armature/damping onto (q1, q2).  The rear
    # motor armature 0.002 reflects as 0.002/f'^2 on the knee; the diagonal
    # approximation leaves the small q1-q2 cross term out.
    for side in ("left", "right"):
        hip = int(proxy.joint(f"{side}_link1_joint").dofadr[0])
        knee = int(proxy.joint(f"{side}_link2_joint").dofadr[0])
        wheel = int(proxy.joint(f"{side}_link_3_joint").dofadr[0])
        proxy.dof_armature[[hip, knee, wheel]] = [0.004, 0.0062, 0.002]
        proxy.dof_damping[[hip, knee, wheel]] = [0.10, 0.20, 0.05]
    pdata = mujoco.MjData(proxy)
    base_rotation = data.xmat[closed.body("base").id].reshape(3, 3)
    base_position = data.xpos[closed.body("base").id].copy()
    # The proxy world is the CAD base frame; rotate gravity into that frame.
    proxy.opt.gravity[:] = base_rotation.T @ np.array([0.0, 0.0, -9.81])

    def cq(name):
        return int(closed.joint(name).qposadr[0])

    def cv(name):
        return int(closed.joint(name).dofadr[0])

    def pq(name):
        return int(proxy.joint(name).qposadr[0])

    def pv(name):
        return int(proxy.joint(name).dofadr[0])

    diff_nominal = closure.q1_nominal - closure.q4_nominal
    q2_nominal = closure.q2(diff_nominal)
    for side, spec in SIDES.items():
        pdata.qpos[pq(spec["hip"])] = closure.q1_nominal
        pdata.qpos[pq(spec["hip"].replace("link1", "link2"))] = q2_nominal
    mujoco.mj_forward(proxy, pdata)

    dt = closed.opt.timestep
    substeps = max(int(round(1.0 / (args.control_hz * dt))), 1)
    steps = int(round(args.seconds * args.control_hz))
    wheel_index = {side: closed.body(spec["wheel_closed"]).id for side, spec in SIDES.items()}
    proxy_wheel = {side: proxy.body(spec["wheel_proxy"]).id for side, spec in SIDES.items()}
    hip_index = {side: closed.body(spec["hip"].replace("_joint", "")).id for side, spec in SIDES.items()}
    proxy_hip = {side: proxy.body(spec["hip"].replace("_joint", "")).id for side, spec in SIDES.items()}

    errors = {side: [] for side in SIDES}
    length_errors = {side: [] for side in SIDES}
    joint_errors = {side: [] for side in SIDES}
    targets = []
    for step in range(steps):
        t = step / args.control_hz
        delta_common = args.hip_amplitude * np.sin(2 * np.pi * args.hip_frequency * t)
        delta_diff = args.diff_amplitude * np.sin(2 * np.pi * args.diff_frequency * t)
        q1_target = closure.q1_nominal + delta_common + 0.5 * delta_diff
        q4_target = closure.q4_nominal + delta_common - 0.5 * delta_diff
        targets.append((t, q1_target, q4_target))

        # ---- closed CAD model: four-bar closes q2, spring 450 N on the slide
        for _ in range(substeps):
            torques = []
            for side in ("left", "right"):
                spec = SIDES[side]
                q1 = data.qpos[cq(spec["hip"])]
                q4 = data.qpos[cq(spec["rear"])]
                v1 = data.qvel[cv(spec["hip"])]
                v4 = data.qvel[cv(spec["rear"])]
                torques.append(clamp_motor(KP * (q1_target - q1) - KD * v1, v1,
                                           LEG_TORQUE_LIMIT, LEG_SPEED_LIMIT))
                torques.append(clamp_motor(KP * (q4_target - q4) - KD * v4, v4,
                                           LEG_TORQUE_LIMIT, LEG_SPEED_LIMIT))
            wheel_torques = []
            for name in WHEEL_JOINTS:
                speed = data.qvel[cv(name)]
                wheel_torques.append(clamp_motor(WHEEL_KV * (0.0 - speed), speed,
                                                 WHEEL_TORQUE_LIMIT, WHEEL_SPEED_LIMIT))
            # Motor order: four leg motors, two wheels, then the built-in gas
            # spring actuators (constant 450 N, ctrl ignored because gain is 0).
            data.ctrl[:] = np.array(torques + wheel_torques + [0.0, 0.0])
            mujoco.mj_step(closed, data)
            data.qpos[:7] = closed.key_qpos[0][:7]
            data.qvel[:6] = 0.0

        # ---- proxy: reconstruct q4/qd4 and apply the transformed forces
        for _ in range(substeps):
            pdata.qfrc_applied[:] = 0.0
            for side in ("left", "right"):
                spec = SIDES[side]
                q1 = pdata.qpos[pq(spec["hip"])]
                q2 = pdata.qpos[pq(spec["hip"].replace("link1", "link2"))]
                v1 = pdata.qvel[pv(spec["hip"])]
                v2 = pdata.qvel[pv(spec["hip"].replace("link1", "link2"))]
                diff_now = closure.diff(q2)
                q4 = q1 - diff_now
                v4 = v1 - closure.ddiff_dq2(q2) * v2
                tau1 = clamp_motor(KP * (q1_target - q1) - KD * v1, v1,
                                   LEG_TORQUE_LIMIT, LEG_SPEED_LIMIT)
                tau4 = clamp_motor(KP * (q4_target - q4) - KD * v4, v4,
                                   LEG_TORQUE_LIMIT, LEG_SPEED_LIMIT)
                slope = closure.dq2_ddiff(diff_now)
                comp_hip, comp_knee = (
                    gravity_comp.evaluate(q1, q2, proxy.opt.gravity)
                    if gravity_comp is not None else (0.0, 0.0)
                )
                hip_force = tau1 + tau4 + comp_hip
                knee_force = (
                    args.spring_scale * closure.spring_torque(q2) - tau4 / slope + comp_knee
                )
                pdata.qfrc_applied[pv(spec["hip"])] = hip_force
                pdata.qfrc_applied[pv(spec["hip"].replace("link1", "link2"))] = knee_force
                wheel = pdata.qvel[pv(spec["hip"].replace("link1", "link_3"))]
                pdata.qfrc_applied[pv(spec["hip"].replace("link1", "link_3"))] = clamp_motor(
                    WHEEL_KV * (0.0 - wheel), wheel, WHEEL_TORQUE_LIMIT, WHEEL_SPEED_LIMIT)
            mujoco.mj_step(proxy, pdata)

        for side in SIDES:
            spec = SIDES[side]
            closed_wheel = base_rotation.T @ (
                data.xpos[wheel_index[side]] - base_position)
            proxy_wheel_pos = pdata.xpos[proxy_wheel[side]]
            errors[side].append(float(np.linalg.norm(closed_wheel - proxy_wheel_pos)))
            closed_hip = base_rotation.T @ (
                data.xpos[hip_index[side]] - base_position)
            proxy_hip_pos = pdata.xpos[proxy_hip[side]]
            closed_length = np.linalg.norm(closed_wheel - closed_hip)
            proxy_length = np.linalg.norm(proxy_wheel_pos - proxy_hip_pos)
            length_errors[side].append(float(abs(closed_length - proxy_length)))
            q2_closed = data.qpos[cq(spec["hip"].replace("link1", "link2"))]
            q2_proxy = pdata.qpos[pq(spec["hip"].replace("link1", "link2"))]
            joint_errors[side].append(float(abs(q2_closed - q2_proxy)))

    def stats(values):
        array = np.asarray(values)
        return dict(rms=float(np.sqrt(np.mean(array ** 2))), max=float(np.max(np.abs(array))))

    settle = max(int(0.2 * steps), 1)
    settled = {side: stats(errors[side][-settle:]) for side in SIDES}
    for side in SIDES:
        spec = SIDES[side]
        q2_closed = data.qpos[cq(spec["hip"].replace("link1", "link2"))]
        q2_proxy = pdata.qpos[pq(spec["hip"].replace("link1", "link2"))]
        print(
            f"{side}: final closed q1 {data.qpos[cq(spec['hip'])]:+.4f} "
            f"q4 {data.qpos[cq(spec['rear'])]:+.4f} q2 {q2_closed:+.4f}; "
            f"proxy q1 {pdata.qpos[pq(spec['hip'])]:+.4f} q2 {q2_proxy:+.4f} "
            f"diff {closure.diff(q2_proxy):+.4f}",
            flush=True,
        )

    report = dict(
        simulation_only=True,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        closed_model=str(args.closed),
        proxy_model=str(args.proxy),
        map=str(args.map),
        seconds=args.seconds,
        control_hz=args.control_hz,
        fixed_base=True,
        contacts_disabled=True,
        base_frame="CAD base frame",
        gravity_compensation=str(args.gravity_comp) if gravity_comp is not None else None,
        proxy_armature=dict(hip=0.004, knee=0.0062, wheel=0.002),
        proxy_damping=dict(hip=0.10, knee=0.20, wheel=0.05),
        gas_spring_scale=args.spring_scale,
        targets=dict(
            hip_amplitude_rad=args.hip_amplitude,
            diff_amplitude_rad=args.diff_amplitude,
            hip_frequency_hz=args.hip_frequency,
            diff_frequency_hz=args.diff_frequency,
        ),
        metrics={
            side: dict(
                wheel_center_error_m=stats(errors[side]),
                leg_length_error_m=stats(length_errors[side]),
                knee_angle_error_rad=stats(joint_errors[side]),
            )
            for side in SIDES
        },
        max_wheel_center_error_m=float(max(max(errors[side]) for side in SIDES)),
        max_leg_length_error_m=float(max(max(length_errors[side]) for side in SIDES)),
        settled_wheel_center_error_m=settled,
        final_wheel_center_error_m={side: float(errors[side][-1]) for side in SIDES},
    )
    report["pass"] = report["max_wheel_center_error_m"] <= 0.01
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
