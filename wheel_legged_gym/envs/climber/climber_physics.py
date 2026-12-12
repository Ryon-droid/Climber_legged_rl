"""Climber closed-chain proxy math, kinematics, gravity comp, and thermal limiter.

Provides:
- Pure-Python/scalar implementations for unit tests, tooling, and MuJoCo sim2sim.
- GPU-vectorized PyTorch implementations (ClosureMapTorch, GravityCompTorch,
  ClimberLegKinematicsTorch, ThermalPeakTorqueLimiterTorch) for Isaac Gym.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Tuple

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-Python tests without torch
    torch = None  # type: ignore[assignment]


SPRING_REFERENCE_N = 450.0
Q2_MAP_RANGE: Tuple[float, float] = (-0.8, 0.17)
MIN_CLOSURE_SLOPE = 0.1

# Canonical policy DOF order (matches real coaxial motors + wheels):
#   0: left_front (q1_L), 1: left_rear_chain (q4_L), 2: left_wheel,
#   3: right_front (q1_R), 4: right_rear_chain (q4_R), 5: right_wheel.
POLICY_JOINT_ORDER = (
    "left_link1_joint",
    "left_link_rear_1_joint",
    "left_link_3_joint",
    "right_link1_joint",
    "right_rear_link1_joint",
    "right_link_3_joint",
)

URDF_2R_JOINT_NAMES = (
    "left_link1_joint",
    "left_link2_joint",
    "left_link_3_joint",
    "right_link1_joint",
    "right_link2_joint",
    "right_link_3_joint",
)

# Note the space in MuJoCo closed-chain wheel joint names.
MUJOCO_CLOSED_JOINT_NAMES = (
    "left_link1_joint",
    "left_link_rear_1_joint",
    "left_link 3_joint",
    "right_link1_joint",
    "right_rear_link1_joint",
    "right_link 3_joint",
)

MUJOCO_CLOSED_ACTUATOR_MAP = (
    ("left_link1_joint", "motor_0"),
    ("left_link_rear_1_joint", "motor_1"),
    ("left_link 3_joint", "motor_4"),
    ("right_link1_joint", "motor_2"),
    ("right_rear_link1_joint", "motor_3"),
    ("right_link 3_joint", "motor_5"),
)

# Unified URDF aligns both wheels to +Y (forward roll = +dq); in climber_closed.xml
# right_link 3_joint spins around -Y, so policy <-> closed MJCF multiplies index 5 by -1.
MUJOCO_CLOSED_JOINT_SIGNS = (1.0, 1.0, 1.0, 1.0, 1.0, -1.0)

# Nominal standing joint angles (from closure_map.json)
Q1_NOMINAL = -0.25621800057774
Q4_NOMINAL = -0.656712054312427
Q2_NOMINAL = -0.196419055234899

NOMINAL_MOTOR_ANGLES = (
    Q1_NOMINAL,
    Q4_NOMINAL,
    0.0,
    Q1_NOMINAL,
    Q4_NOMINAL,
    0.0,
)

NOMINAL_URDF_2R_ANGLES = (
    Q1_NOMINAL,
    Q2_NOMINAL,
    0.0,
    Q1_NOMINAL,
    Q2_NOMINAL,
    0.0,
)

# Planar leg geometry in hip joint frame (from climber_proxy.urdf)
LEG_P12 = (0.13155133, -0.16368948)
LEG_P23 = (-0.051225064, 0.24469571)
# Hip0 frame local X and Y axes projected onto chassis (X_fwd, Z_up) plane:
HIP0_UX_XZ = (-0.3792616, -0.9252895)
HIP0_UY_XZ = (0.9252895, -0.3792616)


def _compute_r_cad_from_chassis() -> Tuple[Tuple[float, float, float], ...]:
    fwd = [-0.3792616, 0.0, -0.9252895]
    fn = math.sqrt(sum(v * v for v in fwd))
    fwd = [v / fn for v in fwd]
    left_raw = [0.0, -1.0, 0.0]
    proj = sum(a * b for a, b in zip(left_raw, fwd))
    left = [left_raw[i] - proj * fwd[i] for i in range(3)]
    ln = math.sqrt(sum(v * v for v in left))
    left = [v / ln for v in left]
    up = [
        fwd[1] * left[2] - fwd[2] * left[1],
        fwd[2] * left[0] - fwd[0] * left[2],
        fwd[0] * left[1] - fwd[1] * left[0],
    ]
    un = math.sqrt(sum(v * v for v in up))
    up = [v / un for v in up]
    return (
        (fwd[0], left[0], up[0]),
        (fwd[1], left[1], up[1]),
        (fwd[2], left[2], up[2]),
    )


# Columns are chassis axes (+X fwd, +Y left, +Z up) expressed in CAD base frame.
R_CAD_FROM_CHASSIS = _compute_r_cad_from_chassis()
R_CHASSIS_FROM_CAD = tuple(
    tuple(R_CAD_FROM_CHASSIS[j][i] for j in range(3)) for i in range(3)
)


def _poly_eval_scalar(x: float, coefs: list[float], powers: list[int]) -> float:
    return float(sum(c * (x**p) for c, p in zip(coefs, powers)))


def _poly_deriv_scalar(
    x: float, coefs: list[float], powers: list[int], scale: float
) -> float:
    return (
        float(sum(c * p * (x ** (p - 1)) for c, p in zip(coefs, powers) if p > 0))
        / scale
    )


class ClosureMapData:
    """Pure-Python reader and evaluator for Climber's fitted closure_map.json."""

    def __init__(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        side = payload["sides"]["left"]
        self.q1_nominal, self.q4_nominal = payload["nominal_q1_q4"]["left"]

        m1 = side["map_1d"]
        self.map_center = float(m1["center"])
        self.map_scale = float(m1["scale"])
        self.map_powers = [int(p) for p in m1["powers"]]
        self.map_coef = [float(c) for c in m1["coef"]]

        inv = side["inverse_map"]
        self.inv_center = float(inv["q2_center"])
        self.inv_scale = float(inv["q2_scale"])
        self.inv_powers = [int(p) for p in inv["powers"]]
        self.inv_coef = [float(c) for c in inv["coef"]]

        gs = side["gas_spring"]["length_poly_q2"]
        self.gs_center = float(gs["q2_center"])
        self.gs_scale = float(gs["q2_scale"])
        self.gs_powers = [int(p) for p in gs["powers"]]
        self.gs_coef = [float(c) for c in gs["coef"]]

        self.q2_nominal = self.q2(self.q1_nominal - self.q4_nominal)

    def q2(self, diff: float) -> float:
        x = (diff - self.map_center) / self.map_scale
        return _poly_eval_scalar(x, self.map_coef, self.map_powers)

    def dq2_ddiff(self, diff: float) -> float:
        x = (diff - self.map_center) / self.map_scale
        return _poly_deriv_scalar(x, self.map_coef, self.map_powers, self.map_scale)

    def diff(self, q2: float) -> float:
        x = (q2 - self.inv_center) / self.inv_scale
        return _poly_eval_scalar(x, self.inv_coef, self.inv_powers)

    def ddiff_dq2(self, q2: float) -> float:
        x = (q2 - self.inv_center) / self.inv_scale
        return _poly_deriv_scalar(x, self.inv_coef, self.inv_powers, self.inv_scale)

    def spring_torque(self, q2: float, spring_force_n: float = SPRING_REFERENCE_N) -> float:
        x = (q2 - self.gs_center) / self.gs_scale
        return spring_force_n * _poly_deriv_scalar(
            x, self.gs_coef, self.gs_powers, self.gs_scale
        )


class GravityCompData:
    """Pure-Python reader and evaluator for proxy_gravity_comp.json."""

    def __init__(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.q1_center = float(payload["q1_center"])
        self.q1_scale = float(payload["q1_scale"])
        self.q2_center = float(payload["q2_center"])
        self.q2_scale = float(payload["q2_scale"])
        self.powers = [(int(i), int(j)) for i, j in payload["powers"]]
        self.hip_coef = [
            [float(v) for v in axis["hip_coef"]] for axis in payload["axes"]
        ]
        self.knee_coef = [
            [float(v) for v in axis["knee_coef"]] for axis in payload["axes"]
        ]

    def evaluate(
        self, q1: float, q2: float, g_cad: Tuple[float, float, float] | list[float]
    ) -> Tuple[float, float]:
        x = (q1 - self.q1_center) / self.q1_scale
        y = (q2 - self.q2_center) / self.q2_scale
        basis = [(x**i) * (y**j) for i, j in self.powers]
        hip = 0.0
        knee = 0.0
        for k in range(3):
            gk = float(g_cad[k])
            hip += sum(c * b for c, b in zip(self.hip_coef[k], basis)) * gk
            knee += sum(c * b for c, b in zip(self.knee_coef[k], basis)) * gk
        return hip, knee


def leg_kinematics_scalar(q1: float, q2: float) -> Tuple[float, float]:
    """Compute (L0, theta0) in chassis XZ plane from proxy (q1, q2).

    theta0 = atan2(dx, -dz): 0 means wheel directly below hip, + means wheel forward.
    """
    c1, s1 = math.cos(q1), math.sin(q1)
    c12, s12 = math.cos(q1 + q2), math.sin(q1 + q2)

    hx = LEG_P12[0] * c1 - LEG_P12[1] * s1 + LEG_P23[0] * c12 - LEG_P23[1] * s12
    hy = LEG_P12[0] * s1 + LEG_P12[1] * c1 + LEG_P23[0] * s12 + LEG_P23[1] * c12

    dx = HIP0_UX_XZ[0] * hx + HIP0_UY_XZ[0] * hy
    dz = HIP0_UX_XZ[1] * hx + HIP0_UY_XZ[1] * hy
    l0 = math.hypot(dx, dz)
    theta0 = math.atan2(dx, -dz)
    return l0, theta0


class ThermalPeakTorqueLimiterScalar:
    """Stateful I^2*t thermal burst limiter for 8009P motors (scalar/list form)."""

    def __init__(
        self,
        num_joints: int = 4,
        rated_torque: float = 20.0,
        peak_torque: float = 40.0,
        peak_window_s: float = 0.6,
        cool_time_s: float = 2.4,
        speed_limit: float = 15.0,
        enable_peak_burst: bool = True,
        derate_margin: float = 0.15,
    ) -> None:
        self.num_joints = num_joints
        self.rated_torque = float(rated_torque)
        self.peak_torque = float(peak_torque)
        self.peak_window_s = float(peak_window_s)
        self.cool_time_s = float(cool_time_s)
        self.speed_limit = float(speed_limit)
        self.enable_peak_burst = bool(enable_peak_burst)
        self.derate_margin = float(derate_margin)
        self.heat = [0.0] * num_joints

    def reset(self) -> None:
        self.heat = [0.0] * self.num_joints

    def available_limit(self, idx: int) -> float:
        if not self.enable_peak_burst:
            return self.rated_torque
        frac = max(0.0, min(1.0, (1.0 - self.heat[idx]) / self.derate_margin))
        return self.rated_torque + (self.peak_torque - self.rated_torque) * frac

    def apply(
        self, torques: list[float], velocities: list[float], dt: float
    ) -> list[float]:
        out = [0.0] * self.num_joints
        span = max(self.peak_torque - self.rated_torque, 1e-6)
        for i in range(self.num_joints):
            lim = self.available_limit(i)
            tau = max(-lim, min(lim, float(torques[i])))
            vel = float(velocities[i])
            if abs(vel) > self.speed_limit and tau * vel > 0.0:
                tau = 0.0
            out[i] = tau

            excess = max(0.0, abs(tau) - self.rated_torque) / span
            heat_inc = (excess * excess) * (dt / max(self.peak_window_s, 1e-6))
            cool = max(0.0, 1.0 - (abs(tau) / self.rated_torque) ** 2) * (
                dt / max(self.cool_time_s, 1e-6)
            )
            self.heat[i] = max(0.0, min(1.0, self.heat[i] + heat_inc - cool))
        return out


# ==============================================================================
# PyTorch GPU-Vectorized Classes (for Isaac Gym)
# ==============================================================================
if torch is not None:

    class ClosureMapTorch:
        """GPU-vectorized polynomial evaluator for Climber closure_map.json."""

        def __init__(self, path: str | Path, device: str | torch.device) -> None:
            data = ClosureMapData(path)
            self.device = device
            self.q1_nominal = data.q1_nominal
            self.q4_nominal = data.q4_nominal
            self.q2_nominal = data.q2_nominal

            self.map_center = data.map_center
            self.map_scale = data.map_scale
            self.map_coef = torch.tensor(data.map_coef, dtype=torch.float32, device=device)
            self.map_powers = torch.tensor(data.map_powers, dtype=torch.float32, device=device)

            self.inv_center = data.inv_center
            self.inv_scale = data.inv_scale
            self.inv_coef = torch.tensor(data.inv_coef, dtype=torch.float32, device=device)
            self.inv_powers = torch.tensor(data.inv_powers, dtype=torch.float32, device=device)

            self.gs_center = data.gs_center
            self.gs_scale = data.gs_scale
            self.gs_coef = torch.tensor(data.gs_coef, dtype=torch.float32, device=device)
            self.gs_powers = torch.tensor(data.gs_powers, dtype=torch.float32, device=device)

        @staticmethod
        def _eval_poly(x: torch.Tensor, coef: torch.Tensor, powers: torch.Tensor) -> torch.Tensor:
            # x: (...) -> xp: (..., P)
            xp = x.unsqueeze(-1).pow(powers)
            return torch.sum(xp * coef, dim=-1)

        @staticmethod
        def _eval_deriv(
            x: torch.Tensor, coef: torch.Tensor, powers: torch.Tensor, scale: float
        ) -> torch.Tensor:
            mask = powers > 0
            p_pos = powers[mask]
            c_pos = coef[mask] * p_pos
            xp = x.unsqueeze(-1).pow(p_pos - 1.0)
            return torch.sum(xp * c_pos, dim=-1) / scale

        def q2(self, diff: torch.Tensor) -> torch.Tensor:
            x = (diff - self.map_center) / self.map_scale
            return self._eval_poly(x, self.map_coef, self.map_powers)

        def dq2_ddiff(self, diff: torch.Tensor) -> torch.Tensor:
            x = (diff - self.map_center) / self.map_scale
            slope = self._eval_deriv(x, self.map_coef, self.map_powers, self.map_scale)
            # Slope is negative across workspace (~ -0.57); guard against near-zero.
            sign = torch.where(slope >= 0.0, torch.ones_like(slope), -torch.ones_like(slope))
            return torch.where(slope.abs() < MIN_CLOSURE_SLOPE, sign * MIN_CLOSURE_SLOPE, slope)

        def diff(self, q2: torch.Tensor) -> torch.Tensor:
            q2c = torch.clamp(q2, Q2_MAP_RANGE[0], Q2_MAP_RANGE[1])
            x = (q2c - self.inv_center) / self.inv_scale
            return self._eval_poly(x, self.inv_coef, self.inv_powers)

        def ddiff_dq2(self, q2: torch.Tensor) -> torch.Tensor:
            q2c = torch.clamp(q2, Q2_MAP_RANGE[0], Q2_MAP_RANGE[1])
            x = (q2c - self.inv_center) / self.inv_scale
            return self._eval_deriv(x, self.inv_coef, self.inv_powers, self.inv_scale)

        def spring_torque(
            self, q2: torch.Tensor, spring_force_n: float | torch.Tensor = SPRING_REFERENCE_N
        ) -> torch.Tensor:
            q2c = torch.clamp(q2, Q2_MAP_RANGE[0], Q2_MAP_RANGE[1])
            x = (q2c - self.gs_center) / self.gs_scale
            d_len_dq2 = self._eval_deriv(x, self.gs_coef, self.gs_powers, self.gs_scale)
            return spring_force_n * d_len_dq2

    class GravityCompTorch:
        """GPU-vectorized gravity compensation evaluator Q_comp = C(q1, q2) @ g_cad."""

        def __init__(self, path: str | Path, device: str | torch.device) -> None:
            data = GravityCompData(path)
            self.device = device
            self.q1_center = data.q1_center
            self.q1_scale = data.q1_scale
            self.q2_center = data.q2_center
            self.q2_scale = data.q2_scale
            self.pow_i = torch.tensor(
                [p[0] for p in data.powers], dtype=torch.float32, device=device
            )
            self.pow_j = torch.tensor(
                [p[1] for p in data.powers], dtype=torch.float32, device=device
            )
            # Shape: (3, num_terms)
            self.hip_coef = torch.tensor(data.hip_coef, dtype=torch.float32, device=device)
            self.knee_coef = torch.tensor(data.knee_coef, dtype=torch.float32, device=device)
            self.r_cad_from_chassis = torch.tensor(
                R_CAD_FROM_CHASSIS, dtype=torch.float32, device=device
            )

        def chassis_gravity_to_cad(
            self, projected_gravity: torch.Tensor, g_mag: float = 9.81
        ) -> torch.Tensor:
            """Convert unit projected gravity in chassis frame to g_cad (m/s^2)."""
            g_chassis = projected_gravity * g_mag
            return torch.matmul(g_chassis, self.r_cad_from_chassis.t())

        def evaluate(
            self, q1: torch.Tensor, q2: torch.Tensor, g_cad: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Evaluate gravity compensation torques.

            Args:
                q1: (N, 2) hip angles [left, right]
                q2: (N, 2) knee angles [left, right]
                g_cad: (N, 3) gravity vector in CAD base frame (m/s^2)
            Returns:
                (comp_hip, comp_knee) each of shape (N, 2)
            """
            q2c = torch.clamp(q2, Q2_MAP_RANGE[0], Q2_MAP_RANGE[1])
            x = (q1 - self.q1_center) / self.q1_scale
            y = (q2c - self.q2_center) / self.q2_scale
            basis = x.unsqueeze(-1).pow(self.pow_i) * y.unsqueeze(-1).pow(self.pow_j)
            # basis: (N, 2, B), hip_coef: (3, B) -> term_axis: (N, 2, 3)
            hip_axes = torch.matmul(basis, self.hip_coef.t())
            knee_axes = torch.matmul(basis, self.knee_coef.t())
            comp_hip = torch.sum(hip_axes * g_cad.unsqueeze(1), dim=-1)
            comp_knee = torch.sum(knee_axes * g_cad.unsqueeze(1), dim=-1)
            return comp_hip, comp_knee

    def leg_kinematics_torch(
        q1: torch.Tensor, q2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized Climber leg FK returning (L0, theta0) of shape matching q1."""
        c1, s1 = torch.cos(q1), torch.sin(q1)
        c12, s12 = torch.cos(q1 + q2), torch.sin(q1 + q2)

        hx = LEG_P12[0] * c1 - LEG_P12[1] * s1 + LEG_P23[0] * c12 - LEG_P23[1] * s12
        hy = LEG_P12[0] * s1 + LEG_P12[1] * c1 + LEG_P23[0] * s12 + LEG_P23[1] * c12

        dx = HIP0_UX_XZ[0] * hx + HIP0_UY_XZ[0] * hy
        dz = HIP0_UX_XZ[1] * hx + HIP0_UY_XZ[1] * hy
        l0 = torch.sqrt(dx * dx + dz * dz)
        theta0 = torch.atan2(dx, -dz)
        return l0, theta0

    class ThermalPeakTorqueLimiterTorch:
        """GPU-vectorized I^2*t thermal peak torque limiter for 8009P leg motors."""

        def __init__(
            self,
            num_envs: int,
            num_leg_joints: int = 4,
            rated_torque: float = 20.0,
            peak_torque: float = 40.0,
            peak_window_s: float = 0.6,
            cool_time_s: float = 2.4,
            speed_limit: float = 15.0,
            enable_peak_burst: bool = True,
            derate_margin: float = 0.15,
            device: str | torch.device = "cpu",
        ) -> None:
            self.num_envs = num_envs
            self.num_leg_joints = num_leg_joints
            self.rated_torque = float(rated_torque)
            self.peak_torque = float(peak_torque)
            self.peak_window_s = float(peak_window_s)
            self.cool_time_s = float(cool_time_s)
            self.speed_limit = float(speed_limit)
            self.enable_peak_burst = bool(enable_peak_burst)
            self.derate_margin = float(derate_margin)
            self.device = device
            self.heat = torch.zeros(
                (num_envs, num_leg_joints), dtype=torch.float32, device=device
            )

        def reset(self, env_ids: torch.Tensor) -> None:
            if len(env_ids) > 0:
                self.heat[env_ids] = 0.0

        def apply(
            self, torques: torch.Tensor, velocities: torch.Tensor, dt: float
        ) -> torch.Tensor:
            if self.enable_peak_burst:
                frac = torch.clamp((1.0 - self.heat) / self.derate_margin, 0.0, 1.0)
                tau_avail = self.rated_torque + (
                    self.peak_torque - self.rated_torque
                ) * frac
            else:
                tau_avail = torch.full_like(torques, self.rated_torque)

            tau = torch.clamp(torques, -tau_avail, tau_avail)
            overspeed = (velocities.abs() > self.speed_limit) & (tau * velocities > 0.0)
            tau = torch.where(overspeed, torch.zeros_like(tau), tau)

            span = max(self.peak_torque - self.rated_torque, 1e-6)
            excess = torch.clamp(tau.abs() - self.rated_torque, min=0.0) / span
            heat_inc = (excess * excess) * (dt / max(self.peak_window_s, 1e-6))
            cool = torch.clamp(
                1.0 - (tau.abs() / self.rated_torque) ** 2, min=0.0
            ) * (dt / max(self.cool_time_s, 1e-6))
            self.heat = torch.clamp(self.heat + heat_inc - cool, 0.0, 1.0)
            return tau
