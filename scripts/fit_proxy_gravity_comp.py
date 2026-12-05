#!/usr/bin/env python3
"""Fit the gravity-generalized-force mismatch between proxy and closed chain.

Merging the passive rear four-bar and gas-spring bodies into link1/link2 keeps
the total mass but changes the gravity torque that each DOF sees.  For the
fixed-base validation the closed leg is gravity-balanced at the standing pose
while the proxy is not, which produces a centimetre-scale static offset.

For a linear gravity model the generalized gravity force is linear in the
gravity vector, so the mismatch is a 2x3 matrix function of (q1, q2):

    Q_comp(q1, q2) = Q_closed(q1, q2) - Q_proxy(q1, q2)
                   = C(q1, q2) @ g_base

This script samples that mismatch for the three unit gravity directions,
fits every component as a 2-D polynomial and writes the coefficients so the
proxy environment can add Q_comp as a feed-forward torque.

Input : assets/climber/climber_closed.xml, climber_proxy.urdf,
        outputs/proxy/closure_map.json
Output: outputs/proxy/proxy_gravity_comp.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
CLOSED = ROOT / "assets/climber/climber_closed.xml"
PROXY = ROOT / "assets/climber/climber_proxy.urdf"
MAP = ROOT / "outputs/proxy/closure_map.json"
OUT = ROOT / "outputs/proxy/proxy_gravity_comp.json"

SIDE = dict(
    hip="left_link1_joint",
    rear="left_link_rear_1_joint",
    knee="left_link2_joint",
    passive=[
        "left_link2_joint", "base_linkother2_joint", "left_link_rear3_joint",
        "left_link_rear4_joint", "base_linkother_joint", "left_gas_pin_joint",
        "left_gas_slide_joint", "left_link_reear2_joint",
    ],
    closures=["closure_001", "closure_003", "closure_008"],
)
LEG_BODIES = [
    "left_link1", "left_link2", "left_link 3", "left_link_rear3",
    "left_link_rear4", "base_linkother", "base_linkother2",
    "left_link_rear_1", "left_link_reear2", "left_gas_cylinder", "left_gas_rod",
]


def poly_terms(x, y, degree):
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    columns = [np.power(x, i) * np.power(y, j) for i, j in powers]
    return np.stack(columns, axis=-1), powers


def fit_poly(x, y, z, degree):
    a, powers = poly_terms(x, y, degree)
    coef, *_ = np.linalg.lstsq(a, z, rcond=None)
    residual = a @ coef - z
    return coef, powers, residual


class LegSolver:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(CLOSED))
        self.data = mujoco.MjData(self.model)
        self.key = self.model.key_qpos[0].copy()
        self.guess = np.array([self.key[self.qadr(name)] for name in SIDE["passive"]])
        self.body_ids = [self.model.body(name).id for name in LEG_BODIES]
        self.masses = self.model.body_mass[self.body_ids]

    def qadr(self, name):
        return int(self.model.joint(name).qposadr[0])

    def residual(self, values, q1, q4):
        qpos = self.key.copy()
        qpos[self.qadr(SIDE["hip"])] = q1
        qpos[self.qadr(SIDE["rear"])] = q4
        for name, value in zip(SIDE["passive"], values):
            qpos[self.qadr(name)] = value
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return np.concatenate([
            self.data.site_xpos[self.model.eq_obj1id[self.model.equality(name).id]]
            - self.data.site_xpos[self.model.eq_obj2id[self.model.equality(name).id]]
            for name in SIDE["closures"]
        ])

    def solve(self, q1, q2, inverse):
        q4 = q1 - inverse(q2)
        result = least_squares(self.residual, self.guess, args=(q1, q4),
                               xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=300)
        if np.linalg.norm(result.fun) < 1e-7:
            self.guess = result.x
        qpos = self.key.copy()
        qpos[self.qadr(SIDE["hip"])] = q1
        qpos[self.qadr(SIDE["rear"])] = q4
        for name, value in zip(SIDE["passive"], result.x):
            qpos[self.qadr(name)] = value
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.xipos[self.body_ids].copy(), float(np.linalg.norm(result.fun))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--q1-range", type=float, nargs=2, default=(-0.50, 0.10))
    parser.add_argument("--q2-range", type=float, nargs=2, default=(-0.55, 0.05))
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    map_data = json.loads(MAP.read_text(encoding="utf-8"))["sides"]["left"]
    inverse_item = map_data["inverse_map"]

    def inverse(q2):
        x = (q2 - inverse_item["q2_center"]) / inverse_item["q2_scale"]
        return sum(c * x ** p for c, p in zip(inverse_item["coef"], inverse_item["powers"]))

    legs = LegSolver()
    proxy = mujoco.MjModel.from_xml_path(str(PROXY))
    proxy.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    pdata = mujoco.MjData(proxy)
    hip_dof = int(proxy.joint(SIDE["hip"]).dofadr[0])
    knee_dof = int(proxy.joint(SIDE["knee"]).dofadr[0])

    q1_values = np.arange(args.q1_range[0], args.q1_range[1] + 1e-9, args.step)
    q2_values = np.arange(args.q2_range[0], args.q2_range[1] + 1e-9, args.step)
    gravity_basis = np.eye(3)
    samples = {k: [] for k in range(3)}
    closure_max = 0.0
    for q1 in q1_values:
        for q2 in q2_values:
            plus = legs.solve(q1 + args.eps, q2, inverse)
            minus = legs.solve(q1 - args.eps, q2, inverse)
            knee_plus = legs.solve(q1, q2 + args.eps, inverse)
            knee_minus = legs.solve(q1, q2 - args.eps, inverse)
            closure_max = max(closure_max, plus[1], minus[1], knee_plus[1], knee_minus[1])
            for k in range(3):
                g = gravity_basis[k]
                qg1 = -np.sum(legs.masses * ((plus[0] - minus[0]) @ g)) / (2 * args.eps)
                qg2 = -np.sum(legs.masses * ((knee_plus[0] - knee_minus[0]) @ g)) / (2 * args.eps)
                pdata.qpos[:] = 0
                pdata.qpos[int(proxy.joint(SIDE["hip"]).qposadr[0])] = q1
                pdata.qpos[int(proxy.joint(SIDE["knee"]).qposadr[0])] = q2
                proxy.opt.gravity[:] = g
                mujoco.mj_forward(proxy, pdata)
                # qfrc_bias = -Q_gravity, so Q_closed - Q_proxy = qg + bias.
                samples[k].append((q1, q2, qg1 + pdata.qfrc_bias[hip_dof],
                                   qg2 + pdata.qfrc_bias[knee_dof]))

    centers = [0.5 * (args.q1_range[0] + args.q1_range[1]),
               0.5 * (args.q2_range[0] + args.q2_range[1])]
    scales = [0.5 * (args.q1_range[1] - args.q1_range[0]),
              0.5 * (args.q2_range[1] - args.q2_range[0])]
    fits = []
    for k in range(3):
        rows = np.array(samples[k])
        x = (rows[:, 0] - centers[0]) / scales[0]
        y = (rows[:, 1] - centers[1]) / scales[1]
        hip_coef, powers, hip_res = fit_poly(x, y, rows[:, 2], args.degree)
        knee_coef, _, knee_res = fit_poly(x, y, rows[:, 3], args.degree)
        fits.append(dict(
            gravity_axis=k,
            hip_coef=[float(c) for c in hip_coef],
            knee_coef=[float(c) for c in knee_coef],
            hip_residual_Nm=dict(rms=float(np.sqrt(np.mean(hip_res ** 2))),
                                 max=float(np.max(np.abs(hip_res)))),
            knee_residual_Nm=dict(rms=float(np.sqrt(np.mean(knee_res ** 2))),
                                  max=float(np.max(np.abs(knee_res)))),
        ))
        print(f"axis {k}: hip max {fits[-1]['hip_residual_Nm']['max']:.3f} Nm, "
              f"knee max {fits[-1]['knee_residual_Nm']['max']:.3f} Nm")

    payload = dict(
        simulation_only=True,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        description="Q_comp = C(q1,q2) @ g_base = Q_closed - Q_proxy (add to proxy torques)",
        q1_center=centers[0], q1_scale=scales[0],
        q2_center=centers[1], q2_scale=scales[1],
        degree=args.degree,
        powers=powers,
        closure_residual_max_m=float(closure_max),
        axes=fits,
        note="Add (hip_comp, knee_comp) to the proxy joint torques; g_base is the "
             "world gravity rotated into the CAD base frame.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
