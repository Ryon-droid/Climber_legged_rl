#!/usr/bin/env python3
"""Fit the closed-chain knee map and gas-spring load of the Climber leg.

The CAD model keeps six closures per robot: closure_001/003/008 on the left
leg and closure_r_005/closure_t_006/closure_007 on the right.  Each leg keeps
two actuated hinges (hip link1, rear link_rear_1) and one wheel; every other
joint is passive and is determined by the three connect constraints.  This
script solves that kinematics on a (q1, q4) grid and fits

    q2 = f(q1, q4)          knee angle, one polynomial per side
    l  = h(q2)              gas-slide length (the spring hangs between link1
                            and link2, so the length depends on the knee only)

The spring acts with a constant 450 N along the slide axis, so its generalized
force is Q_q = 450 * dl/dq.  On the closure manifold dq2 = f_q1 dq1 + f_q4 dq4,
which turns the knee torque 450 * dl/dq2 into the equivalent loads seen by the
two coaxial motors.

All reported quantities are simulation-only; the mesh model is the exported
CAD asset assets/climber/climber_closed.xml.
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
DEFAULT_MODEL = ROOT / "assets/climber/climber_closed.xml"
DEFAULT_OUT = ROOT / "outputs/proxy"
SPRING_FORCE_N = 450.0

SIDES = {
    "left": dict(
        hip="left_link1_joint",
        knee="left_link2_joint",
        rear="left_link_rear_1_joint",
        wheel="left_link 3_joint",
        gas_slide="left_gas_slide_joint",
        passive=[
            "left_link2_joint",
            "base_linkother2_joint",
            "left_link_rear3_joint",
            "left_link_rear4_joint",
            "base_linkother_joint",
            "left_gas_pin_joint",
            "left_gas_slide_joint",
            "left_link_reear2_joint",
        ],
        closures=["closure_001", "closure_003", "closure_008"],
    ),
    "right": dict(
        hip="right_link1_joint",
        knee="right_link2_joint",
        rear="right_rear_link1_joint",
        wheel="right_link 3_joint",
        gas_slide="right_gas_slide_joint",
        passive=[
            "right_link2_joint",
            "right_other 1_joint",
            "right_rear_link3_joint",
            "right_rear_link 4_joint",
            "right_other 1_joint_2",
            "right_gas_pin_joint",
            "right_gas_slide_joint",
            "right_rear_link2_joint",
        ],
        closures=["closure_r_005", "closure_t_006", "closure_007"],
    ),
}


def poly_terms(x, y, degree):
    """Total-degree polynomial basis, powers [(i, j), ...] and matrix A."""
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    columns = [np.power(x, i) * np.power(y, j) for i, j in powers]
    return np.stack(columns, axis=-1), powers


def poly_terms_1d(x, degree):
    powers = list(range(degree + 1))
    return np.stack([np.power(x, p) for p in powers], axis=-1), powers


def fit_poly(x, y, z, degree):
    a, powers = poly_terms(x, y, degree)
    coef, *_ = np.linalg.lstsq(a, z, rcond=None)
    residual = a @ coef - z
    return coef, powers, residual


def fit_poly_1d(x, z, degree):
    a, powers = poly_terms_1d(x, degree)
    coef, *_ = np.linalg.lstsq(a, z, rcond=None)
    residual = a @ coef - z
    return coef, powers, residual


def poly_eval_1d(x, coef, powers):
    return sum(c * np.power(x, p) for c, p in zip(coef, powers))


def poly_derivative_1d(x, coef, powers):
    return sum(c * p * np.power(x, p - 1) for c, p in zip(coef, powers) if p > 0)


class ClosureSolver:
    def __init__(self, model_path: Path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.key = self.model.key_qpos[0].copy()
        self.nominal = {
            side: (
                float(self.key[self.qadr(spec["hip"])]),
                float(self.key[self.qadr(spec["rear"])]),
            )
            for side, spec in SIDES.items()
        }
        self._eq_rows = {
            side: [
                (
                    int(self.model.eq_obj1id[self.model.equality(name).id]),
                    int(self.model.eq_obj2id[self.model.equality(name).id]),
                )
                for name in spec["closures"]
            ]
            for side, spec in SIDES.items()
        }

    def qadr(self, name: str) -> int:
        return int(self.model.joint(name).qposadr[0])

    def closure_residual(self, qpos, side: str):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return np.concatenate(
            [self.data.site_xpos[a] - self.data.site_xpos[b] for a, b in self._eq_rows[side]]
        )

    def solve(self, side: str, q1: float, q4: float, guess: np.ndarray):
        spec = SIDES[side]

        def residual(values):
            qpos = self.key.copy()
            qpos[self.qadr(spec["hip"])] = q1
            qpos[self.qadr(spec["rear"])] = q4
            for name, value in zip(spec["passive"], values):
                qpos[self.qadr(name)] = value
            return self.closure_residual(qpos, side)

        result = least_squares(
            residual,
            guess,
            xtol=1e-13,
            ftol=1e-13,
            gtol=1e-13,
            max_nfev=300,
        )
        return result.x, float(np.linalg.norm(result.fun))

    def joint_violations(self, side: str, qpos: np.ndarray):
        bad = []
        for name in SIDES[side]["passive"]:
            joint = self.model.joint(name)
            if not bool(self.model.jnt_limited[joint.id]):
                continue
            value = float(qpos[self.qadr(name)])
            low, high = self.model.jnt_range[joint.id]
            if value < low - 1e-9 or value > high + 1e-9:
                bad.append(name)
        return bad


def sample_side(solver: ClosureSolver, side: str, q1_values, q4_values):
    """Breadth-first continuation outward from the nominal pose.

    Every closure system has two assembly modes of the rear four-bar (the link
    that mirrors around the hip).  The CAD keyframe sits on one of them, and a
    row-major warm start can jump to the other near the workspace corners.  The
    knee map is branch independent, but the feasibility report is not, so walk
    the grid from the nominal point and always restart from a solved neighbour.
    """
    from collections import deque

    spec = SIDES[side]
    passive = spec["passive"]
    knee_index = passive.index(spec["knee"])
    gas_index = passive.index(spec["gas_slide"])
    nominal_q1, nominal_q4 = solver.nominal[side]
    start = (
        int(np.argmin(np.abs(q1_values - nominal_q1))),
        int(np.argmin(np.abs(q4_values - nominal_q4))),
    )
    q1_count, q4_count = len(q1_values), len(q4_values)
    solved = {}
    guesses = {start: np.array([solver.key[solver.qadr(name)] for name in passive])}
    queue = deque([start])
    while queue:
        index = queue.popleft()
        if index in solved:
            continue
        i, j = index
        q1, q4 = float(q1_values[i]), float(q4_values[j])
        values, closure = solver.solve(side, q1, q4, guesses[index])
        qpos = solver.key.copy()
        qpos[solver.qadr(spec["hip"])] = q1
        qpos[solver.qadr(spec["rear"])] = q4
        for name, value in zip(passive, values):
            qpos[solver.qadr(name)] = value
        solved[index] = dict(
            q1=q1,
            q4=q4,
            q2=float(values[knee_index]),
            gas=float(values[gas_index]),
            closure=closure,
            violations=solver.joint_violations(side, qpos),
        )
        next_guess = values if closure < 1e-7 else guesses[index]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour = (i + di, j + dj)
            if (0 <= neighbour[0] < q1_count and 0 <= neighbour[1] < q4_count
                    and neighbour not in solved and neighbour not in guesses):
                guesses[neighbour] = next_guess
                queue.append(neighbour)
    return [solved[(i, j)] for i in range(q1_count) for j in range(q4_count) if (i, j) in solved]


def side_report(solver: ClosureSolver, side: str, rows, args):
    spec = SIDES[side]
    q1 = np.array([r["q1"] for r in rows])
    q4 = np.array([r["q4"] for r in rows])
    q2 = np.array([r["q2"] for r in rows])
    gas = np.array([r["gas"] for r in rows])
    closure = np.array([r["closure"] for r in rows])
    violations = [r["violations"] for r in rows]

    c1, s1 = -0.25, 0.5
    c4, s4 = -0.60, 0.5
    coef2d, powers2d, residual2d = fit_poly((q1 - c1) / s1, (q4 - c4) / s4, q2, args.degree)

    diff = q1 - q4
    dc, ds = 0.40, 0.60
    coef1d, powers1d, residual1d = fit_poly_1d((diff - dc) / ds, q2, args.degree_1d)

    q2_center, q2_scale = float(q2.mean()), float(max(np.ptp(q2), 1e-6) / 2.0)
    coef_inv, powers_inv, residual_inv = fit_poly_1d(
        (q2 - q2_center) / q2_scale, diff, args.degree_inverse
    )
    coef_gas, powers_gas, residual_gas = fit_poly_1d((q2 - q2_center) / q2_scale, gas, 4)
    gas_residual = residual_gas.copy()
    gas_pred = poly_eval_1d((q2 - q2_center) / q2_scale, coef_gas, powers_gas)
    gas_torque = SPRING_FORCE_N * poly_derivative_1d(
        (q2 - q2_center) / q2_scale, coef_gas, powers_gas
    ) / q2_scale
    diff_derivative = poly_derivative_1d((diff - dc) / ds, coef1d, powers1d) / ds
    q1_torque = gas_torque * diff_derivative
    q1_coef, q1_powers, q1_residual = fit_poly_1d((q2 - q2_center) / q2_scale, q1_torque, 4)

    limited = [name for name in spec["passive"] if solver.model.jnt_limited[solver.model.joint(name).id]]
    gas_low, gas_high = solver.model.jnt_range[solver.model.joint(spec["gas_slide"]).id]
    gas_ok = (gas >= gas_low - 1e-9) & (gas <= gas_high + 1e-9)
    passive_ok = np.array([not v for v in violations])
    strict_ok = gas_ok & passive_ok

    nominal = solver.nominal[side]
    standing_index = int(np.argmin((q1 - nominal[0]) ** 2 + (q4 - nominal[1]) ** 2))
    box = (
        (np.abs(q1 - nominal[0]) <= args.workspace_scale)
        & (np.abs(q4 - nominal[1]) <= args.workspace_scale)
    )
    box_ok = box & strict_ok

    def stats(values):
        return dict(
            rms=float(np.sqrt(np.mean(np.square(values)))),
            max=float(np.max(np.abs(values))),
        )

    report = dict(
        side=side,
        samples=int(len(rows)),
        closure_residual_max_m=float(closure.max()),
        map_2d=dict(
            q1_center=c1, q1_scale=s1, q4_center=c4, q4_scale=s4,
            degree=int(args.degree), powers=powers2d, coef=[float(c) for c in coef2d],
            residual_rad=stats(residual2d),
            residual_mrad=stats(residual2d * 1000.0),
        ),
        map_1d=dict(
            variable="q1_minus_q4", center=dc, scale=ds, degree=int(args.degree_1d),
            powers=powers1d, coef=[float(c) for c in coef1d],
            residual_rad=stats(residual1d),
            residual_mrad=stats(residual1d * 1000.0),
        ),
        inverse_map=dict(
            variable="q1_minus_q4_from_q2", q2_center=q2_center, q2_scale=q2_scale,
            degree=int(args.degree_inverse), powers=powers_inv,
            coef=[float(c) for c in coef_inv],
            residual_rad=stats(residual_inv),
            residual_mrad=stats(residual_inv * 1000.0),
        ),
        gas_spring=dict(
            force_N=SPRING_FORCE_N,
            length_poly_q2=dict(
                q2_center=q2_center, q2_scale=q2_scale, degree=4,
                powers=powers_gas, coef=[float(c) for c in coef_gas],
                residual_m=stats(gas_residual),
            ),
            length_range_m=[float(gas.min()), float(gas.max())],
            length_limit_m=[float(gas_low), float(gas_high)],
            length_within_limit_fraction=float(gas_ok.mean()),
            knee_torque_Nm=dict(
                at_standing=float(gas_torque[standing_index]),
                minimum=float(gas_torque.min()),
                maximum=float(gas_torque.max()),
            ),
            equivalent_q1_torque_Nm=dict(
                at_standing=float(q1_torque[standing_index]),
                minimum=float(q1_torque.min()),
                maximum=float(q1_torque.max()),
            ),
            equivalent_q4_torque_Nm=dict(
                at_standing=float(-q1_torque[standing_index]),
                minimum=float(-q1_torque.max()),
                maximum=float(-q1_torque.min()),
            ),
            equivalent_q1_torque_poly_q2=dict(
                q2_center=q2_center, q2_scale=q2_scale, degree=4,
                powers=q1_powers, coef=[float(c) for c in q1_coef],
                residual_Nm=stats(q1_residual),
                note="q4 sees the opposite torque; q1 and q4 are coaxial",
            ),
        ),
        feasibility=dict(
            all_samples_closure_ok=bool(np.all(closure < 1e-7)),
            gas_stroke_ok_samples=int(gas_ok.sum()),
            gas_stroke_ok_fraction=float(gas_ok.mean()),
            passive_limit_ok_samples=int(passive_ok.sum()),
            passive_limit_ok_fraction=float(passive_ok.mean()),
            strict_ok_samples=int(strict_ok.sum()),
            strict_ok_fraction=float(strict_ok.mean()),
            q2_range_rad=[float(q2.min()), float(q2.max())],
            gas_range_m=[float(gas.min()), float(gas.max())],
            limited_joints=limited,
            note=("The standing keyframe is a parallelogram change-point of the rear "
                  "four-bar, so the passive branch (base_linkother/base_linkother2) "
                  "is not unique; the knee map and gas length are branch independent."),
        ),
        workspace=dict(
            definition=f"|q1-q1_nominal| and |q4-q4_nominal| <= {args.workspace_scale} rad",
            nominal_q1_q4=[float(nominal[0]), float(nominal[1])],
            samples=int(box.sum()),
            gas_stroke_ok_fraction=float(gas_ok[box].mean()) if box.any() else None,
            passive_limit_ok_fraction=float(passive_ok[box].mean()) if box.any() else None,
            strict_ok_fraction=float(box_ok.sum() / max(int(box.sum()), 1)),
            map_2d_residual_mrad=stats(residual2d[box] * 1000.0) if box.any() else None,
            map_1d_residual_mrad=stats(residual1d[box] * 1000.0) if box.any() else None,
            q2_range_rad=[float(q2[box].min()), float(q2[box].max())] if box.any() else None,
            knee_torque_Nm=[float(gas_torque[box].min()), float(gas_torque[box].max())] if box.any() else None,
        ),
        arrays=dict(q1=q1, q4=q4, q2=q2, gas=gas, closure=closure, strict_ok=strict_ok),
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--step", type=float, default=0.02, help="grid step in rad")
    parser.add_argument("--q1-range", type=float, nargs=2, default=(-0.70, 0.20))
    parser.add_argument("--q4-range", type=float, nargs=2, default=(-1.00, -0.20))
    parser.add_argument("--degree", type=int, default=6, help="2-D polynomial degree")
    parser.add_argument("--degree-1d", type=int, default=6, help="q1-q4 polynomial degree")
    parser.add_argument("--degree-inverse", type=int, default=8,
                        help="q1-q4 as a function of q2 polynomial degree")
    parser.add_argument("--workspace-scale", type=float, default=0.25,
                        help="leg action scale around the nominal pose")
    args = parser.parse_args()

    solver = ClosureSolver(args.model)
    q1_values = np.arange(args.q1_range[0], args.q1_range[1] + 1e-9, args.step)
    q4_values = np.arange(args.q4_range[0], args.q4_range[1] + 1e-9, args.step)
    reports, arrays = {}, {}
    for side in SIDES:
        rows = sample_side(solver, side, q1_values, q4_values)
        report = side_report(solver, side, rows, args)
        arrays[side] = report.pop("arrays")
        reports[side] = report
        print(
            f"{side}: {report['samples']} samples, closure {report['closure_residual_max_m']:.2e} m, "
            f"map2d max {report['map_2d']['residual_mrad']['max']:.3f} mrad, "
            f"map1d max {report['map_1d']['residual_mrad']['max']:.3f} mrad, "
            f"gas stroke ok {report['feasibility']['gas_stroke_ok_fraction']*100:.1f}% "
            f"(workspace {report['workspace']['gas_stroke_ok_fraction']*100:.1f}%)",
            flush=True,
        )

    symmetry = float(
        np.max(np.abs(arrays["left"]["q2"] - arrays["right"]["q2"]))
    ) if arrays["left"]["q1"].shape == arrays["right"]["q1"].shape else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(
        simulation_only=True,
        model=str(args.model.resolve()),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        grid=dict(step=args.step, q1_range=list(args.q1_range), q4_range=list(args.q4_range)),
        nominal_q1_q4={side: list(solver.nominal[side]) for side in SIDES},
        left_right_q2_max_difference_rad=symmetry,
        sides=reports,
    )
    json_path = args.out_dir / "closure_map.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    npz_path = args.out_dir / "closure_map_samples.npz"
    np.savez(
        npz_path,
        **{f"{side}_{name}": value for side, values in arrays.items() for name, value in values.items()},
    )
    print(f"WROTE {json_path}")
    print(f"WROTE {npz_path}")
    print(
        json.dumps(
            {
                "left_right_q2_max_difference_rad": symmetry,
                "workspace": {side: reports[side]["workspace"] for side in reports},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
