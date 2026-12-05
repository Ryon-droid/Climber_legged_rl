#!/usr/bin/env python3
"""Quantify the error of approximating the five-bar leg as an open chain.

Loads the repaired MJCF twice: once with its six equality constraints, once with
the <equality> block removed. Both are driven by the same joint-space actions for
1.5 s; the side-view leg length and wheel-centre positions are compared.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import mujoco
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from climber_legged_rl.mujoco_model import load_config  # noqa: E402
from climber_legged_rl.mujoco_env import make_mujoco_env  # noqa: E402
from climber_legged_rl.stance_geometry import virtual_leg_geometry  # noqa: E402

XML = ROOT / "outputs/cad_balance_spring208_phase3d1_velocity_yaw_residual/robot_experiment.xml"
CONFIG = ROOT / "configs/robot/cad_balance_spring208_phase3d1_velocity_yaw_fast90.yaml"
STEPS = 150


def inner(env):
    return getattr(env, "env", env)


def geometry(env):
    e = inner(env)
    return virtual_leg_geometry(
        e.model, e.data, e.motor_midpoints, e.wheel_centers, e.chassis_axes
    )


def main() -> None:
    cfg = load_config(CONFIG)
    cfg["robustness"]["base_mass_delta_kg"] = [0.0, 0.0]
    cfg["robustness"]["base_com_delta_xyz_m"] = [0.0, 0.0, 0.0]
    cfg["task"]["terminate_base_height_m"] = -10.0
    cfg["task"]["terminate_max_closure_error_m"] = 10.0
    cfg["task"]["terminate_tilt_rad"] = 3.0
    tmp_cfg = ROOT / "outputs/cad_repaired/quantify_config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    closed = make_mujoco_env(str(XML), str(tmp_cfg))
    opened = make_mujoco_env(str(XML), str(tmp_cfg))
    inner(opened).model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY
    closed.reset(seed=7)
    opened.reset(seed=7)

    def base_hold(env):
        e = inner(env)
        for j in range(e.model.njnt):
            if e.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                qa, da = int(e.model.jnt_qposadr[j]), int(e.model.jnt_dofadr[j])
                return qa, da, e.data.qpos[qa:qa + 7].copy()
        raise RuntimeError("no free base joint")

    closed_hold, open_hold = base_hold(closed), base_hold(opened)

    leg_closed, leg_open, wheel_closed, wheel_open = [], [], [], []
    done_at = {"closed": None, "open": None}
    for t in range(STEPS):
        action = np.zeros(6)
        action[:4] = 0.08 * np.sin(2 * np.pi * t / 80.0 + np.array([0.0, 0.4, 0.0, 0.4]))
        _, _, done_c, trunc_c, _ = closed.step(action)
        _, _, done_o, trunc_o, _ = opened.step(action)
        for env, hold in ((closed, closed_hold), (opened, open_hold)):
            e = inner(env)
            qa, da, base_q = hold
            e.data.qpos[qa:qa + 7] = base_q
            e.data.qvel[da:da + 6] = 0.0
            mujoco.mj_forward(e.model, e.data)
        cg, og = geometry(closed), geometry(opened)
        ci, oi = inner(closed), inner(opened)
        base_c = ci.data.xpos[ci.base_id]
        base_o = oi.data.xpos[oi.base_id]
        leg_closed.append(cg["side_view_distance_m"].mean())
        leg_open.append(og["side_view_distance_m"].mean())
        wheel_closed.append((cg["wheel_centers_world_m"] - base_c))
        wheel_open.append((og["wheel_centers_world_m"] - base_o))
        if done_c or trunc_c:
            done_at["closed"] = done_at["closed"] or t
        if done_o or trunc_o:
            done_at["open"] = done_at["open"] or t
        if done_c or trunc_c or done_o or trunc_o:
            break

    lc, lo = np.array(leg_closed), np.array(leg_open)
    wc, wo = np.array(wheel_closed), np.array(wheel_open)
    leg_diff = lo - lc
    wheel_diff = wo - wc
    n = min(len(lc), len(lo))
    report = {
        "steps_compared": int(n),
        "closed_done_step": done_at["closed"],
        "open_done_step": done_at["open"],
        "closed_leg_mean_m": float(lc[:n].mean()),
        "open_leg_mean_m": float(lo[:n].mean()),
        "leg_rms_error_m": float(np.sqrt((leg_diff[:n] ** 2).mean())),
        "leg_max_error_m": float(np.abs(leg_diff[:n]).max()),
        "wheel_relative_rms_error_m": float(np.sqrt((wheel_diff[:n] ** 2).sum(axis=2).mean())),
        "wheel_relative_max_error_m": float(np.sqrt((wheel_diff[:n] ** 2).sum(axis=2)).max()),
        "closed_leg_range_m": [float(lc[:n].min()), float(lc[:n].max())],
        "open_leg_range_m": [float(lo[:n].min()), float(lo[:n].max())],
    }
    print(yaml.safe_dump(report, sort_keys=False))
    out = ROOT / "outputs/cad_repaired/closed_chain_error.yaml"
    out.write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
