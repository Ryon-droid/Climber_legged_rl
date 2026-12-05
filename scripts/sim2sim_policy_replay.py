#!/usr/bin/env python3
"""Replay one trained policy on the reference and the exported closed-chain model.

The two models must be physically identical: the reference is the training XML,
the exported model is climber_closed.xml with its built-in gas-spring actuators
removed, because the environment applies the same 450 N through qfrc_applied.
Both are reset from the same state and fed the same actions.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from climber_legged_rl.mujoco_env import make_mujoco_env  # noqa: E402
from climber_legged_rl.mujoco_model import load_config  # noqa: E402
from climber_legged_rl.velocity_training import command_cases  # noqa: E402


def reference_copy(source: Path, mesh_dir: Path, out: Path) -> Path:
    root = ET.parse(source).getroot()
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", str((mesh_dir / Path(mesh.get("file")).name).resolve()))
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def exported_copy(source: Path, out: Path) -> Path:
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str((source.parent / "meshes").resolve()))
    actuators = root.find("actuator")
    for actuator in list(actuators.findall("general")):
        if actuator.get("name", "").startswith("gas_spring_"):
            actuators.remove(actuator)
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def replay_config(config_path: Path, out: Path) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["robustness"]["base_mass_delta_kg"] = [0.0, 0.0]
    config["robustness"]["base_com_delta_xyz_m"] = [0.0, 0.0, 0.0]
    config["task"]["reset_tilt_std_rad"] = 0.0
    config["task"]["reset_velocity_std"] = 0.0
    out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out


def load_policy(checkpoint: Path, config: dict):
    from stable_baselines3 import PPO
    if config["training"].get("yaw_residual", {}).get("enabled"):
        from climber_legged_rl.yaw_residual import YawResidualPPO
        return YawResidualPPO.load(str(checkpoint), device="cpu")
    return PPO.load(str(checkpoint), device="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42000)
    parser.add_argument("--out", type=Path, default=Path("/tmp/sim2sim_replay.json"))
    args = parser.parse_args()

    config = load_config(args.config)
    policy = load_policy(args.policy, config)
    cases = command_cases(config)
    horizon = args.seconds
    tmp = Path("/tmp/climber_sim2sim")
    tmp.mkdir(parents=True, exist_ok=True)
    reference = reference_copy(args.reference.resolve(), args.meshes.resolve(), tmp / "reference.xml")
    exported = exported_copy(args.exported.resolve(), tmp / "exported.xml")
    config_path = replay_config(args.config.resolve(), tmp / "config.yaml")

    envs = [make_mujoco_env(str(reference), str(config_path)),
            make_mujoco_env(str(exported), str(config_path))]
    dt = envs[0].dt
    steps = int(round(horizon / dt))
    records = []
    try:
        for case, command in cases:
            options = dict(velocity_command=command, stop_after_seconds=horizon * 0.6)
            obs, _ = envs[0].reset(seed=args.seed, options=options)
            envs[1].reset(seed=args.seed, options=options)
            max_qpos = max_qvel = 0.0
            speeds, tilts, closures = [], [], []
            reason = "timeout"
            for _ in range(steps):
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, done, truncated, info = envs[0].step(action)
                envs[1].step(action)
                max_qpos = max(max_qpos, float(np.max(np.abs(envs[0].data.qpos - envs[1].data.qpos))))
                max_qvel = max(max_qvel, float(np.max(np.abs(envs[0].data.qvel - envs[1].data.qvel))))
                speeds.append(info["forward_velocity_m_s"])
                tilts.append(info["tilt_rad"])
                closures.append(info["closure_error_m"])
                if done or truncated:
                    reason = info.get("termination_reason") or ("done" if done else "timeout")
                    break
            records.append(dict(
                case=case,
                command=command,
                seconds=len(speeds) * dt,
                reason=reason,
                mean_forward_velocity_m_s=float(np.mean(speeds)),
                mean_tilt_deg=float(np.degrees(np.mean(tilts))),
                max_closure_error_m=float(np.max(closures)),
                max_qpos_difference=float(max_qpos),
                max_qvel_difference=float(max_qvel),
            ))
            print(json.dumps(records[-1]), flush=True)
    finally:
        for env in envs:
            env.close()

    report = dict(
        simulation_only=True,
        policy=str(args.policy),
        reference_model=str(args.reference),
        exported_model=str(args.exported),
        seconds=horizon,
        seed=args.seed,
        max_qpos_difference=float(max(r["max_qpos_difference"] for r in records)),
        max_qvel_difference=float(max(r["max_qvel_difference"] for r in records)),
        cases=records,
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
