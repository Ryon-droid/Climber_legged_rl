#!/usr/bin/env python3
"""Export Climber ActorCriticSequence policy (encoder + actor) to ONNX."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    import isaacgym  # noqa: F401 - must precede torch when Isaac Gym is installed
except ImportError:
    pass

import torch
import torch.nn as nn

from wheel_legged_gym.envs.climber.climber_physics import (
    NOMINAL_MOTOR_ANGLES,
    POLICY_JOINT_ORDER,
    R_CAD_FROM_CHASSIS,
)
from wheel_legged_gym.rsl_rl.modules.actor_critic_sequence import ActorCriticSequence

NUM_OBS = 25
OBS_HISTORY_LEN = 5
LATENT_DIM = 3
NUM_ACTIONS = 6
NUM_ENCODER_OBS = NUM_OBS * OBS_HISTORY_LEN


class PolicyONNXWrapper(nn.Module):
    def __init__(self, actor_critic: ActorCriticSequence) -> None:
        super().__init__()
        self.encoder = actor_critic.encoder
        self.actor = actor_critic.actor

    def forward(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(obs_history)
        return self.actor(torch.cat([obs, latent], dim=-1))


def build_interface_metadata(onnx_path: str) -> dict:
    return {
        "robot": "Climber",
        "architecture": "Fudan_ActorCriticSequence",
        "onnx_file": os.path.basename(onnx_path),
        "inputs": {
            "obs": [1, NUM_OBS],
            "obs_history": [1, NUM_ENCODER_OBS],
        },
        "outputs": {
            "actions": [1, NUM_ACTIONS],
        },
        "obs_layout": [
            {"name": "base_ang_vel_chassis", "dim": 3, "scale": 0.25},
            {"name": "projected_gravity_chassis", "dim": 3, "scale": 1.0},
            {"name": "commands_vx_vyaw_height", "dim": 3, "scales": [2.0, 0.25, 5.0]},
            {"name": "leg_motor_pos_minus_nominal", "dim": 4, "indices": [0, 1, 3, 4], "scale": 1.0},
            {"name": "motor_vel", "dim": 6, "scale": 0.05},
            {"name": "last_actions", "dim": 6, "scale": 1.0},
        ],
        "obs_history_length": OBS_HISTORY_LEN,
        "clip_observations": 100.0,
        "clip_actions": 100.0,
        "policy_joint_order": list(POLICY_JOINT_ORDER),
        "nominal_motor_angles_rad": list(NOMINAL_MOTOR_ANGLES),
        "wheel_sign_convention": "+1 = forward roll on both left and right wheels (axis +Y in aligned chassis frame)",
        "control": {
            "policy_hz": 100,
            "pos_action_scale_rad": 0.5,
            "vel_action_scale_rad_s": 12.0,
            "leg_kp": 40.0,
            "leg_kd": 1.8,
            "wheel_kv": 0.25,
            "leg_rated_torque_nm": 20.0,
            "leg_peak_torque_nm": 40.0,
            "leg_peak_window_s": 0.6,
            "leg_cool_time_s": 2.4,
            "leg_speed_limit_rad_s": 15.0,
            "wheel_torque_limit_nm": 4.9,
            "wheel_speed_limit_rad_s": 45.0,
        },
        "chassis_frame": {
            "axes": "x_forward_y_left_z_up",
            "r_cad_from_chassis": [list(row) for row in R_CAD_FROM_CHASSIS],
        },
    }


def export_onnx(pt_path: str, onnx_path: str) -> None:
    model = ActorCriticSequence(
        num_obs=NUM_OBS,
        num_critic_obs=1,
        num_actions=NUM_ACTIONS,
        num_encoder_obs=NUM_ENCODER_OBS,
        latent_dim=LATENT_DIM,
        encoder_hidden_dims=[128, 64],
        actor_hidden_dims=[128, 64, 32],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )

    ckpt = torch.load(pt_path, map_location="cpu")
    state_dict = ckpt["model_state_dict"]
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("critic.")}
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    policy = PolicyONNXWrapper(model).eval()
    onnx_dir = os.path.dirname(onnx_path)
    if onnx_dir:
        os.makedirs(onnx_dir, exist_ok=True)

    dummy_obs = torch.zeros(1, NUM_OBS, dtype=torch.float32)
    dummy_obs_history = torch.zeros(1, NUM_ENCODER_OBS, dtype=torch.float32)

    torch.onnx.export(
        policy,
        (dummy_obs, dummy_obs_history),
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["obs", "obs_history"],
        output_names=["actions"],
        dynamic_axes={
            "obs": {0: "batch"},
            "obs_history": {0: "batch"},
            "actions": {0: "batch"},
        },
    )
    print(f"[ONNX] Exported to: {onnx_path}")

    meta_path = Path(f"{onnx_path}.interface.json")
    meta_path.write_text(
        json.dumps(build_interface_metadata(onnx_path), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[ONNX] Interface metadata: {meta_path}")

    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        test_obs = torch.randn(1, NUM_OBS, dtype=torch.float32)
        test_hist = torch.randn(1, NUM_ENCODER_OBS, dtype=torch.float32)
        with torch.no_grad():
            pt_out = policy(test_obs, test_hist).numpy()
        ort_out = sess.run(
            None,
            {"obs": test_obs.numpy(), "obs_history": test_hist.numpy()},
        )[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[ONNX] PyTorch vs ONNXRuntime max diff: {max_diff:.3e}")
    except ImportError:
        print("[ONNX] onnxruntime not installed; skipped numerical parity check.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Export Climber ActorCriticSequence policy to ONNX")
    parser.add_argument("--load_run", type=str, required=True, help="Run directory name under log_root")
    parser.add_argument("--checkpoint", type=int, required=True, help="Checkpoint iteration (e.g. 1000)")
    parser.add_argument("--log_root", type=str, default="logs/climber", help="Root log directory")
    parser.add_argument("--out", type=str, default="climber_policy.onnx", help="Output ONNX path")
    args = parser.parse_args()

    pt_path = os.path.join(args.log_root, str(args.load_run), f"model_{args.checkpoint}.pt")
    if not os.path.isfile(pt_path):
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

    export_onnx(pt_path=pt_path, onnx_path=args.out)
