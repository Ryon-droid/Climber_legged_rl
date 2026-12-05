#!/usr/bin/env python3
"""Write golden actor vectors for the C reference parity test.

Run in the training environment (needs stable_baselines3 + the repo source):

    python make_parity_vectors.py \
        --motion-checkpoint outputs/.../yaw_residual_gain_1_1.zip \
        --getup-checkpoint outputs/.../best/best_model.zip \
        --output parity_vectors.txt

Each line is "<m|g> <36 observations> <6 clipped actions>".
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-checkpoint", type=Path, required=True)
    parser.add_argument("--getup-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from climber_legged_rl.yaw_residual import YawResidualPPO

    motion = YawResidualPPO.load(str(args.motion_checkpoint), device="cpu").policy
    getup = PPO.load(str(args.getup_checkpoint), device="cpu").policy
    for policy in (motion, getup):
        policy.set_training_mode(False)

    rng = np.random.default_rng(args.seed)
    obs = rng.uniform(-10.0, 10.0, (args.samples, 36)).astype(np.float32)
    structured = np.zeros((1, 36), dtype=np.float32)
    structured[0, 5] = -1.0
    structured[0, 35] = 1.0
    obs = np.vstack((structured, obs))

    lines = []
    for tag, policy in (("m", motion), ("g", getup)):
        actions = np.clip(policy.predict(obs, deterministic=True)[0], -1.0, 1.0)
        for frame, action in zip(obs, actions):
            lines.append(tag + " " +
                         " ".join(format(float(v), ".9g") for v in frame) + " " +
                         " ".join(format(float(v), ".9g") for v in action))
    args.output.write_text("\n".join(lines) + "\n")
    print("wrote", args.output, len(lines), "vectors")


if __name__ == "__main__":
    main()
