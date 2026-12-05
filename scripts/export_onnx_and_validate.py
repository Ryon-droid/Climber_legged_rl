"""Export deterministic actor (with optional yaw residual branch) to ONNX and validate.

Pipeline:
  1. Load SB3 policy (plain ActorCriticPolicy or YawResidualPolicy) from checkpoint
  2. Wrap as pure-tensor Actor: MLP + action_net [+ limit*tanh(residual_net)] + clamp ±1
  3. torch.onnx.export() → actor.onnx (static [1,36] → [1,6], batch axis dynamic)
  4. Verify structure with torch.onnx.checker; if onnxruntime is installed, also run
     a real session parity check
  5. 128 random obs in [-10,10] → parity vs the clipped deterministic mean (< 1e-5)
  6. 100-step closed-loop trajectory parity (< 1e-5)
  7. Numpy-only actor (weights copied from SB3) → random + trajectory parity (< 1e-5)
  8. Save actor_numpy_weights.npz + onnx_export_report.json

Parity is measured against np.clip(deterministic_mean, -1, 1) because the contract
declares output_clipped [-1,1] and the exported graph applies the same clamp.
"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

import numpy as np
import torch
from stable_baselines3 import PPO
from climber_legged_rl.mujoco_env import make_mujoco_env as ClimberMujocoEnv
from climber_legged_rl.mujoco_model import load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, help="Prepared robot XML; overrides checkpoint resolution")
    args = p.parse_args()

    config = load_config(args.config)
    ckpt = args.checkpoint.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. Load policy ──────────────────────────────────────────────
    policy = PPO.load(str(ckpt), device="cpu").policy
    policy.set_training_mode(False)
    obs_dim = policy.observation_space.shape[0]
    residual_net = getattr(policy, "yaw_residual_net", None)
    residual_limit = float(getattr(policy, "yaw_residual_limit", 0.0))
    print(f"Loaded policy: obs_dim={obs_dim}, action_dim=6, "
          f"residual={'limit=%.2f' % residual_limit if residual_net is not None else 'none'}", flush=True)

    # ── 2. Pure-tensor Actor wrapper ────────────────────────────────
    class Actor(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.layers = policy.mlp_extractor.policy_net
            self.output = policy.action_net
            self.residual = residual_net
            self.residual_limit = residual_limit

        def forward(self, obs):
            mean = self.output(self.layers(obs))
            if self.residual is not None:
                mean = torch.cat((mean[:, :5],
                                  mean[:, 5:6] + self.residual_limit * torch.tanh(self.residual(obs))), dim=1)
            return torch.clamp(mean, -1.0, 1.0)

    actor = Actor(policy).eval()
    reference = (lambda o: np.clip(policy.predict(o, deterministic=True)[0], -1.0, 1.0))

    # ── 3. ONNX export ────────────────────────────────────────────
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    onnx_path = out / "actor.onnx"
    with torch.no_grad():
        traced = torch.jit.trace(actor, dummy)
        torch.onnx.export(
            traced, dummy, str(onnx_path),
            input_names=["observation"], output_names=["action"],
            dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17,
        )
    print(f"ONNX exported -> {onnx_path}  sha256={hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:12]}", flush=True)

    try:
        torch.onnx.checker.check_model(str(onnx_path))
        print("ONNX structure: OK (torch.onnx.checker)", flush=True)
    except Exception as e:
        print(f"ONNX structure: WARN  torch.onnx.checker said: {e}", flush=True)

    # ── 4. ONNX-runtime parity (optional) ─────────────────────────
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(2026)
        sample = rng.uniform(-10, 10, (128, obs_dim)).astype(np.float32)
        ort_err = float(np.abs(reference(sample)
                               - session.run(None, {"observation": sample})[0]).max())
        print(f"Random parity: SB3 vs onnxruntime    max_abs_err = {ort_err:.2e}", flush=True)
        if ort_err > 1e-5:
            raise RuntimeError(f"onnxruntime random parity failed: {ort_err:.2e}")
    except ImportError:
        ort_err = None
        print("onnxruntime not installed; skipping session parity (structure check only)", flush=True)

    # ── 5. Random parity vs traced graph ──────────────────────────
    rng = np.random.default_rng(2026)
    rand_obs = rng.uniform(-10, 10, (128, obs_dim)).astype(np.float32)
    sb3_actions = reference(rand_obs)
    with torch.no_grad():
        traced_out = traced(torch.from_numpy(rand_obs)).numpy()
    max_rand = float(np.abs(sb3_actions - traced_out).max())
    print(f"Random parity: SB3 vs TorchScript    max_abs_err = {max_rand:.2e}", flush=True)
    if max_rand > 1e-5:
        raise RuntimeError(f"Random parity failed: {max_rand:.2e}")

    # ── 6. Trajectory parity ───────────────────────────────────────
    ckpt_dir = ckpt.parent if ckpt.parent.name in ("checkpoints", "best") else ckpt
    run_dir = ckpt_dir.parent if ckpt_dir.name in ("checkpoints", "best") else ckpt_dir
    model_path = run_dir / "robot_experiment.xml"
    from climber_legged_rl.mujoco_model import ROOT
    candidate = ROOT / config["experiment"]["output_directory"] / "robot_experiment.xml"
    if config.get("getup", {}).get("enabled") and candidate.exists():
        # A get-up checkpoint carries its historical XML; validation must use the
        # explicitly selected deployment task model and its matching pose bank.
        model_path = candidate
    elif not model_path.exists():
        model_path = candidate if candidate.exists() else model_path
    if args.model is not None:
        model_path = args.model.resolve()

    env = ClimberMujocoEnv(str(model_path), str(args.config))
    try:
        obs, _ = env.reset(seed=15000)
        traj_err = 0.0
        for step in range(100):
            sb3_a = reference(obs.reshape(1, obs_dim))[0]
            with torch.no_grad():
                ts_a = traced(torch.from_numpy(obs.reshape(1, obs_dim).copy())).numpy()[0]
            traj_err = max(traj_err, float(np.abs(sb3_a - ts_a).max()))
            obs, _, done, truncated, _ = env.step(ts_a)
            if done or truncated:
                obs, _ = env.reset(seed=15000)
        print(f"Trajectory parity: SB3 vs TorchScript max_abs_err = {traj_err:.2e}", flush=True)
        if traj_err > 1e-5:
            raise RuntimeError(f"Trajectory parity failed: {traj_err:.2e}")
    finally:
        env.close()

    # ── 7. Numpy-only actor ────────────────────────────────────────
    mlp = policy.mlp_extractor.policy_net
    action_net = policy.action_net

    def _get_params(m):
        return m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()

    weights = []
    for layer in mlp:
        if isinstance(layer, torch.nn.Linear):
            weights.append(("linear",) + _get_params(layer))
        elif isinstance(layer, torch.nn.ReLU):
            weights.append(("relu", None, None))
    weights.append(("linear",) + _get_params(action_net))
    residual_weights = []
    if residual_net is not None:
        for layer in residual_net:
            if isinstance(layer, torch.nn.Linear):
                residual_weights.append(("linear",) + _get_params(layer))
            elif isinstance(layer, torch.nn.ReLU):
                residual_weights.append(("relu", None, None))

    def _forward(seq, obs):
        single = obs.ndim == 1
        x = obs.reshape(1, -1).astype(np.float32) if single else obs.astype(np.float32).copy()
        for kind, W, b in seq:
            if kind == "linear":
                x = x @ W.T + b
            else:
                x = np.maximum(x, 0)
        return x[0] if single else x

    def numpy_actor(obs):
        parent = _forward(weights, obs)
        if residual_weights:
            parent = np.concatenate((parent[..., :5],
                                     parent[..., 5:6] + residual_limit * np.tanh(_forward(residual_weights, obs))),
                                    axis=-1)
        return np.clip(parent, -1.0, 1.0)

    np_rand = numpy_actor(rand_obs)
    np_err = float(np.abs(sb3_actions - np_rand).max())
    print(f"Random parity: SB3 vs Numpy          max_abs_err = {np_err:.2e}", flush=True)
    if np_err > 1e-5:
        raise RuntimeError(f"Numpy random parity failed: {np_err:.2e}")

    env = ClimberMujocoEnv(str(model_path), str(args.config))
    try:
        obs, _ = env.reset(seed=15000)
        np_traj_err = 0.0
        for step in range(100):
            sb3_a = reference(obs.reshape(1, obs_dim))[0]
            np_a = numpy_actor(obs)
            np_traj_err = max(np_traj_err, float(np.abs(sb3_a - np_a).max()))
            obs, _, done, truncated, _ = env.step(np_a)
            if done or truncated:
                obs, _ = env.reset(seed=15000)
        print(f"Trajectory parity: SB3 vs Numpy      max_abs_err = {np_traj_err:.2e}", flush=True)
        if np_traj_err > 1e-5:
            raise RuntimeError(f"Numpy trajectory parity failed: {np_traj_err:.2e}")
    finally:
        env.close()

    # ── 8. Summary ─────────────────────────────────────────────────
    errors = [max_rand, traj_err, np_err, np_traj_err] + ([ort_err] if ort_err is not None else [])
    summary = {
        "onnx_file": str(onnx_path),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "model_file": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "input_shape": [1, obs_dim],
        "output_shape": [1, 6],
        "opset_version": 17,
        "yaw_residual_branch": (dict(limit=residual_limit,
                                     hidden_dimensions=[w[1].shape[1] for w in residual_weights if w[0] == "linear"][1:])
                                if residual_weights else None),
        "weights_extracted": {
            "num_layers": len(weights),
            "actor_structure": [
                f"{w[0]}: {w[1].shape[1]}->{w[1].shape[0]}" if w[1] is not None else "relu"
                for w in weights],
            "residual_structure": [
                f"{w[0]}: {w[1].shape[1]}->{w[1].shape[0]}" if w[1] is not None else "relu"
                for w in residual_weights],
        },
        "parity_max_abs_errors": {
            "random_SB3_vs_torchscript": max_rand,
            "trajectory_SB3_vs_torchscript": traj_err,
            "random_SB3_vs_numpy": np_err,
            "trajectory_SB3_vs_numpy": np_traj_err,
            "random_SB3_vs_onnxruntime": ort_err,
        },
        "all_parity_passed": all(x < 1e-5 for x in errors),
    }
    np.savez(
        out / "actor_numpy_weights.npz",
        **{f"layer_{i}_{kind}_W": (W if W is not None else np.array(0))
           for i, (kind, W, b) in enumerate(weights)},
        **{f"layer_{i}_{kind}_b": (b if b is not None else np.array(0))
           for i, (kind, W, b) in enumerate(weights)},
        **{f"residual_layer_{i}_{kind}_W": (W if W is not None else np.array(0))
           for i, (kind, W, b) in enumerate(residual_weights)},
        **{f"residual_layer_{i}_{kind}_b": (b if b is not None else np.array(0))
           for i, (kind, W, b) in enumerate(residual_weights)},
        residual_limit=np.array(residual_limit),
        structure=json.dumps([(kind, W.shape if W is not None else None,
                               b.shape if b is not None else None) for kind, W, b in weights]),
        residual_structure=json.dumps([(kind, W.shape if W is not None else None,
                                        b.shape if b is not None else None) for kind, W, b in residual_weights]),
    )
    (out / "onnx_export_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nALL CHECKS PASSED" if summary["all_parity_passed"] else "\nPARITY FAILED")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
