"""Validate the deployment controller chain against the training pipeline.

The controller under test replicates the firmware path: assemble the 36-input
observation from raw state (MuJoCo sensors stand in for IMU/encoders), run the
actor from actor_numpy_weights.npz only (no policy code), and feed the executed
action to the environment. The slew limiter stays inside the environment, exactly
as in the validated 70-episode evaluation.

Checks per episode (official protocol: 20 s horizon, command held for 12 s then
stopped, 7 commands x 3 seeds, seeds 42000-42002):
  1. Assembled observation vs the pipeline observation (float32 frame diff)
  2. npz-actor action vs the SB3 deterministic action on the same frame
  3. No early termination; every episode truncates at the horizon
If 1 and 2 hold on the same config that evaluates 21/21 officially, the
controller replay is equivalent to the validated pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

import mujoco


def load_actor(npz_path):
    """Numpy-only actor built strictly from the saved weight template."""
    z = np.load(npz_path)
    limit = float(z["residual_limit"])
    structure = json.loads(str(z["structure"]))
    residual = json.loads(str(z["residual_structure"]))

    def run_block(prefix, seq, x):
        for i, (kind, _, _) in enumerate(seq):
            if kind == "linear":
                x = x @ z[f"{prefix}_{i}_linear_W"].T + z[f"{prefix}_{i}_linear_b"]
            else:
                x = np.maximum(x, 0)
        return x

    def actor(obs):
        flat = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        parent = run_block("layer", structure, flat)
        branch = run_block("residual_layer", residual, flat)
        mean = np.concatenate((parent[:, :5],
                               parent[:, 5:6] + limit * np.tanh(branch)), axis=1)
        return np.clip(mean, -1.0, 1.0)[0]

    return actor


class Controller:
    """Firmware-side state: previous issued action and the hold reference."""

    def __init__(self, env, target_hip_height):
        self.env = env
        self.target_hip_height = target_hip_height
        self.prev_action = np.zeros(6)
        self.prev_idle = True
        self._latch()

    def _rotation(self):
        return self.env.data.xmat[self.env.base_id].reshape(3, 3) @ self.env.chassis_axes

    def _latch(self):
        self.hold_position = self.env.data.xpos[self.env.base_id, :2].copy()
        rotation = self._rotation()
        self.hold_heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def observe(self):
        """Assemble the 36-input frame from raw state per interface.json."""
        env = self.env
        data = env.data
        rotation = self._rotation()
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(env.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                 env.base_id, velocity, 0)
        angular = rotation.T @ velocity[:3]
        linear = rotation.T @ velocity[3:]
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        obs = np.concatenate((
            angular * 0.25, gravity,
            env.commands * [2.0, 0.25],
            data.qpos[env.q_indices[:4]] - env.nominal_legs,
            data.qvel[env.v_indices] * 0.05,
            self.prev_action[:4],
            np.clip([self.prev_action[4] - self.prev_action[5],
                     self.prev_action[4] + self.prev_action[5]], -1.0, 1.0)))
        if env.idle_hold:
            displacement = data.xpos[env.base_id, :2] - self.hold_position
            local = rotation.T @ np.r_[displacement, 0.0]
            heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
            heading_error = float(np.arctan2(np.sin(heading - self.hold_heading),
                                             np.cos(heading - self.hold_heading)))
            obs = np.r_[obs, local[:2] * 5.0, np.sin(heading_error),
                        np.cos(heading_error) - 1.0]
        else:
            obs = np.r_[obs, np.zeros(4)]
        obs = np.r_[obs, linear[:2] * 2.0, np.zeros(4),
                    (float(np.mean(data.xpos[env.hip_ids, 2])) - self.target_hip_height) * 5.0,
                    1.0]
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def update_after_step(self, issued_action):
        """Latch the hold reference on the transition into idle, like the task;
        remember the latest issued (clipped) action for frame dims 18-23."""
        idle = bool(self.env.idle_hold)
        if idle and not self.prev_idle:
            self._latch()
        self.prev_idle = idle
        self.prev_action = np.clip(issued_action, -1.0, 1.0).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--episodes-per-case", type=int, default=3)
    args = parser.parse_args()

    run = args.run.resolve()
    deploy = args.deploy.resolve()
    base_config = yaml.safe_load((run / "config.yaml").read_text())
    # Isolate the assembly contract: no observation noise, no action delay, no
    # domain randomization. The slew limiter stays, as in the validated evaluation.
    base_config.setdefault("robustness", {})["observation_noise"] = {
        k: 0.0 for k in ("angular_velocity", "gravity", "joint_velocity", "leg_position")}
    base_config["robustness"]["action_delay_steps"] = [0, 0]
    base_config["robustness"]["wheel_friction_multiplier"] = [1.0, 1.0]
    base_config["robustness"]["motor_strength"] = [1.0, 1.0]
    base_config["control"]["wheel_command_slew_limit"] = 0.05
    config_path = Path("/tmp/replay_config.yaml")
    config_path.write_text(yaml.safe_dump(base_config, allow_unicode=True))

    from climber_legged_rl.mujoco_env import make_mujoco_env
    from climber_legged_rl.velocity_training import command_cases
    from climber_legged_rl.yaw_residual import YawResidualPPO

    policy = YawResidualPPO.load(str(run / "yaw_residual_gain_1_1.zip"), device="cpu").policy
    policy.set_training_mode(False)
    actor = load_actor(deploy / "actor_numpy_weights.npz")
    env = make_mujoco_env(run / "robot_experiment.xml", config_path)
    env.max_steps = int(round(20.0 / env.dt))

    cases = command_cases(yaml.safe_load(config_path.read_text()))
    seed_base = 42000
    obs_diff_max, act_diff_max = 0.0, 0.0
    results = []
    try:
        for index, (case, command) in enumerate(cases * args.episodes_per_case):
            episode_seed = seed_base + index // len(cases)
            obs_pipeline, _ = env.reset(
                seed=episode_seed,
                options=dict(velocity_command=command, stop_after_seconds=12.0))
            controller = Controller(env, float(env.target_hip_height))
            max_tilt, terminated, truncated = 0.0, False, False
            for _ in range(int(round(20.0 / env.dt))):
                obs_ctrl = controller.observe()
                obs_diff_max = max(obs_diff_max, float(np.abs(obs_ctrl - obs_pipeline).max()))
                action_ctrl = actor(obs_ctrl)
                action_sb3, _ = policy.predict(obs_pipeline, deterministic=True)
                act_diff_max = max(act_diff_max, float(np.abs(action_ctrl - action_sb3).max()))
                obs_pipeline, _, terminated, truncated, info = env.step(action_ctrl)
                controller.update_after_step(action_ctrl)
                max_tilt = max(max_tilt, float(np.degrees(info["tilt_rad"])))
                if terminated:
                    break
            results.append(dict(case=case, seed=episode_seed, terminated=bool(terminated),
                                truncated=bool(truncated), max_tilt_deg=round(max_tilt, 2)))
            print("%-14s seed %d term=%s trunc=%s tilt=%.2f" % (
                case, episode_seed, terminated, truncated, max_tilt), flush=True)
    finally:
        env.close()

    ok = (obs_diff_max < 1e-4 and act_diff_max < 1e-4
          and all(not r["terminated"] and r["truncated"] for r in results))
    report = dict(obs_max_abs_diff=obs_diff_max, action_max_abs_diff=act_diff_max,
                  episodes=results, replay_valid=ok)
    (deploy / "replay_validation_report.json").write_text(json.dumps(report, indent=2))
    print("\nOBS_DIFF %.2e  ACTION_DIFF %.2e  REPLAY_%s" % (
        obs_diff_max, act_diff_max, "VALID" if ok else "INVALID"))


if __name__ == "__main__":
    main()
