import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg = load_config(ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")

# Use the rise path from pose bank
pose = env.pose_bank[0]
path = np.asarray(pose['rise_leg_references_rad'])  # N x 4
progress = np.asarray(pose['rise_reference_progress'])

print(f"path shape {path.shape}, progress min/max {progress.min():.3f} {progress.max():.3f}")
print(f"nominal_legs {env.nominal_legs}")

# Walk the path as leg target, with small gain P on error; wheel as before
succ = acq = 0; reasons = []; lens = []
for i in range(10):
    obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
    for step in range(round(10.0 / env.dt)):
        q = env.data.qpos[env.q_indices[:4]]
        # Interpolate target leg position based on env progress (use length retraction progress)
        # Use getup_progress from env.steps vs rise_seconds
        t = env.steps * env.dt
        # Simple linear interpolation: 0 -> rise_seconds maps to progress 0 -> 0.99
        p = min(1.0, max(0.0, t / env.getup['rise_seconds']))
        target_legs = np.array([np.interp(p, progress, path[:, j]) for j in range(4)])
        # P controller with small gain to track target
        leg_a = np.clip(0.6*(target_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
        pitch = env._attitude()[0]; pitch_rate = env.data.qvel[env.v_indices[1]]
        w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
        sign = env.control['wheel_action_sign']
        a = np.r_[leg_a, np.clip(w, -1, 1)*sign[0], np.clip(w, -1, 1)*sign[1]]
        obs, r, term, trunc, info = env.step(a)
        if step == 0 or step == 200 or term or trunc:
            hip = info.get('hip_height_m', 0); up = info.get('upright', 0)
            print(f"  [{i}] t={t:.2f} p={p:.2f} hip={hip:.3f} up={up:.2f} pitch={pitch:.3f} target={target_legs[:2].round(3)}")
        if term or trunc: break
    succ += int(bool(info.get('combined_success')))
    acq += int(bool(info.get('getup_acquired')))
    lens.append(env.steps*env.dt)
    reasons.append(info.get('termination_reason') or ('acq' if info.get('getup_acquired') else 'to'))
print(f"succ {succ}/10 acq {acq} mean_s {np.mean(lens):.2f} reasons {sorted(set(reasons))}")
env.close()
