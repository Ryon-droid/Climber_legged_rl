"""Search a simple balance controller: wheel velocity feedback + rear-leg pitch feedback."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)

def trial(kw, kwr, kleg, leg_gain=0.5, seconds=4.0):
    tilts = []; hips = []
    for i in range(2):
        obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
        info = None
        for _ in range(round(seconds/env.dt)):
            q = env.data.qpos[env.q_indices[:4]]
            tgt = env.nominal_legs.copy()
            pitch, roll = env._attitude()
            tgt[1] += kleg*pitch; tgt[3] += kleg*pitch
            leg_a = np.clip(leg_gain*(tgt - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
            pitch_rate = env._kinematics()[0][1]
            w = np.clip(kw*pitch + kwr*pitch_rate, -30, 30)/env.control['wheel_action_scale_rad_s']
            w = float(np.clip(w, -1, 1))
            a = np.r_[leg_a, w, w]
            obs, r, term, trunc, info = env.step(a)
            if term or trunc: break
        tilts.append(info['tilt_rad']); hips.append(info['hip_height_m'])
    return float(np.mean(tilts)), float(np.mean(hips))

best = []
for kw in (0, 20, 60, 120, -20, -60):
    for kleg in (0.0, 0.5, 1.0, -0.5):
        t, h = trial(kw, 1.0, kleg)
        best.append((t, h, kw, kleg))
        print(f"kw={kw:6.1f} kleg={kleg:5.2f} tilt={t:.3f} hip={h:.3f}", flush=True)
best.sort()
print("BEST:", best[:5])
env.close()
