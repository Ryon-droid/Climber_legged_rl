"""Handcrafted expert WITHOUT manual wheel-sign (env applies wheel_action_sign)."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

for cfg_file in ("configs/robot/cad_balance_spring208_getup.yaml",
                 "configs/robot/cad_balance_spring208_imitation.yaml"):
    cfg = load_config(ROOT/cfg_file)
    xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
    env = make_mujoco_env(xml, ROOT/cfg_file)
    for leg_gain in (0.5, 1.0, 2.0):
        succ = acq = 0; reasons = []; lens = []
        for i in range(10):
            obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
            for _ in range(round(10.0 / env.dt)):
                q = env.data.qpos[env.q_indices[:4]]
                leg_a = np.clip(leg_gain*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
                pitch = env._attitude()[0]; pitch_rate = env.data.qvel[env.v_indices[1]]
                w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
                w = float(np.clip(w, -1, 1))
                a = np.r_[leg_a, w, w]
                obs, r, term, trunc, info = env.step(a)
                if term or trunc: break
            succ += int(bool(info.get('combined_success')))
            acq += int(bool(info.get('getup_acquired')))
            lens.append(env.steps*env.dt)
            reasons.append(info.get('termination_reason') or ('acq' if info.get('getup_acquired') else 'to'))
        print(f"{cfg_file.split('/')[-1]} gain={leg_gain} succ {succ}/10 acq {acq} mean_s {np.mean(lens):.2f} reasons {sorted(set(reasons))}", flush=True)
    env.close()
