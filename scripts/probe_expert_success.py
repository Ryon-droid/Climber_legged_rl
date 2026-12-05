"""Full 20 s episodes: expert success rate for two balance gain sets."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)

def run(name, kp, kd, kpos, kvel, gain, n=10):
    succ = acq = 0; reasons = []; tilts = []; after = []
    for i in range(n):
        obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
        info = None
        for _ in range(round(20.0/env.dt)):
            q = env.data.qpos[env.q_indices[:4]]
            leg_a = np.clip(gain*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
            pitch, _ = env._attitude()
            ang, lin, _ = env._kinematics()
            disp, _h = env._hold_errors()
            local = env._rotation().T @ np.r_[disp, 0.]
            fwd = float(np.clip(kp*pitch + kd*ang[1] + kpos*local[0] + kvel*lin[0], -10, 10))
            w = float(np.clip(fwd/env.control['wheel_action_scale_rad_s'], -1, 1))
            obs, r, term, trunc, info = env.step(np.r_[leg_a, w, w])
            if term or trunc: break
        succ += int(bool(info.get('combined_success')))
        acq += int(bool(info.get('getup_acquired')))
        tilts.append(info['tilt_rad'])
        reasons.append(info.get('termination_reason') or ('acq' if info.get('getup_acquired') else 'to'))
    print(f"{name}: success {succ}/{n} acquired {acq} final_tilt {np.mean(tilts):.3f} reasons {sorted(set(reasons))}", flush=True)

run("pitch_only gain1", 185.37, 12.38, 0.0, 0.0, 1.0)
run("pitch_only gain2", 185.37, 12.38, 0.0, 0.0, 2.0)
run("full gain1", 185.37, 12.38, -22.98, 46.68, 1.0)
run("full gain2", 185.37, 12.38, -22.98, 46.68, 2.0)
env.close()
