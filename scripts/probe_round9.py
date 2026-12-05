"""Test round9-style tuned balance controller on 208 mm student env."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)

def run(kp, kd, kpos, kvel, kbias, bias_start, gain, seconds=10.0, n=3):
    succ = acq = 0; reasons = []; tilts = []
    for i in range(n):
        obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
        info = None
        for _ in range(round(seconds/env.dt)):
            q = env.data.qpos[env.q_indices[:4]]
            leg_a = np.clip(gain*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
            pitch, _ = env._attitude()
            ang, lin, _ = env._kinematics()
            disp, heading = env._hold_errors()
            local = env._rotation().T @ np.r_[disp, 0.]
            late = float(np.clip((env.steps*env.dt-bias_start)/1.0, 0., 1.))
            fwd = kp*pitch + kd*ang[1] + kpos*local[0] + kvel*lin[0] + kbias*late
            fwd = float(np.clip(fwd, -10, 10))/env.control['wheel_action_scale_rad_s']
            w = float(np.clip(fwd, -1, 1))
            a = np.r_[leg_a, w, w]
            obs, r, term, trunc, info = env.step(a)
            if term or trunc: break
        succ += int(bool(info.get('combined_success')))
        acq += int(bool(info.get('getup_acquired')))
        tilts.append(info['tilt_rad'])
        reasons.append(info.get('termination_reason') or ('acq' if info.get('getup_acquired') else 'to'))
    print(f"kp={kp} kd={kd} kpos={kpos} kvel={kvel} bias={kbias} gain={gain} succ {succ}/{n} acq {acq} "
          f"tilt {np.mean(tilts):.3f} reasons {sorted(set(reasons))}", flush=True)

for gain in (1.0, 2.0):
    run(185.37, 12.38, -22.98, 46.68, -4.07, -1.0, gain)
    run(185.37, 12.38, 0.0, 0.0, 0.0, -1.0, gain)
    run(60.0, 8.0, -10.0, 20.0, 0.0, -1.0, gain)
env.close()
