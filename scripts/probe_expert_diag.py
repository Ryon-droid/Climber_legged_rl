"""Verbose diagnostics of the best candidate expert."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)
print("target_hip", env.target_hip_height, "target_leg_len", env.target_virtual_leg_length)

obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(round(10.0/env.dt)):
    q = env.data.qpos[env.q_indices[:4]]
    leg_a = np.clip(1.0*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
    pitch, roll = env._attitude()
    pitch_rate = env._kinematics()[0][1]
    w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
    w = float(np.clip(w, -1, 1))
    a = np.r_[leg_a, w, w]
    obs, r, term, trunc, info = env.step(a)
    if step % 10 == 0 or term or trunc:
        print(f"t={env.steps*env.dt:.2f} hip={info['hip_height_m']:.3f} tilt={info['tilt_rad']:.3f} "
              f"p={pitch:.3f} r={roll:.3f} wc={info['wheel_contacts']} L={np.round(info['virtual_leg_lengths_m'],3)} "
              f"prog={info.get('getup_progress',0):.2f} spd={info['planar_speed_m_s']:.3f} "
              f"hdg={info['heading_error_rad']:.3f} yawr={info['yaw_rate_rad_s']:.3f} acq={env.acquired}")
    if term or trunc:
        print("END reason", info.get('termination_reason'))
        break
env.close()
