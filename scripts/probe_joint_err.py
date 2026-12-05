"""Joint tracking error vs nominal during rise."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)
print("nominal_legs", np.round(env.nominal_legs, 3), "leg_low", np.round(env.leg_low, 2), "leg_high", np.round(env.leg_high, 2))
for gain in (0.5, 1.0, 2.0, 4.0):
    obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
    info = None
    for _ in range(round(5.0/env.dt)):
        q = env.data.qpos[env.q_indices[:4]]
        leg_a = np.clip(gain*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
        pitch, _ = env._attitude()
        ang = env._kinematics()[0]
        w = float(np.clip(np.clip(20*pitch + 1*ang[1], -30, 30)/env.control['wheel_action_scale_rad_s'], -1, 1))
        a = np.r_[leg_a, w, w]
        obs, r, term, trunc, info = env.step(a)
        if term or trunc: break
    q = env.data.qpos[env.q_indices[:4]]
    print(f"gain={gain} q={np.round(q,3)} err={np.round(q-env.nominal_legs,3)} L={np.round(info['virtual_leg_lengths_m'],3)} "
          f"pitch={env._attitude()[0]:.3f} tilt={info['tilt_rad']:.3f} hip={info['hip_height_m']:.3f} "
          f"t={env.steps*env.dt:.2f} acq={env.acquired}")
env.close()
