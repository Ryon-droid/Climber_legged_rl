import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg = load_config(ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")

print("=== verbose folded expert on policy_getup ===")
obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(1000):
    q = env.data.qpos[env.q_indices[:4]]
    leg_a = np.clip(1.5*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
    pitch = env._attitude()[0]; pitch_rate = env.data.qvel[env.v_indices[1]]
    w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
    sign = env.control['wheel_action_sign']
    a = np.r_[leg_a, np.clip(w, -1, 1)*sign[0], np.clip(w, -1, 1)*sign[1]]
    obs, r, term, trunc, info = env.step(a)
    if step % 20 == 0 or term or trunc:
        hip = info.get('hip_height_m', 0); up = info.get('upright', 0)
        print(f"t={step*env.dt:.2f} leg_a={leg_a[:2].round(3)} wheel_a={a[4:].round(3)} hip={hip:.3f} up={up:.2f} pitch={pitch:.3f} roll={env._attitude()[1]:.3f} acq={env.acquired} reason={info.get('termination_reason')}")
    if term or trunc: break
env.close()
