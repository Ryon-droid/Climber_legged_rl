import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg = load_config(ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/"configs/robot/cad_balance_spring208_imitation.yaml")
pose = env.pose_bank[0]
path = np.asarray(pose['rise_leg_references_rad'])
progress = np.asarray(pose['rise_reference_progress'])
rise_s = env.getup['rise_seconds']

obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(round(10.0 / env.dt)):
    q = env.data.qpos[env.q_indices[:4]]
    t = env.steps * env.dt
    p = min(1.0, max(0.0, t / rise_s))
    target_legs = np.array([np.interp(p, progress, path[:, j]) for j in range(4)])
    leg_a = np.clip(3.0*(target_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
    pitch = env._attitude()[0]; pitch_rate = env.data.qvel[env.v_indices[1]]
    w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
    sign = env.control['wheel_action_sign']
    a = np.r_[leg_a, np.clip(w, -1, 1)*sign[0], np.clip(w, -1, 1)*sign[1]]
    obs, r, term, trunc, info = env.step(a)
    if step % 20 == 0 or term or trunc:
        hip = info.get('hip_height_m', 0); up = info.get('upright', 0)
        wheels = env.data.qvel[env.v_indices[4:]]
        print(f"t={t:.2f} p={p:.2f} hip={hip:.3f} up={up:.2f} pitch={pitch:.3f} leg_a={leg_a[:2].round(3)} target={target_legs[:2].round(3)} wheel_speeds={wheels.round(2)}")
    if term or trunc: break
env.close()
