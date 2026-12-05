"""Verbose probe of support env folded reset."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_path = ROOT/"configs/robot/cad_balance_spring208_teacher.yaml"
cfg = load_config(cfg_path)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, cfg_path)
for trial in range(3):
    obs, _ = env.reset(seed=50000+trial, options={"reset_mode": "folded"})
    a = np.zeros(6)
    print(f"=== trial {trial} ===")
    for step in range(400):
        obs, r, term, trunc, info = env.step(a)
        if step % 50 == 0 or term or trunc:
            hip = info.get("hip_height_m", 0)
            upright = info.get("upright", 0)
            tgt = info.get("target_hip_height_m", 0)
            pitch, roll = env._attitude()
            print(f"  t={step*env.dt:.2f} hip={hip:.3f}/{tgt:.3f} up={upright:.2f} p={pitch:.3f} r={roll:.3f} assist={env._assisting()} acq={env.acquired} term={term} reason={info.get('termination_reason')}")
        if term or trunc: break
env.close()
