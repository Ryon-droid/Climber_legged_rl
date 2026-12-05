"""Check S1A standing policy tilt in steady state."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from stable_baselines3 import PPO
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)
pol = PPO.load(ROOT/"outputs/mujoco_runs/coldstart_getup_s1b_20261123/best/best_model.zip", device="cpu")
tilts = []
for i in range(5):
    obs, _ = env.reset(seed=42000+i, options={"reset_mode": "standing"})
    info = None
    for _ in range(2000):
        a, _ = pol.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc: break
        if env.steps > 500: tilts.append(info['tilt_rad'])
    print(f"ep{i} final tilt={info['tilt_rad']:.3f} hip={info['hip_height_m']:.3f} up={info['upright']:.2f} end={info.get('termination_reason')}")
print(f"mean tilt after 5s: {np.mean(tilts):.3f} max {np.max(tilts):.3f}")
env.close()
