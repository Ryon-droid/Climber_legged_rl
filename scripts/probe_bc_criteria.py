"""Why the BC student never acquires: print all success criteria."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from stable_baselines3 import PPO
from climber_legged_rl.mujoco_env import make_mujoco_env
from climber_legged_rl.mujoco_model import ROOT, load_config

cfg_path = ROOT/"configs/robot/cad_balance_spring208_imitation.yaml"
cfg = load_config(cfg_path)
env = make_mujoco_env(ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml", cfg_path)
pol = PPO.load(ROOT/"outputs/mujoco_runs/imitation_handcrafted_20261123/policy_after_imitation.zip", device="cpu")
obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(1000):
    sa, _ = pol.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(sa)
    if step % 50 == 0:
        L = np.asarray(info['virtual_leg_lengths_m'])
        print(f"t={env.steps*env.dt:.2f} hip={info['hip_height_m']:.3f} tilt={info['tilt_rad']:.3f} "
              f"L={np.round(L,3)} wc={info['wheel_contacts']} spd={info['planar_speed_m_s']:.3f} "
              f"hdg={info['heading_error_rad']:.3f} yaw={info['yaw_rate_rad_s']:.3f} "
              f"disp={info['planar_displacement_m']:.3f} acq={env.acquired}")
    if term or trunc:
        print("END", info.get("termination_reason")); break
env.close()
