"""Compare BC student actions with the expert controller in closed loop."""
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

def expert(env):
    q = env.data.qpos[env.q_indices[:4]]
    leg = np.clip(1.0*(env.nominal_legs - q)/0.6, -1, 1)
    pitch, _ = env._attitude()
    pr = env._kinematics()[0][1]
    w = float(np.clip(np.clip(185.37*pitch + 12.38*pr, -10, 10)/10.0, -1, 1))
    return np.r_[leg, w, w]

obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(300):
    ea = expert(env)
    sa, _ = pol.predict(obs, deterministic=True)
    sa = np.asarray(sa, dtype=float)
    if step % 20 == 0:
        print(f"t={env.steps*env.dt:.2f} expert={np.round(ea,3)} student={np.round(sa,3)} "
              f"pitch={env._attitude()[0]:.3f}")
    obs, r, term, trunc, info = env.step(sa)
    if term or trunc:
        print("END", info.get("termination_reason"), "acq", info.get("getup_acquired")); break
env.close()
