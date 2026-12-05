"""Probe support_control env with zero policy action (pure reference + wheel_gains)."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_path = ROOT/"configs/robot/cad_balance_spring208_teacher.yaml"
cfg = load_config(cfg_path)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, cfg_path)
for mode, base in (("standing", 42000), ("folded", 52000)):
    succ = 0; acq = 0; lens = []; reasons = []
    for i in range(20):
        obs, _ = env.reset(seed=base+i, options={"reset_mode": mode})
        a = np.zeros(6)
        n = 0
        while True:
            obs, r, term, trunc, info = env.step(a)
            n += 1
            if term or trunc: break
        lens.append(n*env.dt)
        reasons.append(info.get("termination_reason") or ("acquired" if info.get("getup_acquired") else "timeout"))
        acq += int(bool(info.get("getup_acquired")))
        succ += int(bool(info.get("combined_success")))
    print(f"{mode} success {succ}/20 acquired {acq} mean_s {np.mean(lens):.2f} reasons {sorted(set(reasons))}")
env.close()
