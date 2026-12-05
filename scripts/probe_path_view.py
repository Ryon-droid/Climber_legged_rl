import sys, json
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg = load_config(ROOT/"configs/robot/cad_balance_spring208_teacher.yaml")
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/"configs/robot/cad_balance_spring208_teacher.yaml")
pose = env.pose_bank[0]
path = np.asarray(pose['rise_leg_references_rad'])
progress = np.asarray(pose['rise_reference_progress'])
print(f"path N={len(path)}, leg cols:")
for j in range(4):
    print(f"  leg{j+1}: range {path[:,j].min():.3f} -> {path[:,j].max():.3f}")
print("progress:", progress[:5], "...", progress[-5:])
print("path at prog 0,0.25,0.5,0.75,1:")
for p in (0, 0.25, 0.5, 0.75, 1.0):
    tgt = [np.interp(p, progress, path[:, j]) for j in range(4)]
    print(f"  p={p}: {[f'{v:.3f}' for v in tgt]}")
env.close()
