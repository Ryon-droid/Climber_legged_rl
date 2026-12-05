"""Raw-state diagnostics for the wheel-feedback expert."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

cfg_file = "configs/robot/cad_balance_spring208_getup.yaml"
cfg = load_config(ROOT/cfg_file)
xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
env = make_mujoco_env(xml, ROOT/cfg_file)

obs, _ = env.reset(seed=50000, options={"reset_mode": "folded"})
for step in range(round(6.0/env.dt)):
    q = env.data.qpos[env.q_indices[:4]]
    leg_a = np.clip(0.5*(env.nominal_legs - q)/env.dynamic['incremental_target_scale_rad'], -1, 1)
    pitch, roll = env._attitude()
    angular, linear, _ = env._kinematics()
    w = float(np.clip(np.clip(20*pitch + 1*angular[1], -30, 30)/env.control['wheel_action_scale_rad_s'], -1, 1))
    a = np.r_[leg_a, w, w]
    obs, r, term, trunc, info = env.step(a)
    if step % 50 == 0:
        ws = env.data.qvel[env.v_indices[4:]]
        print(f"t={env.steps*env.dt:.2f} pitch={pitch:.3f} ang_y={angular[1]:.3f} lin_x={linear[0]:.3f} "
              f"wheel_qvel={np.round(ws,2)} wcmd={w:.2f} tilt={info['tilt_rad']:.3f} "
              f"hip={info['hip_height_m']:.3f} up={info['upright']:.2f} wc={info['wheel_contacts']}")
    if term or trunc:
        print("END", info.get('termination_reason')); break
env.close()
