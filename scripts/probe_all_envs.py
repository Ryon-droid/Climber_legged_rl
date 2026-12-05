"""Probe expert on plain MujocoEnv (no getup wrapper)."""
import sys
sys.path.insert(0, "/home/climber/Climber_legged_rl/source")
import numpy as np
from climber_legged_rl.mujoco_model import ROOT, load_config
from climber_legged_rl.mujoco_env import make_mujoco_env

# Try both imitation config (policy_getup env) and getup config (dynamic_getup env)
for cfg_file in ("configs/robot/cad_balance_spring208_imitation.yaml",
                 "configs/robot/cad_balance_spring208_getup.yaml",
                 "configs/robot/cad_balance_spring208_coldstart.yaml"):
    cfg = load_config(ROOT/cfg_file)
    xml = ROOT/cfg["experiment"]["output_directory"]/"robot_experiment.xml"
    env = make_mujoco_env(xml, ROOT/cfg_file)
    cls_name = env.__class__.__name__
    succ = acq = 0; reasons = []
    for i in range(10):
        obs, _ = env.reset(seed=50000+i, options={"reset_mode": "folded"})
        for _ in range(round(10.0 / env.dt)):
            q = env.data.qpos[env.q_indices[:4]]
            nominal = env.nominal_legs
            # Which leg action scale does this env use?
            try:
                dyn_scale = env.dynamic['incremental_target_scale_rad']
            except Exception:
                dyn_scale = env.control['leg_action_scale_rad']
            leg_a = np.clip(1.5*(nominal - q)/dyn_scale, -1, 1)
            pitch = env._attitude()[0]; pitch_rate = env.data.qvel[env.v_indices[1]]
            w = np.clip(20*pitch + 1*pitch_rate, -10, 10)/env.control['wheel_action_scale_rad_s']
            sign = env.control['wheel_action_sign']
            a = np.r_[leg_a, np.clip(w, -1, 1)*sign[0], np.clip(w, -1, 1)*sign[1]]
            obs, r, term, trunc, info = env.step(a)
            if term or trunc: break
        succ += int(bool(info.get('combined_success')))
        acq += int(bool(info.get('getup_acquired')))
        reasons.append(info.get('termination_reason') or ('acq' if info.get('getup_acquired') else 'to'))
    print(f"{cfg_file} [{cls_name}] folded succ {succ}/10 acq {acq} reasons {sorted(set(reasons))}")
    env.close()
