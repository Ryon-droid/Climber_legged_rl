"""Validate the dual-policy get-up state machine in simulation.

Runs inside the get-up task environment: the get-up specialist was trained with
the environment-side guided PD leg reference, so a prone evaluation in the
velocity environment is not a fair test of the specialist.

Sequence per episode: folded prone reset -> MOTION actor detects the prone
signature -> GETUP actor with guided reference -> settle verification -> MOTION
actor hand-off with velocity-layout observations and a re-latched hold reference.

Modes:
  MOTION: 36-input velocity layout (dims 30-33 zero, dim 35 = 1), v_yaw actor
          actions and 0.05 common-mode wheel slew
  GETUP:  dims 30-33 = guided leg reference offset, dim 35 = rise phase,
          direct left/right wheel actions without slew
The hand-off also sets env.acquired so leg actions use the standing residual map.
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
import numpy as np
import yaml
import mujoco
from stable_baselines3 import PPO
from climber_legged_rl.mujoco_env import make_mujoco_env
from climber_legged_rl.yaw_residual import YawResidualPPO

ROOT = Path(__file__).resolve().parents[1]
motion = YawResidualPPO.load(str(ROOT / "outputs/mujoco_runs/spring208_phase3d1_s5v33_yaw_residual_dense_resume/yaw_residual_gain_1_1.zip"), device="cpu").policy
getup = PPO.load(str(ROOT / "outputs/mujoco_runs/spring208_phase2c_20261124/best/best_model.zip"), device="cpu").policy
getup_cfg_path = ROOT / "configs/robot/cad_balance_spring208_getup_deploy.yaml"
getup_cfg = yaml.safe_load(open(getup_cfg_path))
env = make_mujoco_env(ROOT / getup_cfg["experiment"]["output_directory"] / "robot_experiment.xml",
                      getup_cfg_path)
nominal = env.nominal_legs.copy()
rise_seconds = float(getup_cfg["getup"]["rise_seconds"])
settle_seconds = float(getup_cfg["getup"]["settle_seconds"])
# The task's own termination would end a prone episode before the state machine
# can react; hardware has no such termination, so the state machine criteria
# below are the only verdict here.
env.unwrapped._termination_reason = lambda *args: None
env.max_steps = 3000
FALL_TILT = 0.9
FALL_HOLD = 0.3
PRONE_LEG_M = 0.25
WHEEL_COMMON_SLEW = 0.05
EPISODES = 10
MIN_SUCCESS = 8


def rotation():
    return env.data.xmat[env.base_id].reshape(3, 3) @ env.chassis_axes


def observe(mode, prev_action, applied_wheels, reset_legs, hold_position, hold_heading, seconds):
    data = env.data
    rot = rotation()
    v = np.empty(6)
    mujoco.mj_objectVelocity(env.model, data, mujoco.mjtObj.mjOBJ_BODY, env.base_id, v, 0)
    angular, linear = rot.T @ v[:3], rot.T @ v[3:]
    gravity = rot.T @ np.array([0., 0., -1.])
    # dims 22-23 are the wheel commands actually applied last tick, matching the
    # velocity environment (post-slew in MOTION, raw and un-slewed in GETUP).
    previous_wheels = applied_wheels if mode == "MOTION" else prev_action[4:]
    obs = np.concatenate((angular * .25, gravity, env.commands * [2., .25],
                          data.qpos[env.q_indices[:4]] - nominal, data.qvel[env.v_indices] * .05,
                          prev_action[:4], previous_wheels))
    displacement = data.xpos[env.base_id, :2] - hold_position
    local = rot.T @ np.r_[displacement, 0.]
    heading = float(np.arctan2(rot[1, 0], rot[0, 0]))
    herr = float(np.arctan2(np.sin(heading - hold_heading), np.cos(heading - hold_heading)))
    obs = np.r_[obs, local[:2] * 5., np.sin(herr), np.cos(herr) - 1.]
    hip = (float(np.mean(data.xpos[env.hip_ids, 2])) - env.target_hip_height) * 5.
    if mode == "GETUP":
        # The observation must describe the reference the environment is actually
        # applying, so take its own phase/leg reference instead of a second copy.
        reference = env._leg_reference() - nominal
        phase = float(env._phase())
        return np.clip(np.r_[obs, linear[:2] * 2., reference, hip, phase], -10., 10.).astype(np.float32)
    return np.clip(np.r_[obs, linear[:2] * 2., np.zeros(4), hip, 1.], -10., 10.).astype(np.float32)


results = []
for episode in range(EPISODES):
    env.reset(seed=72000 + episode, options={"reset_mode": "folded"})
    reset_legs = env.data.qpos[env.q_indices[:4]].copy()
    mode, fall_time, settle, prev_action = "MOTION", 0., 0., np.zeros(6)
    motion_wheels = np.zeros(2)
    hold_position = env.data.xpos[env.base_id, :2].copy()
    hold_heading = float(np.arctan2(rotation()[1, 0], rotation()[0, 0]))
    acquire_s = switch_s = None
    lengths_mean = 0.135
    refell = False
    switch_wall = None
    for step in range(3000):
        seconds = env.steps * env.dt
        tilt = float(np.arccos(np.clip(rotation()[2, 2], -1., 1.)))
        prone = tilt > FALL_TILT or lengths_mean > PRONE_LEG_M
        if mode == "MOTION" and prone:
            fall_time += env.dt
        elif mode == "MOTION":
            fall_time = 0.
        if mode == "MOTION" and fall_time >= FALL_HOLD:
            refell = refell or switch_s is not None
            mode, acquire_s, settle = "GETUP", seconds, 0.
            prev_action[:] = 0.
        obs = observe(mode, prev_action, motion_wheels, reset_legs, hold_position, hold_heading,
                      0. if acquire_s is None else seconds - acquire_s)
        action = getup.predict(obs, deterministic=True)[0] if mode == "GETUP" else motion.predict(obs, deterministic=True)[0]
        executed_action = action.copy()
        if mode == "MOTION":
            # The residual motion actor emits [v, yaw]; the get-up environment
            # accepts direct left/right wheel actions. Dims 18-21 keep the raw
            # clipped leg action; dims 22-23 observe the post-slew applied wheels.
            desired = np.clip([action[4] - action[5], action[4] + action[5]], -1., 1.)
            common = float(np.mean(desired))
            previous_common = float(np.mean(motion_wheels))
            limited_common = previous_common + float(np.clip(
                common - previous_common, -WHEEL_COMMON_SLEW, WHEEL_COMMON_SLEW))
            differential = 0.5 * float(desired[1] - desired[0])
            motion_wheels[:] = np.clip([limited_common - differential,
                                        limited_common + differential], -1., 1.)
            executed_action[4:] = motion_wheels
        _, _, terminated, _, info = env.step(executed_action)
        lengths_mean = float(np.mean(info["virtual_leg_lengths_m"]))
        prev_action = np.clip(action, -1., 1.)
        if mode == "GETUP":
            upright = rotation()[2, 2] > np.cos(0.3)
            leg_err = abs(lengths_mean - 0.135)
            settle = settle + env.dt if (upright and leg_err < 0.02) else 0.
            if settle >= settle_seconds:
                mode, switch_s, switch_wall = "MOTION", seconds, seconds
                # Switch both the actor and the low-level standing control map.
                # Otherwise the motion action is still interpreted as an incremental
                # rising target instead of a residual around the nominal leg pose.
                env.acquired = True
                env.acquisition_step = env.steps
                hold_position = env.data.xpos[env.base_id, :2].copy()
                hold_heading = float(np.arctan2(rotation()[1, 0], rotation()[0, 0]))
                prev_action[:] = 0.
                motion_wheels[:] = 0.
            if seconds - acquire_s > 12.:
                break
        if switch_wall is not None and seconds - switch_wall > 5.:
            break
        if terminated:
            break
    stable_s = 0. if switch_wall is None else max(0., seconds - switch_wall)
    results.append(dict(episode=episode, switch_s=switch_s, mode=mode, refell=refell,
                        motion_stable_s=stable_s))
    print("EP %d acquire=%s switch=%s mode=%s refell=%s leg=%.3f stable=%.2f" % (
        episode, acquire_s, switch_s, mode, refell, lengths_mean, stable_s), flush=True)
ok = sum(r["switch_s"] is not None and r["mode"] == "MOTION" and not r["refell"]
         and r["motion_stable_s"] >= 5. for r in results)
print("STATE_MACHINE", ok, "/", len(results), "required", MIN_SUCCESS)
env.close()
report = dict(episodes=len(results), success_count=ok, required_success=MIN_SUCCESS,
              motion_stable_required_s=5., wheel_common_slew=WHEEL_COMMON_SLEW,
              results=results)
report_path = ROOT / getup_cfg["experiment"]["output_directory"] / "dual_policy_state_machine.json"
report_path.write_text(json.dumps(report, indent=2))
if ok < MIN_SUCCESS:
    raise SystemExit(1)
