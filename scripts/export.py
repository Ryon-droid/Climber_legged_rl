"""Export a simulation-only deterministic actor and verify numerical parity."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "source"))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,
        help="Deployment config; defaults to the checkpoint run's saved config.yaml")
    parser.add_argument("--model",type=Path,
        help="Prepared robot XML; overrides the checkpoint directory model")
    args=parser.parse_args()
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from climber_legged_rl.mujoco_env import make_mujoco_env as ClimberMujocoEnv
    from climber_legged_rl.mujoco_model import ROOT, load_config
    directory=args.checkpoint.resolve().parent
    if directory.name in ("checkpoints","best"):
        directory=directory.parent
    config_path=args.config.resolve() if args.config else directory/"config.yaml"
    model_path=directory/"robot_experiment.xml"
    config=load_config(config_path)
    if config.get('getup', {}).get('enabled'):
        # The checkpoint's historical XML does not match the selected deployment
        # pose bank; get-up export must use the explicitly prepared task model.
        model_path=ROOT/config['experiment']['output_directory']/"robot_experiment.xml"
    if args.model is not None:
        model_path=args.model.resolve()
    policy=PPO.load(str(args.checkpoint),device="cpu").policy
    policy.set_training_mode(False)

    class Actor(torch.nn.Module):
        def __init__(self,policy):
            super().__init__()
            self.layers=policy.mlp_extractor.policy_net
            self.output=policy.action_net
            # YawResidualPolicy: a5 = parent a5 + limit * tanh(residual_net(obs)).
            # Plain policies carry no branch and the forward keeps the old path.
            self.residual=getattr(policy,'yaw_residual_net',None)
            self.residual_limit=float(getattr(policy,'yaw_residual_limit',0.0))

        def forward(self,obs):
            mean=self.output(self.layers(obs))
            if self.residual is not None:
                mean=torch.cat((mean[:,:5],mean[:,5:6]+self.residual_limit*torch.tanh(self.residual(obs))),dim=1)
            return torch.clamp(mean,-1.0,1.0)

    actor=Actor(policy).eval()
    from climber_legged_rl.velocity_estimation import VelocityEstimatedPolicy
    estimates_velocity = isinstance(policy, VelocityEstimatedPolicy)
    training_observation_dim=policy.observation_space.shape[0]
    observation_dim=(policy.mlp_extractor.policy_net.actor_dimensions if estimates_velocity
                     else training_observation_dim)
    traced=torch.jit.trace(actor,torch.zeros((1,observation_dim),dtype=torch.float32))
    rng=np.random.default_rng(2026)
    observations=rng.uniform(-10,10,(128,training_observation_dim)).astype(np.float32)
    expected,_=policy.predict(observations,deterministic=True)
    # The contract declares output_clipped [-1,1]; the traced graph applies the same
    # clamp, so parity is measured against the clipped deterministic mean.
    expected=np.clip(expected,-1.0,1.0)
    with torch.no_grad():
        actual=traced(torch.from_numpy(observations[:, :observation_dim].copy())).numpy()
    max_error=float(np.abs(expected-actual).max())
    if max_error>1e-5:
        raise RuntimeError("Export parity failed: "+str(max_error))
    env=ClimberMujocoEnv(model_path,config_path)
    try:
        obs,_=env.reset(seed=15000)
        trajectory_error=0.0
        for _ in range(100):
            expected,_=policy.predict(obs,deterministic=True)
            expected=np.clip(expected,-1.0,1.0)
            with torch.no_grad():
                actual=traced(torch.from_numpy(obs[:observation_dim].copy()).reshape(1,observation_dim)).numpy()[0]
            trajectory_error=max(trajectory_error,float(np.abs(expected-actual).max()))
            obs,_,done,truncated,_=env.step(actual)
            if done or truncated:
                obs,_=env.reset(seed=15000)
        if trajectory_error>1e-5:
            raise RuntimeError("Trajectory export parity failed")
        contract={
            "simulation_only":True,"hardware_deployment_permitted":False,
            "format":"TorchScript","dtype":"float32","input_shape":[1,observation_dim],"output_shape":[1,6],
            "observation_clip":[-10,10],
            "observations_in_order":[
                {"name":"base_ang_vel","size":3,"scale":0.25,"unit":"rad/s"},
                {"name":"projected_gravity","size":3,"scale":1.0},
                {"name":"commands_forward_yaw","size":2,"scales":[2.0,0.25]},
                {"name":"leg_q_minus_numerical_reset","size":4,"scale":1.0},
                {"name":"active_joint_velocities","size":6,"scale":0.05},
                {"name":"previous_clipped_policy_action","size":6,"scale":1.0}],
            "action_order":config["control"]["leg_joints"]+config["control"]["wheel_joints"],
            "output_clipped":[-1,1],"nominal_leg_q_rad":env.nominal_legs.tolist(),
            "leg_action_scale_rad":config["control"]["leg_action_scale_rad"],
            "wheel_action_scale_rad_s":config["control"]["wheel_action_scale_rad_s"],
            "wheel_action_sign":list(config["control"].get("wheel_action_sign",[1.0,-1.0])),
            "control_frequency_hz":1.0/env.dt,
            "control_period_s":float(env.dt),
            "control_gains":{
                "leg_kp":float(config['control']['leg_kp']),"leg_kd":float(config['control']['leg_kd']),
                "wheel_kv":float(config['control']['wheel_kv']),
                "leg_torque_limit_Nm":float(config['control']['leg_torque_limit_Nm']),
                "wheel_torque_limit_Nm":float(config['control']['wheel_torque_limit_Nm']),
                "leg_speed_limit_rad_s":float(config['control']['leg_speed_limit_rad_s']),
                "wheel_speed_limit_rad_s":float(config['control']['wheel_speed_limit_rad_s']),
                "decimation":int(config['control']['decimation'])},
            "leg_joint_limits_rad":{
                name:[float(lo),float(hi)] for name,lo,hi in
                zip(config['control']['leg_joints'],env.leg_low,env.leg_high)},
            "target_hip_height_m":float(env.target_hip_height),
            "target_virtual_leg_length_m":float(env.target_virtual_leg_length),
            "standing_base_quat_wxyz":env.nominal_qpos[3:7].tolist(),
            "chassis_axes_in_base":env.chassis_axes.tolist(),
            # Report the contact layer actually present in the XML, not the config
            # default: the motion actor must be exported against the unified model.
            "ground_contact":("wheels_only" if int(np.count_nonzero(env.model.geom_contype))<=2
                              else "all_meshes"),
            "model_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "random_observation_max_abs_error":max_error,
            "trajectory_max_abs_error":trajectory_error,
            "warning":"Not ONNX/CubeAI conversion. Hardware axes/encoders, spring, limits and inertias are uncalibrated."}
        if env.stationary_hold:
            contract['observations_in_order'].extend([
                {"name":"reset_position_error_in_body_xy","size":2,"scale":5.0,"unit":"m"},
                {"name":"heading_error_sin_cos_minus_one","size":2,"scale":1.0},
                {"name":"body_planar_velocity","size":2,"scale":2.0,"unit":"m/s"}])
        if getattr(env, 'getup_standing_layout', False):
            # Velocity task with the 36-input getup_standing layout: the 24 base
            # dims plus the six stationary-feedback dims and the standing branch's
            # get-up context. Without this block the contract stops at 24 dims.
            contract['observations_in_order'].extend([
                {"name":"hold_reference_error_in_body_xy","size":2,"scale":5.0,"unit":"m",
                 "detail":"R^T(xpos_base - hold_position) xy; zeros while moving, hold error while idle"},
                {"name":"heading_error_sin_cos_minus_one","size":2,"scale":1.0,
                 "detail":"[sin(err), cos(err)-1] of wrapped heading error; zeros while moving"},
                {"name":"body_planar_velocity","size":2,"scale":2.0,"unit":"m/s",
                 "detail":"chassis-body vx, vy"},
                {"name":"reserved_zero_leg_reference_offset","size":4,"scale":1.0,
                 "detail":"constant zeros for the standing velocity task"},
                {"name":"hip_height_error","size":1,"scale":5.0,"unit":"m",
                 "detail":"(mean hip body z - target_hip_height) * 5"},
                {"name":"rise_phase","size":1,"scale":1.0,
                 "detail":"constant 1.0 for the standing velocity task"}])
        if config.get('getup', {}).get('enabled'):
            contract['observations_in_order'].extend([
                {"name":"scheduled_leg_reference_minus_standing","size":4,"scale":1.0,"unit":"rad"},
                {"name":"hip_height_error","size":1,"scale":5.0,"unit":"m"},
                {"name":"rise_phase","size":1,"scale":1.0}])
            contract['getup_reference_schedule']=config['getup']
            contract['action_reference']='scheduled folded-to-standing leg reference; reproduce smoothstep schedule'
            contract['folded_pose_bank']=env.pose_report
            if config['getup'].get('policy_control', {}).get('enabled'):
                contract['action_reference'] = 'learned incremental target while rising; nominal residual while standing'
        from climber_legged_rl.observation_history import history_frames
        contract['observation_history'] = dict(frames=history_frames(config),
            frame_dimensions=sum(block['size'] for block in contract['observations_in_order']),
            order='oldest_to_newest', reset_fill='repeat_first_frame',
            update='once per policy step; overwrite dims 18-23 with the latest raw clipped policy action, then append')
        layout = config['task'].get('wheel_command_layout', 'left_right')
        contract['wheel_command_layout'] = layout
        contract['action_mixing'] = {
            "leg_target": "nominal_leg_q_rad + action[0:4] * leg_action_scale_rad, then joint-limit clip and leg PD",
            "wheel_left": "action[4] - action[5]" if layout == 'v_yaw' else "action[4]",
            "wheel_right": "action[4] + action[5]" if layout == 'v_yaw' else "action[5]",
            "wheel_scale_rad_s": config['control']['wheel_action_scale_rad_s'],
            "wheel_sign": list(config['control'].get('wheel_action_sign', [1.0, -1.0])),
            "yaw_sign": ("positive action[5] slows the left wheel and speeds the right, giving positive yaw rate (CCW / left turn)"
                         if layout == 'v_yaw' else
                         "positive (left-right) split gives positive yaw rate (CCW / left turn)")}
        # After export, build the obs action slots from the RAW actor output, then apply
        # the same mixer below to the executed action.
        contract['observation_history']['action_slots'] = (
            "dims 18-21 = clipped raw leg action a[0:4]; dims 22-23 = the wheel "
            "commands actually applied on the previous control step"
            + (" (v_yaw mix then MOTION-only slew)" if layout == 'v_yaw' else "")
            + "; do not re-derive them from the unexecuted actor output")
        contract['observation_history']['feedforward_in_action_slots'] = False
        feedforward = config['task'].get('yaw_feedforward', {})
        contract['yaw_feedforward'] = {
            "enabled": bool(feedforward.get('enabled', False)),
            "gain": float(feedforward.get('gain', 0.6)),
            "speed_attenuation": float(feedforward.get('speed_attenuation', 1.6)),
            "formula": "action[5] = clip(gain / (1 + speed_attenuation * |command_forward|) * command_yaw, -1, 1)",
            "applies_when": "wheel_command_layout == v_yaw",
            "note": ("Applied inside the environment after the actor output, so it is not part of "
                     "actor_simulation_only.ts and is not reflected in obs dims 22-23. Reproduce it in "
                     "the controller or the policy will not turn."
                     if feedforward.get('enabled', False) else
                     "Disabled for this checkpoint: the yaw residual branch emits the wheel split natively. "
                     "Do NOT add any controller-side yaw feed-forward on top of the actor output.")}
        if hasattr(policy, 'yaw_residual_net'):
            dimensions = [int(layer.in_features) for layer in policy.yaw_residual_net
                          if isinstance(layer, torch.nn.Linear)]
            contract['yaw_residual_branch'] = dict(
                hidden_dimensions=dimensions[1:],
                limit=float(policy.yaw_residual_limit),
                formula='action[5] = clamp(parent_action[5] + limit * tanh(residual_net(obs)), -1, 1)',
                note='Baked into actor_simulation_only.ts; the exported graph already contains it')
        contract['deployment_wheel_command_slew_limit'] = dict(
            recommended=0.05, validated=[0.04, 0.05], collapse_observed_at=0.02,
            applies_to='common (mean) component of the two applied wheel commands; differential passes through unfiltered',
            formula='v_next = v_prev + clip(v_target - v_prev, -limit, limit); L = v_next - d, R = v_next + d',
            note='Controller-side damping of the 12 Hz wheel-servo limit cycle (the only measured smoother). '
                 'The actor graph does not contain it; mirror it exactly')
        if config.get('getup', {}).get('enabled'):
            contract['deployment_wheel_command_slew_limit'].update(
                applies_when='MOTION only; bypass the limiter throughout GETUP',
                enabled_during_getup=False)
        contract['robustness'] = config.get('robustness', {})
        contract['observation_frame'] = ("chassis frame = base xmat @ chassis_axes; "
            "gravity = R^T [0,0,-1]; angular/linear velocity = R^T body velocity")
        if getattr(env, 'getup_standing_layout', False):
            contract['target_hip_height_m'] = float(env.target_hip_height)
            contract['hold_reference'] = ("hold_position = base world xy and hold_heading = "
                "atan2(R[1,0], R[0,0]) latched at reset and whenever the command returns to zero; "
                "dims 24-27 are zero while a nonzero command is tracked")
        if estimates_velocity:
            contract['training_input_dimensions'] = training_observation_dim
            contract['velocity_estimator'] = dict(input_dimensions=observation_dim,
                output_dimensions=3, output_unit='m/s', output_frame='chassis_body',
                sensor_indices=policy.mlp_extractor.policy_net.sensor_indices.tolist(),
                actor_velocity_slots='Every frame 28:30 is ignored; estimated vx/vy inserted in latest frame',
                privileged_velocity_labels='Three appended labels exist only during training; excluded from export',
                remaining_state_requirements=['reset-relative planar position', 'heading', 'hip height', 'phase'])
            contract['observations_in_order'][8]['name'] = 'ignored_velocity_slots_fill_zero'
        if history_frames(config) > 1 or config.get('robustness'):
            contract['observations_in_order'][5]['name'] = 'previous_clipped_policy_command'
        if config['training'].get('history_standing_actor'):
            contract['phase_split'] = dict(threshold=.95, phase_index_in_latest_frame=35,
                rising_reads_latest_frame_only=True, standing_reads_all_frames=True)
    finally:
        env.close()
    args.output.mkdir(parents=True,exist_ok=True)
    traced.save(str(args.output/"actor_simulation_only.ts"))
    if estimates_velocity:
        class Estimator(torch.nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.register_buffer('indices', layers.sensor_indices.clone())
                self.network = layers.velocity_estimator

            def forward(self, obs):
                return self.network(obs.index_select(1, self.indices))

        estimator=Estimator(policy.mlp_extractor.policy_net).eval()
        traced_estimator=torch.jit.trace(estimator, torch.zeros(1, observation_dim))
        with torch.no_grad():
            sample=torch.from_numpy(observations[:, :observation_dim].copy())
            error=float((traced_estimator(sample)-policy.mlp_extractor.policy_net.estimate_velocity(sample)).abs().max())
        if error > 1e-5:
            raise RuntimeError('Velocity estimator export parity failed')
        contract['velocity_estimator']['export_max_abs_error_m_s'] = error
        traced_estimator.save(str(args.output/'velocity_estimator.ts'))
    (args.output/"interface.json").write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(contract,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
