"""Optional supervised rehearsal after PPO updates; never used during playback."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from stable_baselines3 import PPO

from .mujoco_model import ROOT, load_config


def load_demonstration_replay(settings, config, model_path):
    dataset = (ROOT / settings['dataset']).resolve()
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != settings['dataset_sha256']:
        raise ValueError('Demonstration dataset hash mismatch')
    report_path = dataset.parent / 'imitation_report.json'
    report = json.loads(report_path.read_text())
    source = load_config(dataset.parent / 'config.yaml')
    if report['model_sha256'] != hashlib.sha256(Path(model_path).read_bytes()).hexdigest():
        raise ValueError('Demonstration physical model differs')
    for key in ('control', 'physics', 'spring'):
        if source[key] != config[key]:
            raise ValueError('Demonstration configuration differs: ' + key)
    for key in ('policy_control', 'dynamic_control', 'rearward_offsets_m'):
        if source['getup'][key] != config['getup'][key]:
            raise ValueError('Demonstration action or initial-state mapping differs: ' + key)
    if not settings.get('successful_expert_only'):
        raise ValueError('Replay requires the successful expert prefix')
    outcomes = [r for r in report['expert_outcomes'] if r['mode'] == 'folded']
    if not outcomes or not all(r['success'] for r in outcomes):
        raise ValueError('Expert prone trajectories must all succeed')
    count = int(report['stages'][0]['samples'])
    with np.load(dataset, allow_pickle=False) as data:
        x = np.asarray(data['observations'][:count], dtype=np.float32)
        y = np.asarray(data['actions'][:count], dtype=np.float32)
        w = np.asarray(data['weights'][:count], dtype=np.float64)
    if (count < 1 or x.shape != (count, 36) or y.shape != (count, 6)
            or w.shape != (count,) or not all(np.isfinite(a).all() for a in (x, y, w))
            or (w <= 0).any() or (np.abs(y) > 1.000001).any()):
        raise ValueError('Invalid expert replay arrays')
    for key in ('updates_per_rollout', 'batch_size'):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError('Invalid replay setting: ' + key)
    if not np.isfinite(settings['learning_rate']) or settings['learning_rate'] <= 0:
        raise ValueError('Invalid replay learning rate')
    provenance = dict(dataset=str(dataset.relative_to(ROOT)), dataset_sha256=digest,
        report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        expert_samples=count, successful_expert_only=True, runtime_reference_assistance=False)
    return (x, y, w / w.sum()), provenance


class DemonstrationReplayPPO(PPO):
    """Standard PPO followed by a few actor-only supervised replay updates."""
    def configure_replay(self, arrays, settings, seed, config_path=None, model_path=None):
        x, y, probabilities = arrays
        backtracks = settings.get('prone_gate_backtracks', 0)
        if type(backtracks) is not int or not 0 <= backtracks <= 4:
            raise ValueError('prone_gate_backtracks must be an integer in [0,4]')
        if backtracks and not settings.get('preserve_successful_prone', False):
            raise ValueError('Prone gate backtracking requires prone protection')
        if x.shape[1:] != self.observation_space.shape or y.shape[1:] != self.action_space.shape:
            raise ValueError('Replay observation/action dimensions differ')
        self._replay_x = torch.as_tensor(x, device=self.device)
        self._replay_y = torch.as_tensor(y, device=self.device)
        self._replay_probabilities = probabilities
        self._replay_rng = np.random.default_rng(seed)
        self._replay_settings = dict(settings)
        # The MLP actor and critic are separate. No value/std parameters enter this optimizer.
        actor = list(self.policy.mlp_extractor.policy_net.parameters()) + list(self.policy.action_net.parameters())
        self._replay_parameters = actor
        self._replay_optimizer = torch.optim.Adam(actor, lr=settings['learning_rate'])
        self._success_gate = bool(settings.get('preserve_successful_prone', False))
        if self._success_gate:
            if config_path is None or model_path is None:
                raise ValueError('Prone success gate requires the training configuration and physical model')
            self._gate_config = str(config_path)
            self._gate_model = str(model_path)
            if not self._passes_prone_gate():
                raise ValueError('Prone success gate requires a successful initial policy')

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            '_replay_x', '_replay_y', '_replay_probabilities', '_replay_rng',
            '_replay_settings', '_replay_parameters', '_replay_optimizer',
            '_success_gate', '_gate_config', '_gate_model']

    def _passes_prone_gate(self):
        # Training only. Runtime policies have no gate environment or controller.
        from .mujoco_env import make_mujoco_env
        env = make_mujoco_env(self._gate_model, self._gate_config)
        # Protect the original get-up skill independently of randomized push trials.
        # Push recovery is measured separately by the checkpoint-selection callback.
        env.push.enabled = False
        try:
            for pose in list(env.pose_bank):
                env.pose_bank = [pose]
                obs, _ = env.reset(seed=41000, options={'reset_mode': 'folded'})
                while True:
                    action, _ = self.predict(obs, deterministic=True)
                    obs, _, done, truncated, info = env.step(action)
                    if done or truncated:
                        break
                if not info['combined_success']:
                    return False
            return True
        finally:
            env.close()

    def _restore_actor(self, previous):
        with torch.no_grad():
            for parameter, value in zip(self._replay_parameters, previous):
                parameter.copy_(value)
                # Discard moments from rejected actor steps, retain critic learning.
                self.policy.optimizer.state.pop(parameter, None)
                self._replay_optimizer.state.pop(parameter, None)

    def _gate_actor_update(self, previous):
        if self._passes_prone_gate():
            return 1.0
        candidate = [p.detach().clone() for p in self._replay_parameters]
        for attempt in range(1, self._replay_settings.get('prone_gate_backtracks', 0) + 1):
            fraction = .5 ** attempt
            with torch.no_grad():
                for parameter, old, new in zip(self._replay_parameters, previous, candidate):
                    parameter.copy_(old + fraction * (new - old))
            if self._passes_prone_gate():
                # Moments describe the full rejected step, not the smaller accepted one.
                for parameter in self._replay_parameters:
                    self.policy.optimizer.state.pop(parameter, None)
                    self._replay_optimizer.state.pop(parameter, None)
                return fraction
        self._restore_actor(previous)
        return 0.0

    def replay_update(self):
        settings = self._replay_settings
        losses = []
        for _ in range(settings['updates_per_rollout']):
            indices = self._replay_rng.choice(len(self._replay_x), settings['batch_size'],
                                               p=self._replay_probabilities)
            mean = self.policy.get_distribution(self._replay_x[indices]).distribution.mean
            loss = (mean - self._replay_y[indices]).square().mean()
            self._replay_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._replay_parameters, self.max_grad_norm)
            self._replay_optimizer.step()
            losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def train(self):
        if not hasattr(self, '_replay_settings'):
            raise RuntimeError('Configure training-only demonstration replay before learning')
        previous = ([p.detach().clone() for p in self._replay_parameters]
                    if self._success_gate else None)
        super().train()
        self.logger.record('train/demonstration_mse', self.replay_update())
        self.logger.record('train/demonstration_updates', self._replay_settings['updates_per_rollout'])
        if self._success_gate:
            fraction = self._gate_actor_update(previous)
            accepted = fraction > 0
            self.logger.record('train/prone_actor_update_accepted', float(accepted))
            self.logger.record('train/prone_actor_update_fraction', fraction)
            print('PRONE_ACTOR_UPDATE ' + ('accepted fraction='+str(fraction) if accepted else 'rejected; restored previous successful actor'), flush=True)


def yaw_command_targets(observations, feedforward):
    """Map single-frame velocity observations to the validated differential action."""
    observations = np.asarray(observations, dtype=np.float32).reshape(-1, 36)
    gain = float(feedforward.get('gain', 0.6))
    attenuation = float(feedforward.get('speed_attenuation', 1.6))
    if not np.isfinite(gain) or gain <= 0 or not np.isfinite(attenuation) or attenuation < 0:
        raise ValueError('Invalid yaw command teacher gain or speed attenuation')
    forward = observations[:, 6] / 2.0
    yaw = observations[:, 7] / 0.25
    return np.clip(gain / (1.0 + attenuation * np.abs(forward)) * yaw, -1.0, 1.0).astype(np.float32)


class YawCommandAuxPPO(PPO):
    """PPO with an on-policy actor-only yaw command supervision update."""

    def _yaw_actor_parameters(self):
        return (list(self.policy.mlp_extractor.policy_net.parameters())
                + list(self.policy.action_net.parameters()))

    def configure_yaw_imitation(self, settings, task, seed, restore_optimizer=False):
        enabled = settings.get('enabled', False)
        if type(enabled) is not bool:
            raise ValueError('Yaw command imitation enabled must be a boolean')
        self.yaw_imitation_settings = dict(settings)
        self._yaw_aux_optimizer = None
        if not enabled:
            return None
        if self.observation_space.shape != (36,) or self.action_space.shape != (6,):
            raise ValueError('Yaw command imitation requires one 36-input frame and six actions')
        if not task.get('velocity_tracking') or task.get('wheel_command_layout') != 'v_yaw':
            raise ValueError('Yaw command imitation requires the v_yaw velocity task')
        feedforward = task.get('yaw_feedforward', {})
        if feedforward.get('enabled', False):
            raise ValueError('Yaw command imitation training requires yaw_feedforward.enabled=false')
        if task.get('yaw_bootstrap', {}).get('enabled', False):
            raise ValueError('Yaw command imitation training requires yaw_bootstrap.enabled=false')
        for key in ('updates_per_rollout', 'batch_size'):
            if type(settings.get(key)) is not int or settings[key] < 1:
                raise ValueError('Invalid yaw command imitation setting: ' + key)
        for key, allow_zero in (('learning_rate', False), ('anchor_weight', True)):
            value = float(settings[key])
            if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                raise ValueError('Invalid yaw command imitation setting: ' + key)
        self._yaw_aux_gain = float(feedforward.get('gain', 0.6))
        self._yaw_aux_attenuation = float(feedforward.get('speed_attenuation', 1.6))
        # Validate the shared teacher formula before starting a run.
        yaw_command_targets(np.zeros((1, 36), dtype=np.float32), feedforward)
        self._yaw_aux_parameters = self._yaw_actor_parameters()
        self._yaw_aux_optimizer = torch.optim.Adam(self._yaw_aux_parameters, lr=settings['learning_rate'])
        self._yaw_aux_rng = np.random.default_rng(seed)
        if restore_optimizer and hasattr(self, 'yaw_imitation_state'):
            state = self.yaw_imitation_state
            self._yaw_aux_optimizer.load_state_dict(state['optimizer'])
            self._yaw_aux_rng.bit_generator.state = state['rng']
        return dict(gain=self._yaw_aux_gain, speed_attenuation=self._yaw_aux_attenuation,
                    target='clip(gain/(1+speed_attenuation*abs(obs[6]/2))*(obs[7]/0.25),-1,1)')

    def yaw_imitation_update(self, observations):
        if self._yaw_aux_optimizer is None:
            raise RuntimeError('Configure yaw command imitation before learning')
        observations = np.asarray(observations, dtype=np.float32)
        targets = yaw_command_targets(observations, dict(gain=self._yaw_aux_gain,
            speed_attenuation=self._yaw_aux_attenuation))
        x = torch.as_tensor(observations.reshape(-1, 36), device=self.device)
        y = torch.as_tensor(targets, device=self.device)
        with torch.no_grad():
            anchor = self.policy.get_distribution(x).distribution.mean.detach()
        settings = self.yaw_imitation_settings
        losses, yaw_errors, anchor_errors = [], [], []
        for _ in range(settings['updates_per_rollout']):
            indices = self._yaw_aux_rng.integers(0, len(x), size=settings['batch_size'])
            mean = self.policy.get_distribution(x[indices]).distribution.mean
            yaw_error = (mean[:, 5] - y[indices]).square()
            anchor_error = (mean[:, :5] - anchor[indices, :5]).square().mean(dim=1)
            loss = yaw_error.mean() + float(settings['anchor_weight']) * anchor_error.mean()
            self._yaw_aux_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._yaw_aux_parameters, self.max_grad_norm)
            self._yaw_aux_optimizer.step()
            losses.append(float(loss.detach()))
            yaw_errors.append(float(yaw_error.mean().detach()))
            anchor_errors.append(float(anchor_error.mean().detach()))
        return dict(loss=float(np.mean(losses)), yaw_rmse=float(np.sqrt(np.mean(yaw_errors))),
                    anchor_rmse=float(np.sqrt(np.mean(anchor_errors))))

    def train(self):
        enabled = getattr(self, 'yaw_imitation_settings', {}).get('enabled', False)
        if enabled and self._yaw_aux_optimizer is None:
            raise RuntimeError('Configure yaw command imitation before resuming training')
        super().train()
        if enabled:
            metrics = self.yaw_imitation_update(self.rollout_buffer.observations)
            self.logger.record('train/yaw_aux_loss', metrics['loss'])
            self.logger.record('train/yaw_a5_rmse', metrics['yaw_rmse'])
            self.logger.record('train/yaw_anchor_rmse', metrics['anchor_rmse'])
            self.logger.record('train/yaw_aux_updates', self.yaw_imitation_settings['updates_per_rollout'])

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            '_yaw_aux_optimizer', '_yaw_aux_parameters', '_yaw_aux_rng',
            '_yaw_aux_gain', '_yaw_aux_attenuation']

    def save(self, path, exclude=None, include=None):
        def cpu(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu(v) for v in value]
            if isinstance(value, tuple):
                return tuple(cpu(v) for v in value)
            return value
        if getattr(self, '_yaw_aux_optimizer', None) is not None:
            self.yaw_imitation_state = dict(
                optimizer=cpu(self._yaw_aux_optimizer.state_dict()),
                rng=self._yaw_aux_rng.bit_generator.state)
        return super().save(path, exclude=exclude, include=include)
