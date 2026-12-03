"""Frozen parent actor with a separately trained, bounded yaw residual branch."""
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

from .ppo_replay import YawCommandAuxPPO


class YawResidualPolicy(ActorCriticPolicy):
    def __init__(self, *args, yaw_residual_hidden_dims=(32,), yaw_residual_limit=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        limit = float(yaw_residual_limit)
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError('Yaw residual limit must be finite and positive')
        dimensions = tuple(int(d) for d in yaw_residual_hidden_dims)
        if not dimensions or any(d < 1 for d in dimensions):
            raise ValueError('Yaw residual hidden dimensions must be positive')
        layers = []
        inputs = self.features_dim
        for dimension in dimensions:
            layers.extend((nn.Linear(inputs, dimension), nn.ReLU()))
            inputs = dimension
        layers.append(nn.Linear(inputs, 1))
        self.yaw_residual_limit = limit
        self.yaw_residual_net = nn.Sequential(*layers)
        nn.init.zeros_(self.yaw_residual_net[-1].weight)
        nn.init.zeros_(self.yaw_residual_net[-1].bias)
        # ActorCriticPolicy builds its optimizer before this branch is constructed.
        self.optimizer.add_param_group(dict(params=self.yaw_residual_net.parameters()))

    def get_distribution(self, obs):
        base = super().get_distribution(obs)
        mean = base.distribution.mean
        residual = self.yaw_residual_limit * torch.tanh(self.yaw_residual_net(obs))
        mean = torch.cat((mean[:, :5], mean[:, 5:6] + residual), dim=1)
        return self.action_dist.proba_distribution(mean, self.log_std)

    def freeze_parent_actor(self):
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        self.log_std.requires_grad_(False)
        self.yaw_residual_net.requires_grad_(True)


def copy_parent_policy(parent, child):
    incompatible = child.load_state_dict(parent.state_dict(), strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith('yaw_residual_net.')]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError('Yaw residual parent copy changed the base policy: '
                           + str((missing, incompatible.unexpected_keys)))


class YawResidualPPO(YawCommandAuxPPO):
    def _yaw_actor_parameters(self):
        return list(self.policy.yaw_residual_net.parameters())

    def configure_yaw_imitation(self, settings, task, seed, restore_optimizer=False):
        result = super().configure_yaw_imitation(settings, task, seed, restore_optimizer)
        if settings.get('enabled', False):
            if settings.get('train_parent_actor', False):
                # Smoothness fine-tune: PPO shapes the parent actor through the
                # environment reward (including the wheel rate penalty) while the
                # teacher keeps the residual branch anchored. log_std stays frozen
                # so exploration noise cannot drift.
                self.policy.mlp_extractor.policy_net.requires_grad_(True)
                self.policy.action_net.requires_grad_(True)
                self.policy.log_std.requires_grad_(False)
                self.policy.yaw_residual_net.requires_grad_(True)
            else:
                self.policy.freeze_parent_actor()
        return result

    def train(self):
        enabled = getattr(self, 'yaw_imitation_settings', {}).get('enabled', False)
        if not enabled:
            return PPO.train(self)
        if self._yaw_aux_optimizer is None:
            raise RuntimeError('Configure yaw residual before resuming training')
        # PPO updates only the critic. The residual actor is trained by the command
        # teacher below, preventing the no-turn RL optimum from undoing supervision.
        self.policy.yaw_residual_net.requires_grad_(False)
        try:
            PPO.train(self)
        finally:
            self.policy.yaw_residual_net.requires_grad_(True)
        metrics = self.yaw_imitation_update(self.rollout_buffer.observations)
        self.logger.record('train/yaw_aux_loss', metrics['loss'])
        self.logger.record('train/yaw_a5_rmse', metrics['yaw_rmse'])
        self.logger.record('train/yaw_anchor_rmse', metrics['anchor_rmse'])
        self.logger.record('train/yaw_aux_updates', self.yaw_imitation_settings['updates_per_rollout'])
