import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from climber_legged_rl.yaw_residual import (YawResidualPPO, YawResidualPolicy,
                                             copy_parent_policy)


class _Env(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-10., 10., shape=(36,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(6,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._observation(), {}

    def _observation(self):
        obs = np.zeros(36, dtype=np.float32)
        obs[7] = .075
        return obs

    def step(self, action):
        # An action-dependent reward gives the PPO stage a real gradient so the
        # train-parent test can observe the actor moving.
        return self._observation(), float(action[4]), False, False, {}


class YawResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = _Env()
        kwargs = dict(n_steps=8, batch_size=8, n_epochs=1, device='cpu', seed=12,
                      policy_kwargs=dict(net_arch=dict(pi=[32, 16], vf=[32, 16])))
        self.parent = PPO('MlpPolicy', self.env, **kwargs)
        policy_kwargs = dict(self.parent.policy_kwargs, yaw_residual_hidden_dims=[16],
                             yaw_residual_limit=.3)
        self.model = YawResidualPPO(YawResidualPolicy, self.env, policy_kwargs=policy_kwargs,
                                    **{k: v for k, v in kwargs.items() if k != 'policy_kwargs'})
        copy_parent_policy(self.parent.policy, self.model.policy)
        self.task = dict(velocity_tracking=True, wheel_command_layout='v_yaw',
            yaw_feedforward=dict(enabled=False, gain=.6, speed_attenuation=1.6),
            yaw_bootstrap=dict(enabled=False))
        self.settings = dict(enabled=True, updates_per_rollout=4, batch_size=16,
                             learning_rate=1e-3, anchor_weight=0.0)

    def tearDown(self):
        self.env.close()

    def test_zero_initialized_branch_preserves_parent_then_freezes_it(self):
        obs = np.random.default_rng(3).uniform(-1, 1, 36).astype(np.float32)
        expected, _ = self.parent.predict(obs, deterministic=True)
        actual, _ = self.model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(actual, expected)
        self.model.configure_yaw_imitation(self.settings, self.task, 12)
        self.assertFalse(self.model.policy.action_net.weight.requires_grad)
        self.assertFalse(self.model.policy.mlp_extractor.policy_net[0].weight.requires_grad)
        self.assertFalse(self.model.policy.log_std.requires_grad)
        self.assertTrue(self.model.policy.yaw_residual_net[-1].weight.requires_grad)
        self.assertTrue(self.model.policy.value_net.weight.requires_grad)

    def test_auxiliary_update_only_changes_yaw_action(self):
        self.model.configure_yaw_imitation(self.settings, self.task, 12)
        rng = np.random.default_rng(4)
        obs = rng.uniform(-.1, .1, (32, 36)).astype(np.float32)
        obs[:, 7] = rng.uniform(-.075, .075, 32)
        before, _ = self.model.predict(obs, deterministic=True)
        before_state = {k: v.clone() for k, v in self.model.policy.state_dict().items()}
        initial = self.model.yaw_imitation_update(obs)['yaw_rmse']
        for _ in range(20):
            final = self.model.yaw_imitation_update(obs)
        after, _ = self.model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(after[:, :5], before[:, :5])
        self.assertLess(final['yaw_rmse'], initial)
        for key, value in self.model.policy.state_dict().items():
            if not key.startswith('yaw_residual_net.'):
                torch.testing.assert_close(before_state[key], value, rtol=0, atol=0)

    def test_residual_is_bounded(self):
        with torch.no_grad():
            self.model.policy.yaw_residual_net[-1].bias.fill_(10.)
        obs = torch.zeros(1, 36)
        base = self.parent.policy.get_distribution(obs).distribution.mean
        combined = self.model.policy.get_distribution(obs).distribution.mean
        self.assertAlmostEqual(float((combined[:, 5] - base[:, 5])[0]), .3, places=5)

    def test_ppo_stage_leaves_residual_actor_unchanged(self):
        self.model.configure_yaw_imitation(self.settings, self.task, 12)
        self.model.yaw_imitation_update = lambda observations: dict(loss=0., yaw_rmse=0., anchor_rmse=0.)
        before = {k: v.clone() for k, v in self.model.policy.yaw_residual_net.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            self.model.learn(total_timesteps=16)
        for key, value in self.model.policy.yaw_residual_net.state_dict().items():
            torch.testing.assert_close(before[key], value, rtol=0, atol=0)

    def test_learn_and_resume_keep_parent_actor_fixed(self):
        self.model.configure_yaw_imitation(self.settings, self.task, 12)
        before = {k: v.clone() for k, v in self.model.policy.state_dict().items()
                  if not k.startswith('yaw_residual_net.') and 'value_net' not in k}
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            self.model.learn(total_timesteps=16)
            for key, value in self.model.policy.state_dict().items():
                if key in before:
                    torch.testing.assert_close(before[key], value, rtol=0, atol=0)
            path = Path(directory)/'residual.zip'
            self.model.save(path)
            expected, _ = self.model.predict(np.zeros(36, dtype=np.float32), deterministic=True)
            loaded = YawResidualPPO.load(path, env=self.env, device='cpu')
            loaded.configure_yaw_imitation(self.settings, self.task, 99, restore_optimizer=True)
            actual, _ = loaded.predict(np.zeros(36, dtype=np.float32), deterministic=True)
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(loaded._yaw_aux_optimizer.state)
            self.assertFalse(loaded.policy.action_net.weight.requires_grad)

    def test_train_parent_actor_option_unlocks_ppo(self):
        settings = dict(self.settings, train_parent_actor=True)
        self.model.configure_yaw_imitation(settings, self.task, 12)
        self.assertTrue(self.model.policy.action_net.weight.requires_grad)
        self.assertTrue(self.model.policy.mlp_extractor.policy_net[0].weight.requires_grad)
        self.assertFalse(self.model.policy.log_std.requires_grad)
        self.assertTrue(self.model.policy.yaw_residual_net[-1].weight.requires_grad)
        # The PPO stage moves the parent actor; the residual branch stays put during
        # it because train() freezes the branch around PPO updates.
        before_actor = self.model.policy.action_net.weight.detach().clone()
        before_residual = {k: v.clone() for k, v in self.model.policy.yaw_residual_net.state_dict().items()}
        self.model.yaw_imitation_update = lambda observations: dict(loss=0., yaw_rmse=0., anchor_rmse=0.)
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            self.model.learn(total_timesteps=16)
        self.assertFalse(torch.equal(before_actor, self.model.policy.action_net.weight.detach()))
        for key, value in self.model.policy.yaw_residual_net.state_dict().items():
            torch.testing.assert_close(before_residual[key], value, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
