"""Rehearsal changes only actor parameters and saves ordinary playback policies."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source'))
from climber_legged_rl.ppo_replay import DemonstrationReplayPPO, YawCommandAuxPPO, yaw_command_targets


class ReplayTests(unittest.TestCase):
    def test_backtracking_accepts_only_a_smaller_valid_actor_and_resets_moments(self):
        self.model._replay_settings['prone_gate_backtracks'] = 3
        previous = [p.detach().clone() for p in self.model._replay_parameters]
        with torch.no_grad():
            for p in self.model._replay_parameters:
                p.add_(1.)
                self.model.policy.optimizer.state[p] = {'step': 1}
                self.model._replay_optimizer.state[p] = {'step': 1}
        with patch.object(self.model, '_passes_prone_gate', side_effect=[False, False, True]) as gate:
            fraction = self.model._gate_actor_update(previous)
        self.assertEqual(fraction, .25)
        self.assertEqual(gate.call_count, 3)
        for parameter, old in zip(self.model._replay_parameters, previous):
            torch.testing.assert_close(parameter, old + .25)
            self.assertNotIn(parameter, self.model.policy.optimizer.state)
            self.assertNotIn(parameter, self.model._replay_optimizer.state)

    def test_backtracking_exhaustion_restores_exact_original_actor(self):
        self.model._replay_settings['prone_gate_backtracks'] = 2
        previous = [p.detach().clone() for p in self.model._replay_parameters]
        with torch.no_grad():
            for parameter in self.model._replay_parameters:
                parameter.add_(1.)
        with patch.object(self.model, '_passes_prone_gate', return_value=False) as gate:
            self.assertEqual(self.model._gate_actor_update(previous), 0.)
        self.assertEqual(gate.call_count, 3)
        for parameter, old in zip(self.model._replay_parameters, previous):
            torch.testing.assert_close(parameter, old, rtol=0, atol=0)

    def test_invalid_backtracking_settings_fail_early(self):
        for value in (-1, 5, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.model.configure_replay((self.x, self.y, np.ones(32)/32),
                    dict(self.settings, prone_gate_backtracks=value), 9)
        with self.assertRaisesRegex(ValueError, 'requires prone protection'):
            self.model.configure_replay((self.x, self.y, np.ones(32)/32),
                dict(self.settings, prone_gate_backtracks=1), 9)

    def test_prone_protection_gate_runs_without_random_pushes(self):
        self.model._gate_model='model.xml';self.model._gate_config='config.yaml'
        push=SimpleNamespace(enabled=True)
        def step(action):
            self.assertFalse(push.enabled)
            return np.zeros(3,dtype=np.float32),0.,False,True,dict(combined_success=True)
        closed=[]
        env=SimpleNamespace(push=push,pose_bank=[{}],
            reset=lambda **kwargs:(np.zeros(3,dtype=np.float32),{}),step=step,close=lambda:closed.append(True))
        with patch('climber_legged_rl.mujoco_env.make_mujoco_env',return_value=env):
            self.assertTrue(self.model._passes_prone_gate())
        self.assertEqual(closed,[True])

    def setUp(self):
        torch.set_num_threads(1)
        self.env = gym.make('Pendulum-v1')
        self.model = DemonstrationReplayPPO('MlpPolicy', self.env, n_steps=8, batch_size=8,
            n_epochs=1, device='cpu', seed=9)
        self.x = np.zeros((32, 3), dtype=np.float32)
        self.y = np.full((32, 1), .25, dtype=np.float32)
        self.settings = dict(updates_per_rollout=4, batch_size=16, learning_rate=1e-3)
        self.model.configure_replay((self.x, self.y, np.ones(32)/32), self.settings, 9)

    def tearDown(self):
        self.env.close()

    def test_actor_replay_does_not_modify_value_or_exploration_parameters(self):
        before = {k:v.clone() for k,v in self.model.policy.state_dict().items()}
        loss = self.model.replay_update()
        after = self.model.policy.state_dict()
        self.assertTrue(np.isfinite(loss))
        for key in before:
            if 'value_net' in key or key == 'log_std':
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(before[k], v) for k,v in after.items() if 'action_net' in k))

    def test_combined_update_runs_and_checkpoint_loads_without_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            self.model.learn(total_timesteps=16)
            self.assertIn('train/demonstration_mse', self.model.logger.name_to_value)
            path=Path(directory)/'policy.zip'
            self.model.save(path)
            loaded=PPO.load(path, device='cpu')
            self.assertFalse(hasattr(loaded, '_replay_x'))
            expected,_=self.model.predict(self.x[:1], deterministic=True)
            actual,_=loaded.predict(self.x[:1], deterministic=True)
            np.testing.assert_array_equal(actual, expected)

    def test_rejects_observation_mapping_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            self.model.configure_replay((np.zeros((32,4),dtype=np.float32),self.y,np.ones(32)/32),self.settings,9)

    def test_failed_prone_gate_restores_actor_but_retains_critic_learning(self):
        self.model._success_gate = True
        before = {k:v.clone() for k,v in self.model.policy.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            with patch.object(self.model, '_passes_prone_gate', return_value=False):
                self.model.learn(total_timesteps=16)
            after = self.model.policy.state_dict()
            actor_keys = [k for k in before if 'policy_net' in k or 'action_net' in k]
            for key in actor_keys:
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
            self.assertTrue(any(not torch.equal(before[k], v) for k,v in after.items() if 'value_net' in k))
            self.assertEqual(self.model.logger.name_to_value['train/prone_actor_update_accepted'], 0.)
            for parameter in self.model._replay_parameters:
                self.assertNotIn(parameter, self.model.policy.optimizer.state)
                self.assertNotIn(parameter, self.model._replay_optimizer.state)
            path = Path(directory) / 'gated_policy.zip'
            self.model.save(path)
            loaded = PPO.load(path, device='cpu')
            self.assertFalse(hasattr(loaded, '_success_gate'))
            self.assertFalse(hasattr(loaded, '_gate_model'))
            self.assertFalse(hasattr(loaded, '_replay_x'))

    def test_successful_prone_gate_accepts_actor_update(self):
        self.model._success_gate = True
        before = self.model.policy.action_net.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            with patch.object(self.model, '_passes_prone_gate', return_value=True):
                self.model.learn(total_timesteps=8)
            self.assertFalse(torch.equal(before, self.model.policy.action_net.weight))
            self.assertEqual(self.model.logger.name_to_value['train/prone_actor_update_accepted'], 1.)


class _YawEnv(gym.Env):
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
        return self._observation(), 0., False, False, {}


class YawCommandAuxTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = _YawEnv()
        self.task = dict(velocity_tracking=True, wheel_command_layout='v_yaw',
            yaw_feedforward=dict(enabled=False, gain=.6, speed_attenuation=1.6),
            yaw_bootstrap=dict(enabled=False))
        self.settings = dict(enabled=True, updates_per_rollout=4, batch_size=16,
                             learning_rate=1e-3, anchor_weight=1.0)
        self.model = self._model()

    def _model(self):
        model = YawCommandAuxPPO('MlpPolicy', self.env, n_steps=8, batch_size=8,
                                 n_epochs=1, device='cpu', seed=9)
        model.configure_yaw_imitation(self.settings, self.task, 9)
        return model

    def tearDown(self):
        self.env.close()

    def test_command_targets_recover_units_sign_attenuation_and_clip(self):
        obs = np.zeros((4, 36), dtype=np.float32)
        obs[:, 6] = [0., .6, -.6, 0.]
        obs[:, 7] = [.075, .075, -.075, 10.]
        target = yaw_command_targets(obs, self.task['yaw_feedforward'])
        np.testing.assert_allclose(target[:3], [.18, .6/1.48*.3, -.6/1.48*.3], rtol=1e-6)
        self.assertEqual(target[3], 1.)

    def test_auxiliary_update_changes_only_actor_and_learns_teacher(self):
        rng = np.random.default_rng(4)
        obs = rng.uniform(-.1, .1, (32, 36)).astype(np.float32)
        obs[:, 7] = rng.uniform(-.075, .075, 32)
        before = {k: v.clone() for k, v in self.model.policy.state_dict().items()}
        initial = self.model.yaw_imitation_update(obs)['yaw_rmse']
        for _ in range(20):
            final = self.model.yaw_imitation_update(obs)
        self.assertLess(final['yaw_rmse'], initial)
        for key, value in self.model.policy.state_dict().items():
            if 'value_net' in key or key == 'log_std':
                torch.testing.assert_close(before[key], value, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(before[k], v)
            for k, v in self.model.policy.state_dict().items() if 'action_net' in k))

    def test_checkpoint_restores_auxiliary_state_and_plain_ppo_playback(self):
        with tempfile.TemporaryDirectory() as directory:
            self.model.set_logger(configure(directory, []))
            self.model.learn(total_timesteps=16)
            for key in ('train/yaw_aux_loss', 'train/yaw_a5_rmse', 'train/yaw_anchor_rmse'):
                self.assertIn(key, self.model.logger.name_to_value)
            path = Path(directory)/'policy.zip'
            self.model.save(path)
            expected, _ = self.model.predict(np.zeros(36, dtype=np.float32), deterministic=True)
            plain = PPO.load(path, device='cpu')
            actual, _ = plain.predict(np.zeros(36, dtype=np.float32), deterministic=True)
            np.testing.assert_array_equal(actual, expected)
            loaded = YawCommandAuxPPO.load(path, env=self.env, device='cpu')
            loaded.configure_yaw_imitation(self.settings, self.task, 99, restore_optimizer=True)
            self.assertTrue(loaded._yaw_aux_optimizer.state)
            self.assertEqual(loaded._yaw_aux_rng.bit_generator.state,
                             self.model._yaw_aux_rng.bit_generator.state)

    def test_rejects_external_teacher_and_wrong_observation_layout(self):
        task = dict(self.task, yaw_feedforward=dict(self.task['yaw_feedforward'], enabled=True))
        with self.assertRaisesRegex(ValueError, 'enabled=false'):
            self.model.configure_yaw_imitation(self.settings, task, 9)
        model = YawCommandAuxPPO('MlpPolicy', gym.make('Pendulum-v1'), n_steps=8,
                                 batch_size=8, device='cpu')
        with self.assertRaisesRegex(ValueError, '36-input'):
            model.configure_yaw_imitation(self.settings, self.task, 9)
