import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
from climber_legged_rl.mujoco_env import make_mujoco_env

CONFIG = ROOT / 'configs/robot/cad_balance_spring208_phase3d1_velocity_yaw_residual.yaml'
MODEL = ROOT / 'outputs/cad_balance_spring208_phase3d1_velocity_yaw_residual/robot_experiment.xml'


@unittest.skipUnless(MODEL.is_file(), 'run prepare_cad_dynamics.py for the yaw residual experiment first')
class WheelCommandSlewTests(unittest.TestCase):
    def _env(self, directory, limit):
        config = yaml.safe_load(CONFIG.read_text())
        config['control']['wheel_command_slew_limit'] = limit
        # The evaluation path applies the worst-case action delay, which would hide the
        # per-step ramp this test measures.
        if 'robustness' in config:
            config['robustness']['action_delay_steps'] = [0, 0]
        path = Path(directory) / 'config.yaml'
        path.write_text(yaml.safe_dump(config, allow_unicode=True))
        return make_mujoco_env(MODEL, path)

    def test_default_is_unlimited(self):
        env = make_mujoco_env(MODEL, CONFIG)
        try:
            self.assertIsNone(env.unwrapped.wheel_command_slew_limit)
        finally:
            env.close()

    def test_limit_bounds_each_applied_wheel_step(self):
        with tempfile.TemporaryDirectory() as directory:
            env = self._env(directory, 0.05)
            try:
                env.reset(seed=7)
                action = np.array([0., 0., 0., 0., 0.6, 0.2], dtype=np.float32)
                previous = env.unwrapped.observed_wheel_actions.copy()
                for _ in range(6):
                    env.step(action)
                    current = env.unwrapped.observed_wheel_actions.copy()
                    self.assertLessEqual(abs(np.mean(current) - np.mean(previous)), 0.05 + 1e-9)
                    # The differential must pass through immediately.
                    self.assertAlmostEqual(float(current[1] - current[0]), 0.4, places=6)
                    previous = current
                np.testing.assert_allclose(previous, [0.1, 0.5], atol=1e-9)
            finally:
                env.close()

    def test_invalid_limit_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'slew_limit must be finite and positive'):
                self._env(directory, 0.0)


if __name__ == '__main__':
    unittest.main()
