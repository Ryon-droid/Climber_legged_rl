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
class WheelActionRateTests(unittest.TestCase):
    def _env(self, directory, weight):
        config = yaml.safe_load(CONFIG.read_text())
        if weight is not None:
            config['reward']['wheel_action_rate'] = weight
        # The evaluation path applies the worst-case action delay, which would
        # desynchronize the executed action from the one this test issues.
        if 'robustness' in config:
            config['robustness']['action_delay_steps'] = [0, 0]
        path = Path(directory) / 'config.yaml'
        path.write_text(yaml.safe_dump(config, allow_unicode=True))
        return make_mujoco_env(MODEL, path)

    def test_absent_weight_leaves_a_zero_term(self):
        with tempfile.TemporaryDirectory() as directory:
            env = self._env(directory, None)
            try:
                env.reset(seed=7)
                _, _, _, _, info = env.step(np.zeros(6, dtype=np.float32))
                self.assertEqual(info['reward_terms']['wheel_action_rate'], 0.0)
            finally:
                env.close()

    def test_rate_penalizes_only_the_common_wheel_component(self):
        with tempfile.TemporaryDirectory() as directory:
            env = self._env(directory, 2.0)
            try:
                env.reset(seed=7)
                _, _, _, _, info = env.step(np.array([0., 0., 0., 0., 0.5, 0.3], dtype=np.float32))
                # Applied wheels are clip([0.5-0.3, 0.5+0.3]) = [0.2, 0.8]; the common
                # component moves 0 -> 0.5.
                self.assertAlmostEqual(info['reward_terms']['wheel_action_rate'], -2.0 * 0.25, places=6)
                _, _, _, _, info = env.step(np.array([0., 0., 0., 0., 0.5, -0.3], dtype=np.float32))
                # Wheels move [0.2, 0.8] -> [0.8, 0.2]: a pure differential change, exempt.
                self.assertEqual(info['reward_terms']['wheel_action_rate'], 0.0)
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
