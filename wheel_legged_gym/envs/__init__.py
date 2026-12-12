"""Environment task registry for Climber wheel-legged RL."""
from __future__ import annotations

try:
    from wheel_legged_gym.envs.climber.climber import ClimberRobot
    from wheel_legged_gym.envs.climber.climber_config import ClimberCfg, ClimberCfgPPO
    from wheel_legged_gym.utils.task_registry import task_registry

    task_registry.register(
        "climber", ClimberRobot, ClimberCfg(), ClimberCfgPPO()
    )
except ImportError as exc:
    # Allows pure-Python tooling and MuJoCo-only sim2sim environments without
    # Isaac Gym / PyTorch to still import climber_physics cleanly.
    if exc.name not in ("isaacgym", "torch"):
        raise
