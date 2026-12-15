"""Manager-based fault-tolerant locomotion environments (ManagerBasedRLEnv).

Registered as FaultLocomotion-<Robot>-{Flat, Rough-Blind, Rough-Vision}.
"""

import gymnasium as gym

from . import agents
from .go2_env_cfg import Go2FlatEnvCfg, Go2RoughBlindEnvCfg, Go2RoughVisionEnvCfg
from .pegasus_env_cfg import PegasusFlatEnvCfg, PegasusRoughBlindEnvCfg, PegasusRoughVisionEnvCfg

_ENVS = {
    "Go2": (Go2FlatEnvCfg, Go2RoughBlindEnvCfg, Go2RoughVisionEnvCfg),
    "Pegasus": (PegasusFlatEnvCfg, PegasusRoughBlindEnvCfg, PegasusRoughVisionEnvCfg),
}

for _robot, (_flat, _rough_blind, _rough_vision) in _ENVS.items():
    for _variant, _cfg, _runner in (
        ("Flat", _flat, "FlatPPORunnerCfg"),
        ("Rough-Blind", _rough_blind, "RoughPPORunnerCfg"),
        ("Rough-Vision", _rough_vision, "RoughPPORunnerCfg"),
    ):
        gym.register(
            id=f"FaultLocomotion-{_robot}-{_variant}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _cfg,
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_runner}",
            },
        )
