"""Terrain levels of the rough envs, by failure type.

At every reset each env gets a random terrain level (row of the terrain generator, its column is kept) up to a
maximum that depends on its failure type (commands.JointFailureCommand.failure_type): all the levels without failures,
up to max_level / single_leg_level_divisor with one failed leg (or some failed joints), up to
max_level / two_legs_level_divisor with two failed legs.

The curriculum manager runs the term at every reset before the reset events, so the new env origins are used by the
root state reset (events.reset_root_state_locomotion). It needs the terrain generated as a curriculum (rows = levels,
cols = types): the env cfg sets terrain_generator.curriculum when the term is active.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .utils import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class failure_terrain_levels(ManagerTermBase):
    """See the module docstring. Logged as Curriculum/<term name>/terrain_levels."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.terrain = env.scene.terrain
        generator_cfg = self.terrain.cfg.terrain_generator
        if generator_cfg is None or not generator_cfg.curriculum:
            raise ValueError("The terrain levels by failure type need a terrain generator with curriculum=True")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        failure_command_name: str = "joint_failure",
        single_leg_level_divisor: float = 2.0,
        two_legs_level_divisor: float = 3.5,
    ) -> dict[str, float]:
        ids = resolve_env_ids(env, env_ids)
        failure = env.command_manager.get_term(failure_command_name)
        failure_type = failure.failure_type[ids]
        two_legs_down = failure.type_two_legs_down[failure_type]

        max_level = self.terrain.max_terrain_level
        num_levels = torch.full_like(failure_type, max_level)
        num_levels[failure_type != 0] = int(max_level // single_leg_level_divisor)
        num_levels[two_legs_down] = int(max_level // two_legs_level_divisor)
        levels = (torch.rand(len(ids), device=env.device) * num_levels.clamp(min=1)).long()

        self.terrain.terrain_levels[ids] = levels
        self.terrain.env_origins[ids] = self.terrain.terrain_origins[levels, self.terrain.terrain_types[ids]]
        return {"terrain_levels": torch.mean(self.terrain.terrain_levels.float()).item()}
