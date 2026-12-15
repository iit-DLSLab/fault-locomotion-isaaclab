"""Termination terms of the fault locomotion env."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

from .utils import feet_contacts, legs_down, resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def illegal_contact_with_failures(
    env: ManagerBasedRLEnv,
    base_cfg: SceneEntityCfg,
    hips_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    failure_command_name: str = "joint_failure",
) -> torch.Tensor:
    """Base or hip contacts (total force norm above the threshold over the sensor history).

    With two or more failed legs only the hips of the working legs count, and the base contacts are ignored when the
    robot walks on its front legs (both rear legs failed)."""
    contact_sensor = env.scene.sensors[base_cfg.name]
    base_contact = torch.any(feet_contacts(contact_sensor, base_cfg.body_ids, threshold), dim=1)
    hips_contact = feet_contacts(contact_sensor, hips_cfg.body_ids, threshold)

    down = legs_down(env, failure_command_name)
    num_legs_down = down.sum(dim=1)
    rl_rr_down = down[:, 2] & down[:, 3] & (num_legs_down == 2)

    died = base_contact | torch.any(hips_contact, dim=1)
    two_legs_died = torch.any(hips_contact & ~down, dim=1) | (base_contact & ~rl_rr_down)
    return torch.where(num_legs_down >= 2, two_legs_died, died)


class random_length_time_out(ManagerTermBase):
    """Time out at a random length of each episode, sampled at every reset uniformly in [min_episode_length_s,
    episode_length_s] (the time out comes one step before the sampled length, as with a fixed length).

    The random lengths spread the resets in time. With a fixed length the envs that fall together at the start of the
    training (e.g. the ones with a failed leg) keep timing out together: every rollout sees them at the same time of
    their episode, and the episode logs oscillate with the period of an episode.

    The sampled lengths (:attr:`max_episode_lengths`) drive the episode schedule of the commands (velocity changes and
    stop, failure while walking), see utils.max_episode_lengths. They are sampled by the termination manager, which is
    reset after the command manager: at reset the commands only see the start of the new episode, before any event of
    the schedule, so min_episode_length_s must leave room for the whole schedule (checked here)."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.min_length = int(math.ceil(cfg.params["min_episode_length_s"] / env.step_dt))
        if not 1 < self.min_length <= env.max_episode_length:
            raise ValueError(
                f"min_episode_length_s ({cfg.params['min_episode_length_s']}) must be in (step_dt,"
                f" episode_length_s ({env.max_episode_length_s})]."
            )
        # The schedule of the commands counts the steps before the time out: it must fit in the shortest episode
        schedule_steps = [0]
        for name in env.command_manager.active_terms:
            term_cfg = env.command_manager.get_term(name).cfg
            schedule_steps += list(getattr(term_cfg, "resample_steps", ())) + list(getattr(term_cfg, "rest_steps", ()))
            schedule_steps.append(getattr(term_cfg, "onset_steps_before_time_out", 0))
        if self.min_length <= max(schedule_steps) + 1:
            raise ValueError(
                f"min_episode_length_s ({cfg.params['min_episode_length_s']}) is shorter than the episode schedule of"
                f" the commands ({max(schedule_steps)} steps before the time out)."
            )
        self.max_episode_lengths = torch.full(
            (env.num_envs,), env.max_episode_length, dtype=torch.long, device=env.device
        )

    def reset(self, env_ids=None):
        ids = resolve_env_ids(self._env, env_ids)
        self.max_episode_lengths[ids] = torch.randint(
            self.min_length, self._env.max_episode_length + 1, (ids.numel(),), device=self._env.device
        )

    def __call__(self, env: ManagerBasedRLEnv, min_episode_length_s: float) -> torch.Tensor:
        return env.episode_length_buf >= self.max_episode_lengths - 1
