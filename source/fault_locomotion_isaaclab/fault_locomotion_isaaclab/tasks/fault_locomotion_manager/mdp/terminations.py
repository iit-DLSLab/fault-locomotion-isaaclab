"""Termination terms of the fault locomotion env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .utils import feet_contacts, legs_down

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


def time_out_before_max_length(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Time out one step before the maximum episode length (episodes of max_episode_length - 1 steps)."""
    return env.episode_length_buf >= env.max_episode_length - 1
