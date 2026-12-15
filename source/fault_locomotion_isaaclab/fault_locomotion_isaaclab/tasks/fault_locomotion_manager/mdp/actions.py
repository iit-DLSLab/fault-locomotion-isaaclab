"""Joint position action of the fault locomotion policy: noise, varying action space, clip and low-pass filter on the
policy output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelCfg

from .utils import JOINT_TYPES, LEGS, varying_action_source_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class FaultJointPositionAction(JointPositionAction):
    """Joint position targets = default joint positions + scale * filtered(clip(rearrange(noise(action)))).

    Processing of the policy output:
    - the action noise model (gaussian + bias sampled at reset) is applied to the policy output first;
    - with ``varying_action_space`` the actions of the experts with a failure (grouped per leg, working legs first,
      see utils.varying_action_source_ids) are brought to the joint order, using the joint status seen by the policy
      when it computed them (the RMA prediction if used, see commands.JointFailureCommand.policy_joint_status);
    - the action is clipped to +/- ``raw_action_clip``: this clipped action is the "last action" seen by the policy and
      used by the action rate/smoothness rewards (see :attr:`raw_actions`, :attr:`prev_actions`,
      :attr:`prev_prev_actions`);
    - an exponential moving average (``filter_alpha`` on the new action) smooths it before scaling.
    """

    cfg: FaultJointPositionActionCfg

    def __init__(self, cfg: FaultJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._filtered_actions = torch.zeros_like(self._raw_actions)
        self._prev_actions = torch.zeros_like(self._raw_actions)
        self._prev_prev_actions = torch.zeros_like(self._raw_actions)
        self._noise_model = None
        if cfg.noise_model is not None:
            self._noise_model = cfg.noise_model.class_type(cfg.noise_model, num_envs=self.num_envs, device=self.device)
        if cfg.varying_action_space:
            # varying_action_source_ids and the joint status assume all hips, all thighs, all calves
            joint_order = [f"{leg}_{joint_type}_joint" for joint_type in JOINT_TYPES for leg in LEGS]
            if list(self._joint_names) != joint_order:
                raise ValueError(f"The varying action space requires the joint order {joint_order}.")

    @property
    def prev_actions(self) -> torch.Tensor:
        """Clipped action of the previous step."""
        return self._prev_actions

    @property
    def prev_prev_actions(self) -> torch.Tensor:
        """Clipped action of two steps ago."""
        return self._prev_prev_actions

    def process_actions(self, actions: torch.Tensor):
        self._prev_prev_actions[:] = self._prev_actions
        self._prev_actions[:] = self._raw_actions

        if self._noise_model is not None:
            actions = self._noise_model(actions)
        if self.cfg.varying_action_space:
            # Not done in place, otherwise the actions stored by the runner would change too
            policy_joint_status = self._env.command_manager.get_term(self.cfg.failure_command_name).policy_joint_status
            legs_down = ~policy_joint_status.bool().all(dim=2)
            actions = torch.gather(actions, 1, varying_action_source_ids(legs_down))
        if self.cfg.raw_action_clip is not None:
            actions = torch.clamp(actions, -self.cfg.raw_action_clip, self.cfg.raw_action_clip)
        self._raw_actions[:] = actions

        if self.cfg.filter_alpha is not None:
            alpha = self.cfg.filter_alpha
            self._filtered_actions[:] = alpha * self._raw_actions + (1.0 - alpha) * self._filtered_actions
            actions = self._filtered_actions
        else:
            actions = self._raw_actions

        self._processed_actions = actions * self._scale + self._offset
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._filtered_actions[ids] = 0.0
        self._prev_actions[ids] = 0.0
        self._prev_prev_actions[ids] = 0.0
        if self._noise_model is not None:
            self._noise_model.reset(env_ids)


@configclass
class FaultJointPositionActionCfg(JointPositionActionCfg):
    """Configuration of :class:`FaultJointPositionAction`."""

    class_type: type = FaultJointPositionAction

    raw_action_clip: float | None = None
    """The policy output is clipped to +/- this value (before the filter and the scale). None: no clip."""

    filter_alpha: float | None = None
    """Weight of the new action in the exponential moving average (lower is smoother). None: no filter."""

    noise_model: NoiseModelCfg | None = None
    """Noise model applied to the policy output (e.g. gaussian noise + bias sampled at reset). None: no noise."""

    varying_action_space: bool = False
    """The experts with a failure output the actions grouped per leg, working legs first (moe_cfg expert_output_dims).
    Requires the joint order all hips, all thighs, all calves."""

    failure_command_name: str = "joint_failure"
    """The joint failure command term, which gives the joint status seen by the policy."""
