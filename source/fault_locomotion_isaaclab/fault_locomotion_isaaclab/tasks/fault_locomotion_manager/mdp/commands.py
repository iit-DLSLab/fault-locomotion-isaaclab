"""Command terms of the fault locomotion env: base velocity, gait (clock of the legs) and joint failures.

Command logic:
- base velocity: uniform in +/- the ranges at reset, a new command ``resample_steps[0]`` steps before the time out, a
  stop from ``rest_steps[0]`` to ``rest_steps[1]`` steps before it, then a new command ``resample_steps[1]`` steps
  before it; ``num_standing_envs`` random envs always stand;
- gait: phase of each leg, advanced at a step frequency that ramps with the commanded speed and held at the phase
  offset while standing. The command is the clock [sin(2 pi phase), cos(2 pi phase)] of the four legs;
- joint failures: each env gets a failure type at the start of the training (FAILURE_TYPES, with the weights of the
  cfg), applied at every reset by zeroing the P and D gains of its joints. The healthy envs get a failure while
  walking, ``onset_steps_before_time_out`` steps before the time out. The command is the joint status (1 working,
  0 failed) in the joint order of the actions.

The joint failures are a command term because they are sampled at reset after the reset events (which randomize the
actuator gains), updated every step before the observations, and observed by the policy.

The command manager updates the terms in the order of the cfg: base_velocity must come before gait.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from .utils import JOINT_TYPES, LEGS, max_episode_lengths, resolve_env_ids, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# The commands are resampled by the episode schedule, never by the time-based resampling of the command manager
NO_TIME_RESAMPLING = (1.0e9, 1.0e9)


class LocomotionVelocityCommand(CommandTerm):
    """Base velocity command (vx, vy, yaw rate) in the base frame, see the module docstring.

    It also accumulates the episode tracking errors and logs them at reset
    (``Metrics/base_velocity/lin_vel_l1_error_percent`` and ``.../ang_vel_z_l1_error``).
    """

    cfg: LocomotionVelocityCommandCfg

    def __init__(self, cfg: LocomotionVelocityCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        self.standing_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.num_envs > cfg.num_standing_envs:
            self.standing_envs[torch.randperm(self.num_envs, device=self.device)[: cfg.num_standing_envs]] = True
        self._ranges = torch.tensor([cfg.lin_vel_x_max, cfg.lin_vel_y_max, cfg.ang_vel_z_max], device=self.device)

        # Episode sums of the tracking errors. Accumulating the L1 error and the command magnitude gives a stable
        # episode-level percentage even when the commands are small
        self.lin_vel_l1_error_sum = torch.zeros(self.num_envs, device=self.device)
        self.lin_vel_command_l1_sum = torch.zeros(self.num_envs, device=self.device)
        self.ang_vel_z_l1_error_sum = torch.zeros(self.num_envs, device=self.device)
        self.error_steps = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            "LocomotionVelocityCommand:\n"
            f"\tRanges (+/-): vx {self.cfg.lin_vel_x_max}, vy {self.cfg.lin_vel_y_max}, wz {self.cfg.ang_vel_z_max}\n"
            f"\tHeading envs fraction: {self.cfg.heading_envs_fraction}\n"
            f"\tStanding envs: {int(self.standing_envs.sum())}"
        )

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    # Episode metrics --------------------------------------------------------------------------------------------------

    def has_linear_commands(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self.lin_vel_command_l1_sum[env_ids] > 0.0

    def lin_vel_l1_error_percent(self, env_ids: torch.Tensor) -> torch.Tensor:
        return 100.0 * self.lin_vel_l1_error_sum[env_ids] / torch.clamp(self.lin_vel_command_l1_sum[env_ids], min=1.0e-6)

    def ang_vel_z_l1_error(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self.ang_vel_z_l1_error_sum[env_ids] / torch.clamp(self.error_steps[env_ids], min=1.0)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = resolve_env_ids(self._env, env_ids)
        has_linear = self.has_linear_commands(ids)
        extras = {
            "lin_vel_l1_error_percent": (
                torch.sum(self.lin_vel_l1_error_percent(ids) * has_linear) / torch.clamp(has_linear.sum(), min=1)
            ).item(),
            "ang_vel_z_l1_error": torch.mean(self.ang_vel_z_l1_error(ids)).item() if len(ids) > 0 else 0.0,
        }
        self.lin_vel_l1_error_sum[ids] = 0.0
        self.lin_vel_command_l1_sum[ids] = 0.0
        self.ang_vel_z_l1_error_sum[ids] = 0.0
        self.error_steps[ids] = 0.0
        extras.update(super().reset(env_ids))
        return extras

    # Implementation ---------------------------------------------------------------------------------------------------

    def _sample(self, num: int) -> torch.Tensor:
        return torch.empty(num, 3, device=self.device).uniform_(-1.0, 1.0) * self._ranges

    def _sample_heading_modes(self, num: int) -> torch.Tensor:
        return torch.rand(num, device=self.device) < self.cfg.heading_envs_fraction

    def _update_metrics(self):
        command = self.vel_command_b
        lin_vel_b = t(self.robot.data.root_lin_vel_b)
        ang_vel_b = t(self.robot.data.root_ang_vel_b)
        lin_vel_command_l1 = torch.sum(torch.abs(command[:, :2]), dim=1)
        tracks_linear_command = lin_vel_command_l1 > 0.01
        lin_vel_l1_error = torch.sum(torch.abs(command[:, :2] - lin_vel_b[:, :2]), dim=1)
        self.lin_vel_l1_error_sum += lin_vel_l1_error * tracks_linear_command
        self.lin_vel_command_l1_sum += lin_vel_command_l1 * tracks_linear_command
        self.ang_vel_z_l1_error_sum += torch.abs(command[:, 2] - ang_vel_b[:, 2])
        self.error_steps += 1.0

    def _resample_command(self, env_ids: Sequence[int]):
        ids = resolve_env_ids(self._env, env_ids)
        self.vel_command_b[ids] = self._sample(len(ids))
        # The desired heading of the heading mode starts at the spawn yaw (the root state is reset before the commands)
        self.heading_mode[ids] = self._sample_heading_modes(len(ids))
        _, _, yaw = math_utils.euler_xyz_from_quat(t(self.robot.data.root_quat_w)[ids])
        self.heading_target[ids] = yaw
        # The schedule and the constraints are applied right away. The env resets the episode
        # length after the command manager: the reset envs are at the start of their new episode
        self._update_command(reset_ids=ids)

    def _update_command(self, reset_ids: torch.Tensor | None = None):
        episode_length = self._env.episode_length_buf
        if reset_ids is not None:
            episode_length = episode_length.clone()
            episode_length[reset_ids] = 0
        # Length of the current episode of each env (random, see terminations.random_length_time_out)
        max_episode_length = max_episode_lengths(self._env)

        # Change direction while moving, stop, move again
        resample_1 = episode_length == max_episode_length - self.cfg.resample_steps[0]
        rest = (episode_length >= max_episode_length - self.cfg.rest_steps[0]) & (
            episode_length < max_episode_length - self.cfg.rest_steps[1]
        )
        resample_2 = episode_length == max_episode_length - self.cfg.resample_steps[1]
        resample_ids = (resample_1 | resample_2).nonzero(as_tuple=False).squeeze(-1)
        if resample_ids.numel() > 0:
            self.vel_command_b[resample_ids] = self._sample(resample_ids.numel())
            self.heading_mode[resample_ids] = self._sample_heading_modes(resample_ids.numel())
            self.heading_target[resample_ids] = torch.empty(resample_ids.numel(), device=self.device).uniform_(
                -math.pi, math.pi
            )
        self.vel_command_b[rest] = 0.0

        # Heading mode: the yaw rate is a P law on the heading error (not during the stop)
        _, _, yaw = math_utils.euler_xyz_from_quat(t(self.robot.data.root_quat_w))
        heading_error = math_utils.wrap_to_pi(self.heading_target - yaw)
        heading_yaw_rate = torch.clamp(
            self.cfg.heading_stiffness * heading_error, -self.cfg.ang_vel_z_max, self.cfg.ang_vel_z_max
        )
        self.vel_command_b[:, 2] = torch.where(self.heading_mode & ~rest, heading_yaw_rate, self.vel_command_b[:, 2])

        # Always standing envs
        self.vel_command_b[self.standing_envs] = 0.0


@configclass
class LocomotionVelocityCommandCfg(CommandTermCfg):
    """Configuration of :class:`LocomotionVelocityCommand`."""

    class_type: type = LocomotionVelocityCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    asset_name: str = "robot"

    lin_vel_x_max: float = MISSING
    """Each command is sampled uniformly in [-max, max] [m/s]."""
    lin_vel_y_max: float = MISSING
    ang_vel_z_max: float = MISSING
    """[rad/s], also the clip of the yaw rate of the heading mode."""

    num_standing_envs: int = 500
    """num_standing_envs random envs always get a zero command."""

    resample_steps: tuple[int, int] = (450, 200)
    """[steps before the time out] a new command while moving, and after the stop."""
    rest_steps: tuple[int, int] = (300, 200)
    """[steps before the time out] start and end of the stop."""

    heading_envs_fraction: float = 0.0
    """Fraction of the commands whose yaw rate comes from a desired heading."""
    heading_stiffness: float = 0.5
    """[1/s] wz = clip(stiffness * wrap(heading_des - yaw), +/- ang_vel_z_max)."""


class GaitCommand(CommandTerm):
    """Desired gait: phase of each leg in [0, 1), in stance while phase < duty factor.

    The command is the clock of the legs, [sin(2 pi phase) FL..RR, cos(2 pi phase) FL..RR], continuous at the wrap.
    """

    cfg: GaitCommandCfg

    def __init__(self, cfg: GaitCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.phase_offset = torch.tensor(cfg.phase_offset, device=self.device).repeat(self.num_envs, 1) % 1.0
        self.phase = self.phase_offset.clone()
        self.step_freq = torch.full((self.num_envs, 1), cfg.step_freq, device=self.device)
        self.duty_factor = torch.tensor(cfg.duty_factor, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat((torch.sin(2.0 * math.pi * self.phase), torch.cos(2.0 * math.pi * self.phase)), dim=1)

    @property
    def in_stance(self) -> torch.Tensor:
        """Desired contact of each leg."""
        return self.phase < self.duty_factor

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        ids = resolve_env_ids(self._env, env_ids)
        self.phase[ids] = self.phase_offset[ids]

    def _update_command(self):
        velocity = self._env.command_manager.get_command(self.cfg.velocity_command_name)
        # Step frequency: step_freq below step_freq_vel_norm_low, step_freq_max above step_freq_vel_norm_high
        cmd_lin_vel_xy_norm = torch.norm(velocity[:, :2], dim=1, keepdim=True)
        ramp = (cmd_lin_vel_xy_norm - self.cfg.step_freq_vel_norm_low) / (
            self.cfg.step_freq_vel_norm_high - self.cfg.step_freq_vel_norm_low
        )
        ramp = torch.clamp(ramp, 0.0, 1.0)
        self.step_freq = self.cfg.step_freq + ramp * (self.cfg.step_freq_max - self.cfg.step_freq)

        self.phase = (self.phase + self._env.step_dt * self.step_freq) % 1.0
        # While standing the phase is held at the offset, so walking always starts from the same point of the cycle
        should_move = torch.norm(velocity[:, :3], dim=1) > 0.01
        self.phase = torch.where(should_move.unsqueeze(1), self.phase, self.phase_offset)


@configclass
class GaitCommandCfg(CommandTermCfg):
    """Configuration of :class:`GaitCommand`. Defaults: trot."""

    class_type: type = GaitCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    velocity_command_name: str = "base_velocity"
    step_freq: float = 1.4
    """[Hz] at (and below) step_freq_vel_norm_low."""
    step_freq_max: float = 1.8
    """[Hz] at (and above) step_freq_vel_norm_high."""
    step_freq_vel_norm_low: float = 0.4
    step_freq_vel_norm_high: float = 0.8
    duty_factor: float = 0.65
    phase_offset: list[float] = [0.0, 0.5, 0.5, 0.0]
    """FL, FR, RL, RR."""


# Joint failures -------------------------------------------------------------------------------------------------------

ALL_JOINTS = JOINT_TYPES
FAILURE_TYPES: dict[str, dict[str, tuple[str, ...]]] = {
    "all_fine": {},
    "rl_rr_all_failed": {"RL": ALL_JOINTS, "RR": ALL_JOINTS},
    **{f"{leg.lower()}_thigh_calf_failed": {leg: ("thigh", "calf")} for leg in LEGS},
    **{f"{leg.lower()}_hip_failed": {leg: ("hip",)} for leg in LEGS},
    **{f"{leg.lower()}_thigh_failed": {leg: ("thigh",)} for leg in LEGS},
    **{f"{leg.lower()}_calf_failed": {leg: ("calf",)} for leg in LEGS},
    **{f"{leg.lower()}_hip_thigh_failed": {leg: ("hip", "thigh")} for leg in LEGS},
    **{f"{leg.lower()}_hip_calf_failed": {leg: ("hip", "calf")} for leg in LEGS},
    **{f"{leg.lower()}_all_failed": {leg: ALL_JOINTS} for leg in LEGS},
    # two legs: lateral (fl_rl, fr_rr) and diagonal (fl_rr, fr_rl)
    "fl_rl_all_failed": {"FL": ALL_JOINTS, "RL": ALL_JOINTS},
    "fr_rr_all_failed": {"FR": ALL_JOINTS, "RR": ALL_JOINTS},
    "fl_rr_all_failed": {"FL": ALL_JOINTS, "RR": ALL_JOINTS},
    "fr_rl_all_failed": {"FR": ALL_JOINTS, "RL": ALL_JOINTS},
}
"""The failure types and their failed joints (per leg), in the order of their ids (failure_type of the command)."""


def failure_type_status() -> torch.Tensor:
    """Joint status of each failure type, shape (num failure types, 4 legs, 3 joints), legs FL, FR, RL, RR and joints
    hip, thigh, calf: 1 working, 0 failed."""
    status = torch.ones(len(FAILURE_TYPES), len(LEGS), len(JOINT_TYPES))
    for type_id, failed in enumerate(FAILURE_TYPES.values()):
        for leg, joint_types in failed.items():
            for joint_type in joint_types:
                status[type_id, LEGS.index(leg), JOINT_TYPES.index(joint_type)] = 0.0
    return status


class JointFailureCommand(CommandTerm):
    """Joint failures, see the module docstring.

    - :attr:`failure_type`: the failure type of each env (id in FAILURE_TYPES), sampled once and applied at every reset;
    - :attr:`per_leg_joint_status`: the current joint status, shape (N, 4 legs, 3 joints), 1 working 0 failed;
    - :attr:`policy_joint_status`: the joint status seen by the policy, the ground truth or the RMA prediction when the
      policy observes it (set by observations.rma_joint_status). It drives the explicit expert activation and the
      varying action space, as in the deploy.

    A failed joint has zero P and D gains (Pace actuators). The gains of the healthy joints are the ones randomized
    by the reset events, recorded at every reset before applying the failure.
    """

    cfg: JointFailureCommandCfg

    def __init__(self, cfg: JointFailureCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        unknown = set(cfg.failure_type_weights) - set(FAILURE_TYPES)
        if unknown:
            raise ValueError(f"Unknown failure types {sorted(unknown)}, available: {list(FAILURE_TYPES)}")
        self.type_weights = torch.tensor(
            [float(cfg.failure_type_weights.get(name, 0.0)) for name in FAILURE_TYPES], device=self.device
        )
        if self.type_weights.sum() <= 0.0:
            raise ValueError("At least one failure type (all_fine included) needs a positive weight.")
        self.type_status = failure_type_status().to(self.device)
        # Two legs down (rl_rr, fl_rl, fr_rr, fl_rr, fr_rl), for the terrain levels of curriculums.failure_terrain_levels
        self.type_two_legs_down = (~self.type_status.bool().all(dim=2)).sum(dim=1) >= 2

        self.failure_type = torch.multinomial(self.type_weights / self.type_weights.sum(), self.num_envs, replacement=True)
        self.per_leg_joint_status = torch.ones(self.num_envs, len(LEGS), len(JOINT_TYPES), device=self.device)
        self._rma_joint_status: torch.Tensor | None = None

        # Column of each joint in the gains of its actuator, and the healthy gains of each actuator
        self.actuator_leg_ids = {
            joint_type: {
                leg: self.robot.actuators[joint_type].joint_names.index(f"{leg}_{joint_type}_joint") for leg in LEGS
            }
            for joint_type in JOINT_TYPES
        }
        self.healthy_stiffness = {jt: self.robot.actuators[jt].stiffness.clone() for jt in JOINT_TYPES}
        self.healthy_damping = {jt: self.robot.actuators[jt].damping.clone() for jt in JOINT_TYPES}

    def __str__(self) -> str:
        active = [name for name, weight in zip(FAILURE_TYPES, self.type_weights.tolist()) if weight > 0.0]
        return f"JointFailureCommand:\n\tFailure types: {active}\n\tOnset: {self.cfg.onset_steps_before_time_out} steps"

    @property
    def command(self) -> torch.Tensor:
        """Joint status in the joint order of the actions (all hips, all thighs, all calves), shape (N, 12)."""
        return self.per_leg_joint_status.permute(0, 2, 1).reshape(self.num_envs, -1)

    @property
    def policy_joint_status(self) -> torch.Tensor:
        """Joint status seen by the policy, shape (N, 4, 3): the RMA prediction if the policy observes it."""
        return self.per_leg_joint_status if self._rma_joint_status is None else self._rma_joint_status

    def set_policy_joint_status(self, joint_status: torch.Tensor):
        """Joint status predicted by the RMA, in the joint order of the actions, shape (N, 12)."""
        self._rma_joint_status = joint_status.reshape(self.num_envs, len(JOINT_TYPES), len(LEGS)).permute(0, 2, 1)

    def steps_since_failure_onset(self) -> torch.Tensor:
        """Steps since the failure injected while walking (0 at the injection), -1 for the envs without one."""
        injected = (self.failure_type == 0) & ~self.per_leg_joint_status.flatten(1).bool().all(dim=1)
        steps = self._env.episode_length_buf - (max_episode_lengths(self._env) - self.cfg.onset_steps_before_time_out)
        return torch.where(injected & (steps >= 0), steps, torch.full_like(steps, -1))

    def apply_failures(self, env_ids: torch.Tensor, failure_type: torch.Tensor):
        """Set the joint status of the failure types (one per env id) and zero the gains of the failed joints."""
        self.per_leg_joint_status[env_ids] = self.type_status[failure_type]
        for joint_type in JOINT_TYPES:
            actuator = self.robot.actuators[joint_type]
            stiffness = self.healthy_stiffness[joint_type][env_ids].clone()
            damping = self.healthy_damping[joint_type][env_ids].clone()
            for leg, column in self.actuator_leg_ids[joint_type].items():
                working = self.per_leg_joint_status[env_ids, LEGS.index(leg), JOINT_TYPES.index(joint_type)]
                stiffness[:, column] *= working
                damping[:, column] *= working
            actuator.stiffness[env_ids] = stiffness
            actuator.damping[env_ids] = damping

    # Implementation ---------------------------------------------------------------------------------------------------

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        ids = resolve_env_ids(self._env, env_ids)
        # Healthy gains: the ones just randomized by the reset events. A joint failed in the previous episode keeps
        # zero gains if no event rewrote them: then its previous healthy gains are kept
        for joint_type in JOINT_TYPES:
            actuator = self.robot.actuators[joint_type]
            for gains, healthy in ((actuator.stiffness, self.healthy_stiffness), (actuator.damping, self.healthy_damping)):
                current = gains[ids]
                healthy[joint_type][ids] = torch.where(current == 0.0, healthy[joint_type][ids], current)
        self.apply_failures(ids, self.failure_type[ids])

    def _update_command(self):
        """Failure while walking: the healthy envs get one of the active failure types (all fine excluded). The failure
        type of the env is not changed: it is restored at the next reset, so the distribution of the failures does not
        drift away from the weights over the episodes."""
        onset = self._env.episode_length_buf == max_episode_lengths(self._env) - self.cfg.onset_steps_before_time_out
        healthy_ids = torch.nonzero(onset & (self.failure_type == 0), as_tuple=False).squeeze(-1)
        if healthy_ids.numel() == 0:
            return
        weights = self.type_weights.clone()
        weights[0] = 0.0
        if weights.sum() <= 0.0:
            return
        new_type = torch.multinomial(weights / weights.sum(), healthy_ids.numel(), replacement=True)
        self.apply_failures(healthy_ids, new_type)


@configclass
class JointFailureCommandCfg(CommandTermCfg):
    """Configuration of :class:`JointFailureCommand`."""

    class_type: type = JointFailureCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    asset_name: str = "robot"

    failure_type_weights: dict[str, float] = {"all_fine": 1.0}
    """Sampling weight of each failure type (names of FAILURE_TYPES, the missing ones have weight 0)."""

    onset_steps_before_time_out: int = 100
    """[steps before the time out] the healthy envs get a failure while walking."""
