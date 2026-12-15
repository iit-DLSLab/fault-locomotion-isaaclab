"""Reward terms of the fault locomotion env.

Each term returns the unscaled reward: the reward manager multiplies it by the weight of the term and by step_dt.
Terms with weight 0 are not computed. The terms depend on the joint failures (commands.JointFailureCommand, ground
truth): the joints and the feet of the failed legs are not considered, and some terms change with the failed legs.

Common parameters:
- ``asset_cfg``: the robot, with ``body_names`` = the feet (FL, FR, RL, RR, preserve_order=True) where per-foot;
- ``sensor_cfg``: the contact sensor, with ``body_names`` = the feet (or the bodies of the term);
- ``command_name``: the base velocity command. The gait (phase, step frequency, duty factor) is the "gait" command;
- ``foot_radius``: radius of the foot collision sphere [m] (the foot body is its center);
- swing height terms: ``desired_feet_height`` (swing height of the foot bottom [m]) and ``terrain_height_half_size``
  (the terrain under a foot is the mean of the foot scanner rays within this distance [m]);
- edge terms: ``edge_height_threshold``, the height jump between two cells of the edge height grid that is an edge [m].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from . import terrain_utils
from .utils import FOOT_SCANNERS, feet_contacts, is_moving, joints_status, legs_down, robot_joints_status, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _legs(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Working legs (float), failed legs (bool) and number of failed legs."""
    down = legs_down(env)
    return (~down).float(), down, down.sum(dim=1)


# Base tracking --------------------------------------------------------------------------------------------------------


def track_height_exp(
    env: ManagerBasedRLEnv, desired_base_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Base height above the terrain under it. Not with both rear legs failed (two_legs_track_height_exp there)."""
    _, down, num_down = _legs(env)
    terrain_height = terrain_utils.terrain_height_under_base(env.scene.sensors[sensor_name])
    height_error = torch.square(desired_base_height + terrain_height - t(env.scene[asset_cfg.name].data.root_pos_w)[:, 2])
    return torch.exp(-height_error / 0.01) * ((num_down <= 2) & ~(down[:, 2] & down[:, 3]))


def two_legs_track_height_exp(
    env: ManagerBasedRLEnv, desired_front_hip_height: float, hip_cfg: SceneEntityCfg,
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Height of the front hips (hip_cfg: FL, FR hips) above the terrain in front of the base, only with both rear legs
    failed (walking on the front legs)."""
    _, down, num_down = _legs(env)
    scanner = env.scene.sensors[sensor_name]
    heights = terrain_utils.clean_hits_z(scanner)
    _, x_points, _ = terrain_utils.grid_shape(scanner)
    half = int(x_points / 2)
    cols_front = (torch.arange(half, heights.shape[1], x_points).unsqueeze(1) + torch.arange(half)).flatten()
    terrain_front = torch.mean(heights[:, cols_front.to(env.device)], dim=1)
    hips_z = t(env.scene[hip_cfg.name].data.body_pos_w)[:, hip_cfg.body_ids, 2]
    error = torch.sum(torch.square(desired_front_hip_height + terrain_front.unsqueeze(1) - hips_z), dim=1)
    return torch.exp(-error / 0.01) * (down[:, 2] & down[:, 3] & (num_down == 2))


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity"
):
    """Linear velocity tracking, worth 1.5 times more with one failed leg and 2 times more with two."""
    _, _, num_down = _legs(env)
    command = env.command_manager.get_command(command_name)
    error = torch.sum(torch.square(command[:, :2] - t(env.scene[asset_cfg.name].data.root_lin_vel_b)[:, :2]), dim=1)
    reward = torch.exp(-error / 0.05)
    reward = torch.where(num_down == 1, reward * 1.5, reward)
    return torch.where(num_down == 2, reward * 2.0, reward)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), command_name: str = "base_velocity"
):
    """Yaw rate tracking, worth 1.5 times more with one failed leg and 2 times more with two."""
    _, _, num_down = _legs(env)
    command = env.command_manager.get_command(command_name)
    error = torch.square(command[:, 2] - t(env.scene[asset_cfg.name].data.root_ang_vel_b)[:, 2])
    reward = torch.exp(-error / 0.25)
    reward = torch.where(num_down == 1, reward * 1.5, reward)
    return torch.where(num_down == 2, reward * 2.0, reward)


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Vertical base velocity, with less than two failed legs."""
    _, _, num_down = _legs(env)
    return torch.square(t(env.scene[asset_cfg.name].data.root_lin_vel_b)[:, 2]) * (num_down < 2)


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(t(env.scene[asset_cfg.name].data.root_ang_vel_b)[:, :2]), dim=1)


def track_orientation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """Base roll and pitch error w.r.t. the terrain pitch. With two failed legs the pitch is free, apart from the lateral
    case (FL-RL, FR-RR) where instead the robot has to roll."""
    _, down, num_down = _legs(env)
    terrain_pitch = terrain_utils.terrain_pitch(env.scene.sensors[sensor_name], env.device)
    roll, pitch, _ = math_utils.euler_xyz_from_quat(t(env.scene[asset_cfg.name].data.root_quat_w))
    roll = torch.atan2(torch.sin(roll), torch.cos(roll))
    pitch = torch.atan2(torch.sin(pitch), torch.cos(pitch))

    lateral_down = ((down[:, 0] & down[:, 2]) | (down[:, 1] & down[:, 3])) & (num_down == 2)
    pitch_error = torch.square(terrain_pitch - pitch) * ~((num_down == 2) & ~lateral_down)
    roll_error = torch.square(roll) * ~lateral_down
    return pitch_error + roll_error


# Contacts and actions -------------------------------------------------------------------------------------------------


def undesired_contacts(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """Number of the bodies of sensor_cfg in contact: base, then hips, thighs and calves (FL, FR, RL, RR each).

    The contacts of the failed legs are penalized with one failed leg and with two lateral (FL-RL, FR-RR) or diagonal
    (FL-RR, FR-RL) failed legs, otherwise the policy can lean on a failed leg instead of standing on the working ones.
    They are ignored with both front or both rear legs failed. The base contacts are ignored with both rear legs
    failed (walking on the front legs)."""
    working, down, num_down = _legs(env)
    is_contact = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids, threshold)

    front_down = down[:, 0] & down[:, 1] & (num_down == 2)
    rear_down = down[:, 2] & down[:, 3] & (num_down == 2)
    penalize_failed_legs = (num_down == 1) | ((num_down == 2) & ~front_down & ~rear_down)
    legs_mask = torch.where(penalize_failed_legs.unsqueeze(1), torch.ones_like(working), working).bool()
    base_mask = (num_down <= 2) & ~rear_down

    is_contact[:, 0] &= base_mask
    is_contact[:, 1:] &= legs_mask.repeat(1, 3)
    return torch.sum(is_contact, dim=1)


def action_rate_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Action rate of the working joints."""
    action = env.action_manager.get_term(action_name)
    status = joints_status(env)
    return torch.sum(torch.square((action.raw_actions - action.prev_actions) * status), dim=1)


def action_smoothness_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Action smoothness of the working joints."""
    action = env.action_manager.get_term(action_name)
    status = joints_status(env)
    smoothness = (action.raw_actions - 2 * action.prev_actions + action.prev_prev_actions) * status
    return torch.sum(torch.square(smoothness), dim=1)


# Joints (the failed ones are not considered) --------------------------------------------------------------------------


def joint_deviation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared deviation of the joints of asset_cfg from their default positions (hips, thighs or calves)."""
    robot = env.scene[asset_cfg.name]
    status = robot_joints_status(env, asset_cfg.name)[:, asset_cfg.joint_ids]
    joint_pos = t(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    default_joint_pos = t(robot.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square((joint_pos - default_joint_pos) * status), dim=1)


def joint_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    status = robot_joints_status(env, asset_cfg.name)
    return torch.sum(torch.square(t(env.scene[asset_cfg.name].data.joint_acc) * status), dim=1)


def joint_torques_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    status = robot_joints_status(env, asset_cfg.name)
    return torch.sum(torch.square(t(env.scene[asset_cfg.name].data.applied_torque) * status), dim=1)


def joint_power_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Mechanical power of the joints, sum of |torque * velocity| [W]."""
    robot = env.scene[asset_cfg.name]
    status = robot_joints_status(env, asset_cfg.name)
    return torch.sum(torch.abs(t(robot.data.applied_torque) * t(robot.data.joint_vel) * status), dim=1)


# Feet: timing (the failed legs are not considered) --------------------------------------------------------------------


def feet_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity") -> torch.Tensor:
    """Reward the stance and swing durations up to the ones of the gait, then an increasingly steep penalty."""
    working, _, _ = _legs(env)
    gait_term = env.command_manager.get_term("gait")
    step_period = 1.0 / gait_term.step_freq
    desired_contact_time = gait_term.duty_factor * step_period
    desired_air_time = (1.0 - gait_term.duty_factor) * step_period

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    current_air_time = t(contact_sensor.data.current_air_time)[:, sensor_cfg.body_ids]
    current_contact_time = t(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids]
    in_contact = current_contact_time > 0.0
    current_time = torch.where(in_contact, current_contact_time, current_air_time)
    desired_time = torch.where(
        in_contact, desired_contact_time.expand_as(current_time), desired_air_time.expand_as(current_time)
    )

    bounded_reward = torch.clamp(current_time / desired_time, max=1.0)
    excess_ratio = torch.clamp((current_time - desired_time) / desired_time, min=0.0)
    excess_penalty = 1.0 * torch.expm1(torch.clamp(2.0 * excess_ratio, max=20.0))
    feet_reward = torch.clamp(bounded_reward - excess_penalty, min=-1.0, max=1.0)
    return torch.sum(feet_reward * working, dim=1) * is_moving(env, command_name)


def feet_air_time_variance(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Variance of the last air and contact times of the feet of the working legs."""
    working, _, _ = _legs(env)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    last_air_time = torch.clip(t(contact_sensor.data.last_air_time)[:, sensor_cfg.body_ids], max=0.5)
    last_contact_time = torch.clip(t(contact_sensor.data.last_contact_time)[:, sensor_cfg.body_ids], max=0.5)
    num_working = torch.sum(working, dim=1).clamp(min=1.0)
    mean_air_time = torch.sum(last_air_time * working, dim=1, keepdim=True) / num_working.unsqueeze(1)
    mean_contact_time = torch.sum(last_contact_time * working, dim=1, keepdim=True) / num_working.unsqueeze(1)
    air_var = torch.sum(torch.square(last_air_time - mean_air_time) * working, dim=1)
    contact_var = torch.sum(torch.square(last_contact_time - mean_contact_time) * working, dim=1)
    return (air_var + contact_var) / (num_working - 1.0).clamp(min=1.0)


def periodic_contact_suggestion(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"):
    """Fraction of the feet whose contact matches the one of the gait, while walking without failures."""
    _, _, num_down = _legs(env)
    contacts = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
    in_stance = env.command_manager.get_term("gait").in_stance
    matches = torch.sum(in_stance * contacts, dim=1) + torch.sum(~in_stance * ~contacts, dim=1)
    return matches * is_moving(env, command_name) / 4.0 * (num_down == 0)


def stance_contact_suggestion(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"):
    """Fraction of the feet of the working legs in contact, while standing."""
    working, _, _ = _legs(env)
    contacts = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
    return torch.sum(contacts * working, dim=1) * ~is_moving(env, command_name) / 4.0


def feet_min_stance_contacts(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_feet_in_stance: int = 1, grace: float = 0.0
) -> torch.Tensor:
    """Number of feet in stance missing to reach min_feet_in_stance. With 1 only the flight phases (all the feet in the
    air) are penalized, also with the failed legs that are always lifted. A foot counts as in the air after ``grace``
    seconds of air time."""
    air_time = t(env.scene.sensors[sensor_cfg.name].data.current_air_time)[:, sensor_cfg.body_ids]
    return torch.clamp(min_feet_in_stance - torch.sum(air_time <= grace, dim=1), min=0).float()


# Feet: swing height (the failed legs are not considered) --------------------------------------------------------------


def _feet_z_target_error(feet_z, feet_terrain_height, desired_feet_height, foot_radius):
    """Error of the foot bottom from the desired swing height above the terrain (higher is penalized 2 times less)."""
    error = desired_feet_height + feet_terrain_height + foot_radius - feet_z
    error = torch.where(error < 0.0, error * 0.5, error)
    return torch.clamp(torch.abs(error), max=desired_feet_height)


class feet_height_clearance_aperiodic(ManagerTermBase):
    """Peak height of each swing (the max over the swing, not the current height) w.r.t. the desired swing height, the
    swing being the measured one (no contact), while moving."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.swing_peak = torch.zeros(env.num_envs, 4, device=env.device)

    def reset(self, env_ids=None):
        self.swing_peak[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        desired_feet_height: float,
        foot_radius: float,
        terrain_height_half_size: float,
        scanner_names=FOOT_SCANNERS,
        command_name: str = "base_velocity",
    ) -> torch.Tensor:
        working, _, _ = _legs(env)
        contacts = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
        self.swing_peak *= ~contacts
        feet_z = t(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
        self.swing_peak = torch.max(self.swing_peak, feet_z.clone())
        feet_terrain_height = terrain_utils.feet_terrain_heights(env, terrain_height_half_size, scanner_names)
        error = _feet_z_target_error(self.swing_peak, feet_terrain_height, desired_feet_height, foot_radius)
        return torch.sum(torch.exp(-error / 0.01) * working, dim=1) * is_moving(env, command_name)


def feet_height_clearance_periodic(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    desired_feet_height: float,
    foot_radius: float,
    terrain_height_half_size: float,
    scanner_names=FOOT_SCANNERS,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Feet at the swing height during the swing phase of the gait, without failures."""
    working, _, num_down = _legs(env)
    feet_terrain_height = terrain_utils.feet_terrain_heights(env, terrain_height_half_size, scanner_names)
    feet_z = t(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
    error = _feet_z_target_error(feet_z, feet_terrain_height, desired_feet_height, foot_radius)
    in_swing = ~env.command_manager.get_term("gait").in_stance
    reward = torch.sum(torch.exp(-error / 0.01) * in_swing * working, dim=1)
    return reward * is_moving(env, command_name) * (num_down == 0)


def _feet_swing_trajectory(
    env, asset_cfg, swing_progress, in_swing, desired_feet_height, foot_radius, terrain_height_half_size, scanner_names,
):
    """Tracking of a raised cosine swing height reference of the foot bottom above the terrain under the foot (higher
    is penalized 5 times less), for the feet of the working legs."""
    working, _, _ = _legs(env)
    robot = env.scene[asset_cfg.name]
    feet_terrain_height = terrain_utils.feet_terrain_heights(env, terrain_height_half_size, scanner_names)
    feet_z_ref, feet_z_std = terrain_utils.feet_swing_reference(
        env, robot, asset_cfg.body_ids, feet_terrain_height, swing_progress, desired_feet_height, False, 0.0,
        scanner_names,
    )
    feet_z = t(robot.data.body_pos_w)[:, asset_cfg.body_ids, 2] - feet_terrain_height - foot_radius
    error = feet_z_ref - feet_z
    error = torch.where(error < 0.0, error * 0.2, error)
    return torch.sum(torch.exp(-torch.square(error) / feet_z_std**2) * in_swing * working, dim=1)


def feet_swing_trajectory_periodic(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    desired_feet_height: float,
    foot_radius: float,
    terrain_height_half_size: float,
    scanner_names=FOOT_SCANNERS,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Dense tracking of a swing height reference driven by the phase of the gait, without failures."""
    _, _, num_down = _legs(env)
    gait_term = env.command_manager.get_term("gait")
    in_swing = gait_term.phase >= gait_term.duty_factor
    swing_progress = torch.clamp((gait_term.phase - gait_term.duty_factor) / (1.0 - gait_term.duty_factor), 0.0, 1.0)
    reward = _feet_swing_trajectory(
        env, asset_cfg, swing_progress, in_swing, desired_feet_height, foot_radius, terrain_height_half_size,
        scanner_names,
    )
    return reward * is_moving(env, command_name) * (num_down == 0)


def feet_swing_trajectory_aperiodic(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    desired_feet_height: float,
    foot_radius: float,
    terrain_height_half_size: float,
    scanner_names=FOOT_SCANNERS,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Same reference, with the swing progress from the measured air time (liftoff timing left free)."""
    gait_term = env.command_manager.get_term("gait")
    current_air_time = t(env.scene.sensors[sensor_cfg.name].data.current_air_time)[:, sensor_cfg.body_ids]
    desired_air_time = (1.0 - gait_term.duty_factor) / gait_term.step_freq
    in_swing = (current_air_time > 0.0) & (current_air_time < desired_air_time)
    swing_progress = torch.clamp(current_air_time / desired_air_time, 0.0, 1.0)
    reward = _feet_swing_trajectory(
        env, asset_cfg, swing_progress, in_swing, desired_feet_height, foot_radius, terrain_height_half_size,
        scanner_names,
    )
    return reward * is_moving(env, command_name)


# Feet: contacts, placement (the failed legs are not considered) -------------------------------------------------------


def feet_slide(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    working, _, _ = _legs(env)
    contacts = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
    feet_vel = t(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    return torch.sum(feet_vel.norm(dim=-1) * contacts * working, dim=1)


class feet_landing_vel_l2(ManagerTermBase):
    """Squared downward foot velocity at touchdown (the velocity of the step before, still in the air)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.last_feet_vz = torch.zeros(env.num_envs, 4, device=env.device)

    def reset(self, env_ids=None):
        self.last_feet_vz[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        working, _, _ = _legs(env)
        contact_sensor = env.scene.sensors[sensor_cfg.name]
        first_contact = t(contact_sensor.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids]
        feet_vz_down = torch.clamp(self.last_feet_vz, max=0.0)
        reward = torch.sum(torch.square(feet_vz_down) * first_contact * working, dim=1)
        self.last_feet_vz[:] = t(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids, 2]
        return reward


def feet_to_hip_distance_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    hip_cfg: SceneEntityCfg,
    desired_hip_offset_x: float = 0.0,
    desired_hip_offset_y: float = 0.0,
) -> torch.Tensor:
    """Horizontal distance (heading frame) of each foot from its hip, shifted outward by the desired offsets, summed
    over the working legs."""
    working, _, _ = _legs(env)
    robot = env.scene[asset_cfg.name]
    offset_y = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=env.device) * desired_hip_offset_y
    offset_x = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=env.device) * desired_hip_offset_x
    rot_w2h = math_utils.matrix_from_quat(math_utils.yaw_quat(t(robot.data.root_quat_w)))
    root_pos = t(robot.data.root_pos_w)[:, :3].unsqueeze(1)
    body_pos = t(robot.data.body_pos_w)
    feet_h = torch.matmul(rot_w2h.transpose(1, 2), (body_pos[:, asset_cfg.body_ids, :3] - root_pos).transpose(1, 2))
    hips_h = torch.matmul(rot_w2h.transpose(1, 2), (body_pos[:, hip_cfg.body_ids, :3] - root_pos).transpose(1, 2))
    distance_x = torch.square(feet_h[:, 0] + offset_x.unsqueeze(0) - hips_h[:, 0]) * working
    distance_y = torch.square(feet_h[:, 1] + offset_y.unsqueeze(0) - hips_h[:, 1]) * working
    return torch.sum(torch.sqrt(distance_x + distance_y), dim=1)


class com_support_polygon(ManagerTermBase):
    """With one failed leg, reward the COM for staying inside the triangle of the three working feet.

    Continuous in the distance of the COM from the closest edge of the triangle: 0 on the edge (or outside), growing
    linearly up to 1 at ``margin`` [m], and constant after it. The policy is pushed away from the edge (e.g. the
    working diagonal) but gains nothing by moving the COM further inside."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # The three working feet for each failed leg
        self.support_feet = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=torch.long, device=env.device)

    def __call__(
        self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, margin: float = 0.05
    ) -> torch.Tensor:
        _, down, num_down = _legs(env)
        robot = env.scene[asset_cfg.name]
        support_ids = self.support_feet[torch.argmax(down.int(), dim=1)]
        feet_xy = t(robot.data.body_pos_w)[:, asset_cfg.body_ids, :2]
        support_xy = torch.gather(feet_xy, 1, support_ids.unsqueeze(-1).expand(-1, -1, 2))

        # the masses randomized by the startup events
        body_masses = t(robot.data.body_mass)
        com_xy = torch.sum(t(robot.data.body_com_pos_w)[:, :, :2] * body_masses.unsqueeze(-1), dim=1)
        com_xy = com_xy / torch.sum(body_masses, dim=1, keepdim=True).clamp(min=1.0e-6)

        a, b, c = support_xy[:, 0], support_xy[:, 1], support_xy[:, 2]
        # Twice the signed area of the triangle: its sign (counterclockwise or clockwise feet order) makes the edge
        # distances below positive inside the triangle and negative outside
        double_area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        orientation = torch.sign(double_area)

        def _signed_distance(start, end):
            edge = end - start
            to_com = com_xy - start
            cross = (edge[:, 0] * to_com[:, 1] - edge[:, 1] * to_com[:, 0]) * orientation
            return cross / torch.linalg.norm(edge, dim=1).clamp(min=1.0e-6)

        min_distance = torch.minimum(torch.minimum(_signed_distance(a, b), _signed_distance(b, c)), _signed_distance(c, a))
        reward = torch.clamp(min_distance / margin, min=0.0, max=1.0)
        return reward * (torch.abs(double_area) > 1.0e-6) * (num_down == 1)


def _edge_map(env: ManagerBasedRLEnv, scanner, edge_height_threshold: float, radius_px: int) -> torch.Tensor:
    """Cells of the edge height grid next to a height jump above the threshold, dilated by radius_px cells."""
    height_grid, _, _, _ = terrain_utils.edge_height_grid(env, scanner)
    edge_map = torch.zeros_like(height_grid, dtype=torch.bool)
    x_edges = torch.abs(height_grid[:, :, 1:] - height_grid[:, :, :-1]) > edge_height_threshold
    edge_map[:, :, :-1] |= x_edges
    edge_map[:, :, 1:] |= x_edges
    y_edges = torch.abs(height_grid[:, 1:, :] - height_grid[:, :-1, :]) > edge_height_threshold
    edge_map[:, :-1, :] |= y_edges
    edge_map[:, 1:, :] |= y_edges
    kernel_size = 2 * radius_px + 1
    edge_map = F.max_pool2d(edge_map.unsqueeze(1).float(), kernel_size=kernel_size, stride=1, padding=radius_px)
    return edge_map.squeeze(1).bool()


def feet_edge_stance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    edge_height_threshold: float,
    edge_radius_px: int = 0,
    scanner_name: str = "edge_height_scanner",
) -> torch.Tensor:
    """Stance feet on an edge cell of the edge height grid: distance to the closest cell that is not an edge, per foot.
    Zero without the scanner."""
    if scanner_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    working, _, _ = _legs(env)
    scanner = env.scene.sensors[scanner_name]
    _, x_points, y_points = terrain_utils.grid_shape(scanner)
    resolution = scanner.cfg.pattern_cfg.resolution
    contacts = feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids)
    edge_map = _edge_map(env, scanner, edge_height_threshold, edge_radius_px).reshape(env.num_envs, -1)

    feet_xy, inside = terrain_utils.feet_xy_in_scanner(env, env.scene[asset_cfg.name], asset_cfg.body_ids, scanner)
    grid_xy = terrain_utils.edge_grid_points_xy(env, scanner).to(dtype=feet_xy.dtype).reshape(-1, 2)
    grid_min = grid_xy.min(dim=0).values
    grid_max = grid_xy.max(dim=0).values
    feet_ix = torch.clamp(torch.round((feet_xy[..., 0] - grid_min[0]) / resolution).long(), 0, x_points - 1)
    feet_iy = torch.clamp(torch.round((feet_xy[..., 1] - grid_min[1]) / resolution).long(), 0, y_points - 1)
    feet_at_edge = torch.gather(edge_map, 1, feet_iy * x_points + feet_ix)
    violating = contacts & inside & feet_at_edge & working.bool()

    distances = torch.linalg.norm(feet_xy.unsqueeze(2) - grid_xy.unsqueeze(0).unsqueeze(0), dim=-1)
    nearest_feasible = torch.min(distances.masked_fill(edge_map.unsqueeze(1), torch.inf), dim=-1).values
    nearest_feasible = torch.where(
        torch.isfinite(nearest_feasible), nearest_feasible, torch.linalg.norm(grid_max - grid_min)
    )
    return torch.sum(nearest_feasible * violating, dim=1)


def feet_edge_swing(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    foot_radius: float,
    edge_height_threshold: float,
    margin: float = 0.04,
    height_margin: float = 0.01,
    scanner_name: str = "edge_height_scanner",
) -> torch.Tensor:
    """Swing feet closer than margin to a riser face while still below its top. Zero without the scanner."""
    if scanner_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    working, _, _ = _legs(env)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    distance, riser_contacts = terrain_utils.feet_riser_proximity(
        env, env.scene[asset_cfg.name], asset_cfg.body_ids, contact_sensor, sensor_cfg.body_ids,
        env.scene.sensors[scanner_name], foot_radius, edge_height_threshold, height_margin,
    )
    contacts = torch.linalg.norm(t(contact_sensor.data.net_forces_w)[:, sensor_cfg.body_ids, :], dim=-1) > 1.0
    in_stance = contacts & ~riser_contacts
    too_close = torch.clamp((foot_radius + margin - distance) / margin, 0.0, 1.0)
    return torch.sum(too_close * ~in_stance * working, dim=1)


def feet_vertical_surface_contacts(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    foot_radius: float,
    edge_height_threshold: float,
    height_margin: float = 0.01,
    scanner_name: str = "edge_height_scanner",
) -> torch.Tensor:
    """A foot of a working leg touching a riser face above the floor at its base (from the geometry, whatever the
    friction). Zero without the scanner."""
    if scanner_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    working, _, _ = _legs(env)
    robot = env.scene[asset_cfg.name]
    _, riser_contacts = terrain_utils.feet_riser_proximity(
        env, robot, asset_cfg.body_ids, env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids,
        env.scene.sensors[scanner_name], foot_radius, edge_height_threshold, height_margin,
    )
    upright = torch.clamp(-t(robot.data.projected_gravity_b)[:, 2], 0, 0.7) / 0.7
    return torch.any(riser_contacts & working.bool(), dim=1).float() * upright
