"""Small helpers shared by the MDP terms of the manager-based fault locomotion env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Names of the legs, in the order used by every per-foot term, by the joint status and by the deploy
LEGS = ("FL", "FR", "RL", "RR")
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
HIPS = ["FL_hip", "FR_hip", "RL_hip", "RR_hip"]
THIGHS = ["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"]
CALVES = ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
JOINT_TYPES = ("hip", "thigh", "calf")

# Names of the foot height scanners of the scene (see SceneCfg of the robot cfgs)
FOOT_SCANNERS = ("fl_foot_height_scanner", "fr_foot_height_scanner", "rl_foot_height_scanner", "rr_foot_height_scanner")


def t(x):
    """Isaac Lab 3 data buffers are warp-backed proxies: return the torch view (tensors are returned unchanged)."""
    return x.torch if hasattr(x, "torch") else x


def resolve_env_ids(env: ManagerBasedRLEnv, env_ids) -> torch.Tensor:
    """Environment ids as a long tensor on the env device (None or a slice means all the envs)."""
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids if env_ids is not None else slice(None)]
    if not torch.is_tensor(env_ids):
        try:
            import warp as wp

            env_ids = wp.to_torch(env_ids)
        except Exception:
            env_ids = torch.as_tensor(env_ids, device=env.device)
    return env_ids.to(device=env.device, dtype=torch.long)


def max_episode_lengths(env: ManagerBasedRLEnv) -> torch.Tensor | int:
    """Length [steps] of the current episode of each env: the random one of the time out term
    (terminations.random_length_time_out), or env.max_episode_length with a fixed length."""
    manager = getattr(env, "termination_manager", None)
    if manager is not None and "time_out" in manager.active_terms:
        lengths = getattr(manager.get_term_cfg("time_out").func, "max_episode_lengths", None)
        if lengths is not None:
            return lengths
    return env.max_episode_length


def is_moving(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """True where the robot is commanded to move."""
    return torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1) > 0.01


def feet_contacts(contact_sensor, body_ids, threshold: float = 1.0) -> torch.Tensor:
    """Contact of each foot over the sensor history (max of the force norms above the threshold).

    With a sensor filtered on some objects (e.g. the ground) only the contacts with them count, otherwise the net force
    (all the contacts, self-collisions included)."""
    if contact_sensor.data.force_matrix_w_history is not None:
        forces = t(contact_sensor.data.force_matrix_w_history)[:, :, body_ids].sum(dim=3)
    else:
        forces = t(contact_sensor.data.net_forces_w_history)[:, :, body_ids, :]
    return forces.norm(dim=-1).max(dim=1)[0] > threshold


# Joint failures (see commands.JointFailureCommand) --------------------------------------------------------------------


def failure_term(env: ManagerBasedRLEnv, command_name: str = "joint_failure"):
    """The joint failure command term."""
    return env.command_manager.get_term(command_name)


def legs_status(per_leg_joint_status: torch.Tensor) -> torch.Tensor:
    """1 for each working leg (all its joints working), 0 for a failed one, shape (N, 4) in FL, FR, RL, RR order."""
    return per_leg_joint_status.bool().all(dim=2).float()


def legs_down(env: ManagerBasedRLEnv, command_name: str = "joint_failure") -> torch.Tensor:
    """True for each failed leg (ground truth), shape (N, 4)."""
    return ~legs_status(failure_term(env, command_name).per_leg_joint_status).bool()


def joints_status(env: ManagerBasedRLEnv, command_name: str = "joint_failure") -> torch.Tensor:
    """1 for each working joint, 0 for a failed one (ground truth), in the joint order of the actions (all hips, all
    thighs, all calves), shape (N, 12)."""
    status = failure_term(env, command_name).per_leg_joint_status
    return status.permute(0, 2, 1).reshape(status.shape[0], -1)


def robot_joints_status(env: ManagerBasedRLEnv, asset_name: str = "robot", command_name: str = "joint_failure"):
    """1 for each working joint, 0 for a failed one (ground truth), in the joint order of the robot, shape (N, joints)."""
    failure = failure_term(env, command_name)
    if not hasattr(failure, "robot_joint_ids"):
        names = env.scene[asset_name].joint_names
        failure.robot_joint_ids = torch.tensor(
            [LEGS.index(name.split("_")[0]) * len(JOINT_TYPES) + JOINT_TYPES.index(name.split("_")[1]) for name in names],
            device=env.device,
        )
    return failure.per_leg_joint_status.flatten(1)[:, failure.robot_joint_ids]


def varying_action_source_ids(legs_down: torch.Tensor) -> torch.Tensor:
    """Indices that bring the actions of the varying action space (actions cfg varying_action_space) to the joint
    order (all hips, all thighs, all calves): joint_actions = actions.gather(1, ids).

    The experts with a failure output the actions grouped per leg [hip, thigh, calf]: first the working legs, then
    the failed ones (zero padded), both in FL, FR, RL, RR order. E.g.
    fl_down -> [FR, RL, RR, FL], rl_rr_down -> [FL, FR, RL, RR], fl_rr_down -> [FR, RL, FL, RR].
    Without failures the actions are already in the joint order.

    Args:
        legs_down: The failed legs in FL, FR, RL, RR order, shape (N, 4).

    Returns:
        The indices, shape (N, 12).
    """
    leg_slot = torch.argsort(torch.argsort(legs_down.int(), dim=1, stable=True), dim=1)
    joint_in_leg = torch.arange(3, device=legs_down.device).view(1, 3, 1)
    per_leg_ids = (3 * leg_slot.unsqueeze(1) + joint_in_leg).reshape(legs_down.shape[0], -1)
    joint_order_ids = torch.arange(per_leg_ids.shape[1], device=legs_down.device).expand_as(per_leg_ids)
    return torch.where(legs_down.any(dim=1, keepdim=True), per_leg_ids, joint_order_ids)
