"""Observation terms of the fault locomotion env, on top of
the Isaac Lab ones (base_lin_vel, base_ang_vel, projected_gravity, imu_ang_vel, pva_projected_gravity, joint_pos_rel,
joint_vel, generated_commands).

- the last action after the noise and the clip, the perceptive height map and the explicit expert index;
- networks trained alongside the policy: the concurrent state estimator of the base linear velocity and the RMA
  estimate of the joint status;
- privileged terms of the critic.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg

from . import terrain_utils
from .utils import FOOT_SCANNERS, failure_term, feet_contacts, legs_down, legs_status, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Proprioception -------------------------------------------------------------------------------------------------------


def last_clipped_action(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Last action of the policy after the noise, the varying action space and the clip (what the action rate rewards
    see), in the joint order."""
    return env.action_manager.get_term(action_name).raw_actions


def height_map(env: ManagerBasedRLEnv, sensor_name: str, offset: float = 0.5) -> torch.Tensor:
    """Height of the scanner above the hits, minus offset, clipped to [-1, 1]."""
    scanner = env.scene.sensors[sensor_name]
    heights = t(scanner.data.pos_w)[:, 2].unsqueeze(1) - t(scanner.data.ray_hits_w)[..., 2] - offset
    heights = torch.nan_to_num(heights, nan=0.0, posinf=1.0, neginf=-1.0)
    return heights.clip(-1.0, 1.0)


def expert_activation(env: ManagerBasedRLEnv, failure_command_name: str = "joint_failure") -> torch.Tensor:
    """Explicit expert index of the mixture of experts (moe_cfg use_explicit_expert), from the joint status seen by the
    policy (the RMA prediction if used), as in the deploy. It must be the last term of the observation groups.

    0: all legs working, 1: one front leg failed, 2: one rear leg failed, 3: both rear legs failed,
    4: lateral legs failed (FL-RL or FR-RR), 5: diagonal legs failed (FL-RR or FR-RL)."""
    down = ~legs_status(failure_term(env, failure_command_name).policy_joint_status).bool()
    num_down = down.sum(dim=1)
    expert = torch.zeros(env.num_envs, 1, device=env.device)
    expert[(down[:, 0] | down[:, 1]) & (num_down == 1), 0] = 1.0
    expert[(down[:, 2] | down[:, 3]) & (num_down == 1), 0] = 2.0
    expert[down[:, 2] & down[:, 3] & (num_down == 2), 0] = 3.0
    expert[((down[:, 0] & down[:, 2]) | (down[:, 1] & down[:, 3])) & (num_down == 2), 0] = 4.0
    expert[((down[:, 0] & down[:, 3]) | (down[:, 1] & down[:, 2])) & (num_down == 2), 0] = 5.0
    return expert


def proprioceptive_estimator_input(
    env: ManagerBasedRLEnv, joint_cfg: SceneEntityCfg, action_name: str = "joint_pos"
) -> torch.Tensor:
    """One step of the input of the concurrent state estimator and of the RMA: IMU angular velocity, projected gravity,
    velocity command, joint positions and velocities, last action."""
    robot = env.scene[joint_cfg.name]
    return torch.cat(
        (
            t(env.scene.sensors["imu"].data.ang_vel_b),
            t(env.scene.sensors["pva"].data.projected_gravity_b),
            env.command_manager.get_command("base_velocity"),
            t(robot.data.joint_pos)[:, joint_cfg.joint_ids] - t(robot.data.default_joint_pos)[:, joint_cfg.joint_ids],
            t(robot.data.joint_vel)[:, joint_cfg.joint_ids],
            last_clipped_action(env, action_name),
        ),
        dim=-1,
    )


def _estimator_input_noise(env: ManagerBasedRLEnv, group: str, num_joints: int, history_length: int):
    """(noise std, bias std) of each component of the flattened input history, in the order of
    proprioceptive_estimator_input: the ones of the terms with the same name in the observation group ``group``."""
    group_cfg = getattr(env.cfg.observations, group)
    sizes = [
        ("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3),
        ("joint_pos", num_joints), ("joint_vel", num_joints), ("actions", num_joints),
    ]
    std = {}
    for name, _ in sizes:
        term_cfg = getattr(group_cfg, name, None)
        assert term_cfg is not None and term_cfg.noise is not None, f"No noisy term {name} in the group {group}"
        std[name] = (term_cfg.noise.noise_cfg.std, term_cfg.noise.bias_noise_cfg.std)
    terms = sizes * history_length
    noise = [std[name][0] for name, size in terms for _ in range(size)]
    bias = [std[name][1] for name, size in terms for _ in range(size)]
    return noise, bias


class _SupervisedEstimator(ManagerTermBase):
    """Base of the networks trained alongside the policy (concurrent state estimator, RMA) on the history of
    :func:`proprioceptive_estimator_input`, noisy with the noise of the terms of the observation group
    ``input_noise_group`` (None for no noise): it keeps the history and the noise of the input, adds a sample to the
    dataset every step, trains the network every ``ep_saving_interval`` iterations from ``ep_saving_start`` up to
    ``ep_saving_end`` - 500 and saves it next to the exported policy (``<log_dir>/exported/<filename>``)."""

    filename: str = ""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from fault_locomotion_isaaclab.tasks.supervised_learning_networks import create_supervised_network

        p = cfg.params
        # last output of each estimator, read by the critic (estimator_output)
        if not hasattr(env, "estimator_outputs"):
            env.estimator_outputs = {}
        single_input = proprioceptive_estimator_input(env, p["joint_cfg"], p["action_name"])
        self.history_length = p["history_length"]
        self.history = torch.zeros(env.num_envs, self.history_length, single_input.shape[1], device=env.device)
        self.network = create_supervised_network(
            single_input.shape[1] * self.history_length,
            self.output_size(env, p),
            network_type=p["network_type"],
            sequence_length=self.history_length,
            **self.network_kwargs(),
        )
        self.network.to(env.device)

        self.noise_model = None
        if p["input_noise_group"] is not None:
            noise, bias = _estimator_input_noise(
                env, p["input_noise_group"], len(p["joint_cfg"].joint_ids), self.history_length
            )
            noise_cfg = NoiseModelWithAdditiveBiasCfg(
                noise_cfg=GaussianNoiseCfg(mean=0.0, std=torch.tensor(noise, device=env.device), operation="add"),
                bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=torch.tensor(bias, device=env.device), operation="abs"),
            )
            self.noise_model = noise_cfg.class_type(noise_cfg, num_envs=env.num_envs, device=env.device)
            # A first call sizes the bias to the input
            self.noise_model(torch.zeros(env.num_envs, len(noise), device=env.device))

    def output_size(self, env, p) -> int:
        raise NotImplementedError

    def network_kwargs(self) -> dict:
        return {}

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[ids] = 0.0
        if self.noise_model is not None:
            self.noise_model.reset(env_ids)

    def _input(self, env, joint_cfg, action_name) -> torch.Tensor:
        # The newest observation is the last one of the history
        step = proprioceptive_estimator_input(env, joint_cfg, action_name)
        self.history = torch.cat((self.history[:, 1:, :], step.unsqueeze(1)), dim=1)
        obs = torch.flatten(self.history, start_dim=1)
        if self.noise_model is not None:
            obs = self.noise_model(obs.clone())
        return obs

    def _iterations(self, env) -> float:
        # Learning iterations (24 env steps each)
        return env.common_step_counter / 24.0

    def _maybe_train(
        self, env, batch_size, train_epochs, lr, ep_saving_start, ep_saving_interval, ep_saving_end, **train_kwargs
    ):
        iterations = self._iterations(env)
        if (
            iterations % ep_saving_interval == 0
            and iterations > ep_saving_start - 1
            and iterations < ep_saving_end - 500
        ):
            self.network.train_network(
                batch_size=batch_size, epochs=train_epochs, learning_rate=lr, device=env.device, **train_kwargs
            )
            log_dir = getattr(env.cfg, "log_dir", None)
            path = self.filename if log_dir is None else os.path.join(log_dir, "exported", self.filename)
            self.network.save_network(path, env.device)


class concurrent_state_estimation(_SupervisedEstimator):
    """Base linear velocity predicted by the concurrent state estimator (ground truth before ``ep_saving_start``,
    then optionally blended from the ground truth to the prediction over ``ep_saving_interval`` iterations)."""

    filename = "concurrent_state_estimator.pth"

    def output_size(self, env, p) -> int:
        return 3

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        joint_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        action_name: str = "joint_pos",
        history_length: int = 5,
        network_type: str = "tcn",
        input_noise_group: str | None = None,
        batch_size: int = 512,
        train_epochs: int = 1000,
        lr: float = 1e-3,
        ep_saving_start: int = 6000,
        ep_saving_interval: int = 1000,
        ep_saving_end: int = 8000,
        blend_transition: bool = True,
    ) -> torch.Tensor:
        obs = self._input(env, joint_cfg, action_name)
        ground_truth = t(env.scene[asset_cfg.name].data.root_lin_vel_b)
        self.network.dataset.add_sample(obs, ground_truth)

        iterations = self._iterations(env)
        if iterations > ep_saving_start:
            with torch.no_grad():
                lin_vel = self.network(obs)[:, :3]
            if blend_transition:
                alpha = max(0.0, 1.0 - (iterations - ep_saving_start) / ep_saving_interval)
                if alpha > 0.0:
                    lin_vel = alpha * ground_truth + (1.0 - alpha) * lin_vel
        else:
            lin_vel = ground_truth

        self._maybe_train(env, batch_size, train_epochs, lr, ep_saving_start, ep_saving_interval, ep_saving_end)
        env.estimator_outputs["concurrent_state_estimation"] = lin_vel
        return lin_vel


class rma_joint_status(_SupervisedEstimator):
    """Rapid Motor Adaptation: estimate of the joint status (1 working, 0 failed, in the joint order of the actions)
    from the proprioceptive history, trained as logits with a binary cross entropy. The ground truth before
    ``ep_saving_start``. The estimate is the joint status seen by the policy (commands.JointFailureCommand
    .policy_joint_status): it drives the explicit expert index and the varying action space.

    The first steps after a failure injected while walking are rare in the dataset, but they are the ones where the
    RMA has to detect the failure: ``onset_samples_per_step`` of them (``onset_window`` steps after the failure) are
    always saved. The detection metrics are logged as RMA/... once the estimate is used."""

    filename = "rma.pth"

    def output_size(self, env, p) -> int:
        return failure_term(env, p["failure_command_name"]).command.shape[1]

    def network_kwargs(self) -> dict:
        return {"output_activation": "identity"}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        joint_cfg: SceneEntityCfg,
        failure_command_name: str = "joint_failure",
        action_name: str = "joint_pos",
        history_length: int = 5,
        network_type: str = "tcn",
        input_noise_group: str | None = None,
        batch_size: int = 512,
        train_epochs: int = 1000,
        lr: float = 1e-3,
        ep_saving_start: int = 6000,
        ep_saving_interval: int = 1000,
        ep_saving_end: int = 8000,
        onset_samples_per_step: int = 4,
        onset_window: tuple[int, int] = (3, 30),
    ) -> torch.Tensor:
        obs = self._input(env, joint_cfg, action_name)
        failure = failure_term(env, failure_command_name)
        target = failure.command.clone()

        steps_since_onset = failure.steps_since_failure_onset()
        onset_ids = torch.nonzero(
            (steps_since_onset >= onset_window[0]) & (steps_since_onset <= onset_window[1]), as_tuple=False
        ).squeeze(-1)
        self.network.dataset.add_sample(obs, target, priority_ids=onset_ids, num_priority_samples=onset_samples_per_step)

        if self._iterations(env) > ep_saving_start:
            with torch.no_grad():
                logits = self.network(obs)
            output = (torch.sigmoid(logits) >= 0.5).to(logits.dtype)
            _log_rma_metrics(env, output, target, steps_since_onset)
        else:
            output = target

        self._maybe_train(
            env, batch_size, train_epochs, lr, ep_saving_start, ep_saving_interval, ep_saving_end,
            loss_type="binary_cross_entropy_with_logits",
        )
        failure.set_policy_joint_status(output)
        env.estimator_outputs["rma_joint_status"] = output
        return output


def _log_rma_metrics(env, predicted_status: torch.Tensor, joints_status: torch.Tensor, steps_since_onset: torch.Tensor):
    """How well the RMA detects the failed joints (status 0), also right after a failure injected while walking."""
    failed = joints_status < 0.5
    predicted_failed = predicted_status < 0.5

    def failure_recall(env_mask):
        mask = failed & env_mask.unsqueeze(1)
        num_failed = mask.sum()
        return (predicted_failed & mask).sum() / num_failed.clamp(min=1), num_failed > 0

    metrics = {
        "RMA/failure_recall": failure_recall(torch.ones_like(steps_since_onset, dtype=torch.bool)),
        "RMA/onset_failure_recall_0_10_steps": failure_recall((steps_since_onset >= 0) & (steps_since_onset < 10)),
        "RMA/onset_failure_recall_10_30_steps": failure_recall((steps_since_onset >= 10) & (steps_since_onset < 30)),
    }
    num_working = (~failed).sum()
    metrics["RMA/false_failure_rate"] = ((predicted_failed & ~failed).sum() / num_working.clamp(min=1), num_working > 0)

    log = env.extras.setdefault("log", {})
    for key, (value, valid) in metrics.items():
        if valid:
            log[key] = value


def estimator_output(env: ManagerBasedRLEnv, estimator: str) -> torch.Tensor:
    """Last output of a network trained alongside the policy ("concurrent_state_estimation" or "rma_joint_status"),
    computed by the policy group (computed before the critic): the critic observes it without running and training
    the network a second time."""
    return env.estimator_outputs[estimator]


# Privileged (critic) --------------------------------------------------------------------------------------------------


def _normalize(value: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
    """value / nominal, 0 where the nominal value is 0."""
    valid = nominal.abs() > torch.finfo(nominal.dtype).eps
    return torch.where(valid, value / torch.where(valid, nominal, torch.ones_like(nominal)), torch.zeros_like(value))


class actuator_gains(ManagerTermBase):
    """P and D gains of the actuators (hip, thigh, calf, each in its joint order), normalized by the nominal ones (0 for
    the failed joints).

    The nominal gains are read when the observation manager is created, before any reset event randomizes them
    (asset.data.default_joint_stiffness reads 0 for explicit actuators such as the Pace ones)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        names = cfg.params.get("actuator_names", ("hip", "thigh", "calf"))
        self.nominal_stiffness = {name: robot.actuators[name].stiffness.clone() for name in names}
        self.nominal_damping = {name: robot.actuators[name].damping.clone() for name in names}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        actuator_names: tuple[str, ...] = ("hip", "thigh", "calf"),
    ) -> torch.Tensor:
        actuators = env.scene[asset_cfg.name].actuators
        stiffness = [_normalize(actuators[name].stiffness, self.nominal_stiffness[name]) for name in actuator_names]
        damping = [_normalize(actuators[name].damping, self.nominal_damping[name]) for name in actuator_names]
        return torch.cat(stiffness + damping, dim=-1)


def base_height_error(
    env: ManagerBasedRLEnv, desired_base_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str = "pose_height_scanner",
) -> torch.Tensor:
    """|desired_base_height + terrain under the base - base height|."""
    terrain_height = terrain_utils.terrain_height_under_base(env.scene.sensors[sensor_name])
    return torch.abs(
        desired_base_height + terrain_height - t(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
    ).unsqueeze(1)


def terrain_pitch_obs(env: ManagerBasedRLEnv, sensor_name: str = "pose_height_scanner") -> torch.Tensor:
    return terrain_utils.terrain_pitch(env.scene.sensors[sensor_name], env.device).unsqueeze(1)


def feet_contact_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return feet_contacts(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids).float()


def feet_current_air_time(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, failure_command_name: str = "joint_failure"
) -> torch.Tensor:
    """Current air time of each foot, clipped to 1 s, 0 for the failed legs."""
    air_time = torch.clip(t(env.scene.sensors[sensor_cfg.name].data.current_air_time)[:, sensor_cfg.body_ids], max=1.0)
    return air_time * ~legs_down(env, failure_command_name)


def feet_current_contact_time(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, failure_command_name: str = "joint_failure"
) -> torch.Tensor:
    """Current contact time of each foot, clipped to 1 s, 0 for the failed legs."""
    contact_time = t(env.scene.sensors[sensor_cfg.name].data.current_contact_time)[:, sensor_cfg.body_ids]
    return torch.clip(contact_time, max=1.0) * ~legs_down(env, failure_command_name)


def feet_height_error(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    desired_feet_height: float,
    terrain_height_half_size: float,
    scanner_names=FOOT_SCANNERS,
    failure_command_name: str = "joint_failure",
) -> torch.Tensor:
    """|desired_feet_height + terrain under the foot - foot height| of each foot (the foot body, the center of its
    sphere), 0 for the failed legs."""
    feet_terrain_height = terrain_utils.feet_terrain_heights(env, terrain_height_half_size, scanner_names)
    feet_z = t(env.scene[asset_cfg.name].data.body_pos_w)[:, asset_cfg.body_ids, 2]
    return torch.abs(desired_feet_height + feet_terrain_height - feet_z) * ~legs_down(env, failure_command_name)
