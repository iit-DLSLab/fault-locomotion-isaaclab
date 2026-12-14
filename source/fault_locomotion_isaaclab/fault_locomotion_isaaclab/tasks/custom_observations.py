from __future__ import annotations

import os

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from . import custom_events, custom_rewards


def _supervised_network_path(self, filename):
    # Inside the run folder (logs/rsl_rl/<experiment>/<run>/exported), next to the exported policy, when the
    # train script set cfg.log_dir. Otherwise in the current folder, as before
    log_dir = getattr(self.cfg, "log_dir", None)
    if log_dir is None:
        return filename
    return os.path.join(log_dir, "exported", filename)


def _get_concurrent_state_estimation(self):
    # Using a supervised learning state estimation
    obs_concurrent_state_est = torch.cat(
        [
            tensor
            for tensor in (
                #self._imu.data.lin_acc_b,
                self._imu.data.ang_vel_b,
                self._pva.data.projected_gravity_b,
                self._commands,
                self._robot.data.joint_pos[:, self._ids_joints_order] - self._robot.data.default_joint_pos[:, self._ids_joints_order],
                self._robot.data.joint_vel[:, self._ids_joints_order],
                self._actions,
            )
            if tensor is not None
        ],
        dim=-1,
    )
    #the bottom element is the newest observation!!
    self._observation_history_concurrent_state_est = torch.cat((self._observation_history_concurrent_state_est[:,1:,:], obs_concurrent_state_est.unsqueeze(1)), dim=1)
    obs_concurrent_state_est = torch.flatten(self._observation_history_concurrent_state_est, start_dim=1)     

    # Add noise to the observation - this is usually done in direct_rl.py in IsaacLab, but 
    # the obs of concurrent SE does not pass from there - its prediciton yes instead!
    if self.cfg.observation_noise_model:          
        obs_concurrent_state_est = self._observation_noise_model_concurrent_state_est(obs_concurrent_state_est)   

    # Saving data
    output_concurrent_state_est = self._robot.data.root_lin_vel_b
    self._concurrent_state_est_network.dataset.add_sample(obs_concurrent_state_est, output_concurrent_state_est)

    # Prediction
    num_episode_from_start = self.common_step_counter / 24. #self.max_episode_length #HACK this should be taken from rsl rl
    num_final_episode_from_start = self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_end
    if num_episode_from_start > self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_start:
        with torch.no_grad(): 
            prediction_concurrent_state_est = self._concurrent_state_est_network(obs_concurrent_state_est)
        linear_velocity_b = prediction_concurrent_state_est[:, :3]
        # Optional smooth transition: in the first interval after the start, blend ground truth
        # and prediction with a weight alpha on the ground truth decreasing linearly from 1 to 0
        if getattr(self.cfg.concurrent_state_est_cfg, "concurrent_state_est_blend_transition", False):
            progress = (num_episode_from_start - self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_start) / self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_interval
            alpha = max(0.0, 1.0 - progress)
            if alpha > 0.0:
                linear_velocity_b = alpha * self._robot.data.root_lin_vel_b + (1.0 - alpha) * linear_velocity_b
    else:
        linear_velocity_b = self._robot.data.root_lin_vel_b

    # Train at some interval
    if (num_episode_from_start % self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_interval == 0 and 
        num_episode_from_start > self.cfg.concurrent_state_est_cfg.concurrent_state_est_ep_saving_start - 1 and 
            num_episode_from_start < num_final_episode_from_start - 500):  # Adjust the interval as needed
        self._concurrent_state_est_network.train_network(batch_size=self.cfg.concurrent_state_est_cfg.concurrent_state_est_batch_size, 
                                                        epochs=self.cfg.concurrent_state_est_cfg.concurrent_state_est_train_epochs, 
                                                        learning_rate=self.cfg.concurrent_state_est_cfg.concurrent_state_est_lr, device=self.device)
        # Save the network
        self._concurrent_state_est_network.save_network(_supervised_network_path(self, "concurrent_state_estimator.pth"), self.device)    

    return linear_velocity_b  


def _get_rma(self):
    # Learning privileged information via supervised learning
    obs_rma = torch.cat(
        [
            tensor
            for tensor in (
                #self._imu.data.lin_acc_b,
                self._imu.data.ang_vel_b,
                self._pva.data.projected_gravity_b,
                self._commands,
                self._robot.data.joint_pos[:, self._ids_joints_order] - self._robot.data.default_joint_pos[:, self._ids_joints_order],
                self._robot.data.joint_vel[:, self._ids_joints_order],
                self._actions,
            )
            if tensor is not None
        ],
        dim=-1,
    )
    #the bottom element is the newest observation!!
    self._observation_history_rma = torch.cat((self._observation_history_rma[:,1:,:], obs_rma.unsqueeze(1)), dim=1)
    obs = torch.flatten(self._observation_history_rma, start_dim=1)

    # Add noise to the observation - this is usually done in direct_rl.py in IsaacLab, but
    # the obs of concurrent SE does not pass from there - its prediciton yes instead!
    if self.cfg.observation_noise_model:
        obs = self._observation_noise_model_rma(obs.clone())

    # Joint status, 1 for working 0 for failure (order aligns with cfg.desired_joints_order)
    outputs_rma = self._per_leg_joint_status.permute(0, 2, 1).reshape(self._per_leg_joint_status.shape[0], -1).clone()

    # The first steps after a failure injected while walking are rare in the dataset, but they are the ones where
    # the RMA has to detect the failure: we always save some of them. The very first steps are skipped, since the
    # failure is not visible yet in the observations and they would only teach false alarms
    steps_since_onset = custom_events._steps_since_failure_onset(self)
    onset_window = getattr(self.cfg.rma_cfg, "rma_onset_window", (3, 30))
    onset_ids = torch.nonzero(
        (steps_since_onset >= onset_window[0]) & (steps_since_onset <= onset_window[1]), as_tuple=False
    ).squeeze(-1)
    self._rma_network.dataset.add_sample(
        obs, outputs_rma,
        priority_ids=onset_ids,
        num_priority_samples=getattr(self.cfg.rma_cfg, "rma_onset_samples_per_step", 4),
    )

    # Prediction
    num_episode_from_start = self.common_step_counter / 24. #self.max_episode_length #HACK this should be taken from rsl rl
    num_final_episode_from_start = self.cfg.rma_cfg.rma_ep_saving_end
    if num_episode_from_start > self.cfg.rma_cfg.rma_ep_saving_start:
        with torch.no_grad():
            prediction_rma = self._rma_network(obs)
        # The network outputs logits
        obs_rma = (torch.sigmoid(prediction_rma) >= 0.5).to(prediction_rma.dtype)
        _log_rma_metrics(self, obs_rma, outputs_rma, steps_since_onset)
    else:
        obs_rma = outputs_rma

    # Train at some interval
    if (num_episode_from_start % self.cfg.rma_cfg.rma_ep_saving_interval == 0 and
        num_episode_from_start > self.cfg.rma_cfg.rma_ep_saving_start - 1 and
            num_episode_from_start < num_final_episode_from_start - 500):  # Adjust the interval as needed
        self._rma_network.train_network(batch_size=self.cfg.rma_cfg.rma_batch_size,
                                        epochs=self.cfg.rma_cfg.rma_train_epochs,
                                        learning_rate=self.cfg.rma_cfg.rma_lr,
                                        device=self.device,
                                        loss_type="binary_cross_entropy_with_logits")
        # Save the network
        self._rma_network.save_network(_supervised_network_path(self, "rma.pth"), self.device)

    return obs_rma


def _log_rma_metrics(self, predicted_status: torch.Tensor, joints_status: torch.Tensor, steps_since_onset: torch.Tensor):
    """Log how well the RMA detects the failed joints (status 0), also right after a failure injected while walking."""
    failed = joints_status < 0.5
    predicted_failed = predicted_status < 0.5

    def failure_recall(env_mask):
        mask = failed & env_mask.unsqueeze(1)
        num_failed = mask.sum()
        return (predicted_failed & mask).sum() / num_failed.clamp(min=1), num_failed > 0

    all_envs = torch.ones_like(steps_since_onset, dtype=torch.bool)
    metrics = {
        "RMA/failure_recall": failure_recall(all_envs),
        "RMA/onset_failure_recall_0_10_steps": failure_recall((steps_since_onset >= 0) & (steps_since_onset < 10)),
        "RMA/onset_failure_recall_10_30_steps": failure_recall((steps_since_onset >= 10) & (steps_since_onset < 30)),
    }
    num_working = (~failed).sum()
    metrics["RMA/false_failure_rate"] = ((predicted_failed & ~failed).sum() / num_working.clamp(min=1), num_working > 0)

    log = self.extras.setdefault("log", {})
    for key, (value, valid) in metrics.items():
        if valid:
            log[key] = value


def _normalize_actuator_gain(gain: torch.Tensor, nominal_gain: torch.Tensor) -> torch.Tensor:
    """Normalize an explicit actuator gain without dividing by a zero nominal gain."""
    valid = nominal_gain.abs() > torch.finfo(nominal_gain.dtype).eps
    denominator = torch.where(valid, nominal_gain, torch.ones_like(nominal_gain))
    return torch.where(valid, gain / denominator, torch.zeros_like(gain))


def _get_privileged_observation(self):

    asset_cfg = SceneEntityCfg("robot", joint_names=[".*"])
    asset: Articulation = self.scene[asset_cfg.name]

    # PD of the joints
    hip_stiffness = _normalize_actuator_gain(
        asset.actuators["hip"].stiffness, self._nominal_actuator_stiffness["hip"]
    )
    thigh_stiffness = _normalize_actuator_gain(
        asset.actuators["thigh"].stiffness, self._nominal_actuator_stiffness["thigh"]
    )
    calf_stiffness = _normalize_actuator_gain(
        asset.actuators["calf"].stiffness, self._nominal_actuator_stiffness["calf"]
    )

    hip_damping = _normalize_actuator_gain(
        asset.actuators["hip"].damping, self._nominal_actuator_damping["hip"]
    )
    thigh_damping = _normalize_actuator_gain(
        asset.actuators["thigh"].damping, self._nominal_actuator_damping["thigh"]
    )
    calf_damping = _normalize_actuator_gain(
        asset.actuators["calf"].damping, self._nominal_actuator_damping["calf"]
    )

    # height error
    height_data_scanner = self._pose_height_scanner.data.ray_hits_w[..., 2]
    height_data_scanner = torch.nan_to_num(height_data_scanner, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data_scanner = torch.clip(height_data_scanner, min=-5, max=5) # Handle inf values
    mean_height_ray = torch.mean(height_data_scanner, dim=1)
    height_error = torch.abs(self.cfg.rewards_cfg.desired_base_height + mean_height_ray - self._robot.data.root_state_w[:, 2])

    # terrain orientation
    height_map_resolution = self._pose_height_scanner.cfg.pattern_cfg.resolution
    height_map_x_points = int(round(self._pose_height_scanner.cfg.pattern_cfg.size[0] / height_map_resolution)) + 1
    height_map_y_points = int(round(self._pose_height_scanner.cfg.pattern_cfg.size[1] / height_map_resolution))
    distance_between_front_and_back = (height_map_x_points/2)* height_map_resolution

    cols_back = torch.arange(0, height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(int(height_map_x_points/2))
    cols_back = cols_back.flatten().to(height_data_scanner.device)
    selected_height_data_back = height_data_scanner[:, cols_back]

    cols_front = torch.arange(int(height_map_x_points/2), height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(int(height_map_x_points/2))
    cols_front = cols_front.flatten().to(height_data_scanner.device)
    selected_height_data_front = height_data_scanner[:, cols_front]

    mean_height_ray_front = torch.mean(selected_height_data_front, dim=1)
    mean_height_ray_back = torch.mean(selected_height_data_back, dim=1)
    delta_z = mean_height_ray_front - mean_height_ray_back
    delta_s = torch.tensor(distance_between_front_and_back).to(self.device)
    terrain_pitch = -torch.atan2(delta_z, delta_s)

    # contact foot
    contacts_foot = self._contact_sensor.data.net_forces_w_history[:, :, self._feet_contact_sensor_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0

    # air and contact time
    joints_status = self._per_leg_joint_status.permute(0, 2, 1).reshape(self._per_leg_joint_status.shape[0], -1).clone()
    legs_status = (self._per_leg_joint_status.all(dim=2)).float()
    legs_status = legs_status.reshape(legs_status.shape[0], -1)

    current_air_time = self._contact_sensor.data.current_air_time[:, self._feet_contact_sensor_ids]
    current_air_time = torch.clip(current_air_time, max=1.0)*legs_status

    current_contact_time = self._contact_sensor.data.current_contact_time[:, self._feet_contact_sensor_ids]
    current_contact_time = torch.clip(current_contact_time, max=1.0)*legs_status

    # Foot height tracking error (per foot, relative to local terrain height; zeroed for failed legs)
    feet_terrain_height = custom_rewards._get_feet_terrain_heights(self)
    foot_error = torch.abs(
        self.cfg.rewards_cfg.desired_feet_height + feet_terrain_height - self._robot.data.body_pos_w[:, self._feet_ids_robot, 2]
    ) * legs_status

    # Pose height scanner data
    height_data = (
        self._pose_height_scanner.data.pos_w[:, 2].unsqueeze(1)
        - self._pose_height_scanner.data.ray_hits_w[..., 2]
        - 0.5
    )
    height_data = torch.nan_to_num(height_data, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data = height_data.clip(-1.0, 1.0)

    obs_privileged = torch.cat((
                        hip_stiffness, thigh_stiffness, calf_stiffness, #P gain
                        hip_damping, thigh_damping, calf_damping, #D gain
                        self._robot.data.root_lin_vel_b,
                        height_error.unsqueeze(1),
                        terrain_pitch.unsqueeze(1),
                        contacts_foot,
                        current_air_time,
                        current_contact_time,
                        foot_error,
                        height_data,
                        )
                    , dim=-1)
    return obs_privileged
