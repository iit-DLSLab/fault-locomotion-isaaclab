# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from matplotlib import scale

import copy
import gymnasium as gym
import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg, RayCaster, RayCasterCfg, patterns, Imu, Pva, PvaCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseModel


try:
    from .. import custom_rewards, custom_events, custom_observations, custom_visualizations
except Exception:
    from fault_locomotion_isaaclab.tasks import custom_rewards, custom_events, custom_observations, custom_visualizations


from .go2_env_cfg import Go2FlatEnvCfg, Go2RoughVisionEnvCfg, Go2RoughBlindEnvCfg
from .pegasus_env_cfg import PegasusFlatEnvCfg, PegasusRoughVisionEnvCfg, PegasusRoughBlindEnvCfg

from fault_locomotion_isaaclab.tasks.supervised_learning_networks import create_supervised_network


def varying_action_source_ids(legs_down: torch.Tensor) -> torch.Tensor:
    """Indices that bring the actions of the varying action space (cfg.actions_cfg.use_varying_action_space) to
    cfg.desired_joints_order (all hips, all thighs, all calves): joint_actions = actions.gather(1, ids).

    The experts with a failure output the actions grouped per leg [hip, thigh, calf]: first the working legs, then
    the failed ones (zero padded), both in FL, FR, RL, RR order. E.g.
    fl_down -> [FR, RL, RR, FL], rl_rr_down -> [FL, FR, RL, RR], fl_rr_down -> [FR, RL, FL, RR].
    Without failures the actions are already in cfg.desired_joints_order.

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


class FaultLocomotionEnv(DirectRLEnv):

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self._edge_map_visualizer = None
        self._feet_edge_swing_visualizer = None
        self._height_map_visualizer = None
        # Isaac Lab 3.0: the InteractiveScene owns the construction and the cloning of the assets and sensors,
        # so they must be declared on cfg.scene before the scene is created
        self._populate_scene_cfg(cfg)
        super().__init__(cfg, render_mode, **kwargs)

        # Joint position command (deviation from default joint positions)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        self._previous_previous_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        # Vertical feet velocity at the previous step, used to penalize the touchdown velocity
        self._last_feet_vz = torch.zeros(self.num_envs, 4, device=self.device)
        # Output of the exponential moving average action filter
        self._filtered_actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )

        # X/Y linear velocity and yaw angular velocity commands
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)

        # Swing peak
        self._swing_peak = torch.tensor([0.0, 0.0, 0.0, 0.0], device=self.device).repeat(self.num_envs,1)
        self._swing_peak_periodic = torch.tensor([0.0, 0.0, 0.0, 0.0], device=self.device).repeat(self.num_envs,1)
        
        # Desired Hip Offset
        self._desired_hip_offset_y = torch.tensor([-self.cfg.rewards_cfg.desired_hip_offset_y, self.cfg.rewards_cfg.desired_hip_offset_y, -self.cfg.rewards_cfg.desired_hip_offset_y, self.cfg.rewards_cfg.desired_hip_offset_y], device=self.device)
        self._desired_hip_offset_x = torch.tensor([-self.cfg.rewards_cfg.desired_hip_offset_x, -self.cfg.rewards_cfg.desired_hip_offset_x, self.cfg.rewards_cfg.desired_hip_offset_x, self.cfg.rewards_cfg.desired_hip_offset_x], device=self.device)
        self._support_feet_by_failed_leg = torch.tensor(
            [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]],
            dtype=torch.long,
            device=self.device,
        )
        self._body_masses = self._robot.data.body_mass.torch.clone()
        
        # Periodic gait
        # Step frequency ramps linearly with the commanded xy linear velocity norm, from
        # cfg.rewards_cfg.desired_step_freq (at/below cfg.rewards_cfg.step_freq_vel_norm_low) up to
        # cfg.rewards_cfg.desired_step_freq_max (at/above cfg.rewards_cfg.step_freq_vel_norm_high).
        self._step_freq = torch.full((self.num_envs, 1), self.cfg.rewards_cfg.desired_step_freq, device=self.device)
        self._duty_factor = torch.tensor(self.cfg.rewards_cfg.desired_duty_factor, device=self.device)
        self._phase_offset = torch.tensor(self.cfg.rewards_cfg.desired_phase_offset, device=self.device).repeat(self.num_envs,1)
        self._phase_signal = self._phase_offset.clone()# + self.step_dt * self._step_freq * torch.rand(self.num_envs, 1, device=self.device)*10.
        self._phase_signal = self._phase_signal % 1.0


        # Observation history
        self._observation_history = torch.zeros(self.num_envs, cfg.observations_cfg.history_length, cfg.observations_cfg.single_observation_space, device=self.device)

        # Per-leg, per-joint status [num_envs, 4 legs, 3 joints]
        # legs: [FL, FR, RL, RR]; joints: [hip, thigh, calf]
        # Note: _setup_scene may have already created and populated this via custom_events.
        self._per_leg_joint_status = torch.zeros(self.num_envs, 4, 3, dtype=torch.float, device=self.device)
        # Joint status as seen by the policy, same shape: the ground truth, or the RMA prediction when it is used.
        # It drives the explicit expert activation and the action rearrangement, as in deploy
        self._policy_per_leg_joint_status = torch.ones(self.num_envs, 4, 3, dtype=torch.float, device=self.device)


        ############################## LOOK HERE ##############################
        # Per-env failure type persisted across the episode (0: none, 1: FL, 2: FR, 3: RL, 4: RR)
        self._failure_type = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # RMA
        if(cfg.use_rma == True):
            self._rma_network = create_supervised_network(
                cfg.rma_cfg.rma_observation_space,
                cfg.rma_cfg.rma_output_space,
                network_type=getattr(cfg.rma_cfg, "rma_network_type", "mlp"),
                sequence_length=cfg.rma_cfg.rma_history_length,
                output_activation="identity",
            )
            self._rma_network.to(self.device)
            self._observation_history_rma = torch.zeros(self.num_envs, cfg.rma_cfg.rma_history_length, cfg.rma_cfg.single_rma_observation_space, device=self.device)

        # Learned State Estimator
        if(cfg.base_state_source == "concurrent_se"):
            self._concurrent_state_est_network = create_supervised_network(
                cfg.concurrent_state_est_cfg.concurrent_state_est_observation_space,
                cfg.concurrent_state_est_cfg.concurrent_state_est_output_space,
                network_type=getattr(cfg.concurrent_state_est_cfg, "concurrent_state_est_network_type", "mlp"),
                sequence_length=cfg.concurrent_state_est_cfg.concurrent_state_est_history_length,
            )
            self._concurrent_state_est_network.to(self.device)
            self._observation_history_concurrent_state_est = torch.zeros(self.num_envs, cfg.concurrent_state_est_cfg.concurrent_state_est_history_length, cfg.concurrent_state_est_cfg.single_concurrent_state_est_observation_space, device=self.device)

        # Observation noise with a separate std for each term, see cfg.observations_cfg.observation_noise_std.
        # The terms must follow the same order used to build the observations
        if self.cfg.observation_noise_model:
            num_joints = cfg.action_space
            # The policy sees the IMU acceleration only with base_state_source "imu", otherwise a velocity (ground truth or
            # concurrent SE prediction). The RMA and concurrent SE inputs do not use the IMU linear acceleration
            base_linear_term = "base_linear_acc" if cfg.base_state_source == "imu" else "base_linear_vel"
            proprio_terms = [
                (base_linear_term, 3),
                ("base_ang_vel", 3),
                ("projected_gravity", 3),
                ("commands", 3),
                ("joint_pos", num_joints),
                ("joint_vel", num_joints),
                ("actions", num_joints),
            ]
            # with RMA the joint status is replaced by its prediction
            joint_status_term = ("rma", cfg.rma_cfg.rma_output_space) if cfg.use_rma else ("joint_status", num_joints)
            policy_terms = (
                proprio_terms + [("clock", 8 if cfg.observations_cfg.use_clock_signal else 0), joint_status_term]
            ) * cfg.observations_cfg.history_length
            if getattr(cfg, "perceptive_height_scanner", None) is not None:
                pattern_cfg = cfg.perceptive_height_scanner.pattern_cfg
                height_map_x_points = int(round(pattern_cfg.size[0] / pattern_cfg.resolution)) + 1
                height_map_y_points = int(round(pattern_cfg.size[1] / pattern_cfg.resolution)) + 1
                policy_terms += [("height_map", height_map_x_points * height_map_y_points)]
            policy_terms += [("expert_activation", 1)]

            self._observation_noise_model = self._make_observation_noise_model(policy_terms)
            # Global height map offset, the same for all the cells: a bias sampled at reset plus a noise
            # sampled at every time-step, both shared by the whole height map of an env
            self._height_map_global_bias = torch.zeros(self.num_envs, 1, device=self.device)
            if cfg.use_rma:
                # the RMA does not use the IMU linear acceleration
                self._observation_noise_model_rma = self._make_observation_noise_model(
                    proprio_terms[1:] * cfg.rma_cfg.rma_history_length
                )
            if cfg.base_state_source == "concurrent_se":
                # the concurrent SE does not use the IMU linear acceleration
                self._observation_noise_model_concurrent_state_est = self._make_observation_noise_model(
                    proprio_terms[1:] * cfg.concurrent_state_est_cfg.concurrent_state_est_history_length
                )


        # Logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "track_height_exp",
                "track_lin_vel_xy_exp",
                "track_lin_vel_z_l2",
                "track_orientation_l2",
                "track_ang_vel_xy_l2",
                "track_ang_vel_z_exp",

                "undesired_contacts",
                "action_rate_l2",
                "action_smoothness_l2",
                
                "joints_hip_pos_l2",
                "joints_thigh_pos_l2",
                "joints_calf_pos_l2",
                "joints_acc_l2",
                "joints_torques_l2",
                "joints_energy_l1",
                
                "feet_air_time",
                "feet_air_time_variance",
                "feet_height_clearance_aperiodic",
                "feet_height_clearance_periodic",
                "feet_swing_trajectory_periodic",
                "feet_swing_trajectory_aperiodic",
                "feet_slide",
                "feet_landing_vel_l2",
                "feet_to_hip_distance_l2",
                "com_support_polygon",
                "feet_edge_stance",
                "feet_edge_swing",
                "feet_vertical_surface_contacts",

                "periodic_contact_suggestion",
                "stance_contact_suggestion",
                "feet_min_stance_contacts",

                "two_legs_track_height_exp",
            ]
        }
        # Get specific body indices
        self._base_contact_sensor_id, _ = self._contact_sensor.find_bodies("base")
        self._feet_contact_sensor_ids, _ = self._contact_sensor.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        self._hip_contact_sensor_ids, _ = self._contact_sensor.find_bodies(["FL_hip", "FR_hip", "RL_hip", "RR_hip"], preserve_order=True)
        self._thigh_contact_sensor_ids, _ = self._contact_sensor.find_bodies(["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"], preserve_order=True)
        self._calf_contact_sensor_ids, _ = self._contact_sensor.find_bodies(["FL_calf", "FR_calf", "RL_calf", "RR_calf"], preserve_order=True)
        self._undesired_contact_body_ids = self._base_contact_sensor_id + self._hip_contact_sensor_ids + self._thigh_contact_sensor_ids + self._calf_contact_sensor_ids

        #two legs specific undesired contact body ids(front hip thigh)
        self._two_legs_undesired_contact_body_ids = self._hip_contact_sensor_ids[:2]

        self._feet_ids_robot, _ = self._robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        self._hip_ids_robot, _ = self._robot.find_bodies(["FL_hip", "FR_hip", "RL_hip", "RR_hip"], preserve_order=True)

        # Ensure the order is consistent with the one expected in the cfg
        self._ids_joints_order = self._robot.find_joints(name_keys=self.cfg.desired_joints_order, preserve_order=True)[0]

        self._actuator_joint_ids = {}
        self._actuator_leg_ids = {}
        self._nominal_actuator_stiffness = {}
        self._nominal_actuator_damping = {}
        self._healthy_actuator_stiffness = {}
        self._healthy_actuator_damping = {}
        for joint_type in ("hip", "thigh", "calf"):
            actuator = self._robot.actuators[joint_type]
            if isinstance(actuator.joint_indices, slice):
                joint_ids = torch.arange(self._robot.num_joints, device=self.device, dtype=torch.long)[actuator.joint_indices]
            else:
                joint_ids = torch.as_tensor(actuator.joint_indices, dtype=torch.long, device=self.device)
            self._actuator_joint_ids[joint_type] = joint_ids
            self._actuator_leg_ids[joint_type] = {
                leg: actuator.joint_names.index(f"{leg}_{joint_type}_joint") for leg in ("FL", "FR", "RL", "RR")
            }
            self._nominal_actuator_stiffness[joint_type] = actuator.stiffness.clone()
            self._nominal_actuator_damping[joint_type] = actuator.damping.clone()
            self._healthy_actuator_stiffness[joint_type] = actuator.stiffness.clone()
            self._healthy_actuator_damping[joint_type] = actuator.damping.clone()

        if (
            getattr(self.cfg.rewards_cfg, "visualize_edge_map", False)
            or getattr(self.cfg.rewards_cfg, "visualize_feet_edge_swing_zone", False)
            or getattr(self.cfg, "visualize_height_map_with_noise", False)
        ):
            self.set_debug_vis(True)


    @staticmethod
    def _populate_scene_cfg(cfg):
        """Declare the robot, the sensors, the terrain and the light on cfg.scene.

        In Isaac Lab 3.0 the InteractiveScene builds the clone plan from the declared entities, constructs them and
        replicates env_0 (including the PhysX collision filtering with the terrain). The entities keep the names used
        so far, and the env cfg fields (cfg.robot, cfg.terrain, ...) are left in place, so the rest of the code and the
        hydra overrides are unchanged.
        """
        scene = cfg.scene
        scene.robot = cfg.robot
        scene.contact_sensor = cfg.contact_sensor
        # Keep the base-centered scanner for base-height and terrain-orientation terms.
        scene.pose_height_scanner = cfg.pose_height_scanner

        # Use one small height map centered on each foot for the clearance rewards.
        for foot_name in ("FL_foot", "FR_foot", "RL_foot", "RR_foot"):
            # Preserve the configured hierarchy, replacing the leg prefix in each link.
            leg_prefix = foot_name.split("_", 1)[0]
            scanner_cfg = cfg.foot_height_scanner.replace(
                prim_path=cfg.foot_height_scanner.prim_path.replace("FL_", f"{leg_prefix}_"),
                visualizer_cfg=cfg.foot_height_scanner.visualizer_cfg.replace(
                    prim_path=f"/Visuals/{foot_name}HeightScanner"
                ),
            )
            setattr(scene, f"{foot_name.lower()}_height_scanner", scanner_cfg)

        # Add the perceptive scanner only for vision-based locomotion.
        if getattr(cfg, "perceptive_height_scanner", None) is not None:
            scene.perceptive_height_scanner = cfg.perceptive_height_scanner
        # The edge scanner is only used by the feet edge rewards (never observed), so it is available for blind locomotion as well
        if getattr(cfg, "edge_height_scanner", None) is not None:
            scene.edge_height_scanner = cfg.edge_height_scanner

        # we add an imu
        scene.imu = cfg.imu
        # Report ideal projected gravity in the same frame as the IMU measurements.
        scene.pva = PvaCfg(
            prim_path=cfg.imu.prim_path,
            update_period=cfg.imu.update_period,
            offset=PvaCfg.OffsetCfg(pos=cfg.imu.offset.pos, rot=cfg.imu.offset.rot),
        )

        # the scene sets num_envs and env_spacing of the terrain
        scene.terrain = cfg.terrain
        # add lights
        scene.light = AssetBaseCfg(
            prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        )

    def _setup_scene(self):
        # The entities are constructed and cloned by the InteractiveScene, see _populate_scene_cfg
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene["contact_sensor"]
        self._pose_height_scanner = self.scene["pose_height_scanner"]
        self._foot_height_scanners = [
            self.scene[f"{foot_name.lower()}_height_scanner"] for foot_name in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        ]
        if getattr(self.cfg, "perceptive_height_scanner", None) is not None:
            self._perceptive_height_scanner = self.scene["perceptive_height_scanner"]
        if getattr(self.cfg, "edge_height_scanner", None) is not None:
            self._edge_height_scanner = self.scene["edge_height_scanner"]
        self._imu = self.scene["imu"]
        self._pva = self.scene["pva"]
        self._terrain = self.scene.terrain


    def _pre_physics_step(self, actions: torch.Tensor):
        self._previous_previous_actions = self._previous_actions.clone()
        self._previous_actions = self._actions.clone()


        #rearrange actions if explicit expert with use_varying_action_space
        #to change with the number of experts, the action space you choose etc
        if(getattr(self.cfg.actions_cfg, "use_varying_action_space", False)):
            # The status seen by the policy when it computed these actions (RMA prediction if used)
            legs_down = ~self._policy_per_leg_joint_status.bool().all(dim=2)
            # Not done in place, otherwise we would also modify the actions stored by the runner
            actions = torch.gather(actions, 1, varying_action_source_ids(legs_down))


        self._actions = actions.clone()
        
        # Clip the action
        self._actions = torch.clamp(self._actions, -self.cfg.actions_cfg.desired_clip_actions, self.cfg.actions_cfg.desired_clip_actions)

        # Filter the action with an exponential moving average (low-pass on the filter output, not on the raw actions)
        if(self.cfg.actions_cfg.use_filter_actions):
            alpha = self.cfg.actions_cfg.action_filter_alpha
            self._filtered_actions = alpha * self._actions + (1 - alpha) * self._filtered_actions
            self._processed_actions = self.cfg.actions_cfg.action_scale * self._filtered_actions + self._robot.data.default_joint_pos[:, self._ids_joints_order]
        else:
            self._processed_actions = self.cfg.actions_cfg.action_scale * self._actions + self._robot.data.default_joint_pos[:, self._ids_joints_order]


    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions, joint_ids=self._ids_joints_order)


    def _make_observation_noise_model(self, terms: list[tuple[str, int]]) -> NoiseModel:
        # Expand the (noise std, bias std) of each term to one value per observation dimension
        noise_std = [self.cfg.observations_cfg.observation_noise_std[name][0] for name, size in terms for _ in range(size)]
        bias_std = [self.cfg.observations_cfg.observation_noise_std[name][1] for name, size in terms for _ in range(size)]

        noise_model_cfg = copy.deepcopy(self.cfg.observation_noise_model)
        noise_model_cfg.noise_cfg.std = torch.tensor(noise_std, device=self.device)
        noise_model_cfg.bias_noise_cfg.std = torch.tensor(bias_std, device=self.device)
        noise_model = noise_model_cfg.class_type(noise_model_cfg, num_envs=self.num_envs, device=self.device)

        # A first call sizes the bias to the observation, otherwise the first reset fails
        noise_model(torch.zeros(self.num_envs, len(noise_std), device=self.device))
        return noise_model

    def _get_observations(self) -> dict:
        
        # Change the failure type if needed, and update the per-leg joint status accordingly
        custom_events._get_new_random_failures(self)

        # Sample new commands if needed
        custom_events._get_new_random_commands(self)


        # Observation --------------------------------------------------------------------------------------
        clock_data = None
        if(self.cfg.observations_cfg.use_clock_signal):
            # Ramp the step frequency linearly with the commanded xy linear velocity norm:
            # cfg.rewards_cfg.desired_step_freq below cfg.rewards_cfg.step_freq_vel_norm_low, cfg.rewards_cfg.desired_step_freq_max
            # above cfg.rewards_cfg.step_freq_vel_norm_high, linear in between.
            cmd_lin_vel_xy_norm = torch.norm(self._commands[:, :2], dim=1, keepdim=True)
            ramp = (cmd_lin_vel_xy_norm - self.cfg.rewards_cfg.step_freq_vel_norm_low) / (
                self.cfg.rewards_cfg.step_freq_vel_norm_high - self.cfg.rewards_cfg.step_freq_vel_norm_low
            )
            ramp = torch.clamp(ramp, 0.0, 1.0)
            self._step_freq = self.cfg.rewards_cfg.desired_step_freq + ramp * (self.cfg.rewards_cfg.desired_step_freq_max - self.cfg.rewards_cfg.desired_step_freq)

            # Increment the phase signal by the step frequency and wrap to [0, 1)
            self._phase_signal += self.step_dt * self._step_freq
            self._phase_signal = self._phase_signal % 1.0
            # While standing the phase is held at the phase offset, as after a reset, so walking always
            # starts from the same point of the gait cycle instead of a random one (possibly mid swing)
            should_move = torch.norm(self._commands[:, :3], dim=1) > 0.01
            self._phase_signal = torch.where(should_move.unsqueeze(1), self._phase_signal, self._phase_offset)
            # Encode the phase as sin/cos so the signal stays continuous at the 1 -> 0 wrap: [sin FL..RR, cos FL..RR]
            # While standing this is the clock of the phase offset (all feet in stance, since offsets < duty factor)
            clock_data = torch.cat([torch.sin(2.0 * torch.pi * self._phase_signal), torch.cos(2.0 * torch.pi * self._phase_signal)], dim=1)

            # OLD: for all the envs that are not moving, we put -1
            #clock_data[:, :] = clock_data[:, :]*should_move.unsqueeze(1).expand(-1, 8) + -1.0* ~should_move.unsqueeze(1).expand(-1, 8)
            

        # Choosing the main source of observation
        if(self.cfg.base_state_source == "concurrent_se"):
            # If Concurrent SE/Learned State Estimator, we predict linear and angular vel from IMU
            velocity_b = custom_observations._get_concurrent_state_estimation(self)
            angular_velocity_b = self._imu.data.ang_vel_b
            projected_gravity_b = self._pva.data.projected_gravity_b
        elif(self.cfg.base_state_source == "imu"):
            # Using directly the IMU
            velocity_b = self._imu.data.lin_acc_b * 0.0 # we don't use the IMU linear acceleration for now, since it is too noisy and not very useful for locomotion
            angular_velocity_b = self._imu.data.ang_vel_b
            projected_gravity_b = self._pva.data.projected_gravity_b
        else:
            #Using a model-based state estimation
            velocity_b = self._robot.data.root_lin_vel_b
            angular_velocity_b = self._robot.data.root_ang_vel_b
            projected_gravity_b = self._robot.data.projected_gravity_b
        
        
        # Standard Obs for the Actor/Critic
        obs = torch.cat(
            [
                tensor
                for tensor in (
                    velocity_b,
                    angular_velocity_b,
                    projected_gravity_b ,
                    self._commands,
                    self._robot.data.joint_pos[:, self._ids_joints_order] - self._robot.data.default_joint_pos[:, self._ids_joints_order],
                    self._robot.data.joint_vel[:, self._ids_joints_order],
                    self._actions,
                    clock_data,
                )
                if tensor is not None
            ],
            dim=-1,
        )


        # If RMA, we add some other predicted obs
        self._policy_per_leg_joint_status = self._per_leg_joint_status.clone()
        if(self.cfg.use_rma):
            # Predict the RMA observation
            joints_status_rma = custom_observations._get_rma(self)
            obs = torch.cat((obs, joints_status_rma), dim=-1)
            # The policy believes the predicted joint status, [hips, thighs, calves] -> [legs, joints]
            self._policy_per_leg_joint_status = joints_status_rma.reshape(self.num_envs, 3, 4).permute(0, 2, 1).clone()
        else:
            # Append joint status, 1 for working 0 for failure (order aligns with cfg.desired_joints_order)
            joints_status = self._per_leg_joint_status.permute(0, 2, 1).reshape(self._per_leg_joint_status.shape[0], -1).clone()
            obs = torch.cat((obs, joints_status), dim=-1)


        if(self.cfg.observations_cfg.use_observation_history):
            #the bottom element is the newest observation!!
            self._observation_history = torch.cat((self._observation_history[:,1:,:], obs.unsqueeze(1)), dim=1)
            obs = torch.flatten(self._observation_history, start_dim=1)


        # Final observations dictionary
        observations = {"policy": obs}    
        

        # Critic OBS could be different if needed
        if(self.cfg.observations_cfg.use_asymmetric_ppo):
            obs_critic = custom_observations._get_privileged_observation(self)
            observations["critic"] = torch.cat((obs, obs_critic), dim=-1)
        else:
            observations["critic"] = obs


        # Add heightmap data to obs if needed
        if(getattr(self.cfg, "perceptive_height_scanner", None) is not None):
            height_data = (
                self._perceptive_height_scanner.data.pos_w[:, 2].unsqueeze(1) - self._perceptive_height_scanner.data.ray_hits_w[..., 2] - 0.5
            )
            height_data = torch.nan_to_num(height_data, nan=0.0, posinf=1.0, neginf=-1.0)
            height_data = height_data.clip(-1.0, 1.0)
            # The policy also gets the global height map offset, the critic sees the clean height map
            height_data_policy = height_data
            if self.cfg.observation_noise_model:
                global_noise_std = self.cfg.observations_cfg.observation_noise_std["height_map_global"][0]
                height_map_offset = self._height_map_global_bias + global_noise_std * torch.randn_like(self._height_map_global_bias)
                height_data_policy = height_data + height_map_offset
            observations["policy"] = torch.cat((observations["policy"], height_data_policy), dim=-1)
            observations["critic"] = torch.cat((observations["critic"], height_data), dim=-1)

        # explicit expert_activation: scalar expert id
        # 0: all legs working
        # 1: only one front leg down (FL or FR)
        # 2: only one rear leg down (RL or RR)
        # 3: RL and RR down
        # 4: lateral legs down (FL-RL or FR-RR)
        # 5: diagonal legs down (FL-RR or FR-RL)
        # From the status seen by the policy (RMA prediction if used), as in deploy
        legs_status =  (self._policy_per_leg_joint_status.all(dim=2)).float()
        legs_status = legs_status.reshape(legs_status.shape[0], -1)
        legs_down = ~legs_status.bool()
        num_legs_down = legs_down.sum(dim=1)
        expert_activation = torch.zeros(self.num_envs, 1, device=self.device)
        expert_activation[
            (legs_down[:, 0] | legs_down[:, 1]) & (num_legs_down == 1), 0
        ] = 1.0
        expert_activation[
            (legs_down[:, 2] | legs_down[:, 3]) & (num_legs_down == 1), 0
        ] = 2.0
        expert_activation[
            legs_down[:, 2] & legs_down[:, 3] & (num_legs_down == 2), 0
        ] = 3.0
        expert_activation[
            ((legs_down[:, 0] & legs_down[:, 2]) | (legs_down[:, 1] & legs_down[:, 3])) & (num_legs_down == 2), 0
        ] = 4.0
        expert_activation[
            ((legs_down[:, 0] & legs_down[:, 3]) | (legs_down[:, 1] & legs_down[:, 2])) & (num_legs_down == 2), 0
        ] = 5.0
        observations["policy"] = torch.cat((observations["policy"], expert_activation), dim=-1)
        observations["critic"] = torch.cat((observations["critic"], expert_activation), dim=-1)
        # ------------------------------------------------------------------------------------------

        return observations


    def _get_rewards(self) -> torch.Tensor:
        track_height_exp = custom_rewards.track_height_exp(self)
        track_lin_vel_xy_exp = custom_rewards.track_lin_vel_xy_exp(self)
        track_lin_vel_z_l2 = custom_rewards.track_lin_vel_z_l2(self)
        track_orientation_l2 = custom_rewards.track_orientation_l2(self)
        two_legs_track_height_exp = custom_rewards.two_legs_track_height_exp(self)
        track_ang_vel_xy_l2 = custom_rewards.track_ang_vel_xy_l2(self)
        track_ang_vel_z_exp = custom_rewards.track_ang_vel_z_exp(self)
        action_rate_l2 = custom_rewards.action_rate_l2(self)
        action_smoothness_l2 = custom_rewards.action_smoothness_l2(self)
        undesired_contacts = custom_rewards.undesired_contacts(self)
        joints_acc_l2 = custom_rewards.joints_acc_l2(self)
        joints_torques_l2 = custom_rewards.joints_torques_l2(self)
        joints_energy_l1 = custom_rewards.joints_energy_l1(self)
        joints_hip_pos_l2 = custom_rewards.joints_hip_pos_l2(self)
        joints_thigh_pos_l2 = custom_rewards.joints_thigh_pos_l2(self)
        joints_calf_pos_l2 = custom_rewards.joints_calf_pos_l2(self)
        periodic_contact_suggestion = custom_rewards.periodic_contact_suggestion(self)
        stance_contact_suggestion = custom_rewards.stance_contact_suggestion(self)
        feet_min_stance_contacts = custom_rewards.feet_min_stance_contacts(self)
        feet_air_time = custom_rewards.feet_air_time(self)
        feet_air_time_variance = custom_rewards.feet_air_time_variance(self)
        feet_slide = custom_rewards.feet_slide(self)
        feet_height_clearance_periodic = custom_rewards.feet_height_clearance_periodic(self)
        feet_height_clearance_aperiodic = custom_rewards.feet_height_clearance_aperiodic(self)
        feet_to_hip_distance_l2 = custom_rewards.feet_to_hip_distance_l2(self)
        com_support_polygon = custom_rewards.com_support_polygon(self)
        feet_vertical_surface_contacts = custom_rewards.feet_vertical_surface_contacts(self)
        feet_landing_vel_l2 = custom_rewards.feet_landing_vel_l2(self)
        feet_edge_stance = custom_rewards.feet_edge_stance(self)
        feet_edge_swing = custom_rewards.feet_edge_swing(self)
        feet_swing_trajectory_periodic = custom_rewards.feet_swing_trajectory_periodic(self)
        feet_swing_trajectory_aperiodic = custom_rewards.feet_swing_trajectory_aperiodic(self)

        rewards = {
            "track_height_exp": track_height_exp * self.cfg.rewards_cfg.height_reward_scale * self.step_dt,
            "track_lin_vel_xy_exp": track_lin_vel_xy_exp * self.cfg.rewards_cfg.lin_vel_reward_scale * self.step_dt,
            "track_lin_vel_z_l2": track_lin_vel_z_l2 * self.cfg.rewards_cfg.z_vel_reward_scale * self.step_dt,
            "track_orientation_l2": track_orientation_l2 * self.cfg.rewards_cfg.orientation_reward_scale * self.step_dt,
            "track_ang_vel_xy_l2": track_ang_vel_xy_l2 * self.cfg.rewards_cfg.ang_vel_reward_scale * self.step_dt,
            "track_ang_vel_z_exp": track_ang_vel_z_exp * self.cfg.rewards_cfg.yaw_rate_reward_scale * self.step_dt,

            "undesired_contacts": undesired_contacts * self.cfg.rewards_cfg.undersired_contact_reward_scale * self.step_dt,
            "action_rate_l2": action_rate_l2 * self.cfg.rewards_cfg.action_rate_reward_scale * self.step_dt,
            "action_smoothness_l2": action_smoothness_l2 * self.cfg.rewards_cfg.action_smoothness_reward_scale * self.step_dt,

            "joints_hip_pos_l2": joints_hip_pos_l2 * self.cfg.rewards_cfg.joints_hip_position_reward_scale * self.step_dt,
            "joints_thigh_pos_l2": joints_thigh_pos_l2 * self.cfg.rewards_cfg.joints_thigh_position_reward_scale * self.step_dt,
            "joints_calf_pos_l2": joints_calf_pos_l2 * self.cfg.rewards_cfg.joints_calf_position_reward_scale * self.step_dt,
            "joints_acc_l2": joints_acc_l2 * self.cfg.rewards_cfg.joints_accel_reward_scale * self.step_dt,
            "joints_torques_l2": joints_torques_l2 * self.cfg.rewards_cfg.joints_torque_reward_scale * self.step_dt,
            "joints_energy_l1": joints_energy_l1 * self.cfg.rewards_cfg.joints_energy_reward_scale * self.step_dt,

            "feet_air_time": feet_air_time * self.cfg.rewards_cfg.feet_air_time_reward_scale * self.step_dt,
            "feet_air_time_variance": feet_air_time_variance * self.cfg.rewards_cfg.feet_air_time_variance_reward_scale * self.step_dt,

            "feet_height_clearance_aperiodic": feet_height_clearance_aperiodic * self.cfg.rewards_cfg.feet_height_clearance_aperiodic_reward_scale * self.step_dt,
            "feet_height_clearance_periodic": feet_height_clearance_periodic * self.cfg.rewards_cfg.feet_height_clearance_periodic_reward_scale * self.step_dt,
            "feet_swing_trajectory_periodic": feet_swing_trajectory_periodic * self.cfg.rewards_cfg.feet_swing_trajectory_periodic_reward_scale * self.step_dt,
            "feet_swing_trajectory_aperiodic": feet_swing_trajectory_aperiodic * self.cfg.rewards_cfg.feet_swing_trajectory_aperiodic_reward_scale * self.step_dt,

            "feet_slide": feet_slide * self.cfg.rewards_cfg.feet_slide_reward_scale * self.step_dt,
            "feet_landing_vel_l2": feet_landing_vel_l2 * self.cfg.rewards_cfg.feet_landing_vel_reward_scale * self.step_dt,
            "feet_to_hip_distance_l2": feet_to_hip_distance_l2 * self.cfg.rewards_cfg.feet_to_hip_distance_reward_scale * self.step_dt,
            "com_support_polygon": com_support_polygon * self.cfg.rewards_cfg.com_support_polygon_reward_scale * self.step_dt,
            "feet_edge_stance": feet_edge_stance * self.cfg.rewards_cfg.feet_edge_stance_reward_scale * self.step_dt,
            "feet_edge_swing": feet_edge_swing * getattr(self.cfg.rewards_cfg, "feet_edge_swing_reward_scale", 0.0) * self.step_dt,
            "feet_vertical_surface_contacts": feet_vertical_surface_contacts * self.cfg.rewards_cfg.feet_vertical_surface_contacts_reward_scale * self.step_dt,

            "periodic_contact_suggestion": periodic_contact_suggestion * self.cfg.rewards_cfg.periodic_contact_suggestion_reward_scale * self.step_dt,
            "stance_contact_suggestion": stance_contact_suggestion * self.cfg.rewards_cfg.stance_contact_suggestion_reward_scale * self.step_dt,
            "feet_min_stance_contacts": feet_min_stance_contacts * getattr(self.cfg.rewards_cfg, "feet_min_stance_contacts_reward_scale", 0.0) * self.step_dt,

            #two_legs rewards
            "two_legs_track_height_exp": two_legs_track_height_exp * self.cfg.rewards_cfg.two_legs_front_hip_height_reward_scale * self.step_dt,
       }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # Check for NaNs and Infs
        reward_terms = rewards
        if torch.isnan(reward).any() or torch.isinf(reward).any():
            print("NaN or Inf detected in reward computation. Setting reward to zero for affected environments.")
            breakpoint()  # For debugging purposes
            invalid = torch.isnan(reward) | torch.isinf(reward)
            reward = torch.where(invalid, torch.zeros_like(reward), reward)
            reward_terms = {key: torch.where(invalid, torch.zeros_like(value), value) for key, value in rewards.items()}

        # Reward terms, used by the reward decomposition of moe-rsl-rl (grouped into critics by
        # `moe_cfg.reward_decomposition_cfg`)
        self.extras["reward_terms"] = reward_terms

        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value

        # Stored after the rewards, so that at the next step it holds the velocity before a possible touchdown
        self._last_feet_vz[:] = self._robot.data.body_lin_vel_w[:, self._feet_ids_robot, 2]
        return reward


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        legs_status = (self._per_leg_joint_status.all(dim=2)).float()
        legs_status = legs_status.reshape(legs_status.shape[0], -1)
        legs_down = ~legs_status.bool()
        num_legs_down = legs_down.sum(dim=1)

        # Check contacts for base and all hips (used when less than two legs are down)
        hips_contact = torch.max(torch.norm(net_contact_forces[:, :, self._hip_contact_sensor_ids], dim=-1), dim=1)[0] > 1.0
        died_check_base = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._base_contact_sensor_id], dim=-1), dim=1)[0] > 1.0,dim=1,)
        died_check_hips = torch.any(hips_contact, dim=1)
        died_check = torch.logical_or(died_check_base, died_check_hips)

        # two_legs died check (only consider the hips of the working legs; ignore failed-leg hips)
        # (used when two legs are down, e.g. rl_rr -> front hips, fl_rl -> right hips, fl_rr -> FR/RL hips)
        # The base is ignored only for rl_rr (walking on the front legs)
        rl_rr_failed = legs_down[:, 2] & legs_down[:, 3] & (num_legs_down == 2)
        two_legs_died_check = torch.any(hips_contact & legs_status.bool(), dim=1)
        two_legs_died_check = two_legs_died_check | (died_check_base & ~rl_rr_failed)

        is_two_legs_failed = num_legs_down >= 2

        died = torch.where(is_two_legs_failed, two_legs_died_check, died_check)
        
        return died, time_out


    def _reset_idx(self, env_ids: torch.Tensor | None):
        # Isaac Lab 3.0 compat: ids may arrive (or _ALL_INDICES may be) warp arrays
        def _to_torch_ids(ids):
            if ids is not None and not torch.is_tensor(ids):
                import warp as wp
                ids = wp.to_torch(ids)
            return ids.to(dtype=torch.long) if ids is not None else ids

        env_ids = _to_torch_ids(env_ids)
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = _to_torch_ids(self._robot._ALL_INDICES)
            
            # Assignment of the failure case. We may want to assign them completely random,
            # or reserving some fixed number to some cases
            failure_type_activation_torch = torch.tensor(self.cfg.failures_cfg.failure_type_activation, dtype=torch.float, device=self.device)
            failure_type_activation_torch_prob = failure_type_activation_torch/failure_type_activation_torch.sum()            
            failure_activation_indices = torch.nonzero(failure_type_activation_torch > 0.0, as_tuple=False).squeeze(-1)
            self._failure_type = torch.multinomial(failure_type_activation_torch_prob, num_samples=self.num_envs, replacement=True)

            # Between this, choose cfg.commands_cfg.num_standing_envs env that will have zero velocity
            self.num_zero_velocity_envs = self.cfg.commands_cfg.num_standing_envs
            self.zero_velocity_envs = torch.randperm(self.num_envs, device=self.device)[:self.num_zero_velocity_envs]

        assert env_ids is not None, "env_ids should not be None after initial guard"

        if(self._terrain.cfg.terrain_generator is not None and self._terrain.cfg.terrain_generator.curriculum == True):

            # all fine
            all_fine_ids = env_ids[self._failure_type[env_ids] == 0]
            if all_fine_ids.numel() > 0:
                random_level_all_fine = torch.randint_like(self._terrain.terrain_levels[all_fine_ids], self._terrain.max_terrain_level)
                self._terrain.terrain_levels[all_fine_ids] = random_level_all_fine
                self._terrain.env_origins[all_fine_ids] = self._terrain.terrain_origins[self._terrain.terrain_levels[all_fine_ids], self._terrain.terrain_types[all_fine_ids]]

            # two legs failed (rl-rr, fl-rl, fr-rr, fl-rr, fr-rl)
            two_legs_failure_types = torch.tensor([1, 30, 31, 32, 33], device=self.device)
            two_legs_failed_mask = torch.isin(self._failure_type[env_ids], two_legs_failure_types)
            two_legs_failed_ids = env_ids[two_legs_failed_mask]
            if two_legs_failed_ids.numel() > 0:
                random_level_two_legs_failed = torch.randint_like(self._terrain.terrain_levels[two_legs_failed_ids], int(self._terrain.max_terrain_level//3.5))
                self._terrain.terrain_levels[two_legs_failed_ids] = random_level_two_legs_failed
                self._terrain.env_origins[two_legs_failed_ids] = self._terrain.terrain_origins[self._terrain.terrain_levels[two_legs_failed_ids], self._terrain.terrain_types[two_legs_failed_ids]]

            # single leg failed (fl, fr, rl, rr)
            single_leg_failed_ids = env_ids[(self._failure_type[env_ids] != 0) & ~two_legs_failed_mask]
            if single_leg_failed_ids.numel() > 0:
                random_level_single_leg_failed = torch.randint_like(self._terrain.terrain_levels[single_leg_failed_ids], int(self._terrain.max_terrain_level//2.0))
                self._terrain.terrain_levels[single_leg_failed_ids] = random_level_single_leg_failed
                self._terrain.env_origins[single_leg_failed_ids] = self._terrain.terrain_origins[self._terrain.terrain_levels[single_leg_failed_ids], self._terrain.terrain_types[single_leg_failed_ids]]
            

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # The reset events may randomize the explicit Pace actuator gains. Keep
        # those healthy values so failure injection can temporarily zero and
        # later restore individual joints without reading the solver PD gains,
        # which are intentionally zero for explicit actuators.
        for joint_type in ("hip", "thigh", "calf"):
            actuator = self._robot.actuators[joint_type]
            self._healthy_actuator_stiffness[joint_type][env_ids] = actuator.stiffness[env_ids]
            self._healthy_actuator_damping[joint_type][env_ids] = actuator.damping[env_ids]

        if len(env_ids) == self.num_envs: 
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        
        
        # Reset actions and action filtering
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._previous_previous_actions[env_ids] = 0.0
        self._last_feet_vz[env_ids] = 0.0
        self._filtered_actions[env_ids] = 0.0

        # Reset swing peak
        self._swing_peak[env_ids] = torch.tensor([0.0, 0.0, 0.0, 0.0], device=self.device)
        self._swing_peak_periodic[env_ids] = torch.tensor([0.0, 0.0, 0.0, 0.0], device=self.device)
        
        # Reset contact periodic
        self._phase_signal[env_ids] = self._phase_offset[env_ids].clone()# + self.step_dt * self._step_freq * torch.rand(env_ids.shape[0], 1, device=self.device)*10.
        self._phase_signal[env_ids] = self._phase_signal[env_ids]  % 1.0

        # Reset observation history
        self._observation_history[env_ids] *= 0.0

        # Resample the global height map bias
        if self.cfg.observation_noise_model:
            global_bias_std = self.cfg.observations_cfg.observation_noise_std["height_map_global"][1]
            self._height_map_global_bias[env_ids] = global_bias_std * torch.randn(len(env_ids), 1, device=self.device)

        # Reset obs and noise concurrent
        if(self.cfg.base_state_source == "concurrent_se"):
            self._observation_history_concurrent_state_est[env_ids] *= 0.0
            if self.cfg.observation_noise_model:
                self._observation_noise_model_concurrent_state_est.reset(env_ids)
        
        # Reset obs and noise rma
        if(self.cfg.use_rma):
            self._observation_history_rma[env_ids] *= 0.0
            if self.cfg.observation_noise_model:
                self._observation_noise_model_rma.reset(env_ids)

        # Reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_pos += torch.zeros_like(joint_pos).uniform_(-0.2, 0.2)
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        default_root_state[:, 3:7] = math_utils.random_yaw_orientation(env_ids.shape[0], device=self.device)
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Reset commands
        custom_events._get_new_random_commands(self, env_ids)
        
        # Logging
        extras = dict()
        for key in self._episode_sums.keys():
            values = self._episode_sums[key][env_ids]
            non_zero_mask = values != 0.0
            if non_zero_mask.any():
                episodic_sum_avg = torch.mean(values[non_zero_mask])
            else:
                episodic_sum_avg = torch.tensor(0.0, device=self.device)
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/base_contact"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        
        if(self._terrain.cfg.terrain_generator is not None and self._terrain.cfg.terrain_generator.curriculum == True):
            extras["Episode_Curriculum/terrain_levels"] = torch.mean(self._terrain.terrain_levels.float())
        
        self.extras["log"].update(extras)

        # Set the event failure
        custom_events._failures_event_setter(self, env_ids, self._failure_type)


    def _set_debug_vis_impl(self, debug_vis: bool):
        custom_visualizations._set_debug_vis_impl(self, debug_vis)


    def _debug_vis_callback(self, event):
        custom_visualizations._debug_vis_callback(self, event)
