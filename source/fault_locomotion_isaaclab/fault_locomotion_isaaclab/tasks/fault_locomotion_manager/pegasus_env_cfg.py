"""IIT Pegasus with joint failures, manager-based env (ManagerBasedRLEnv). Scene, commands (velocity, gait, joint
failures), actions, observations, rewards, randomizations, terminations and terrain levels, written as manager terms
(mdp/).

PegasusFlatEnvCfg: flat ground. PegasusRoughBlindEnvCfg: rough terrains, blind policy. PegasusRoughVisionEnvCfg: rough terrains,
the policy also observes a height map around the base.
"""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, PvaCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)

from fault_locomotion_isaaclab.assets.pegasus_asset import PEGASUS_CFG

from . import mdp
from .mdp.utils import CALVES, FEET, HIPS, THIGHS

##
# Robot constants
##

# Order of the joints of the actions and of the joint observations (all hips, all thighs, all calves: required by the
# varying action space and by the joint status)
JOINT_ORDER = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]

ROBOT_JOINTS = SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)
ROBOT_FEET = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
CONTACT_FEET = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)

# Position of the IMU in the base frame [m]
IMU_POS = (-0.0077, -0.00036, -0.029)

DESIRED_BASE_HEIGHT = 0.60  # [m] base height above the terrain under it
DESIRED_FRONT_HIP_HEIGHT = 0.45  # [m] front hips height above the terrain, walking on the front legs
FOOT_RADIUS = 0.041  # [m] radius of the foot collision sphere (the foot body is its center)
DESIRED_FEET_HEIGHT = 0.05  # [m] swing height of the foot bottom
TERRAIN_HEIGHT_HALF_SIZE = 0.05  # [m] terrain under a foot = mean of the foot scanner rays within this distance
EDGE_HEIGHT_THRESHOLD = 0.05  # [m] height jump between two cells of the edge height grid that counts as an edge

# History of the proprioceptive observations
HISTORY_LENGTH = 5

##
# Scene
##

@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = terrain_gen.TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        # "max" (not "multiply"): Newton/MJWarp ignores "multiply" and always uses max (IsaacLab PR #8877).
        # With max + low ground mu, effective mu = max(0.2, robot mu) -> spans the full randomized range on all
        # backends.
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="multiply",
            static_friction=0.2,
            dynamic_friction=0.2,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot = PEGASUS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )
    # contacts with the ground only (no self-collisions), used for the terminations
    ground_contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        filter_shape_prim_expr=["/World/ground/.*"],
        history_length=3,
    )
    # IMU on the base (for now we can't use the sites of the xml) and the ideal projected gravity in its frame
    imu = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=ImuCfg.OffsetCfg(pos=IMU_POS),
        debug_vis=False,
    )
    pva = PvaCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=PvaCfg.OffsetCfg(pos=IMU_POS),
    )
    # base height and terrain pitch (rewards, privileged observations)
    pose_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[0.6, 0.6]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    # one small height map on each foot (swing height rewards)
    fl_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base/FL_hip/FL_thigh/FL_calf/FL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.1, 0.1]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    fr_foot_height_scanner = fl_foot_height_scanner.replace(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base/FR_hip/FR_thigh/FR_calf/FR_foot",
    )
    rl_foot_height_scanner = fl_foot_height_scanner.replace(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base/RL_hip/RL_thigh/RL_calf/RL_foot",
    )
    rr_foot_height_scanner = fl_foot_height_scanner.replace(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base/RR_hip/RR_thigh/RR_calf/RR_foot",
    )
    # fine height grid for the feet edge rewards (no edges on flat ground)
    edge_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.2, 1.2]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    # height map in front of the base, observed only by the vision envs
    perceptive_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.4, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.6, 0.8]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


##
# MDP
##


@configclass
class CommandsCfg:
    """base_velocity must come first: gait reads it."""

    base_velocity = mdp.LocomotionVelocityCommandCfg(
        # each command is sampled uniformly in [-max, max]
        lin_vel_x_max=0.3,  # [m/s]
        lin_vel_y_max=0.25,  # [m/s]
        ang_vel_z_max=0.3,  # [rad/s]
        # num_standing_envs random envs always get a zero command
        num_standing_envs=500,
        # new command 450 steps before the time out, stop from 300 to 200 steps before it, then a new command
        resample_steps=(450, 200),
        rest_steps=(300, 200),
    )
    # Trot: diagonal legs together. The step frequency grows from step_freq to step_freq_max with the norm of the
    # velocity command, from step_freq_vel_norm_low to step_freq_vel_norm_high [m/s]. Used by the gait rewards and,
    # with the clock observation, by the policy
    gait = mdp.GaitCommandCfg(
        step_freq=1.4,  # [Hz]
        step_freq_max=1.8,  # [Hz]
        step_freq_vel_norm_low=0.4,
        step_freq_vel_norm_high=0.8,
        duty_factor=0.65,  # fraction of the step in stance
        phase_offset=[0.0, 0.5, 0.5, 0.0],  # FL, FR, RL, RR
    )
    # Failure type of each env, applied at every reset. The healthy envs get one of the other failure types while
    # walking, onset_steps_before_time_out steps before the time out. Failure types: mdp.FAILURE_TYPES
    joint_failure = mdp.JointFailureCommandCfg(
        failure_type_weights={
            "all_fine": 1.0,
            "fl_all_failed": 1.0,
            "rl_all_failed": 1.0,
        },
        onset_steps_before_time_out=100,
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.FaultJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_ORDER,
        preserve_order=True,
        scale=0.5,
        use_default_offset=True,
        raw_action_clip=6.0,
        filter_alpha=0.8,
        noise_model=mdp.additive_bias_noise(0.05, 0.015),
        # True with the explicit experts of different output sizes (moe_cfg expert_output_dims)
        varying_action_space=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Proprioception with history and joint status, from the sensors of the robot: IMU angular velocity, gravity
        at the IMU and base linear velocity of the concurrent state estimator (mdp.base_lin_vel, mdp.base_ang_vel and
        mdp.projected_gravity for the ground truth)."""

        base_lin_vel = ObsTerm(
            func=mdp.concurrent_state_estimation,
            params={
                "joint_cfg": ROBOT_JOINTS,
                "input_noise_group": "policy",  # input noise: the one of the policy terms
                "history_length": 5,
                "network_type": "tcn",
                "ep_saving_start": 8000,  # [iterations] ground truth before, then blended to the estimate
                "ep_saving_interval": 1000,  # [iterations] training and saving interval
                "ep_saving_end": 12000,  # [iterations] last training at ep_saving_end - 500
            },
            noise=mdp.additive_bias_noise(0.05, 0.01),
            history_length=HISTORY_LENGTH,
        )
        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel,
            noise=mdp.additive_bias_noise(0.05, 0.01),
            history_length=HISTORY_LENGTH,
        )
        projected_gravity = ObsTerm(
            func=mdp.pva_projected_gravity,
            noise=mdp.additive_bias_noise(0.05, 0.01),
            history_length=HISTORY_LENGTH,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            noise=mdp.additive_bias_noise(0.01, 0.01),
            history_length=HISTORY_LENGTH,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": ROBOT_JOINTS},
            noise=mdp.additive_bias_noise(0.01, 0.01),
            history_length=HISTORY_LENGTH,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": ROBOT_JOINTS},
            noise=mdp.additive_bias_noise(0.1, 0.01),
            history_length=HISTORY_LENGTH,
        )
        actions = ObsTerm(
            func=mdp.last_clipped_action,
            params={"action_name": "joint_pos"},
            noise=mdp.additive_bias_noise(0.01, 0.01),
            history_length=HISTORY_LENGTH,
        )
        # clock of the gait (sin and cos of the phase of each leg): to use it,
        # ObsTerm(func=mdp.generated_commands, params={"command_name": "gait"},
        # noise=mdp.additive_bias_noise(0.01, 0.01), history_length=HISTORY_LENGTH)
        clock: ObsTerm | None = None
        # joint status, 1 working 0 failed (all hips, all thighs, all calves)
        joint_status = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "joint_failure"},
            history_length=HISTORY_LENGTH,
        )
        # Rapid Motor Adaptation estimate of the joint status from the proprioceptive history, instead of joint_status
        # (set it to None): ObsTerm(func=mdp.rma_joint_status, params={"joint_cfg": ROBOT_JOINTS,
        # "input_noise_group": "policy", "ep_saving_start": 12000, "ep_saving_end": 16000},
        # noise=mdp.additive_bias_noise(0.02, 0.01), history_length=HISTORY_LENGTH)
        rma: ObsTerm | None = None
        # perceptive height map (vision envs)
        height_map: ObsTerm | None = None
        # explicit expert index of the mixture of experts, from the joint status seen by the policy: the last term
        expert_activation = ObsTerm(
            func=mdp.expert_activation,
        )

        enable_corruption = True

    @configclass
    class CriticCfg(PolicyCfg):
        """The observations of the policy, without noise (enable_corruption=False), and the privileged terms. The
        explicit expert index stays the last term."""

        # the last estimate of the concurrent state estimator of the policy (not run twice)
        base_lin_vel = ObsTerm(
            func=mdp.estimator_output,
            params={"estimator": "concurrent_state_estimation"},
            history_length=HISTORY_LENGTH,
        )
        # not a second RMA term, which would train another network: with RMA in the policy, the critic observes its
        # estimate with ObsTerm(func=mdp.estimator_output, params={"estimator": "rma_joint_status"},
        # history_length=HISTORY_LENGTH)
        rma: ObsTerm | None = None

        # privileged
        actuator_gains = ObsTerm(
            func=mdp.actuator_gains,
        )
        base_lin_vel_true = ObsTerm(
            func=mdp.base_lin_vel,
        )
        base_height_error = ObsTerm(
            func=mdp.base_height_error,
            params={"desired_base_height": DESIRED_BASE_HEIGHT},
        )
        terrain_pitch = ObsTerm(
            func=mdp.terrain_pitch_obs,
        )
        feet_contacts = ObsTerm(
            func=mdp.feet_contact_state,
            params={"sensor_cfg": CONTACT_FEET},
        )
        feet_air_time = ObsTerm(
            func=mdp.feet_current_air_time,
            params={"sensor_cfg": CONTACT_FEET},
        )
        feet_contact_time = ObsTerm(
            func=mdp.feet_current_contact_time,
            params={"sensor_cfg": CONTACT_FEET},
        )
        feet_height_error = ObsTerm(
            func=mdp.feet_height_error,
            params={
                "asset_cfg": ROBOT_FEET,
                "desired_feet_height": DESIRED_FEET_HEIGHT,
                "terrain_height_half_size": TERRAIN_HEIGHT_HALF_SIZE,
            },
        )
        pose_height_map = ObsTerm(
            func=mdp.height_map,
            params={"sensor_name": "pose_height_scanner"},
        )

        enable_corruption = False

        def __post_init__(self):
            # the observation manager follows the order of the attributes: the expert index (inherited from the
            # policy group, so before the privileged terms) is moved to the end
            expert_activation = self.expert_activation
            del self.expert_activation
            self.expert_activation = expert_activation

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.25),
            "dynamic_friction_range": (0.2, 1.25),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
        },
    )
    scale_all_link_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-5.0, 5.0),
        },
    )
    randomize_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "friction_distribution_params": (0.8, 1.2),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # the joint failure command zeroes the gains of the failed joints after this event
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_pace_actuator_delay = EventTerm(
        func=mdp.randomize_pace_actuator_delay,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), "min_delay": 0},
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_locomotion,
        mode="reset",
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.2, 0.2), "velocity_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
            }
        },
    )


@configclass
class RewardsCfg:
    """Terms with weight 0 are commented out: uncomment one and set its weight to use it. The terms depend on the
    joint failures (see mdp/rewards.py)."""

    # Tracking
    track_height_exp = RewTerm(
        func=mdp.track_height_exp,
        weight=1.0,
        params={"desired_base_height": DESIRED_BASE_HEIGHT},
    )
    # front hips height, walking on the front legs (both rear legs failed)
    two_legs_track_height_exp = RewTerm(
        func=mdp.two_legs_track_height_exp,
        weight=1.0,
        params={
            "desired_front_hip_height": DESIRED_FRONT_HIP_HEIGHT,
            "hip_cfg": SceneEntityCfg("robot", body_names=HIPS[:2], preserve_order=True),
        },
    )
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
    )
    lin_vel_z_l2 = RewTerm(
        func=mdp.lin_vel_z_l2,
        weight=-2.0,
    )
    track_orientation_l2 = RewTerm(
        func=mdp.track_orientation_l2,
        weight=-15.0,
    )
    ang_vel_xy_l2 = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.25,
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.5,
    )

    # Contacts and actions
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["base"] + HIPS + THIGHS + CALVES, preserve_order=True
            )
        },
    )
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.01,
    )
    action_smoothness_l2 = RewTerm(
        func=mdp.action_smoothness_l2,
        weight=-0.001,
    )

    # Joints
    # joint_deviation_hip_l2 = RewTerm(
    #     func=mdp.joint_deviation_l2,
    #     weight=0.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
    # )
    # joint_deviation_thigh_l2 = RewTerm(
    #     func=mdp.joint_deviation_l2,
    #     weight=0.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint")},
    # )
    # joint_deviation_calf_l2 = RewTerm(
    #     func=mdp.joint_deviation_l2,
    #     weight=0.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint")},
    # )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
    )
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.5e-7,
    )
    joint_power_l1 = RewTerm(
        func=mdp.joint_power_l1,
        weight=-1e-5,
    )

    # Feet timing
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.5,
        params={"sensor_cfg": CONTACT_FEET},
    )
    # feet_air_time_variance = RewTerm(
    #     func=mdp.feet_air_time_variance,
    #     weight=-1.0,
    #     params={"sensor_cfg": CONTACT_FEET},
    # )
    # periodic_contact_suggestion = RewTerm(
    #     func=mdp.periodic_contact_suggestion,
    #     weight=0.0,
    #     params={"sensor_cfg": CONTACT_FEET},
    # )
    stance_contact_suggestion = RewTerm(
        func=mdp.stance_contact_suggestion,
        weight=1.0,
        params={"sensor_cfg": CONTACT_FEET},
    )
    # Minimum number of feet in stance at the same time: every missing foot is penalized. With 1 only the flight
    # phases (all the feet in the air) are penalized, so it works also with one or two failed legs. grace [s]: air
    # time before a foot counts as lifted
    feet_min_stance_contacts = RewTerm(
        func=mdp.feet_min_stance_contacts,
        weight=-1.0,
        params={"sensor_cfg": CONTACT_FEET, "min_feet_in_stance": 1, "grace": 0.2},
    )

    # Feet swing height
    feet_height_clearance_aperiodic = RewTerm(
        func=mdp.feet_height_clearance_aperiodic,
        weight=0.5,
        params={
            "asset_cfg": ROBOT_FEET,
            "sensor_cfg": CONTACT_FEET,
            "desired_feet_height": DESIRED_FEET_HEIGHT,
            "foot_radius": FOOT_RADIUS,
            "terrain_height_half_size": TERRAIN_HEIGHT_HALF_SIZE,
        },
    )
    # feet_height_clearance_periodic = RewTerm(
    #     func=mdp.feet_height_clearance_periodic,
    #     weight=0.0,
    #     params={
    #         "asset_cfg": ROBOT_FEET,
    #         "desired_feet_height": DESIRED_FEET_HEIGHT,
    #         "foot_radius": FOOT_RADIUS,
    #         "terrain_height_half_size": TERRAIN_HEIGHT_HALF_SIZE,
    #     },
    # )
    # feet_swing_trajectory_periodic = RewTerm(
    #     func=mdp.feet_swing_trajectory_periodic,
    #     weight=0.0,
    #     params={
    #         "asset_cfg": ROBOT_FEET,
    #         "desired_feet_height": DESIRED_FEET_HEIGHT,
    #         "foot_radius": FOOT_RADIUS,
    #         "terrain_height_half_size": TERRAIN_HEIGHT_HALF_SIZE,
    #     },
    # )
    # feet_swing_trajectory_aperiodic = RewTerm(
    #     func=mdp.feet_swing_trajectory_aperiodic,
    #     weight=0.0,
    #     params={
    #         "asset_cfg": ROBOT_FEET,
    #         "sensor_cfg": CONTACT_FEET,
    #         "desired_feet_height": DESIRED_FEET_HEIGHT,
    #         "foot_radius": FOOT_RADIUS,
    #         "terrain_height_half_size": TERRAIN_HEIGHT_HALF_SIZE,
    #     },
    # )

    # Feet contacts and placement
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={"asset_cfg": ROBOT_FEET, "sensor_cfg": CONTACT_FEET},
    )
    feet_landing_vel_l2 = RewTerm(
        func=mdp.feet_landing_vel_l2,
        weight=-1.0,
        params={"asset_cfg": ROBOT_FEET, "sensor_cfg": CONTACT_FEET},
    )
    feet_to_hip_distance_l2 = RewTerm(
        func=mdp.feet_to_hip_distance_l2,
        weight=-1.5,
        params={
            "asset_cfg": ROBOT_FEET,
            "hip_cfg": SceneEntityCfg("robot", body_names=HIPS, preserve_order=True),
            "desired_hip_offset_x": 0.112,
            "desired_hip_offset_y": 0.148,
        },
    )
    # COM inside the triangle of the three working feet, with one failed leg. margin [m]: distance from the closest
    # edge of the triangle at which the reward saturates
    com_support_polygon = RewTerm(
        func=mdp.com_support_polygon,
        weight=1.0,
        params={"asset_cfg": ROBOT_FEET, "margin": 0.10},
    )
    # Feet edge terms: zero without edges (flat env)
    # feet_edge_stance = RewTerm(
    #     func=mdp.feet_edge_stance,
    #     weight=0.0,
    #     params={
    #         "asset_cfg": ROBOT_FEET,
    #         "sensor_cfg": CONTACT_FEET,
    #         "edge_height_threshold": EDGE_HEIGHT_THRESHOLD,
    #         "edge_radius_px": 0,
    #     },
    # )
    # feet_edge_swing = RewTerm(
    #     func=mdp.feet_edge_swing,
    #     weight=0.0,
    #     params={
    #         "asset_cfg": ROBOT_FEET,
    #         "sensor_cfg": CONTACT_FEET,
    #         "foot_radius": FOOT_RADIUS,
    #         "edge_height_threshold": EDGE_HEIGHT_THRESHOLD,
    #         "margin": 0.04,
    #         "height_margin": 0.01,
    #     },
    # )
    feet_vertical_surface_contacts = RewTerm(
        func=mdp.feet_vertical_surface_contacts,
        weight=-2.5,
        params={
            "asset_cfg": ROBOT_FEET,
            "sensor_cfg": CONTACT_FEET,
            "foot_radius": FOOT_RADIUS,
            "edge_height_threshold": EDGE_HEIGHT_THRESHOLD,
            "height_margin": 0.01,
        },
    )


@configclass
class TerminationsCfg:
    # time out at a random episode length in [min_episode_length_s, episode_length_s], to spread the resets in time
    # (see mdp/terminations.py). min_episode_length_s leaves room for the episode schedule of the commands
    time_out = DoneTerm(
        func=mdp.random_length_time_out,
        params={"min_episode_length_s": 12.0},
        time_out=True,
    )
    # base and hips contacts with the ground (with two failed legs, the hips of the working legs; see
    # mdp/terminations.py). Self-collisions don't terminate the episode.
    base_contact = DoneTerm(
        func=mdp.illegal_contact_with_failures,
        params={
            "base_cfg": SceneEntityCfg("ground_contact_forces", body_names="base"),
            "hips_cfg": SceneEntityCfg("ground_contact_forces", body_names=HIPS, preserve_order=True),
            "threshold": 1.0,
        },
    )


@configclass
class CurriculumCfg:
    # Terrain levels of the rough envs by failure type, none on flat ground: CurrTerm(func=mdp.failure_terrain_levels)
    terrain_levels: CurrTerm | None = None


##
# Environments
##


@configclass
class PegasusFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # Sign of each joint type after the left-right reflection (agents/rsl_rl_symmetry.py): the hip axes of Pegasus
    # do not change sign with the reflection
    symmetry_joint_signs: dict = {"hip": 1.0, "thigh": 1.0, "calf": 1.0}

    def __post_init__(self):
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=1000,
                nconmax=300,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            num_substeps=2,
            debug_mode=False,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
            # larger collision buffers for the terrains with many triangles
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        )
        self.sim.use_newton_actuators = False
        # the contact sensor updates at the physics rate
        self.scene.contact_forces.update_period = self.sim.dt
        # the tiles of the terrain generator are laid out by difficulty only with the terrain levels term
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain_levels is not None


@configclass
class PegasusRoughBlindEnvCfg(PegasusFlatEnvCfg):
    def __post_init__(self):
        # the rough terrains instead of the flat ground, and the terrain levels by failure type (before
        # super().__post_init__(), which lays out the tiles for the terrain levels)
        self.scene.terrain = terrain_gen.TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=terrain_gen.TerrainGeneratorCfg(
                # set by super().__post_init__(): with the terrain levels the tiles are laid out by difficulty
                # (rows) and type (cols, by proportion), otherwise randomly
                curriculum=False,
                size=(8.0, 8.0),
                border_width=20.0,
                num_rows=10,
                num_cols=20,
                horizontal_scale=0.1,
                vertical_scale=0.005,
                slope_threshold=0.75,
                use_cache=False,
                sub_terrains={
                    "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
                    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                        proportion=0.1,
                        grid_width=0.45,
                        grid_height_range=(0.02, 0.10),
                        platform_width=2.0,
                    ),
                    "star": terrain_gen.MeshStarTerrainCfg(
                        proportion=0.1,
                        num_bars=10,
                        bar_width_range=(0.15, 0.20),
                        bar_height_range=(0.05, 0.15),
                        platform_width=2.0,
                    ),
                    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                        proportion=0.1,
                        noise_range=(0.02, 0.06),
                        noise_step=0.02,
                        border_width=0.25,
                    ),
                    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                        proportion=0.1,
                        slope_range=(0.2, 0.4),
                        platform_width=2.0,
                        border_width=0.25,
                    ),
                    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                        proportion=0.1,
                        slope_range=(0.2, 0.4),
                        platform_width=2.0,
                        border_width=0.25,
                    ),
                    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                        proportion=0.15,
                        step_height_range=(0.02, 0.10),
                        step_width=0.3,
                        platform_width=3.0,
                        border_width=1.0,
                        holes=False,
                    ),
                    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                        proportion=0.15,
                        step_height_range=(0.02, 0.10),
                        step_width=0.3,
                        platform_width=3.0,
                        border_width=1.0,
                        holes=False,
                    ),
                },
            ),
            max_init_terrain_level=10,
            collision_group=-1,
            physics_material=self.scene.terrain.physics_material,
            visual_material=sim_utils.MdlFileCfg(
                mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
                project_uvw=True,
            ),
            debug_vis=False,
        )
        # random terrain level at every reset, up to a maximum that depends on the failure type
        self.curriculum.terrain_levels = CurrTerm(func=mdp.failure_terrain_levels)
        super().__post_init__()


@configclass
class PegasusRoughVisionEnvCfg(PegasusRoughBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_map = ObsTerm(
            func=mdp.height_map,
            params={"sensor_name": "perceptive_height_scanner"},
            noise=mdp.HeightMapNoiseModelCfg(
                noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.02, operation="add"),  # every step, per cell
                bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.01, operation="abs"),  # sampled at reset, per cell
                sample_bias_per_component=True,
                global_noise_std=0.01,  # every step, shared by all the cells
                global_bias_std=0.02,  # sampled at reset, shared by all the cells
            ),
        )
        self.observations.critic.height_map = ObsTerm(
            func=mdp.height_map,
            params={"sensor_name": "perceptive_height_scanner"},
        )
