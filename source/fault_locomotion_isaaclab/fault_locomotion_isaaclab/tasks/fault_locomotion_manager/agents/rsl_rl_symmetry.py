"""Left-right (sagittal) symmetry of the quadruped with joint failures for the RSL-RL data augmentation,
manager-based env.

compute_symmetric_states is the data_augmentation_func of RslRlSymmetryCfg: it appends to the mini-batch the
reflection of every sample about the sagittal (xz) plane of the base. Each observation term is mirrored with a
permutation and a sign, mirrored = obs[perm] * sign:
- vectors (linear velocity, projected gravity) flip y, pseudo-vectors (angular velocity) flip x and z;
- the velocity commands flip vy and the yaw rate;
- the legs swap left and right (FL <-> FR, RL <-> RR) and the joints change sign as set by the env cfg
  symmetry_joint_signs;
- the joint status (or its RMA prediction) swaps left and right: a failure of FL becomes a failure of FR;
- the per-foot terms (clock, contacts, air/contact time, ...) swap left and right; the height maps flip y;
- the explicit expert index is unchanged: each expert covers a class of failures closed under the reflection
  (one front leg, one rear leg, both rear legs, a lateral pair, a diagonal pair).

The actions are offsets from the default joint positions and are mirrored as the joint positions. With the varying
action space (actions cfg varying_action_space) the experts with a failure output the actions grouped per leg,
working legs first (see mdp.varying_action_source_ids), so their layout depends on the failed legs of the sample: the
actions are brought to the joint order, mirrored, and brought to the layout of the mirrored sample. E.g. with FL failed
the experts output [FR, RL, RR] (+ zero padding), and the mirror is [FL, RR, RL] for FR failed. The failed legs are
read from the joint status (or RMA) term of the newest step of the policy observation, the same status the env used to
rearrange them.

The layout of each observation group is read from
the observation manager (active terms, their size and their history), so it follows the cfg without being kept in
sync by hand: each term name has a mirror (permutation, sign) of one step, repeated over its history.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from ..mdp import varying_action_source_ids

FEET = ("FL", "FR", "RL", "RR")
MIRROR_LEG = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
MIRRORED_FEET = [FEET.index(MIRROR_LEG[foot]) for foot in FEET]
JOINT_TYPES = ("hip", "thigh", "calf")

# Terms with the joint status (1 working, 0 failed) in the joint order of the actions
JOINT_STATUS_TERMS = ("joint_status", "rma")


# Terms: each one is a (perm, sign) pair, perm relative to the start of the term ---------------------------------------

def vector():
    return [0, 1, 2], [1.0, -1.0, 1.0]


def pseudo_vector():
    return [0, 1, 2], [-1.0, 1.0, -1.0]


def invariant(size: int = 1):
    return list(range(size)), [1.0] * size


def per_foot():
    """One value per foot (FL, FR, RL, RR): swap left and right."""
    return MIRRORED_FEET, [1.0] * len(FEET)


def joints(names: list[str], joint_signs: dict[str, float] | None):
    """Joint angles, velocities or actions (with joint_signs), or joint parameters such as gains and the joint status
    (joint_signs None)."""
    mirrored = [MIRROR_LEG[name.split("_")[0]] + name[name.index("_"):] for name in names]
    perm = [names.index(name) for name in mirrored]
    sign = [joint_signs[name.split("_")[1]] if joint_signs else 1.0 for name in names]
    return perm, sign


def height_map(scanner_cfg):
    """Height map of a ray caster aligned with the base yaw: flip y."""
    pattern_cfg = scanner_cfg.pattern_cfg
    ray_starts, _ = pattern_cfg.func(pattern_cfg, "cpu")
    xy = ray_starts[:, :2].double()
    distance, perm = torch.cdist(xy * torch.tensor([1.0, -1.0], dtype=torch.float64), xy).min(dim=1)
    assert abs(scanner_cfg.offset.pos[1]) < 1e-6 and distance.max() < 1e-6, "Height map not symmetric about the xz plane"
    return perm.tolist(), [1.0] * len(perm)


def to_tensors(terms, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate the terms into one permutation and one sign."""
    perm, sign = [], []
    for term_perm, term_sign in terms:
        perm += [len(sign) + p for p in term_perm]
        sign += term_sign
    return torch.tensor(perm, dtype=torch.long, device=device), torch.tensor(sign, device=device)


def mirror(data: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return data[..., perm.to(data.device)] * sign.to(data.device, data.dtype)


# Layouts of the observation groups, read from the observation manager ---------------------------------------

def _joint_names(env, term_cfg) -> list[str]:
    asset_cfg = term_cfg.params["asset_cfg"]
    names = env.scene[asset_cfg.name].joint_names
    return [names[int(i)] for i in list(asset_cfg.joint_ids)]


def _action_joint_names(env) -> list[str]:
    return list(env.action_manager.get_term("joint_pos")._joint_names)


def _gains(env, term_cfg):
    robot = env.scene[term_cfg.params["asset_cfg"].name]
    actuator_names = term_cfg.params.get("actuator_names", JOINT_TYPES)
    return [joints(list(robot.actuators[name].joint_names), None) for name in actuator_names] * 2


def term_mirror(env, name: str, term_cfg) -> list:
    """Mirror of one step of a term, as a list of (perm, sign) pieces."""
    signs = env.cfg.symmetry_joint_signs
    if name in ("base_lin_vel", "projected_gravity", "base_lin_vel_true"):
        return [vector()]
    if name == "base_ang_vel":
        return [pseudo_vector()]
    if name == "velocity_commands":
        return [([0, 1, 2], [1.0, -1.0, -1.0])]  # vx, vy, yaw rate
    if name in ("joint_pos", "joint_vel"):
        return [joints(_joint_names(env, term_cfg), signs)]
    if name == "actions":
        return [joints(_action_joint_names(env), signs)]
    if name in JOINT_STATUS_TERMS:
        return [joints(_action_joint_names(env), None)]
    if name == "clock":
        return [per_foot()] * 2  # sin, cos of the phase of each foot
    if name in ("height_map", "pose_height_map"):
        return [height_map(env.scene.sensors[term_cfg.params["sensor_name"]].cfg)]
    if name == "actuator_gains":
        return _gains(env, term_cfg)
    if name in ("base_height_error", "terrain_pitch", "expert_activation"):
        return [invariant(1)]
    if name in ("feet_contacts", "feet_air_time", "feet_contact_time", "feet_height_error"):
        return [per_foot()]
    raise KeyError(f"No left-right mirror for the observation term '{name}': add it to agents/rsl_rl_symmetry.py")


def observation_group(env, group: str) -> list:
    manager = env.observation_manager
    pieces = []
    for name, term_cfg in zip(manager.active_terms[group], manager._group_obs_term_cfgs[group]):
        step = term_mirror(env, name, term_cfg)
        history = term_cfg.history_length if term_cfg.history_length > 0 else 1
        pieces += step * history
    return pieces


def newest_joint_status_slice(env, group: str = "policy") -> slice:
    """Entries of the newest step of the joint status (or RMA) term of an observation group."""
    manager = env.observation_manager
    offset = 0
    for name, term_cfg in zip(manager.active_terms[group], manager._group_obs_term_cfgs[group]):
        history = term_cfg.history_length if term_cfg.history_length > 0 else 1
        size = sum(len(perm) for perm, _ in term_mirror(env, name, term_cfg))
        if name in JOINT_STATUS_TERMS:
            start = offset + (history - 1) * size
            return slice(start, start + size)
        offset += size * history
    raise KeyError(f"The varying action space needs a joint status term {JOINT_STATUS_TERMS} in the group '{group}'")


class SymmetrySpecs:
    def __init__(self, env):
        self.env = env
        self.observations = {}
        action_term = env.action_manager.get_term("joint_pos")
        self.actions = to_tensors([joints(_action_joint_names(env), env.cfg.symmetry_joint_signs)], env.device)
        default_joint_pos = getattr(action_term._offset, "torch", action_term._offset)[0]
        assert torch.allclose(mirror(default_joint_pos, *self.actions), default_joint_pos, atol=1e-4), (
            f"The default joint positions are not symmetric: {default_joint_pos.tolist()}"
        )
        self.varying_action_space = action_term.cfg.varying_action_space
        if self.varying_action_space:
            self.joint_status = newest_joint_status_slice(env)
        # Failed legs of the last observations passed to compute_symmetric_states, see there
        self.legs_down: torch.Tensor | None = None

    def observation(self, group: str, size: int):
        if group not in self.observations:
            self.observations[group] = to_tensors(observation_group(self.env, group), self.env.device)
            assert len(self.observations[group][0]) == size, (
                f"The symmetry layout of '{group}' has {len(self.observations[group][0])} entries, the env returns"
                f" {size}"
            )
        return self.observations[group]

    def failed_legs(self, policy_obs: torch.Tensor) -> torch.Tensor:
        """Failed legs in FL, FR, RL, RR order, from the joint status of the newest step, shape (N, 4)."""
        working_joints = policy_obs[:, self.joint_status] >= 0.5  # [hips, thighs, calves] of FL, FR, RL, RR
        return ~working_joints.reshape(-1, len(JOINT_TYPES), len(FEET)).all(dim=1)

    def mirror_actions(self, actions: torch.Tensor, legs_down: torch.Tensor | None) -> torch.Tensor:
        if not self.varying_action_space:
            return mirror(actions, *self.actions)
        joint_actions = actions.gather(1, varying_action_source_ids(legs_down))
        mirrored_source_ids = varying_action_source_ids(legs_down[:, MIRRORED_FEET])
        return torch.empty_like(actions).scatter_(1, mirrored_source_ids, mirror(joint_actions, *self.actions))


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """Append the left-right mirror of the observations and of the actions to the batch (originals first).

    With the varying action space the mirror of the actions depends on the failed legs of their samples. These are
    taken from ``obs`` when given, otherwise from the last observations passed here: RSL-RL's ``Symmetry`` mirrors
    the actions alone only for the mirror loss, on the action means of the original samples of the batch whose
    observations it has just mirrored."""
    env = env.unwrapped
    if not hasattr(env, "_symmetry_specs"):
        env._symmetry_specs = SymmetrySpecs(env)
    specs = env._symmetry_specs

    obs_aug = None
    if obs is not None:
        if specs.varying_action_space:
            specs.legs_down = specs.failed_legs(obs["policy"])
        obs_aug = TensorDict(
            {
                group: torch.cat((data, mirror(data, *specs.observation(group, data.shape[-1]))), dim=0)
                for group, data in obs.items()
            },
            batch_size=[2 * obs.batch_size[0]],
            device=obs.device,
        )
    actions_aug = None
    if actions is not None:
        legs_down = specs.legs_down
        if specs.varying_action_space and (legs_down is None or legs_down.shape[0] != actions.shape[0]):
            raise RuntimeError(
                "With the varying action space the actions can be mirrored only with their observations, or right"
                " after them (see compute_symmetric_states)."
            )
        actions_aug = torch.cat((actions, specs.mirror_actions(actions, legs_down)), dim=0)
    return obs_aug, actions_aug
