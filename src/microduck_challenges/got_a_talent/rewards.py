"""Custom NaN-safe, mode-gated reward terms for the Got a Talent Hokey Pokey policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp
from mjlab_microduck.tasks import mdp as microduck_mdp

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")


def _mode_masks(env: ManagerBasedRlEnv, command_name: str = "twist"):
    cmd = env.command_manager.get_command(command_name)
    is_sit_stand = (cmd[:, 1].abs() < 0.25) & (cmd[:, 2].abs() < 0.25)
    is_foot_in = (cmd[:, 1] > 0.5) & (cmd[:, 2] > -0.5)
    is_foot_out = cmd[:, 1] < -0.5
    is_foot_shake = (cmd[:, 1] > 0.5) & (cmd[:, 2] < -0.5)
    is_one_leg = is_foot_in | is_foot_out | is_foot_shake
    is_spin = (cmd[:, 1].abs() < 0.25) & (cmd[:, 2] > 0.5)
    return cmd, is_sit_stand, is_foot_in, is_foot_out, is_foot_shake, is_one_leg, is_spin


def _foot_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    found = env.scene[sensor_name].data.found
    if found.ndim == 3:
        found = found.squeeze(-1)
    left_down = (found[:, 0] > 0).float()
    right_up = (found[:, 1] == 0).float()
    return left_down, right_up


def _right_foot_local(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    asset = env.scene[asset_cfg.name]
    if not hasattr(env, "_hokey_rf_site_id"):
        site_ids, _ = asset.find_sites("right_foot")
        env._hokey_rf_site_id = int(site_ids[0])
    rf_pos_w = torch.nan_to_num(
        asset.data.site_pos_w[:, env._hokey_rf_site_id, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    trunk_pos_w = torch.nan_to_num(asset.data.root_link_pos_w, nan=0.0, posinf=0.0, neginf=0.0)
    w, x, y, z = asset.data.root_link_quat_w.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    dx = rf_pos_w[:, 0] - trunk_pos_w[:, 0]
    dy = rf_pos_w[:, 1] - trunk_pos_w[:, 1]
    rel_x = dx * torch.cos(yaw) + dy * torch.sin(yaw)
    site_z = rf_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    g_z = torch.nan_to_num(asset.data.projected_gravity_b[:, 2], nan=0.0)
    up = torch.clamp((-g_z - 0.6) / 0.4, 0.0, 1.0)
    return rel_x, site_z, up


# ── Mode-gated wrappers for the existing sit/stand reward stack ──────────────


def sit_stand_pose_match(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_pose_match(env, **kwargs) * is_sit_stand.float()


def sit_stand_pose_l1(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_pose_l1(env, **kwargs) * is_sit_stand.float()


def sit_stand_height(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_height_gaussian(env, **kwargs) * is_sit_stand.float()


def sit_stand_height_l1(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_height_l1(env, **kwargs) * is_sit_stand.float()


def sit_stand_rise_bootstrap(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_rise_bootstrap(env, **kwargs) * is_sit_stand.float()


def sit_stand_stillness(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_stillness(env, **kwargs) * is_sit_stand.float()


def sit_stand_composite(env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    _, is_sit_stand, *_ = _mode_masks(env, kwargs.get("command_name", "twist"))
    return microduck_mdp.posture_composite(env, **kwargs) * is_sit_stand.float()


def angular_momentum_non_spin(
    env: ManagerBasedRlEnv, sensor_name: str = "robot/root_angmom", command_name: str = "twist"
) -> torch.Tensor:
    *_, is_spin = _mode_masks(env, command_name)
    return mdp.angular_momentum_penalty(env, sensor_name=sensor_name) * (~is_spin).float()


# ── One-leg Hokey Pokey rewards (RIGHT_IN, RIGHT_OUT, RIGHT_SHAKE) ───────────


def stance_foot_planted(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
) -> torch.Tensor:
    """Keep left foot planted while lifting right foot off the floor."""
    _, _, _, _, _, is_one_leg, _ = _mode_masks(env, command_name)
    left_down, right_up = _foot_contacts(env, sensor_name)
    return (left_down * right_up + 0.3 * left_down * (1.0 - right_up)) * is_one_leg.float()


def hokey_foot_target(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Place right foot forward (+0.065 m) for IN/SHAKE or backward (-0.055 m) for OUT, at z=0.045 m."""
    _, _, _, is_foot_out, _, is_one_leg, _ = _mode_masks(env, command_name)
    left_down, _ = _foot_contacts(env, sensor_name)
    rel_x, site_z, up = _right_foot_local(env, asset_cfg)
    tx = torch.where(is_foot_out, torch.full_like(rel_x, -0.055), torch.full_like(rel_x, 0.065))
    tz = 0.045
    pos_score = torch.exp(-(((rel_x - tx) / 0.04) ** 2 + ((site_z - tz) / 0.025) ** 2))
    return pos_score * up * left_down * is_one_leg.float()


def hokey_foot_shake(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Reward smooth ankle/hip-yaw shaking of the lifted right foot in RIGHT_SHAKE mode."""
    _, _, _, _, is_foot_shake, _, _ = _mode_masks(env, command_name)
    asset = env.scene[asset_cfg.name]
    if not hasattr(env, "_hokey_shake_ids"):
        ids, _ = asset.find_joints(r"^(right_hip_yaw|right_ankle)$")
        env._hokey_shake_ids = list(ids)
    left_down, _ = _foot_contacts(env, sensor_name)
    _, site_z, up = _right_foot_local(env, asset_cfg)
    shake_vel = torch.nan_to_num(asset.data.joint_vel[:, env._hokey_shake_ids], nan=0.0).abs().mean(dim=-1)
    r = torch.exp(-((shake_vel - 3.0) ** 2) / (2.0**2)) * (shake_vel > 0.5).float()
    return r * left_down * (site_z > 0.02).float() * up * is_foot_shake.float()


def one_leg_hold_still(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Hold the lifted right leg calm during RIGHT_IN and RIGHT_OUT (not RIGHT_SHAKE)."""
    _, _, is_foot_in, is_foot_out, _, _, _ = _mode_masks(env, command_name)
    hold_mask = (is_foot_in | is_foot_out).float()
    asset = env.scene[asset_cfg.name]
    if not hasattr(env, "_hokey_right_leg_ids"):
        ids, _ = asset.find_joints(r"^right_(hip|knee|ankle).*$")
        env._hokey_right_leg_ids = list(ids)
    left_down, _ = _foot_contacts(env, sensor_name)
    _, site_z, _ = _right_foot_local(env, asset_cfg)
    qvel_sq = torch.nan_to_num(asset.data.joint_vel[:, env._hokey_right_leg_ids], nan=0.0).pow(2).sum(dim=-1)
    return torch.exp(-qvel_sq / 4.0) * left_down * (site_z > 0.02).float() * hold_mask


def one_leg_stay_in_place(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Penalty on horizontal trunk drift while performing one-leg moves."""
    _, _, _, _, _, is_one_leg, _ = _mode_masks(env, command_name)
    asset = env.scene[asset_cfg.name]
    lin_vel_w = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(lin_vel_w.norm(dim=-1), max=2.0) * is_one_leg.float()


# ── Turn-yourself-around spin rewards (TURN_AROUND) ──────────────────────────


def hokey_spin_rate(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Track commanded yaw rate (cmd[2]) upright in TURN_AROUND mode."""
    cmd, _, _, _, _, _, is_spin = _mode_masks(env, command_name)
    asset = env.scene[asset_cfg.name]
    wz = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 2], nan=0.0)
    g_z = torch.nan_to_num(asset.data.projected_gravity_b[:, 2], nan=0.0)
    up = torch.clamp((-g_z - 0.6) / 0.4, 0.0, 1.0)
    return torch.exp(-((wz - cmd[:, 2]) ** 2) / (1.0**2)) * up * is_spin.float()


def hokey_spin_stay_in_place(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Penalty on horizontal trunk drift while spinning in place."""
    *_, is_spin = _mode_masks(env, command_name)
    asset = env.scene[asset_cfg.name]
    lin_vel_w = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    return torch.clamp(lin_vel_w.norm(dim=-1), max=2.0) * is_spin.float()


def hokey_spin_step(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Encourage stepping foot lifts in [0.06, 0.25] s while spinning."""
    *_, is_spin = _mode_masks(env, command_name)
    sensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    in_range = ((air > 0.06) & (air < 0.25)).float().sum(dim=-1)
    asset = env.scene[asset_cfg.name]
    g_z = torch.nan_to_num(asset.data.projected_gravity_b[:, 2], nan=0.0)
    up = torch.clamp((-g_z - 0.6) / 0.4, 0.0, 1.0)
    return in_range * up * is_spin.float()
