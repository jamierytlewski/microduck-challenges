"""Custom NaN-safe reward terms for the 2 m Sprint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")


def _spawn_yaw(env: ManagerBasedRlEnv, asset) -> torch.Tensor:
    """Track each environment's spawn yaw heading (rad), updated on reset."""
    w, x, y, z = asset.data.root_link_quat_w.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    if not hasattr(env, "_sprint_yaw_ref") or env._sprint_yaw_ref.shape[0] != env.num_envs:
        env._sprint_yaw_ref = yaw.clone()
    env._sprint_yaw_ref = torch.where(env.episode_length_buf <= 1, yaw, env._sprint_yaw_ref)
    return env._sprint_yaw_ref


def sprint_velocity(
    env: ManagerBasedRlEnv,
    max_vel: float = 3.0,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Reward forward velocity along the spawn lane direction, gated by uprightness."""
    asset = env.scene[asset_cfg.name]
    yaw_ref = _spawn_yaw(env, asset)
    lin_vel_w = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0, posinf=0.0, neginf=0.0)
    fwd_vel = lin_vel_w[:, 0] * torch.cos(yaw_ref) + lin_vel_w[:, 1] * torch.sin(yaw_ref)
    g_z = torch.nan_to_num(asset.data.projected_gravity_b[:, 2], nan=0.0)
    upright_gate = torch.clamp((-g_z - 0.5) / 0.5, 0.0, 1.0)
    return torch.clamp(fwd_vel, min=0.0, max=max_vel) * upright_gate


def lateral_drift_penalty(
    env: ManagerBasedRlEnv,
    max_lat_vel: float = 2.0,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Penalize sideways velocity perpendicular to the spawn lane direction."""
    asset = env.scene[asset_cfg.name]
    yaw_ref = _spawn_yaw(env, asset)
    lin_vel_w = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0, posinf=0.0, neginf=0.0)
    lat_vel = -lin_vel_w[:, 0] * torch.sin(yaw_ref) + lin_vel_w[:, 1] * torch.cos(yaw_ref)
    return torch.clamp(torch.abs(lat_vel), max=max_lat_vel)


def terminated_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize non-timeout terminations (fell_over / nan_state)."""
    return env.termination_manager.terminated.float()
