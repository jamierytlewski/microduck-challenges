"""Arena-exact custom NaN-safe rewards, terminations, and critic state for 2 m Sprint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")

SETTLE_STEPS = 25      # 0.50 s untimed settle at 50 Hz (matches Arena)
FALL_HOLD_STEPS = 15   # 0.30 s consecutive >60 deg tilt at 50 Hz (matches Arena)
COURSE_LENGTH_M = 2.0
MAX_RACE_TIME_S = 2.0


def _ensure_buffers(env: ManagerBasedRlEnv, asset) -> None:
    """Allocate per-env race tracking buffers on first use or size change."""
    if hasattr(env, "_sprint_yaw_ref") and env._sprint_yaw_ref.shape[0] == env.num_envs:
        return
    quat = asset.data.root_link_quat_w
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    pos_xy = torch.nan_to_num(asset.data.root_link_pos_w[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    env._sprint_yaw_ref = yaw.clone()
    env._sprint_origin_xy = pos_xy.clone()
    env._sprint_start_xy = pos_xy.clone()
    env._sprint_tipped_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env._sprint_state_step = -1
    env._sprint_state = None


def _race_state(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG) -> dict[str, torch.Tensor]:
    """Update and cache per-env race state once per environment step."""
    asset = env.scene[asset_cfg.name]
    _ensure_buffers(env, asset)
    if env._sprint_state is not None and env._sprint_state_step == env.common_step_counter:
        return env._sprint_state

    quat = asset.data.root_link_quat_w
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    pos_xy = torch.nan_to_num(asset.data.root_link_pos_w[:, :2], nan=0.0, posinf=0.0, neginf=0.0)
    lin_vel_w = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0, posinf=0.0, neginf=0.0)
    g_z = torch.nan_to_num(asset.data.projected_gravity_b[:, 2], nan=0.0)

    ep = env.episode_length_buf
    just_reset = ep <= 1
    env._sprint_yaw_ref = torch.where(just_reset, yaw, env._sprint_yaw_ref)
    env._sprint_origin_xy = torch.where(just_reset.unsqueeze(-1), pos_xy, env._sprint_origin_xy)
    env._sprint_tipped_steps = torch.where(just_reset, torch.zeros_like(env._sprint_tipped_steps), env._sprint_tipped_steps)

    # Track consecutive steps tilted >60 deg (g_z > -0.5); matches Arena fall rule.
    tipped = g_z > -0.5
    env._sprint_tipped_steps = torch.where(
        tipped, env._sprint_tipped_steps + 1, torch.zeros_like(env._sprint_tipped_steps)
    )

    # Keep updating start_xy through the 0.50 s untimed settle so progress is measured
    # from the exact post-settle position, matching arena/runner.py.
    in_settle = ep <= SETTLE_STEPS
    env._sprint_start_xy = torch.where(in_settle.unsqueeze(-1), pos_xy, env._sprint_start_xy)

    cos_y = torch.cos(env._sprint_yaw_ref)
    sin_y = torch.sin(env._sprint_yaw_ref)
    fwd_vel = lin_vel_w[:, 0] * cos_y + lin_vel_w[:, 1] * sin_y
    lat_vel = -lin_vel_w[:, 0] * sin_y + lin_vel_w[:, 1] * cos_y

    dx_start = pos_xy - env._sprint_start_xy
    progress_m = torch.where(
        ~in_settle,
        dx_start[:, 0] * cos_y + dx_start[:, 1] * sin_y,
        torch.zeros_like(fwd_vel),
    )
    dx_origin = pos_xy - env._sprint_origin_xy
    lat_offset_m = -dx_origin[:, 0] * sin_y + dx_origin[:, 1] * cos_y

    fell = env._sprint_tipped_steps >= FALL_HOLD_STEPS
    crossed = (~in_settle) & (progress_m >= COURSE_LENGTH_M) & (~fell)
    race_time_s = torch.clamp((ep.float() - SETTLE_STEPS) * env.step_dt, min=0.0)

    state = {
        "fwd_vel": fwd_vel,
        "lat_vel": lat_vel,
        "progress_m": progress_m,
        "lat_offset_m": lat_offset_m,
        "tipped_steps": env._sprint_tipped_steps,
        "in_settle": in_settle,
        "fell": fell,
        "crossed": crossed,
        "race_time_s": race_time_s,
    }
    env._sprint_state = state
    env._sprint_state_step = env.common_step_counter
    return state


def arena_fell_over(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Terminate when tilted >60 deg for 15 consecutive control steps (0.30 s)."""
    return _race_state(env)["fell"]


def crossed_finish(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Terminate as a win once post-settle lane progress reaches 2.0 m before falling."""
    return _race_state(env)["crossed"]


def race_state_obs(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Critic-only 4D race state: [time/2.5, progress/2.0, lat_offset/0.4, tipped/15]."""
    ep = env.episode_length_buf
    zeros = torch.zeros(env.num_envs, 4, device=env.device)
    if not hasattr(env, "_sprint_state") or env._sprint_state is None:
        return zeros
    state = env._sprint_state
    if state["progress_m"].shape[0] != env.num_envs:
        return zeros
    active = (ep > 0).float()
    obs = torch.stack(
        [
            ep.float() * env.step_dt / 2.5,
            state["progress_m"] / 2.0,
            state["lat_offset_m"] / 0.4,
            state["tipped_steps"].float() / float(FALL_HOLD_STEPS),
        ],
        dim=-1,
    )
    return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0) * active.unsqueeze(-1)


def sprint_velocity(
    env: ManagerBasedRlEnv,
    max_vel: float = 3.5,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Superlinear forward lane velocity reward with no upright gate."""
    state = _race_state(env, asset_cfg)
    v = torch.clamp(state["fwd_vel"], min=0.0, max=max_vel)
    superlinear = v + 0.5 * (v * v)
    return torch.where(state["in_settle"], 0.5 * superlinear, superlinear)


def finish_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Time-scaled bonus on crossing the 2.0 m finish line before falling."""
    state = _race_state(env)
    speed_frac = torch.clamp(1.0 - state["race_time_s"] / MAX_RACE_TIME_S, min=0.0, max=1.0)
    return torch.where(state["crossed"], 1.0 + 3.0 * speed_frac, torch.zeros_like(speed_frac))


def lateral_drift_penalty(
    env: ManagerBasedRlEnv,
    max_lat_vel: float = 2.0,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Penalize sideways velocity perpendicular to the spawn lane direction."""
    state = _race_state(env, asset_cfg)
    return torch.clamp(torch.abs(state["lat_vel"]), max=max_lat_vel)


def lane_wall_penalty(
    env: ManagerBasedRlEnv,
    safe_half_width: float = 0.22,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """Penalize drifting laterally beyond the safe center corridor of the lane."""
    state = _race_state(env, asset_cfg)
    return torch.clamp(torch.abs(state["lat_offset_m"]) - safe_half_width, min=0.0)


def fall_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize non-timeout failure terminations (fell_over / nan_state), never crossed_finish."""
    state = _race_state(env)
    return (env.termination_manager.terminated & (~state["crossed"])).float()
