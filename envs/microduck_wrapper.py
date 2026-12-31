"""Thin GPU Environment Wrapper for MicroDuck (mjlab + MuJoCo Warp).

Decouples the physics engine (ManagerBasedRlEnv) cleanly from our 100% pure-PyTorch RL algorithms.
Provides:
  - Programmatic ablation toggles: no_airtime, no_action_rate, stationary_final_stage
  - Standardized GPU tensor returns: (actor_obs[N,65], critic_obs[N,80], rew[N], terminated[N], time_outs[N], extras)
  - Running GPU episode return & length trackers (for accurate telemetry across all algorithms)
  - Evaluation hooks: deterministic command overrides, impulse velocity pushes, friction scaling,
    and close-up 640x480 EGL 3D camera framing.
"""

from __future__ import annotations

import os
from typing import Any, Dict

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

TASK_MAP = {
    "flat": "Mjlab-Velocity-Flat-MicroDuck",
    "rough": "Mjlab-Velocity-Rough-MicroDuck",
    "backlash": "Mjlab-Velocity-Flat-Backlash-MicroDuck",
}


def build_microduck_env_cfg(
    task: str = "flat",
    num_envs: int = 2048,
    play: bool = False,
    no_airtime: bool = False,
    no_action_rate: bool = False,
    stationary_final_stage: bool = False,
    disable_pushes: bool = False,
    friction_scale: float | None = None,
    camera_distance: float | None = None,
):
    """Build and configure an mjlab ManagerBasedRlEnvCfg with explicit ablation toggles."""
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    task_id = TASK_MAP.get(task.lower(), task)
    cfg = load_env_cfg(task_id, play=play)
    cfg.scene.num_envs = int(num_envs)

    # E5 reward ablations
    if no_airtime and "air_time" in cfg.rewards:
        cfg.rewards["air_time"].weight = 0.0
    if no_action_rate:
        if "action_rate_l2" in cfg.rewards:
            cfg.rewards["action_rate_l2"].weight = 0.0
        cfg.curriculum.pop("action_rate_weight", None)

    # E6 stationary final-stage MDP lock (critical for fair Off-Policy / AWAC Replay Buffer!)
    if stationary_final_stage:
        if "action_rate_l2" in cfg.rewards:
            cfg.rewards["action_rate_l2"].weight = -1.0
        if "head_pose_bias" in cfg.rewards:
            cfg.rewards["head_pose_bias"].weight = 3.0
        if "twist" in cfg.commands:
            cfg.commands["twist"].rel_standing_envs = 0.25
        if "head_pose" in cfg.commands:
            cfg.commands["head_pose"].ranges = (
                (-1.10, 1.10),
                (-1.10, 1.10),
                (-2.96, 2.96),
                (-0.31, 0.31),
            )
        if "randomize_com" in cfg.events:
            cfg.events["randomize_com"].params["ranges"] = (-0.015, 0.015)
        if "randomize_head_com" in cfg.events:
            cfg.events["randomize_head_com"].params["ranges"] = (-0.010, 0.010)
        # Remove dynamic weight/range curricula so R(s,a) and command dist are 100% stationary
        for cname in (
            "action_rate_weight",
            "standing_envs",
            "head_pose_range",
            "body_pose_range",
            "com_range",
            "head_com_range",
            "head_pose_bias_weight",
        ):
            cfg.curriculum.pop(cname, None)
        # For Rough stationary evaluation/O2O, disable terrain curriculum so all difficulties mix uniformly
        if getattr(cfg.scene.terrain, "terrain_generator", None) is not None:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.curriculum.pop("terrain_levels", None)

    if disable_pushes:
        cfg.events.pop("push_robot", None)

    if friction_scale is not None and "foot_friction" in cfg.events:
        lo, hi = cfg.events["foot_friction"].params["ranges"]
        mid = 0.5 * (lo + hi) * float(friction_scale)
        cfg.events["foot_friction"].params["ranges"] = (mid, mid)

    if camera_distance is not None:
        cfg.viewer.distance = float(camera_distance)
        cfg.viewer.elevation = -18.0
        cfg.viewer.azimuth = 135.0
        cfg.viewer.width = 640
        cfg.viewer.height = 480

    return cfg


class MicroDuckVecEnv:
    """Thin pure-PyTorch wrapper around mjlab's ManagerBasedRlEnv."""

    def __init__(
        self,
        task: str = "flat",
        num_envs: int = 2048,
        device: str = "cuda:0",
        seed: int | None = None,
        play: bool = False,
        render_mode: str | None = None,
        no_airtime: bool = False,
        no_action_rate: bool = False,
        stationary_final_stage: bool = False,
        disable_pushes: bool = False,
        friction_scale: float | None = None,
        camera_distance: float | None = None,
        clip_actions: float = 10.0,
    ) -> None:
        from mjlab.envs import ManagerBasedRlEnv

        self.task = task
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.clip_actions = float(clip_actions)

        cfg = build_microduck_env_cfg(
            task=task,
            num_envs=num_envs,
            play=play,
            no_airtime=no_airtime,
            no_action_rate=no_action_rate,
            stationary_final_stage=stationary_final_stage,
            disable_pushes=disable_pushes,
            friction_scale=friction_scale,
            camera_distance=camera_distance,
        )
        if seed is not None:
            cfg.seed = int(seed)

        self.env = ManagerBasedRlEnv(cfg=cfg, device=str(self.device), render_mode=render_mode)
        obs, _ = self.env.reset(seed=seed)

        self.actor_obs_dim = int(obs["actor"].shape[-1])
        self.critic_obs_dim = int(obs["critic"].shape[-1])
        self.action_dim = int(self.env.action_manager.total_action_dim)
        self.max_episode_length = int(self.env.max_episode_length)
        self.step_dt = float(self.env.step_dt)

        self._cur_actor_obs = obs["actor"]
        self._cur_critic_obs = obs["critic"]

        # Running episode return/length trackers on GPU
        self._ep_ret = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._ep_len = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._completed_rets: list[float] = []
        self._completed_lens: list[float] = []
        self._completed_falls: int = 0
        self._completed_timeouts: int = 0
        self._completed_nans: int = 0

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        obs, _ = self.env.reset(seed=seed)
        self._cur_actor_obs = obs["actor"]
        self._cur_critic_obs = obs["critic"]
        self._ep_ret.zero_()
        self._ep_len.zero_()
        return self._cur_actor_obs, self._cur_critic_obs

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._cur_actor_obs, self._cur_critic_obs

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Step all parallel envs; returns (actor_obs, critic_obs, rew, terminated, time_outs, extras)."""
        if self.clip_actions > 0.0:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        obs, rew, terminated, time_outs, extras = self.env.step(actions)
        # Sanitize any rare physics NaN into zero reward + terminated flag so network weights stay clean
        nan_mask = ~torch.isfinite(rew)
        if nan_mask.any():
            rew = torch.where(nan_mask, torch.zeros_like(rew), rew)
            terminated = terminated | nan_mask

        actor_obs = torch.nan_to_num(obs["actor"], nan=0.0, posinf=10.0, neginf=-10.0)
        critic_obs = torch.nan_to_num(obs["critic"], nan=0.0, posinf=10.0, neginf=-10.0)
        self._cur_actor_obs = actor_obs
        self._cur_critic_obs = critic_obs

        self._ep_ret += rew
        self._ep_len += 1.0

        dones = terminated | time_outs
        if dones.any():
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            self._completed_rets.extend(self._ep_ret[done_ids].cpu().tolist())
            self._completed_lens.extend(self._ep_len[done_ids].cpu().tolist())
            self._completed_falls += int(terminated.sum().item())
            self._completed_timeouts += int((time_outs & ~terminated).sum().item())
            self._completed_nans += int(nan_mask.sum().item())
            self._ep_ret[done_ids] = 0.0
            self._ep_len[done_ids] = 0.0

        return actor_obs, critic_obs, rew, terminated, time_outs, extras

    def pop_episode_stats(self) -> Dict[str, float]:
        """Drain completed episode return/length/termination stats since last call."""
        n = len(self._completed_rets)
        if n == 0:
            return {
                "ep_count": 0.0,
                "ep_rew_mean": float("nan"),
                "ep_len_mean": float("nan"),
                "fall_rate": float("nan"),
                "timeout_rate": float("nan"),
                "nan_count": 0.0,
            }
        stats = {
            "ep_count": float(n),
            "ep_rew_mean": float(sum(self._completed_rets) / n),
            "ep_len_mean": float(sum(self._completed_lens) / n),
            "fall_rate": float(self._completed_falls / n),
            "timeout_rate": float(self._completed_timeouts / n),
            "nan_count": float(self._completed_nans),
        }
        self._completed_rets.clear()
        self._completed_lens.clear()
        self._completed_falls = 0
        self._completed_timeouts = 0
        self._completed_nans = 0
        return stats

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()
