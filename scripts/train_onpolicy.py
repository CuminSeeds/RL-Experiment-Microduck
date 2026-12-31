"""Unified On-Policy Training Entrypoint (100% Pure PyTorch): E1–E5.

Supports:
  - --algo reinforce  : True episode-level Monte Carlo Policy Gradient (Ch 7.1 p.50, no Critic)
  - --algo a2c        : 1-Epoch Unclipped Advantage Actor-Critic (Ch 7.1 p.50 / 7.2 p.24)
  - --algo ppo        : Asymmetric PPO-Clip + GAE + KL-Adaptive LR + Raw-Obs Mirror Loss
                        (also supports Multi-Epoch No-Clip via --clip-param 1e9 --fixed-lr,
                         TD(0)/TD(lambda)/24-step TD via --gae-lambda, gamma/entropy/sym_critic/
                         no_airtime/no_action_rate ablations)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.ppo import AsymmetricPPOAgent, PPOConfig
from algos.reinforce_a2c import A2CConfig, REINFORCEAgent, REINFORCEConfig, VanillaA2CAgent
from common.logger import MetricsLogger
from common.rollout_buffer import RolloutBuffer
from envs.microduck_wrapper import MicroDuckVecEnv

LOG_KEYS_TO_TRACK = (
    "Episode_Reward/track_linear_velocity",
    "Episode_Reward/track_angular_velocity",
    "Episode_Reward/upright",
    "Episode_Reward/pose",
    "Episode_Reward/air_time",
    "Episode_Reward/action_rate_l2",
    "Episode_Reward/foot_clearance",
    "Episode_Reward/foot_slip",
    "Episode_Reward/self_collisions",
    "Episode_Reward/head_pose_tracking",
    "Episode_Reward/head_pose_bias",
    "Episode_Reward/mouth_tracking",
    "Episode_Termination/fell_over",
    "Episode_Termination/time_out",
    "Episode_Termination/nan_state",
    "Metrics/twist/error_vel_xy",
    "Metrics/twist/error_vel_yaw",
    "Metrics/air_time_mean",
    "Metrics/peak_height_mean",
    "Metrics/slip_velocity_mean",
    "Episode_Metrics/mean_action_acc",
    "Curriculum/action_rate_weight",
    "Curriculum/standing_envs",
    "Curriculum/head_pose_bias_weight",
    "Curriculum/com_range",
    "Curriculum/head_pose_range",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_mjlab_logs(extras: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    log_dict = extras.get("log", {}) if isinstance(extras, dict) else {}
    for k in LOG_KEYS_TO_TRACK:
        if k in log_dict:
            v = log_dict[k]
            val = float(v.item()) if hasattr(v, "item") else float(v)
            clean_key = k.replace("/", "_")
            out[clean_key] = val
    return out


def train_reinforce(args: argparse.Namespace, env: MicroDuckVecEnv, logger: MetricsLogger) -> None:
    """True episode-level Monte Carlo REINFORCE (collects long chunks, masks unfinished tails)."""
    cfg = REINFORCEConfig(
        gamma=args.gamma,
        lr=args.lr,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        init_std=args.init_std,
    )
    agent = REINFORCEAgent(env.actor_obs_dim, env.action_dim, cfg, device=args.device)

    T = args.reinforce_horizon  # default 240 steps (4.8s; captures completed fall/walk episodes)
    N = env.num_envs
    obs_seq = torch.zeros((T, N, env.actor_obs_dim), dtype=torch.float32, device=args.device)
    act_seq = torch.zeros((T, N, env.action_dim), dtype=torch.float32, device=args.device)
    rew_seq = torch.zeros((T, N), dtype=torch.float32, device=args.device)
    done_seq = torch.zeros((T, N), dtype=torch.float32, device=args.device)

    actor_obs, _ = env.get_obs()
    total_steps = 0
    best_rew = -1e9
    num_updates = max(1, args.max_total_steps // (T * N))

    print(f"[REINFORCE] Starting {num_updates} episode-MC updates (T={T}, N={N}, target_steps={args.max_total_steps:,})")
    for upd in range(1, num_updates + 1):
        t0 = time.perf_counter()
        last_extras: Dict[str, Any] = {}
        for t in range(T):
            action, _, _, _ = agent.act(actor_obs, deterministic=False, update_norm=True)
            next_ao, _, rew, term, trunc, extras = env.step(action)
            obs_seq[t].copy_(actor_obs)
            act_seq[t].copy_(action)
            rew_seq[t].copy_(rew)
            done_seq[t].copy_((term | trunc).float())
            actor_obs = next_ao
            last_extras = extras

        total_steps += T * N
        # Mask out partial trailing segments after the LAST done in each env to avoid MC truncation bias
        has_future_done = torch.zeros((T, N), dtype=torch.bool, device=args.device)
        seen_done = torch.zeros(N, dtype=torch.bool, device=args.device)
        for t in reversed(range(T)):
            seen_done = seen_done | (done_seq[t] > 0.5)
            has_future_done[t] = seen_done

        upd_metrics = agent.update_from_trajectories(obs_seq, act_seq, rew_seq, done_seq, has_future_done)
        ep_stats = env.pop_episode_stats()
        dt = time.perf_counter() - t0
        fps = (T * N) / max(dt, 1e-6)
        equiv_iter = total_steps // (args.horizon * N)

        row = {
            "iter": equiv_iter,
            "update": upd,
            "total_steps": total_steps,
            "fps": round(fps, 1),
            **ep_stats,
            **upd_metrics,
            **extract_mjlab_logs(last_extras),
        }
        logger.log(row)

        if not np.isnan(ep_stats["ep_rew_mean"]) and ep_stats["ep_rew_mean"] > best_rew:
            best_rew = ep_stats["ep_rew_mean"]
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "best_model.pt"))

        if upd % max(1, args.log_interval // 5) == 0 or upd == num_updates:
            logger.flush_csv()
            print(
                f"[REINFORCE] upd={upd:4d}/{num_updates} (eq_iter={equiv_iter:4d}) | steps={total_steps:,} | "
                f"ep_rew={ep_stats['ep_rew_mean']:.2f} | ep_len={ep_stats['ep_len_mean']:.1f} | "
                f"fall={ep_stats['fall_rate']:.2f} | std={upd_metrics['action_std_mean']:.3f} | fps={fps:,.0f}",
                flush=True,
            )

    torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "final_model.pt"))
    logger.flush_csv()


def train_a2c_or_ppo(args: argparse.Namespace, env: MicroDuckVecEnv, logger: MetricsLogger) -> None:
    """Train Vanilla A2C or Asymmetric PPO-Clip."""
    if args.algo == "a2c":
        cfg = A2CConfig(
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            lr=args.lr,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            init_std=args.init_std,
        )
        agent = VanillaA2CAgent(env.actor_obs_dim, env.critic_obs_dim, env.action_dim, cfg, device=args.device)
    else:
        cfg = PPOConfig(
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_param=args.clip_param,
            use_clipped_value_loss=not args.no_value_clip,
            value_loss_coef=args.value_loss_coef,
            entropy_coef=args.entropy_coef,
            num_learning_epochs=args.epochs,
            num_mini_batches=args.minibatches,
            learning_rate=args.lr,
            adaptive_lr=not args.fixed_lr,
            desired_kl=args.desired_kl,
            max_grad_norm=args.max_grad_norm,
            init_std=args.init_std,
            symmetric_critic=args.symmetric_critic,
            mirror_loss_coef=args.mirror_loss_coef,
        )
        agent = AsymmetricPPOAgent(env.actor_obs_dim, env.critic_obs_dim, env.action_dim, cfg, device=args.device)

    buf = RolloutBuffer(
        horizon=args.horizon,
        num_envs=env.num_envs,
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        action_dim=env.action_dim,
        device=args.device,
    )

    actor_obs, critic_obs = env.get_obs()
    total_steps = 0
    best_rew = -1e9
    recent_ep_rew = float("nan")
    recent_ep_len = float("nan")

    print(
        f"[{args.algo.upper()}] Starting {args.max_iters} iters | N={env.num_envs}, H={args.horizon} | "
        f"gamma={args.gamma}, lam={args.gae_lambda}, clip={args.clip_param}, "
        f"adaptive_lr={not args.fixed_lr}, sym_critic={args.symmetric_critic}, mirror={args.mirror_loss_coef}"
    )

    for it in range(1, args.max_iters + 1):
        t0 = time.perf_counter()
        buf.reset()
        last_extras: Dict[str, Any] = {}

        for _ in range(args.horizon):
            action, log_prob, value, mean, std = agent.act_and_value(
                actor_obs, critic_obs, deterministic=False, update_norm=True
            )
            next_ao, next_co, rew, term, trunc, extras = env.step(action)
            buf.add(
                actor_obs=actor_obs,
                critic_obs=critic_obs,
                actions=action,
                log_probs=log_prob,
                rewards=rew,
                terminated=term,
                time_outs=trunc,
                values=value,
                action_mean=mean,
                action_std=std,
                gamma=args.gamma,
            )
            actor_obs, critic_obs = next_ao, next_co
            last_extras = extras

        total_steps += args.horizon * env.num_envs

        if args.algo == "a2c":
            last_values = agent.get_value(critic_obs)
        else:
            last_values = agent.get_value(actor_obs, critic_obs)

        buf.compute_returns_and_advantages(
            last_values=last_values,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            normalize_adv=True,
        )
        upd_metrics = agent.update(buf)
        ep_stats = env.pop_episode_stats()
        if not np.isnan(ep_stats["ep_rew_mean"]):
            recent_ep_rew = ep_stats["ep_rew_mean"]
            recent_ep_len = ep_stats["ep_len_mean"]

        dt = time.perf_counter() - t0
        fps = (args.horizon * env.num_envs) / max(dt, 1e-6)
        mj_logs = extract_mjlab_logs(last_extras)

        row = {
            "iter": it,
            "total_steps": total_steps,
            "fps": round(fps, 1),
            "step_rew_mean": float(buf.rewards.mean().item()),
            **ep_stats,
            **upd_metrics,
            **mj_logs,
        }
        logger.log(row)

        if not np.isnan(ep_stats["ep_rew_mean"]) and ep_stats["ep_rew_mean"] > best_rew and it >= 100:
            best_rew = ep_stats["ep_rew_mean"]
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "best_model.pt"))

        if args.save_mid_iter > 0 and it == args.save_mid_iter:
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, f"mid_iter{it}.pt"))

        if it % args.save_interval == 0:
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, f"ckpt_iter{it}.pt"))

        if it % args.log_interval == 0 or it == 1 or it == args.max_iters:
            logger.flush_csv()
            vxy = mj_logs.get("Metrics_twist_error_vel_xy", float("nan"))
            air = mj_logs.get("Episode_Reward_air_time", float("nan"))
            kl = upd_metrics.get("approx_kl", 0.0)
            print(
                f"[{args.algo.upper()}] iter={it:4d}/{args.max_iters} | steps={total_steps:,} | "
                f"ep_rew={recent_ep_rew:6.2f} | ep_len={recent_ep_len:5.1f} | "
                f"vxy_err={vxy:.3f} | air={air:.3f} | kl={kl:.4f} | lr={upd_metrics['lr']:.1e} | "
                f"std={upd_metrics['action_std_mean']:.3f} | ev={upd_metrics['explained_variance']:.2f} | fps={fps:,.0f}",
                flush=True,
            )

    torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "final_model.pt"))
    if not os.path.exists(os.path.join(args.out_dir, "best_model.pt")):
        torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "best_model.pt"))
    logger.flush_csv()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", type=str, default="ppo", choices=["reinforce", "a2c", "ppo"])
    p.add_argument("--task", type=str, default="flat")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--reinforce-horizon", type=int, default=240)
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--max-total-steps", type=int, default=60_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-param", type=float, default=0.2)
    p.add_argument("--no-value-clip", action="store_true")
    p.add_argument("--value-loss-coef", type=float, default=1.0)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fixed-lr", action="store_true")
    p.add_argument("--desired-kl", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--init-std", type=float, default=1.0)
    p.add_argument("--symmetric-critic", action="store_true")
    p.add_argument("--mirror-loss-coef", type=float, default=0.0)
    p.add_argument("--no-airtime", action="store_true")
    p.add_argument("--no-action-rate", action="store_true")
    p.add_argument("--stationary-final-stage", action="store_true")
    p.add_argument("--save-mid-iter", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    set_seed(args.seed)
    env = MicroDuckVecEnv(
        task=args.task,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        no_airtime=args.no_airtime,
        no_action_rate=args.no_action_rate,
        stationary_final_stage=args.stationary_final_stage,
    )
    logger = MetricsLogger(args.out_dir, filename="metrics")

    try:
        if args.algo == "reinforce":
            train_reinforce(args, env, logger)
        else:
            train_a2c_or_ppo(args, env, logger)
    finally:
        env.close()

    with open(os.path.join(args.out_dir, "DONE.flag"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"[DONE] Saved run artifacts -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
