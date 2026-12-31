"""Unified Off-Policy & Offline-to-Online Trainer (100% Pure PyTorch): E6.

Supports:
  - --algo c51_sac   : Asymmetric C51-SAC Online from Scratch (or --use-scalar-q for 5-min debug pilot!)
  - --algo c51_awac  : Asymmetric C51-AWAC Offline-to-Online (Ch 7.2 p.31):
                       1) Loads mixed Flat offline dataset into pinned region of GPU Replay Buffer
                       2) Fits actor/critic EmpiricalNormalizers on offline dataset
                       3) Runs offline pretraining (`--offline-updates`), logs Offline-only checkpoint (online_step=0)
                       4) Fine-tunes online on stationary Rough/Backlash target domain
  - Built-in Q-Overestimation Diagnostic (Ch 7.2 p.31):
    At each eval checkpoint, measures true empirical discounted return G_0 vs Critic Q(s_0, a_0)
    to directly expose offline->online Q-value scale shifts (Cal-QL motivation).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.awac import AWACConfig, AsymmetricC51AWAC
from algos.sac import AsymmetricC51SAC, SACConfig
from common.logger import MetricsLogger
from common.replay_buffer import AsymmetricReplayBuffer
from envs.microduck_wrapper import MicroDuckVecEnv


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_policy_and_q(
    eval_env: MicroDuckVecEnv,
    agent: AsymmetricC51SAC | AsymmetricC51AWAC,
    gamma: float,
    eval_steps: int = 300,
) -> Dict[str, float]:
    """Run deterministic eval rollouts and compare Critic Q(s_0, a_0) vs empirical discounted MC return G_0."""
    agent.actor.eval()
    agent.critic.eval()
    ao, co = eval_env.reset()
    eval_env.pop_episode_stats()

    # Query initial-state Critic Q estimate for Q-overestimation calibration check (Ch 7.2 p.31)
    a0 = agent.select_action(ao, deterministic=True)
    co0_n = agent.critic_norm(co, update=False)
    q0_pred = agent.critic.min_q(co0_n, a0).squeeze(-1)  # [N_eval]

    disc_ret = torch.zeros(eval_env.num_envs, dtype=torch.float32, device=ao.device)
    alive = torch.ones(eval_env.num_envs, dtype=torch.bool, device=ao.device)
    ep_steps = torch.zeros(eval_env.num_envs, dtype=torch.float32, device=ao.device)
    total_rew_sum = 0.0
    g_pow = 1.0

    for _ in range(eval_steps):
        act = agent.select_action(ao, deterministic=True)
        next_ao, next_co, rew, term, trunc, _ = eval_env.step(act)
        total_rew_sum += float(rew.mean().item())
        disc_ret += torch.where(alive, g_pow * rew, torch.zeros_like(rew))
        ep_steps += alive.float()
        alive = alive & ~(term | trunc)
        g_pow *= gamma
        ao, co = next_ao, next_co

    # Bootstrap tail value ONLY for trajectories still alive after eval_steps so G_0 matches infinite-horizon Q
    if alive.any():
        a_end = agent.select_action(ao, deterministic=True)
        q_end = agent.critic.min_q(agent.critic_norm(co, update=False), a_end).squeeze(-1)
        disc_ret_boot = disc_ret + torch.where(alive, g_pow * q_end, torch.zeros_like(q_end))
    else:
        disc_ret_boot = disc_ret

    agent.actor.train()
    agent.critic.train()

    q_pred_mean = float(q0_pred.mean().item())
    mc_trunc_mean = float(disc_ret.mean().item())
    mc_boot_mean = float(disc_ret_boot.mean().item())
    ep_stats = eval_env.pop_episode_stats()

    return {
        "eval_step_rew": total_rew_sum / eval_steps,
        "eval_survive_rate": float(alive.float().mean().item()),
        "eval_ep_len_clip": float(ep_steps.mean().item()),
        "eval_q0_pred": q_pred_mean,
        "eval_mc_ret_trunc": mc_trunc_mean,
        "eval_mc_ret_boot": mc_boot_mean,
        "eval_q_overest_gap": q_pred_mean - mc_boot_mean,
        "eval_ep_rew_completed": ep_stats["ep_rew_mean"],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", type=str, required=True, choices=["c51_sac", "c51_awac"])
    p.add_argument("--task", type=str, default="rough")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--eval-envs", type=int, default=64)
    p.add_argument("--total-online-steps", type=int, default=10_000_000)
    p.add_argument("--warmup-steps", type=int, default=50_000)
    p.add_argument("--buffer-capacity", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--updates-per-step", type=int, default=8, help="Gradient steps per env.step() call")
    p.add_argument("--offline-data", type=str, default="")
    p.add_argument("--offline-updates", type=int, default=25_000)
    p.add_argument("--offline-fraction", type=float, default=0.5, help="Fraction of offline samples in AWAC online batches")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=0.3)
    p.add_argument("--max-weight", type=float, default=20.0)
    p.add_argument("--v-min", type=float, default=-15.0)
    p.add_argument("--v-max", type=float, default=25.0)
    p.add_argument("--use-scalar-q", action="store_true")
    p.add_argument("--stationary-final-stage", action="store_true", default=True)
    p.add_argument("--eval-interval-steps", type=int, default=500_000)
    p.add_argument("--log-interval-iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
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
        stationary_final_stage=args.stationary_final_stage,
    )
    eval_env = MicroDuckVecEnv(
        task=args.task,
        num_envs=args.eval_envs,
        device=args.device,
        seed=args.seed + 999,
        stationary_final_stage=args.stationary_final_stage,
        disable_pushes=True,
    )

    if args.algo == "c51_sac":
        cfg = SACConfig(
            gamma=args.gamma,
            tau=args.tau,
            lr_actor=args.lr,
            lr_critic=args.lr,
            lr_alpha=args.lr,
            v_min=args.v_min,
            v_max=args.v_max,
            use_scalar_q=args.use_scalar_q,
        )
        agent: AsymmetricC51SAC | AsymmetricC51AWAC = AsymmetricC51SAC(
            env.actor_obs_dim, env.critic_obs_dim, env.action_dim, cfg, device=args.device
        )
    else:
        cfg = AWACConfig(
            gamma=args.gamma,
            tau=args.tau,
            lr_actor=args.lr,
            lr_critic=args.lr,
            beta=args.beta,
            max_weight=args.max_weight,
            v_min=args.v_min,
            v_max=args.v_max,
            use_scalar_q=args.use_scalar_q,
        )
        agent = AsymmetricC51AWAC(
            env.actor_obs_dim, env.critic_obs_dim, env.action_dim, cfg, device=args.device
        )

    buf = AsymmetricReplayBuffer(
        capacity=args.buffer_capacity,
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        action_dim=env.action_dim,
        device=args.device,
    )
    logger = MetricsLogger(args.out_dir, filename="metrics")
    best_eval_rew = -1e9

    try:
        # === Phase 1: Offline Pretraining (for C51-AWAC) ===
        if args.offline_data:
            n_off = buf.load_offline(args.offline_data, pin=True)
            print(f"[{args.algo.upper()}] Loaded {n_off:,} pinned offline transitions from {args.offline_data}")
            # Fit normalizers on offline dataset
            agent.actor_norm.update(buf.actor_obs[:n_off])
            agent.critic_norm.update(buf.critic_obs[:n_off])

            t_off = time.perf_counter()
            for u in range(1, args.offline_updates + 1):
                batch = buf.sample(args.batch_size, offline_fraction=None)
                m = agent.update(batch)
                if u % 2500 == 0 or u == 1 or u == args.offline_updates:
                    ev = evaluate_policy_and_q(eval_env, agent, args.gamma)
                    row = {
                        "phase": "offline",
                        "online_steps": 0,
                        "grad_updates": u,
                        **{k: float(v.item()) for k, v in m.items()},
                        **ev,
                    }
                    logger.log(row)
                    logger.flush_csv()
                    print(
                        f"[{args.algo.upper()} OFFLINE] upd={u:5d}/{args.offline_updates} | "
                        f"eval_rew={ev['eval_step_rew']:.4f} | surv={ev['eval_survive_rate']:.2f} | "
                        f"Q0={ev['eval_q0_pred']:.2f} vs G0={ev['eval_mc_ret_boot']:.2f} (gap={ev['eval_q_overest_gap']:+.2f}) | "
                        f"c_loss={m['critic_loss'].item():.3f} | a_loss={m['actor_loss'].item():.3f}",
                        flush=True,
                    )
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "offline_only_model.pt"))
            print(f"[{args.algo.upper()}] Offline pretraining done in {time.perf_counter() - t_off:.1f}s -> saved offline_only_model.pt")

        # === Phase 2: Online Interaction & Fine-Tuning ===
        ao, co = env.reset()
        env.pop_episode_stats()
        online_steps = 0
        grad_updates = args.offline_updates if args.offline_data else 0
        next_eval_at = args.eval_interval_steps
        env_step_iter = 0
        t_last = time.perf_counter()
        last_m: Dict[str, torch.Tensor] = {}

        print(
            f"[{args.algo.upper()} ONLINE] task={args.task} (stationary={args.stationary_final_stage}) | "
            f"N={args.num_envs}, target={args.total_online_steps:,}, scalar_q={args.use_scalar_q}, batch={args.batch_size}"
        )

        while online_steps < args.total_online_steps:
            env_step_iter += 1
            if not args.offline_data and online_steps < args.warmup_steps:
                action = torch.randn((args.num_envs, env.action_dim), device=args.device) * 0.25
            else:
                action = agent.select_action(ao, deterministic=False)

            next_ao, next_co, rew, term, trunc, _ = env.step(action)
            if not args.offline_data:
                agent.actor_norm.update(ao)
                agent.critic_norm.update(co)

            # Skip auto-reset timeout teleport transitions for clean off-policy Bellman targets
            valid = ~(trunc & ~term)
            if valid.any():
                idx = valid.nonzero(as_tuple=False).squeeze(-1)
                buf.add_batch(ao[idx], co[idx], action[idx], rew[idx], next_ao[idx], next_co[idx], term[idx])

            ao, co = next_ao, next_co
            online_steps += args.num_envs

            # Perform gradient updates once buffer has enough samples
            min_ready = args.batch_size if args.offline_data else max(args.warmup_steps, args.batch_size)
            if len(buf) >= min_ready:
                off_frac = args.offline_fraction if (args.offline_data and len(buf) > buf.pin_offline + args.batch_size) else None
                for _ in range(args.updates_per_step):
                    batch = buf.sample(args.batch_size, offline_fraction=off_frac)
                    last_m = agent.update(batch)
                    grad_updates += 1

            do_eval = online_steps >= next_eval_at or online_steps >= args.total_online_steps
            if env_step_iter % args.log_interval_iters == 0 or do_eval:
                ep_stats = env.pop_episode_stats()
                dt = time.perf_counter() - t_last
                t_last = time.perf_counter()
                row: Dict[str, object] = {
                    "phase": "online",
                    "online_steps": online_steps,
                    "grad_updates": grad_updates,
                    "buffer_size": len(buf),
                    **ep_stats,
                    **{k: float(v.item()) for k, v in last_m.items()},
                }
                if do_eval:
                    ev = evaluate_policy_and_q(eval_env, agent, args.gamma)
                    row.update(ev)
                    next_eval_at += args.eval_interval_steps
                    if ev["eval_step_rew"] > best_eval_rew:
                        best_eval_rew = ev["eval_step_rew"]
                        torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "best_model.pt"))
                    print(
                        f"[{args.algo.upper()} ONLINE] steps={online_steps:9,}/{args.total_online_steps:,} | "
                        f"eval_rew={ev['eval_step_rew']:.4f} | surv={ev['eval_survive_rate']:.2f} | "
                        f"Q0={ev['eval_q0_pred']:.2f} vs G0={ev['eval_mc_ret_boot']:.2f} (gap={ev['eval_q_overest_gap']:+.2f}) | "
                        f"ep_rew={ep_stats['ep_rew_mean']:.2f} | q1={row.get('q1_mean', 0.0):.2f} | "
                        f"c_loss={row.get('critic_loss', 0.0):.3f}",
                        flush=True,
                    )
                logger.log(row)
                logger.flush_csv()

        torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "final_model.pt"))
        if not os.path.exists(os.path.join(args.out_dir, "best_model.pt")):
            torch.save(agent.state_dict_all(), os.path.join(args.out_dir, "best_model.pt"))
        logger.flush_csv()
    finally:
        env.close()
        eval_env.close()

    with open(os.path.join(args.out_dir, "DONE.flag"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"[DONE] Saved off-policy artifacts -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
