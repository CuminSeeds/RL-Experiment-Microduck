"""Collect Mixed Stationary Flat Offline Dataset (70% Expert + 30% Suboptimal/Noisy) for E6 AWAC.

Uses `stationary_final_stage=True` so offline rewards match the exact stationary reward scale
of the E6 Rough/Backlash online fine-tuning environment. Skips auto-reset time_out boundary
transitions (trunc & ~terminated) so every stored (s, a, r, s', d) tuple is 100% physically exact.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.ppo import AsymmetricPPOAgent, PPOConfig
from common.replay_buffer import AsymmetricReplayBuffer
from envs.microduck_wrapper import MicroDuckVecEnv


def load_ppo_policy(ckpt_path: str, actor_dim: int, critic_dim: int, act_dim: int, device: str) -> AsymmetricPPOAgent:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", {})
    cfg = PPOConfig(
        hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128))),
        symmetric_critic=bool(saved_cfg.get("symmetric_critic", False)),
        use_obs_norm=bool(saved_cfg.get("use_obs_norm", True)),
    )
    agent = AsymmetricPPOAgent(actor_dim, critic_dim, act_dim, cfg, device=device)
    agent.load_state_dict_all(ckpt)
    agent.actor.eval()
    if agent.actor_norm is not None:
        agent.actor_norm.eval()
    return agent


@torch.no_grad()
def collect_portion(
    env: MicroDuckVecEnv,
    agent: AsymmetricPPOAgent,
    buf: AsymmetricReplayBuffer,
    target_samples: int,
    action_noise_std: float,
) -> dict:
    collected = 0
    ao, co = env.reset()
    env.pop_episode_stats()
    while collected < target_samples:
        action, _, _, _, _ = agent.act_and_value(ao, co, deterministic=(action_noise_std == 0.0), update_norm=False)
        if action_noise_std > 0.0:
            action = action + torch.randn_like(action) * action_noise_std
        next_ao, next_co, rew, term, trunc, _ = env.step(action)

        # Skip pure auto-reset timeout boundary transitions (where next_obs teleported to new episode start)
        valid = ~(trunc & ~term)
        if valid.any():
            n_add = min(int(valid.sum().item()), target_samples - collected)
            idx = valid.nonzero(as_tuple=False).squeeze(-1)[:n_add]
            buf.add_batch(
                ao[idx], co[idx], action[idx], rew[idx], next_ao[idx], next_co[idx], term[idx]
            )
            collected += n_add
        ao, co = next_ao, next_co

    stats = env.pop_episode_stats()
    stats["collected"] = float(collected)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--expert-ckpt", type=str, required=True)
    p.add_argument("--mid-ckpt", type=str, default="", help="Optional mid-training checkpoint for 30% diverse mix")
    p.add_argument("--task", type=str, default="flat")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--total-samples", type=int, default=500_000)
    p.add_argument("--expert-ratio", type=float, default=0.70)
    p.add_argument("--expert-noise", type=float, default=0.05)
    p.add_argument("--diverse-noise", type=float, default=0.25)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-path", type=str, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    env = MicroDuckVecEnv(
        task=args.task,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        stationary_final_stage=True,
    )
    buf = AsymmetricReplayBuffer(
        capacity=args.total_samples,
        actor_obs_dim=env.actor_obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        action_dim=env.action_dim,
        device=args.device,
    )

    expert = load_ppo_policy(args.expert_ckpt, env.actor_obs_dim, env.critic_obs_dim, env.action_dim, args.device)
    mid = (
        load_ppo_policy(args.mid_ckpt, env.actor_obs_dim, env.critic_obs_dim, env.action_dim, args.device)
        if args.mid_ckpt and os.path.exists(args.mid_ckpt)
        else expert
    )

    n_expert = int(args.total_samples * args.expert_ratio)
    n_diverse = args.total_samples - n_expert

    print(f"[OFFLINE-COLLECT] Collecting {n_expert:,} expert (noise={args.expert_noise}) + {n_diverse:,} diverse (noise={args.diverse_noise}) on stationary {args.task}...")
    st_exp = collect_portion(env, expert, buf, n_expert, action_noise_std=args.expert_noise)
    st_div = collect_portion(env, mid, buf, n_diverse, action_noise_std=args.diverse_noise)

    buf.save(args.out_path)
    meta = {
        "total_samples": len(buf),
        "task": args.task,
        "stationary_final_stage": True,
        "expert_stats": st_exp,
        "diverse_stats": st_div,
        "rew_mean": float(buf.rewards[: len(buf)].mean().item()),
        "rew_std": float(buf.rewards[: len(buf)].std().item()),
        "rew_min": float(buf.rewards[: len(buf)].min().item()),
        "rew_max": float(buf.rewards[: len(buf)].max().item()),
        "term_frac": float(buf.terminated[: len(buf)].mean().item()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    meta_path = os.path.splitext(args.out_path)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    env.close()
    print(f"[OFFLINE-COLLECT] Saved {len(buf):,} transitions -> {args.out_path} | meta={meta}", flush=True)


if __name__ == "__main__":
    main()
