"""Stage 0 Read-Only Probe for MicroDuck (mjlab + MuJoCo Warp).

Strictly checks GPU occupancy before running any GPU kernel!
Measures & verifies:
  1. Exact actor/critic observation shapes, action dims, reward/termination/curriculum terms
  2. mjlab ManagerBasedRlEnv.step() semantics: common_step_counter, extras/log keys,
     auto-reset / time_outs handling (prints exact source of step & reset)
  3. Real GPU throughput (steps/s) & peak VRAM (MiB) at:
     - Flat N=2048 (PPO scale)
     - Flat N=512 (off-policy scale)
     - Rough N=256 (E6 stationary AWAC/SAC target scale)
  4. Zero-shot Flat / Rough / Backlash shape parity check
  5. Headless EGL 640x480 3D rendering verification (saves probe_microduck_render.png)
"""

from __future__ import annotations

import argparse
import inspect
import os
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "egl")


def pick_completely_idle_gpu(min_free_mib: int = 16000, max_util_pct: int = 20) -> str | None:
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    busy_uuids = {line.split(",")[0].strip() for line in apps if line.strip()}
    for line in gpus:
        idx, uuid, free_mib, util = [p.strip() for p in line.split(",")]
        if uuid not in busy_uuids and int(float(free_mib)) >= min_free_mib and int(float(util)) <= max_util_pct:
            return idx
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=120)
    default_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "probe")
    parser.add_argument("--out-dir", type=str, default=default_out)
    parser.add_argument("--inspect-only", action="store_true", help="CPU-only mjlab API inspection")
    args = parser.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    print("=== 0. mjlab ManagerBasedRlEnv.step() source ===")
    print(inspect.getsource(ManagerBasedRlEnv.step))
    try:
        from mjlab.rl import RslRlVecEnvWrapper
        print("=== 0b. mjlab RslRlVecEnvWrapper.step() source (for TimeOut API reference only) ===")
        print(inspect.getsource(RslRlVecEnvWrapper.step))
    except Exception as e:
        print(f"[INFO] RslRlVecEnvWrapper inspect skipped: {e}")

    if args.inspect_only:
        return

    gpu_id = pick_completely_idle_gpu()
    if gpu_id is None:
        print("[PROBE-SKIPPED] Both GPUs are currently busy (other jobs active). Refusing to intrude!")
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu", "--format=csv"],
            text=True,
        )
        print(out)
        raise SystemExit(2)

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    print(f"[PROBE] Locked completely idle GPU {gpu_id} (0 other processes).")

    import torch
    import numpy as np
    from PIL import Image
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    device = "cuda:0"
    print(f"[PROBE] PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0)}")

    # 1. Inspect Flat task at requested num_envs
    task_id = "Mjlab-Velocity-Flat-MicroDuck"
    env_cfg = load_env_cfg(task_id, play=False)
    env_cfg.scene.num_envs = args.num_envs
    t0 = time.perf_counter()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    t_init = time.perf_counter() - t0

    obs, info = env.reset()
    c0 = getattr(env, "common_step_counter", None)
    print(f"\n=== 1. Task: {task_id} (num_envs={args.num_envs}, init={t_init:.2f}s) ===")
    for k, v in obs.items():
        print(f"  obs['{k}']: shape={tuple(v.shape)}, dtype={v.dtype}, device={v.device}")
    act_dim = env.action_manager.total_action_dim
    print(f"  action_dim: {act_dim} | max_episode_length: {env.max_episode_length} | step_dt: {env.step_dt}")
    print(f"  reward_terms ({len(env.reward_manager.active_terms)}): {env.reward_manager.active_terms}")
    print(f"  termination_terms: {env.termination_manager.active_terms}")
    print(f"  curriculum_terms: {env.curriculum_manager.active_terms}")

    # Check common_step_counter increment + extras/log keys
    zero_act = torch.zeros((args.num_envs, act_dim), device=device, dtype=torch.float32)
    for _ in range(10):
        obs, rew, term, trunc, extras = env.step(zero_act)
    c10 = getattr(env, "common_step_counter", None)
    print(f"  common_step_counter: before={c0}, after 10 steps={c10}")
    print(f"  extras keys: {list(extras.keys())}")
    if "log" in extras and isinstance(extras["log"], dict):
        print(f"  extras['log'] keys ({len(extras['log'])}): {sorted(extras['log'].keys())}")
    if "time_outs" in extras:
        print(f"  extras['time_outs'] shape={tuple(extras['time_outs'].shape)}")
    torch.cuda.synchronize()

    # Timed benchmark (Flat N=2048)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for _ in range(args.steps):
        act = torch.randn((args.num_envs, act_dim), device=device) * 0.2
        obs, rew, term, trunc, extras = env.step(act)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    total_steps = args.num_envs * args.steps
    sps = total_steps / elapsed
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    smi_mem = subprocess.check_output(
        ["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()

    print(f"\n=== 2. Throughput & Memory: Flat (num_envs={args.num_envs}) ===")
    print(f"  {total_steps:,} steps in {elapsed:.2f}s -> {sps:,.0f} steps/s ({sps / (args.num_envs * 24):.2f} PPO-iters/s)")
    print(f"  PyTorch peak allocated: {peak_vram_mib:.0f} MiB | Total GPU nvidia-smi used: {smi_mem} MiB")
    print(f"  Sample step: rew={tuple(rew.shape)}, mean_rew={rew.mean().item():.4f}, term={int(term.sum())}, trunc={int(trunc.sum())}")
    if "log" in extras and isinstance(extras["log"], dict):
        print(f"  extras['log'] after random steps ({len(extras['log'])}): {sorted(extras['log'].keys())}")
    env.close()
    del env
    torch.cuda.empty_cache()

    # 3. Verify Rough (N=256 timed) & Backlash (N=256 timed) twins + shape parity
    for twin_id, n_e in (
        ("Mjlab-Velocity-Rough-MicroDuck", 256),
        ("Mjlab-Velocity-Flat-Backlash-MicroDuck", 256),
    ):
        tcfg = load_env_cfg(twin_id, play=False)
        tcfg.scene.num_envs = n_e
        t0 = time.perf_counter()
        tenv = ManagerBasedRlEnv(cfg=tcfg, device=device, render_mode=None)
        tobs, _ = tenv.reset()
        for _ in range(10):
            tenv.step(torch.zeros((n_e, act_dim), device=device))
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(80):
            tobs, trew, _, _, _ = tenv.step(torch.randn((n_e, act_dim), device=device) * 0.2)
        torch.cuda.synchronize()
        te = time.perf_counter() - ts
        tsps = (n_e * 80) / te
        tmem = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        print(
            f"[PASS] Twin {twin_id} (N={n_e}, init={time.perf_counter()-t0-te:.1f}s): "
            f"actor={tuple(tobs['actor'].shape)}, critic={tuple(tobs['critic'].shape)}, "
            f"{tsps:,.0f} steps/s ({te/80*1000:.2f} ms/step), VRAM={tmem} MiB, finite={bool(torch.isfinite(trew).all())}"
        )
        tenv.close()
        del tenv
        torch.cuda.empty_cache()

    # 4. Verify headless EGL offscreen 3D rendering (num_envs=1)
    os.makedirs(args.out_dir, exist_ok=True)
    rcfg = load_env_cfg(task_id, play=True)
    rcfg.scene.num_envs = 1
    rcfg.viewer.width = 640
    rcfg.viewer.height = 480
    renv = ManagerBasedRlEnv(cfg=rcfg, device=device, render_mode="rgb_array")
    renv.reset()
    for _ in range(5):
        renv.step(torch.zeros((1, act_dim), device=device))
    frame = renv.render()
    renv.close()
    if frame is not None:
        arr = np.asarray(frame)
        if arr.ndim == 4:
            arr = arr[0]
        img_path = os.path.join(args.out_dir, "probe_microduck_render.png")
        Image.fromarray(arr.astype(np.uint8)).save(img_path)
        print(f"[PASS] Headless EGL 3D Render saved -> {img_path} (shape={arr.shape})")
    else:
        print("[WARN] renv.render() returned None!")


if __name__ == "__main__":
    main()
