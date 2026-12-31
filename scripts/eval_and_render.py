"""E7 & E8 Standardized 6-Axis Evaluation, Classical Lower Bounds, ONNX 50 Hz Benchmark & 3D Rendering.

Evaluates every trained policy (PPO variants, REINFORCE, A2C, C51-AWAC, C51-SAC) PLUS two zero-training
classical control baselines (Static HOME PD & Open-Loop Sinusoidal Gait) on identical fixed benchmarks:
  - Axis 1: Omnidirectional velocity tracking + Turn-in-Place + Zero-Command Standing-Still stability
  - Axis 2: Walking + 4D Head (±120 deg yaw) decoupling & anti-droop (+ mouth 1-line metric)
  - Axis 3: Gait biomechanics (Duty Factor, Step Freq Hz, Peak Foot Clearance mm, L-R Symmetry SI%)
            & Hardware Safety Action Smoothness RMS(||da||_2)
  - Axis 4: Impulse velocity push recovery (0.20 / 0.35 / 0.50 m/s)
  - Axis 5: Zero-shot Rough terrain generalization
  - Axis 6: Zero-shot Backlash (±1 deg) + Foot friction perturbation (0.5x / 1.5x)
  - ONNX:   Fused EmpiricalNormalizer + 65D Actor export, numerical parity (<1e-6), 50 Hz CPU latency
  - Render: Close-up 640x480 EGL 3D MP4, GIF, and 6-frame gait storyboards
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algos.awac import AWACConfig, AsymmetricC51AWAC
from algos.networks import ExportableONNXActor
from algos.ppo import AsymmetricPPOAgent, PPOConfig
from algos.reinforce_a2c import A2CConfig, REINFORCEAgent, REINFORCEConfig, VanillaA2CAgent
from algos.sac import AsymmetricC51SAC, SACConfig
from envs.microduck_wrapper import MicroDuckVecEnv

# Verified exact 80-D critic observation layout from Stage 0 probe:
#   0:3   base_lin_vel        3:6   base_ang_vel       6:9   projected_gravity
#   9:24  joint_pos (15)     24:39  joint_vel (15)    39:54  actions (15)
#  54:57  command (3)        57:59  foot_height (2)   59:61  foot_air_time (2)
#  61:63  foot_contact (2)   63:69  foot_contact_forces (6)
#  69:73  head_command (4)   73:79  body_command (6)  79:80  mouth_command (1)


class PolicyWrapper:
    """Uniform deterministic inference interface for RL checkpoints & classical baselines."""

    def __init__(self, name: str, fn: Callable[[torch.Tensor, int], torch.Tensor], export_mod: torch.nn.Module | None = None):
        self.name = name
        self._fn = fn
        self.export_mod = export_mod

    @torch.no_grad()
    def act(self, actor_obs: torch.Tensor, step_idx: int) -> torch.Tensor:
        return self._fn(actor_obs, step_idx)


def make_classical_policies(device: str) -> list[PolicyWrapper]:
    """Zero-training classical baselines (Ch 7.2 p.26 & Ch 7.4 p.5)."""
    dev = torch.device(device)

    def home_pd(obs: torch.Tensor, step_idx: int) -> torch.Tensor:
        return torch.zeros((obs.shape[0], 15), dtype=torch.float32, device=dev)

    def openloop_gait(obs: torch.Tensor, step_idx: int) -> torch.Tensor:
        # 2.5 Hz alternating sinusoidal hip_pitch / knee / ankle open-loop wave (no feedback!)
        t = step_idx * 0.02
        phase = 2.0 * math.pi * 2.5 * t
        s_l = math.sin(phase)
        s_r = math.sin(phase + math.pi)
        act = torch.zeros((obs.shape[0], 15), dtype=torch.float32, device=dev)
        # Left leg (0..4): hip_roll(1), hip_pitch(2), knee(3), ankle(4)
        act[:, 1] = 0.08 * s_l
        act[:, 2] = 0.25 * s_l
        act[:, 3] = 0.30 * max(0.0, s_l)
        act[:, 4] = -0.15 * s_l
        # Right leg (10..14) opposite sign convention
        act[:, 11] = -0.08 * s_r
        act[:, 12] = -0.25 * s_r
        act[:, 13] = -0.30 * max(0.0, s_r)
        act[:, 14] = 0.15 * s_r
        return act

    return [
        PolicyWrapper("classical_home_pd", home_pd),
        PolicyWrapper("classical_openloop_gait", openloop_gait),
    ]


def load_policy_from_dir(run_name: str, run_dir: str, device: str, ckpt_file: str = "final_model.pt") -> PolicyWrapper | None:
    ckpt_path = os.path.join(run_dir, ckpt_file)
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(run_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        return None

    cfg_path = os.path.join(run_dir, "run_config.json")
    run_cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
    algo = run_cfg.get("algo", "ppo")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", {})

    if algo == "reinforce":
        ag = REINFORCEAgent(65, 15, REINFORCEConfig(hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128)))), device=device)
        ag.actor.load_state_dict(ckpt["actor"])
        if ag.actor_norm is not None and ckpt.get("actor_norm") is not None:
            ag.actor_norm.load_state_dict(ckpt["actor_norm"])
            ag.actor_norm.eval()
        ag.actor.eval()
        return PolicyWrapper(run_name, lambda obs, _: ag.act(obs, deterministic=True, update_norm=False)[0])

    if algo == "a2c":
        ag = VanillaA2CAgent(65, 80, 15, A2CConfig(hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128)))), device=device)
        ag.actor.load_state_dict(ckpt["actor"])
        if ag.actor_norm is not None and ckpt.get("actor_norm") is not None:
            ag.actor_norm.load_state_dict(ckpt["actor_norm"])
            ag.actor_norm.eval()
        ag.actor.eval()
        return PolicyWrapper(run_name, lambda obs, _: ag.actor.act(ag.actor_norm(obs, update=False), deterministic=True)[0])

    if algo == "c51_sac":
        scfg = SACConfig(
            hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128))),
            action_scale=float(saved_cfg.get("action_scale", 3.5)),
            v_min=float(saved_cfg.get("v_min", -15.0)),
            v_max=float(saved_cfg.get("v_max", 25.0)),
            use_scalar_q=bool(saved_cfg.get("use_scalar_q", False)),
        )
        ag = AsymmetricC51SAC(65, 80, 15, scfg, device=device)
        ag.load_state_dict_all(ckpt)
        ag.actor.eval()
        ag.actor_norm.eval()
        return PolicyWrapper(run_name, lambda obs, _: ag.select_action(obs, deterministic=True))

    if algo == "c51_awac":
        acfg = AWACConfig(
            hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128))),
            action_scale=float(saved_cfg.get("action_scale", 3.5)),
            v_min=float(saved_cfg.get("v_min", -15.0)),
            v_max=float(saved_cfg.get("v_max", 25.0)),
            use_scalar_q=bool(saved_cfg.get("use_scalar_q", False)),
        )
        ag = AsymmetricC51AWAC(65, 80, 15, acfg, device=device)
        ag.load_state_dict_all(ckpt)
        ag.actor.eval()
        ag.actor_norm.eval()
        return PolicyWrapper(run_name, lambda obs, _: ag.select_action(obs, deterministic=True))

    # Default: Asymmetric / Symmetric PPO
    pcfg = PPOConfig(
        hidden_dims=tuple(saved_cfg.get("hidden_dims", (512, 256, 128))),
        symmetric_critic=bool(saved_cfg.get("symmetric_critic", False)),
        use_obs_norm=bool(saved_cfg.get("use_obs_norm", True)),
    )
    ag = AsymmetricPPOAgent(65, 80, 15, pcfg, device=device)
    ag.load_state_dict_all(ckpt)
    ag.actor.eval()
    if ag.actor_norm is not None:
        ag.actor_norm.eval()
    export_mod = ExportableONNXActor(ag.actor_norm, ag.actor.net).eval() if ag.actor_norm is not None else None
    return PolicyWrapper(
        run_name,
        lambda obs, _: ag.actor.act(ag.actor_norm(obs, update=False) if ag.actor_norm is not None else obs, deterministic=True)[0],
        export_mod=export_mod,
    )


def set_fixed_commands(
    env: MicroDuckVecEnv,
    vx: float | None = None,
    vy: float | None = None,
    wz: float | None = None,
    head_cmd: tuple[float, float, float, float] | None = None,
) -> None:
    """Override velocity / head command buffers directly for deterministic step-response evaluation."""
    cmd_mgr = env.env.command_manager
    if vx is not None or vy is not None or wz is not None:
        twist = cmd_mgr.get_term("twist")
        if vx is not None:
            twist.vel_command_b[:, 0] = vx
        if vy is not None:
            twist.vel_command_b[:, 1] = vy
        if wz is not None:
            twist.vel_command_b[:, 2] = wz
        if hasattr(twist, "time_left"):
            twist.time_left[:] = 999.0
    if head_cmd is not None:
        hp = cmd_mgr.get_term("head_pose")
        if hasattr(hp, "pose_command"):
            hp.pose_command[:] = torch.tensor(head_cmd, device=env.device, dtype=torch.float32)
        elif hasattr(hp, "command"):
            hp.command[:] = torch.tensor(head_cmd, device=env.device, dtype=torch.float32)
        if hasattr(hp, "time_left"):
            hp.time_left[:] = 999.0


@torch.no_grad()
def run_eval_rollout(
    env: MicroDuckVecEnv,
    policy: PolicyWrapper,
    steps: int = 300,
    fixed_twist: tuple[float, float, float] | None = None,
    head_sweep: bool = False,
    push_vel: float = 0.0,
    push_step: int = 100,
    record_trace: bool = False,
) -> tuple[Dict[str, float], Dict[str, np.ndarray] | None]:
    """Run standardized rollout and compute velocity, head, biomechanics, smoothness & survival metrics."""
    ao, co = env.reset(seed=2026)
    if fixed_twist is not None:
        set_fixed_commands(env, *fixed_twist)

    N = env.num_envs
    alive = torch.ones(N, dtype=torch.bool, device=env.device)
    prev_act = torch.zeros((N, 15), dtype=torch.float32, device=env.device)

    sq_err_vx, sq_err_vy, sq_err_wz = [], [], []
    head_err_rad, mouth_err_rad = [], []
    da_l2_sq = []
    foot_contact_hist = []
    foot_height_hist = []
    step_rew_list = []

    trace_vx, trace_cmd_vx, trace_wz, trace_cmd_wz = [], [], [], []
    trace_head_yaw, trace_cmd_head_yaw = [], []
    trace_contact, trace_height = [], []

    for s in range(steps):
        if fixed_twist is not None:
            if head_sweep:
                # Sweep head_yaw ±120 deg (±2.09 rad) & head_pitch ±0.35 rad while walking
                hy = 2.09 * math.sin(2.0 * math.pi * (s / 200.0))
                hp = 0.35 * math.cos(2.0 * math.pi * (s / 200.0))
                set_fixed_commands(env, *fixed_twist, head_cmd=(0.0, hp, hy, 0.0))
            else:
                set_fixed_commands(env, *fixed_twist)

        # Deterministic impulse velocity kick at push_step
        if push_vel > 0.0 and s == push_step:
            robot = env.env.scene["robot"]
            vel = robot.data.root_link_vel_w.clone()
            # Half envs pushed laterally (+y), half pushed forward (+x)
            vel[: N // 2, 1] += push_vel
            vel[N // 2 :, 0] += push_vel
            robot.write_root_link_velocity_to_sim(vel)

        act = policy.act(ao, s)
        if s > 0:
            da = (act - prev_act).pow(2).sum(dim=-1)
            da_l2_sq.append(da[alive].mean().item() if alive.any() else 0.0)
        prev_act = act

        ao, co, rew, term, trunc, _ = env.step(act)
        if alive.any():
            m = alive
            step_rew_list.append(rew[m].mean().item())
            # Ground-truth velocities & commands from 80D critic_obs
            vx, vy, wz = co[m, 0], co[m, 1], co[m, 5]
            cvx, cvy, cwz = co[m, 54], co[m, 55], co[m, 56]
            sq_err_vx.append((vx - cvx).pow(2).mean().item())
            sq_err_vy.append((vy - cvy).pow(2).mean().item())
            sq_err_wz.append((wz - cwz).pow(2).mean().item())

            # Head joints are indices 5..8 in joint_pos (9:24 -> 14:18); mouth is index 9 (-> 18)
            q_head = co[m, 14:18]
            c_head = co[m, 69:73]
            head_err_rad.append((q_head - c_head).abs().mean().item())
            mouth_err_rad.append((co[m, 18] - co[m, 79]).abs().mean().item())

            foot_height_hist.append(co[m, 57:59].mean(dim=0).cpu().numpy())
            foot_contact_hist.append((co[m, 61:63] > 0.5).float().mean(dim=0).cpu().numpy())

        if record_trace:
            trace_vx.append(float(co[0, 0].item()))
            trace_cmd_vx.append(float(co[0, 54].item()))
            trace_wz.append(float(co[0, 5].item()))
            trace_cmd_wz.append(float(co[0, 56].item()))
            trace_head_yaw.append(float(co[0, 16].item()))
            trace_cmd_head_yaw.append(float(co[0, 71].item()))
            trace_contact.append((co[0, 61:63] > 0.5).float().cpu().numpy())
            trace_height.append(co[0, 57:59].cpu().numpy())

        alive = alive & ~term

    fc = np.asarray(foot_contact_hist) if foot_contact_hist else np.zeros((1, 2))
    fh = np.asarray(foot_height_hist) if foot_height_hist else np.zeros((1, 2))
    duty_l, duty_r = float(fc[:, 0].mean()), float(fc[:, 1].mean())
    si_duty_pct = abs(duty_l - duty_r) / max(0.5 * (duty_l + duty_r), 1e-6) * 100.0
    peak_h_l_mm = float(np.percentile(fh[:, 0], 95) * 1000.0)
    peak_h_r_mm = float(np.percentile(fh[:, 1], 95) * 1000.0)

    # Step frequency from env 0 contact rising edges when recorded
    step_freq_hz = 0.0
    if record_trace and len(trace_contact) > 10:
        tc = np.asarray(trace_contact)
        edges = ((tc[1:] > 0.5) & (tc[:-1] <= 0.5)).sum()
        step_freq_hz = float(edges / (2.0 * len(tc) * 0.02))

    metrics = {
        "survive_rate": float(alive.float().mean().item()),
        "mean_step_rew": float(np.mean(step_rew_list)) if step_rew_list else 0.0,
        "vx_rmse": float(math.sqrt(np.mean(sq_err_vx))) if sq_err_vx else float("nan"),
        "vy_rmse": float(math.sqrt(np.mean(sq_err_vy))) if sq_err_vy else float("nan"),
        "wz_rmse": float(math.sqrt(np.mean(sq_err_wz))) if sq_err_wz else float("nan"),
        "head_mae_deg": float(math.degrees(np.mean(head_err_rad))) if head_err_rad else float("nan"),
        "mouth_mae_deg": float(math.degrees(np.mean(mouth_err_rad))) if mouth_err_rad else float("nan"),
        "action_rms_da": float(math.sqrt(np.mean(da_l2_sq))) if da_l2_sq else float("nan"),
        "duty_l": duty_l,
        "duty_r": duty_r,
        "symmetry_si_pct": si_duty_pct,
        "peak_clearance_mm": 0.5 * (peak_h_l_mm + peak_h_r_mm),
        "step_freq_hz": step_freq_hz,
    }
    trace = None
    if record_trace:
        trace = {
            "t": np.arange(steps) * 0.02,
            "vx": np.asarray(trace_vx),
            "cmd_vx": np.asarray(trace_cmd_vx),
            "wz": np.asarray(trace_wz),
            "cmd_wz": np.asarray(trace_cmd_wz),
            "head_yaw": np.asarray(trace_head_yaw),
            "cmd_head_yaw": np.asarray(trace_cmd_head_yaw),
            "contact": np.asarray(trace_contact),
            "height_mm": np.asarray(trace_height) * 1000.0,
        }
    return metrics, trace


def benchmark_onnx_50hz(export_mod: torch.nn.Module, out_onnx_path: str) -> Dict[str, float]:
    """Export fused Normalizer+65D Actor to ONNX, verify numerical parity, and benchmark single-thread CPU latency."""
    import onnxruntime as ort

    os.makedirs(os.path.dirname(out_onnx_path), exist_ok=True)
    mod_cpu = copy.deepcopy(export_mod).cpu().eval()
    dummy = torch.randn(1, 65, dtype=torch.float32)
    with torch.no_grad():
        ref = mod_cpu(dummy).numpy()

    torch.onnx.export(
        mod_cpu,
        dummy,
        out_onnx_path,
        input_names=["obs_65d"],
        output_names=["joint_target_15d"],
        opset_version=18,
        external_data=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(out_onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp = dummy.numpy()
    out = sess.run(None, {"obs_65d": inp})[0]
    max_abs_err = float(np.abs(ref - out).max())

    # Warmup + 1000 single-frame real-time 50 Hz calls
    for _ in range(50):
        sess.run(None, {"obs_65d": inp})
    lat_ms = []
    for _ in range(1000):
        t0 = time.perf_counter()
        sess.run(None, {"obs_65d": inp})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat_ms)
    return {
        "onnx_size_kb": round(os.path.getsize(out_onnx_path) / 1024.0, 1),
        "max_abs_err": max_abs_err,
        "cpu_1t_mean_ms": float(arr.mean()),
        "cpu_1t_p99_ms": float(np.percentile(arr, 99)),
        "budget_pct_of_20ms": float(arr.mean() / 20.0 * 100.0),
    }


@torch.no_grad()
def render_video_and_storyboard(
    policy: PolicyWrapper,
    task: str,
    out_prefix: str,
    title: str,
    device: str = "cuda:0",
    steps: int = 200,
    fixed_twist: tuple[float, float, float] | None = (0.30, 0.0, 0.0),
    head_sweep: bool = False,
    push_vel: float = 0.0,
) -> None:
    """Render close-up 640x480 EGL 3D MP4, GIF, and 6-frame labeled gait storyboard PNG."""
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    env = MicroDuckVecEnv(
        task=task,
        num_envs=1,
        device=device,
        seed=7,
        play=True,
        render_mode="rgb_array",
        stationary_final_stage=(task == "rough"),
        disable_pushes=True,
        camera_distance=0.68,
    )
    ao, _ = env.reset(seed=7)
    frames = []
    for s in range(steps):
        if fixed_twist is not None:
            if head_sweep:
                hy = 1.8 * math.sin(2.0 * math.pi * (s / 160.0))
                set_fixed_commands(env, *fixed_twist, head_cmd=(0.0, 0.0, hy, 0.0))
            else:
                set_fixed_commands(env, *fixed_twist)
        if push_vel > 0.0 and s == 80:
            robot = env.env.scene["robot"]
            vel = robot.data.root_link_vel_w.clone()
            vel[0, 1] += push_vel
            robot.write_root_link_velocity_to_sim(vel)
        act = policy.act(ao, s)
        ao, _, _, _, _, _ = env.step(act)
        fr = env.render()
        if fr is not None:
            arr = np.asarray(fr)
            if arr.ndim == 4:
                arr = arr[0]
            frames.append(arr.astype(np.uint8))
    env.close()

    if not frames:
        print(f"[WARN] No frames rendered for {out_prefix}")
        return

    # Save MP4 (50 fps -> 25 fps stride 2 for smooth crisp playback)
    imageio.mimsave(f"{out_prefix}.mp4", frames, fps=50, quality=8)
    imageio.mimsave(f"{out_prefix}.gif", frames[::3], fps=16, loop=0)

    # Save 6-panel (2x3) labeled storyboard with crisp TrueType fonts
    idxs = np.linspace(5, len(frames) - 1, 6, dtype=int)
    h, w, _ = frames[0].shape
    pad = 12
    header_h = 52
    canvas = Image.new("RGB", (3 * w + 4 * pad, 2 * h + 3 * pad + header_h), (248, 249, 252))
    draw = ImageDraw.Draw(canvas)
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    fp = next((p for p in font_paths if os.path.exists(p)), None)
    f_hdr = ImageFont.truetype(fp, 24) if fp else ImageFont.load_default()
    f_lbl = ImageFont.truetype(fp, 19) if fp else ImageFont.load_default()
    draw.text((pad + 8, 12), f"{title}  (50 Hz MuJoCo Warp EGL 3D Render)", fill=(20, 28, 40), font=f_hdr)

    for k, fi in enumerate(idxs):
        r, c = divmod(k, 3)
        im = Image.fromarray(frames[fi])
        d2 = ImageDraw.Draw(im)
        t_sec = fi * 0.02
        label = f"t = {t_sec:.2f} s"
        if push_vel > 0.0 and fi >= 80:
            label += f" (post {push_vel:.2f}m/s push)"
        box_w = 340 if (push_vel > 0.0 and fi >= 80) else 150
        d2.rectangle([8, 8, 8 + box_w, 42], fill=(15, 23, 42))
        d2.text((16, 13), label, fill=(255, 255, 255), font=f_lbl)
        canvas.paste(im, (pad + c * (w + pad), header_h + pad + r * (h + pad)))

    canvas.save(f"{out_prefix}_storyboard.png")
    print(f"[RENDER] Saved {out_prefix}.mp4 / .gif / _storyboard.png", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default=os.path.join(ROOT, "results"))
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-envs", type=int, default=64)
    p.add_argument("--skip-render", action="store_true")
    args = p.parse_args()

    out_eval = os.path.join(args.results_dir, "eval")
    os.makedirs(out_eval, exist_ok=True)

    # Discover trained models
    run_specs = [
        ("md_ppo_asym_s42", "final_model.pt"),
        ("md_ppo_asym_s43", "final_model.pt"),
        ("md_ppo_asym_s44", "final_model.pt"),
        ("md_ppo_mirror", "final_model.pt"),
        ("md_ppo_sym_critic", "final_model.pt"),
        ("md_ppo_fixed_lr", "final_model.pt"),
        ("md_ppo_td0", "final_model.pt"),
        ("md_ppo_nstep", "final_model.pt"),
        ("md_ppo_gamma90", "final_model.pt"),
        ("md_ppo_no_ent", "final_model.pt"),
        ("md_ppo_no_airtime", "final_model.pt"),
        ("md_ppo_no_actrate", "final_model.pt"),
        ("md_reinforce", "final_model.pt"),
        ("md_a2c", "final_model.pt"),
        ("md_ppo_noclip_5ep", "final_model.pt"),
        ("md_awac_o2o", "offline_only_model.pt"),
        ("md_awac_o2o", "final_model.pt"),
        ("md_c51_sac_scratch", "final_model.pt"),
    ]

    policies: list[PolicyWrapper] = make_classical_policies(args.device)
    for rname, ckpt_f in run_specs:
        rdir = os.path.join(args.results_dir, rname)
        label = f"{rname}_offline_only" if ckpt_f == "offline_only_model.pt" else rname
        pol = load_policy_from_dir(label, rdir, args.device, ckpt_file=ckpt_f)
        if pol is not None:
            policies.append(pol)

    print(f"[EVAL] Loaded {len(policies)} policies: {[p.name for p in policies]}", flush=True)
    summary: Dict[str, Dict[str, Any]] = {pol.name: {} for pol in policies}
    traces: Dict[str, np.ndarray] = {}

    # === 1. Flat Stationary Standard Eval (Axes 1-4) ===
    flat_env = MicroDuckVecEnv(
        task="flat", num_envs=args.eval_envs, device=args.device, seed=2026,
        stationary_final_stage=True, disable_pushes=True,
    )
    for pol in policies:
        # Axis 1a: Randomized omnidirectional tracking
        m_omni, _ = run_eval_rollout(flat_env, pol, steps=300)
        # Axis 1b: Forward walk biomechanics (vx=0.25) + record trace for key models
        keep_trace = pol.name in {
            "md_ppo_asym_s42", "md_ppo_mirror", "md_ppo_no_airtime", "md_ppo_no_actrate", "classical_openloop_gait"
        }
        m_walk, tr = run_eval_rollout(flat_env, pol, steps=250, fixed_twist=(0.25, 0.0, 0.0), record_trace=keep_trace)
        if tr is not None:
            for k, v in tr.items():
                traces[f"{pol.name}_walk_{k}"] = v
        # Axis 1c: Zero-command standing still
        m_stand, _ = run_eval_rollout(flat_env, pol, steps=200, fixed_twist=(0.0, 0.0, 0.0))
        # Axis 1d: Turn-in-place
        m_turn, _ = run_eval_rollout(flat_env, pol, steps=200, fixed_twist=(0.0, 0.0, 0.8))
        # Axis 2: Walking + ±120 deg Head Decoupling
        m_head, tr_h = run_eval_rollout(
            flat_env, pol, steps=250, fixed_twist=(0.25, 0.0, 0.0), head_sweep=True,
            record_trace=(pol.name == "md_ppo_asym_s42"),
        )
        if tr_h is not None:
            for k, v in tr_h.items():
                traces[f"{pol.name}_head_{k}"] = v
        # Axis 4: Impulse Push Recovery (0.20 / 0.35 / 0.50 m/s)
        push_res = {}
        for pv in (0.20, 0.35, 0.50):
            mp, _ = run_eval_rollout(flat_env, pol, steps=250, fixed_twist=(0.25, 0.0, 0.0), push_vel=pv, push_step=80)
            push_res[f"push_{pv:.2f}_surv"] = mp["survive_rate"]

        summary[pol.name].update({
            "flat_omni": m_omni,
            "flat_walk": m_walk,
            "flat_stand": m_stand,
            "flat_turn": m_turn,
            "flat_head_decouple": m_head,
            "push_recovery": push_res,
        })
        print(
            f"[EVAL FLAT] {pol.name:26s} | surv={m_omni['survive_rate']:.2f} | "
            f"vx_rmse={m_walk['vx_rmse']:.3f} | stand_surv={m_stand['survive_rate']:.2f} | "
            f"head_deg={m_head['head_mae_deg']:.1f} | da={m_walk['action_rms_da']:.3f} | "
            f"clr={m_walk['peak_clearance_mm']:.1f}mm | SI={m_walk['symmetry_si_pct']:.1f}% | "
            f"push0.35={push_res['push_0.35_surv']:.2f}",
            flush=True,
        )
    flat_env.close()

    # === 2. Axis 5: Rough Terrain Generalization ===
    rough_env = MicroDuckVecEnv(
        task="rough", num_envs=args.eval_envs, device=args.device, seed=2026,
        stationary_final_stage=True, disable_pushes=True,
    )
    for pol in policies:
        mr, _ = run_eval_rollout(rough_env, pol, steps=300)
        summary[pol.name]["rough_eval"] = mr
        print(f"[EVAL ROUGH] {pol.name:26s} | surv={mr['survive_rate']:.2f} | rew={mr['mean_step_rew']:.4f} | vx_rmse={mr['vx_rmse']:.3f}", flush=True)
    rough_env.close()

    # === 3. Axis 6: Backlash (±1 deg) & Friction Stress (0.5x / 1.5x) ===
    key_names = {
        "classical_home_pd", "classical_openloop_gait", "md_ppo_asym_s42", "md_ppo_mirror",
        "md_ppo_sym_critic", "md_awac_o2o", "md_c51_sac_scratch",
    }
    key_pols = [p for p in policies if p.name in key_names]

    bl_env = MicroDuckVecEnv(
        task="backlash", num_envs=args.eval_envs, device=args.device, seed=2026,
        stationary_final_stage=True, disable_pushes=True,
    )
    for pol in key_pols:
        mbl, _ = run_eval_rollout(bl_env, pol, steps=300)
        summary[pol.name]["backlash_eval"] = mbl
        print(f"[EVAL BACKLASH] {pol.name:26s} | surv={mbl['survive_rate']:.2f} | vx_rmse={mbl['vx_rmse']:.3f}", flush=True)
    bl_env.close()

    for fscale in (0.5, 1.5):
        fenv = MicroDuckVecEnv(
            task="flat", num_envs=args.eval_envs, device=args.device, seed=2026,
            stationary_final_stage=True, disable_pushes=True, friction_scale=fscale,
        )
        for pol in key_pols:
            mf, _ = run_eval_rollout(fenv, pol, steps=250, fixed_twist=(0.25, 0.0, 0.0))
            summary[pol.name][f"friction_{fscale:.1f}x"] = mf
        fenv.close()

    # === 4. ONNX 50 Hz Deployment Benchmark (Ch 7.2 p.25) ===
    onnx_results = {}
    for pol in policies:
        if pol.name == "md_ppo_asym_s42" and pol.export_mod is not None:
            onnx_path = os.path.join(out_eval, "microduck_ppo_actor_65d.onnx")
            onnx_results = benchmark_onnx_50hz(pol.export_mod, onnx_path)
            print(f"[ONNX 50Hz] {onnx_results}", flush=True)
            break

    with open(os.path.join(out_eval, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"policies": summary, "onnx_50hz": onnx_results}, f, indent=2, ensure_ascii=False)
    if traces:
        np.savez_compressed(os.path.join(out_eval, "gait_traces.npz"), **traces)

    # === 5. Close-Up 640x480 EGL 3D Videos & Storyboards ===
    if not args.skip_render:
        pol_map = {p.name: p for p in policies}
        render_dir = os.path.join(args.results_dir, "renders")
        render_jobs = [
            ("md_ppo_asym_s42", "flat", "flagship_walk_head", "Asymmetric PPO: Walking + ±103° Head Tracking", (0.30, 0.0, 0.0), True, 0.0),
            ("md_ppo_asym_s42", "flat", "flagship_push_recovery", "Asymmetric PPO: 0.35 m/s Lateral Push Recovery", (0.25, 0.0, 0.0), False, 0.35),
            ("md_ppo_no_airtime", "flat", "pathology_no_airtime", "Ablation (No Air-Time): Foot-Dragging Shuffle", (0.30, 0.0, 0.0), False, 0.0),
            ("md_ppo_no_actrate", "flat", "pathology_no_actrate", "Ablation (No Action-Rate): High-Freq Servo Jitter", (0.30, 0.0, 0.0), False, 0.0),
            ("md_ppo_asym_s42", "rough", "rough_ppo_zeroshot", "Rough Terrain: Flat PPO Zero-Shot", (0.25, 0.0, 0.0), False, 0.0),
            ("md_awac_o2o", "rough", "rough_awac_adapted", "Rough Terrain: C51-AWAC Offline-to-Online", (0.25, 0.0, 0.0), False, 0.0),
        ]
        for pname, task, fname, title, twist, hsweep, pv in render_jobs:
            if pname in pol_map:
                render_video_and_storyboard(
                    pol_map[pname], task, os.path.join(render_dir, fname), title,
                    device=args.device, steps=200, fixed_twist=twist, head_sweep=hsweep, push_vel=pv,
                )

    print(f"[EVAL DONE] Saved summary & renders -> {out_eval}", flush=True)


if __name__ == "__main__":
    main()
