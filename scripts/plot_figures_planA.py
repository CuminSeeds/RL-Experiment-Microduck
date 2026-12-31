"""Generate 7 plain matplotlib figures matching the user's HW3 visual style.

Clean white background, 4-sided thin black frame, no grid clutter, native default
color cycle (C0/C1/C2/C3), SimSun + DejaVu Serif typography, crisp compact layout.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# Match HW3 plain Python matplotlib style: clean serif/SimSun, boxed axes, no grid
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimSun", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["mathtext.default"] = "rm"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["lines.linewidth"] = 1.3
plt.rcParams["savefig.dpi"] = 220

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RDIR = os.path.join(ROOT, "results")
FDIR = os.path.join(RDIR, "figures_planA")


def load_csv(rel_dir: str) -> pd.DataFrame | None:
    p = os.path.join(RDIR, rel_dir, "metrics.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    return df if len(df) > 0 else None


def smooth(y: np.ndarray, window: int = 15) -> np.ndarray:
    s = pd.Series(y).interpolate(limit_direction="both")
    return s.rolling(window=max(1, window), min_periods=1).mean().to_numpy()


def add_stage_lines(ax: plt.Axes, max_x: float = 3000) -> None:
    for x in (600, 1500, 2000):
        if x <= max_x:
            ax.axvline(x, color="gray", linestyle="--", linewidth=0.7, alpha=0.55)


def set_log_y(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda y, _: f"$10^{{{int(round(np.log10(y)))}}}$"
            if y > 0 and abs(np.log10(y) - round(np.log10(y))) < 1e-6
            else ""
        )
    )


def style_ax(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=8.5, direction="out", length=3, width=0.7)


def fig1_pg_progression() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5))
    runs = [
        ("md_reinforce", "REINFORCE（无Critic）", "C0"),
        ("md_a2c", "A2C（单轮更新）", "C1"),
        ("md_ppo_noclip_5ep", "5轮无裁剪策略梯度", "C2"),
        ("md_ppo_asym_s42", "PPO裁剪（ε=0.2）", "C3"),
    ]
    for rname, label, col in runs:
        df = load_csv(rname)
        if df is None:
            continue
        x = df["total_steps"].to_numpy() / 1e6
        if "ep_rew_mean" in df:
            axes[0].plot(x, smooth(df["ep_rew_mean"].to_numpy(), 11), color=col, label=label)
        if "ep_len_mean" in df:
            axes[1].plot(x, smooth(df["ep_len_mean"].to_numpy(), 11), color=col, label=label)
        if "approx_kl" in df:
            kl = np.clip(df["approx_kl"].to_numpy(), 1e-5, 1e2)
            axes[2].plot(x, smooth(kl, 7), color=col, label=label)

    axes[0].set_title("(a) 平均回合回报", fontsize=9.5)
    axes[0].set_xlabel("交互步数（百万步）", fontsize=8.8)
    axes[0].set_ylabel("平均回合回报", fontsize=8.8)
    axes[0].legend(fontsize=7.5, frameon=True)

    axes[1].set_title("(b) 平均回合步长", fontsize=9.5)
    axes[1].set_xlabel("交互步数（百万步）", fontsize=8.8)
    axes[1].set_ylabel("回合步数（上限1000）", fontsize=8.8)
    axes[1].legend(fontsize=7.5, frameon=True)

    axes[2].set_title("(c) 策略更新KL散度", fontsize=9.5)
    axes[2].set_xlabel("交互步数（百万步）", fontsize=8.8)
    axes[2].set_ylabel("近似KL散度（对数）", fontsize=8.8)
    set_log_y(axes[2])
    axes[2].axhline(0.01, color="k", linestyle="--", linewidth=0.9, label="目标KL=0.01")
    axes[2].legend(fontsize=7.5, frameon=True)

    for ax in axes:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig1_pg_progression.png"))
    plt.close(fig)


def fig2_ppo_training() -> None:
    dfs = [load_csv(f"md_ppo_asym_s{s}") for s in (42, 43, 44)]
    dfs = [d for d in dfs if d is not None]
    min_len = min(len(d) for d in dfs)
    x = dfs[0]["iter"].to_numpy()[:min_len]

    def agg(col: str, w: int = 15):
        arr = np.stack([smooth(d[col].to_numpy()[:min_len], w) for d in dfs if col in d], axis=0)
        return arr.mean(axis=0), arr.std(axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4))

    m, s = agg("ep_rew_mean")
    axes[0, 0].plot(x, m, label="3组随机种子均值")
    axes[0, 0].fill_between(x, m - s, m + s, alpha=0.2, label="均值±标准差")
    add_stage_lines(axes[0, 0], x[-1])
    axes[0, 0].set_title("(a) 回合回报变化", fontsize=9.5)
    axes[0, 0].set_xlabel("迭代轮数", fontsize=8.8)
    axes[0, 0].set_ylabel("平均回合回报", fontsize=8.8)
    axes[0, 0].legend(fontsize=7.8)

    m1, s1 = agg("Metrics_twist_error_vel_xy")
    m2, s2 = agg("Metrics_twist_error_vel_yaw")
    axes[0, 1].plot(x, m1, label="平面线速度误差(m/s)")
    axes[0, 1].fill_between(x, m1 - s1, m1 + s1, alpha=0.2)
    axes[0, 1].plot(x, m2, label="转向角速度误差(rad/s)")
    axes[0, 1].fill_between(x, m2 - s2, m2 + s2, alpha=0.2)
    add_stage_lines(axes[0, 1], x[-1])
    axes[0, 1].set_title("(b) 速度跟踪误差变化", fontsize=9.5)
    axes[0, 1].set_xlabel("迭代轮数", fontsize=8.8)
    axes[0, 1].set_ylabel("跟踪误差", fontsize=8.8)
    axes[0, 1].legend(fontsize=7.8)

    m_kl, _ = agg("approx_kl", 11)
    m_lr, _ = agg("lr", 11)
    ax_kl = axes[1, 0]
    ax_lr = ax_kl.twinx()
    l1 = ax_kl.plot(x, m_kl, color="C3", label="近似KL散度")
    ax_kl.axhline(0.01, color="C3", linestyle=":", linewidth=0.9)
    l2 = ax_lr.plot(x, m_lr, color="C2", label="自适应学习率")
    set_log_y(ax_lr)
    ax_kl.set_title("(c) KL散度与自适应学习率", fontsize=9.5)
    ax_kl.set_xlabel("迭代轮数", fontsize=8.8)
    ax_kl.set_ylabel("近似KL散度", fontsize=8.8)
    ax_lr.set_ylabel("学习率（对数）", fontsize=8.8)
    style_ax(ax_lr)
    lines = l1 + l2
    ax_kl.legend(lines, [l.get_label() for l in lines], fontsize=7.8, loc="upper right")

    m_std, _ = agg("action_std_mean", 11)
    m_ev, _ = agg("explained_variance", 15)
    axes[1, 1].plot(x, m_std, label="策略动作平均标准差")
    axes[1, 1].plot(x, np.clip(m_ev, -0.2, 1.05), label="Critic价值解释方差")
    add_stage_lines(axes[1, 1], x[-1])
    axes[1, 1].set_title("(d) 动作探索幅度与价值拟合", fontsize=9.5)
    axes[1, 1].set_xlabel("迭代轮数", fontsize=8.8)
    axes[1, 1].set_ylabel("数值", fontsize=8.8)
    axes[1, 1].legend(fontsize=7.8)

    for ax in axes.flat:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig2_ppo_training.png"))
    plt.close(fig)


def fig3_param_compare() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8))

    td_runs = [
        ("md_ppo_td0", "单步TD(0)（λ=0.0）"),
        ("md_ppo_asym_s42", "GAE / TD(λ)（λ = 0.95）"),
        ("md_ppo_nstep", "24步多步TD（λ=1.0）"),
    ]
    for rn, lbl in td_runs:
        df = load_csv(rn)
        if df is not None:
            sub = df[df["iter"] <= 1800]
            axes[0].plot(sub["iter"], smooth(sub["ep_rew_mean"].to_numpy(), 15), label=lbl)
    add_stage_lines(axes[0], 1800)
    axes[0].set_title("(a) 不同回报估计方式对比", fontsize=9.5)
    axes[0].set_xlabel("迭代轮数", fontsize=8.8)
    axes[0].set_ylabel("平均回合回报", fontsize=8.8)
    axes[0].legend(fontsize=7.8)

    mod_runs = [
        ("md_ppo_asym_s42", "基准PPO"),
        ("md_ppo_mirror", "+左右对称约束"),
        ("md_ppo_sym_critic", "去掉辅助观测（65维Critic）"),
        ("md_ppo_fixed_lr", "固定学习率（1e-3）"),
        ("md_ppo_gamma90", "短视野折扣（γ=0.90）"),
        ("md_ppo_no_ent", "无探索熵正则（ent=0）"),
    ]
    for rn, lbl in mod_runs:
        df = load_csv(rn)
        if df is not None:
            sub = df[df["iter"] <= 1800]
            axes[1].plot(sub["iter"], smooth(sub["ep_rew_mean"].to_numpy(), 15), label=lbl)
    add_stage_lines(axes[1], 1800)
    axes[1].set_title("(b) 关键参数与模块对比", fontsize=9.5)
    axes[1].set_xlabel("迭代轮数", fontsize=8.8)
    axes[1].set_ylabel("平均回合回报", fontsize=8.8)
    axes[1].legend(fontsize=7.5, loc="lower right")

    for ax in axes:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig3_param_compare.png"))
    plt.close(fig)


def fig4_reward_compare() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5))
    runs = [
        ("md_ppo_asym_s42", "完整奖励（基准PPO）"),
        ("md_ppo_no_airtime", "去掉抬脚腾空奖励"),
        ("md_ppo_no_actrate", "去掉动作平滑惩罚"),
    ]
    for rn, lbl in runs:
        df = load_csv(rn)
        if df is None:
            continue
        sub = df[df["iter"] <= 1800]
        x = sub["iter"].to_numpy()
        axes[0].plot(x, smooth(sub["Metrics_peak_height_mean"].to_numpy() * 1000.0, 15), label=lbl)
        axes[1].plot(x, smooth(sub["Episode_Metrics_mean_action_acc"].to_numpy(), 15), label=lbl)
        axes[2].plot(x, smooth(sub["Metrics_twist_error_vel_xy"].to_numpy(), 15), label=lbl)

    axes[0].set_title("(a) 平均最高抬脚高度", fontsize=9.5)
    axes[0].set_xlabel("迭代轮数", fontsize=8.8)
    axes[0].set_ylabel("抬脚高度(mm)", fontsize=8.8)
    axes[0].legend(fontsize=7.5)

    axes[1].set_title("(b) 动作变化剧烈程度", fontsize=9.5)
    axes[1].set_xlabel("迭代轮数", fontsize=8.8)
    axes[1].set_ylabel("平均动作二阶变化量", fontsize=8.8)
    axes[1].legend(fontsize=7.5)

    axes[2].set_title("(c) 线速度跟踪误差", fontsize=9.5)
    axes[2].set_xlabel("迭代轮数", fontsize=8.8)
    axes[2].set_ylabel("平面速度误差(m/s)", fontsize=8.8)
    axes[2].legend(fontsize=7.5)

    for ax in axes:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig4_reward_compare.png"))
    plt.close(fig)


def fig5_offpolicy_debug() -> None:
    v1_sc = load_csv(os.path.join("debug_v1_entropy_mismatch", "debug_scalar_q"))
    v1_c51 = load_csv(os.path.join("debug_v1_entropy_mismatch", "debug_c51_q"))
    v2_c51 = load_csv(os.path.join("debug_v2_neg_entropy", "debug_c51_q"))
    v3_sc = load_csv("debug_scalar_q")
    v3_c51 = load_csv("debug_c51_q")

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5))

    for df, lbl in (
        (v1_sc, "第1轮单值Q（熵过大）"),
        (v1_c51, "第1轮分布Q（熵过大）"),
        (v2_c51, "第2轮分布Q（负熵致摔）"),
        (v3_sc, "第3轮单值Q（修复后）"),
        (v3_c51, "第3轮分布Q（修复后）"),
    ):
        if df is not None and "q1_mean" in df:
            axes[0].plot(df["online_steps"].to_numpy() / 1e6, smooth(df["q1_mean"].to_numpy(), 5), label=lbl)
    axes[0].set_title("(a) 三轮调试中的预测Q值", fontsize=9.5)
    axes[0].set_xlabel("在线交互步数（百万步）", fontsize=8.8)
    axes[0].set_ylabel("平均Q1估计值", fontsize=8.8)
    axes[0].legend(fontsize=7.0)

    for df, lbl in (
        (v1_sc, "第1轮单值回归Critic"),
        (v1_c51, "第1轮分段分布Critic(C51)"),
        (v3_sc, "第3轮单值回归Critic"),
        (v3_c51, "第3轮分段分布Critic(C51)"),
    ):
        if df is not None and "critic_grad_norm" in df:
            gn = np.clip(df["critic_grad_norm"].to_numpy(), 1e-3, 1e3)
            axes[1].plot(df["online_steps"].to_numpy() / 1e6, smooth(gn, 5), label=lbl)
    axes[1].set_title("(b) Critic梯度范数对比", fontsize=9.5)
    axes[1].set_xlabel("在线交互步数（百万步）", fontsize=8.8)
    axes[1].set_ylabel("梯度范数（对数）", fontsize=8.8)
    set_log_y(axes[1])
    axes[1].legend(fontsize=7.2)

    for df, lbl in (
        (v1_c51, "第1轮分布Q（原地抖动）"),
        (v2_c51, "第2轮分布Q（12步摔倒）"),
        (v3_sc, "第3轮单值Q（修复后）"),
        (v3_c51, "第3轮分布Q（修复后）"),
    ):
        if df is not None and "eval_step_rew" in df:
            ev_df = df.dropna(subset=["eval_step_rew"])
            if len(ev_df) > 0:
                axes[2].plot(ev_df["online_steps"].to_numpy() / 1e6, ev_df["eval_step_rew"].to_numpy(), "o-", markersize=3.8, label=lbl)
    axes[2].set_title("(c) 崎岖地形测试步回报", fontsize=9.5)
    axes[2].set_xlabel("在线交互步数（百万步）", fontsize=8.8)
    axes[2].set_ylabel("平均单步测试回报", fontsize=8.8)
    axes[2].legend(fontsize=7.2)

    for ax in axes:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig5_offpolicy_debug.png"))
    plt.close(fig)


def fig6_offline_to_online(eval_data: dict) -> None:
    df_awac = load_csv("md_awac_o2o")
    df_sac = load_csv("md_c51_sac_scratch")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8))

    zs = eval_data["policies"]["md_ppo_asym_s42"]["rough_eval"]["mean_step_rew"]
    axes[0].axhline(zs, color="gray", linestyle=":", label=f"平地PPO直接迁移（{zs:.3f}）")

    off = df_awac[df_awac["phase"] == "offline"].dropna(subset=["eval_step_rew"])
    on = df_awac[df_awac["phase"] == "online"].dropna(subset=["eval_step_rew"])
    off_last = float(off["eval_step_rew"].iloc[-1])
    axes[0].plot([0.0], [off_last], "o", markersize=6, label=f"仅离线预训练AWAC（{off_last:.3f}）")
    xs = np.concatenate([[0.0], on["online_steps"].to_numpy() / 1e6])
    ys = np.concatenate([[off_last], on["eval_step_rew"].to_numpy()])
    axes[0].plot(xs, ys, "o-", markersize=3.5, label="AWAC离线预训练+在线微调")

    on_s = df_sac.dropna(subset=["eval_step_rew"])
    axes[0].plot(on_s["online_steps"].to_numpy() / 1e6, on_s["eval_step_rew"].to_numpy(), "s--", markersize=3.5, label="SAC从零在线训练")

    axes[0].set_title("(a) 崎岖地形：离线转在线vs从零训练", fontsize=9.5)
    axes[0].set_xlabel("崎岖地形在线交互步数（百万步）", fontsize=8.8)
    axes[0].set_ylabel("平均单步测试回报", fontsize=8.8)
    axes[0].legend(fontsize=7.6)

    ev_all = df_awac.dropna(subset=["eval_q0_pred", "eval_mc_ret_boot"]).reset_index(drop=True)
    idx = np.arange(len(ev_all))
    n_off_pts = int((ev_all["phase"] == "offline").sum())
    axes[1].plot(idx, ev_all["eval_q0_pred"], "o-", markersize=3.5, label="Critic预测值Q(s0, a0)")
    axes[1].plot(idx, ev_all["eval_mc_ret_boot"], "s-", markersize=3.5, label="实测折扣回报G0")
    axes[1].axvline(n_off_pts - 0.5, color="k", linestyle="--", linewidth=0.9, label="离线转在线切换点")
    axes[1].set_title("(b) AWAC预测Q值与实测回报对比", fontsize=9.5)
    axes[1].set_xlabel("测试评估序号", fontsize=8.8)
    axes[1].set_ylabel("折扣回报/Q值", fontsize=8.8)
    axes[1].legend(fontsize=7.6)

    for ax in axes:
        style_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig6_offline_to_online.png"))
    plt.close(fig)


def fig7_gait_and_robustness(eval_data: dict) -> None:
    tr = np.load(os.path.join(RDIR, "eval", "gait_traces.npz"))
    pols = eval_data["policies"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6))

    for ax, prefix, title in (
        (axes[0, 0], "md_ppo_asym_s42_walk", "(a) 基准PPO正常行走左右脚高度"),
        (axes[0, 1], "md_ppo_no_airtime_walk", "(b) 去掉抬脚奖励后的拖脚滑步"),
    ):
        t = tr[f"{prefix}_t"]
        h = tr[f"{prefix}_height_mm"]
        c = tr[f"{prefix}_contact"]
        mask = t <= 3.5
        ax.plot(t[mask], h[mask, 0], label="左脚高度(mm)")
        ax.plot(t[mask], h[mask, 1], linestyle="--", label="右脚高度(mm)")
        ax.fill_between(t[mask], 0, c[mask, 0] * 3.0, alpha=0.16, label="左脚触地")
        ax.fill_between(t[mask], 0, c[mask, 1] * 3.0, alpha=0.16, label="右脚触地")
        ax.axhline(20.0, color="gray", linestyle=":", linewidth=0.9, label="目标高度(20mm)")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("时间(s)", fontsize=8.8)
        ax.set_ylabel("足底离地高度(mm)", fontsize=8.8)
        ax.set_ylim(-1.0, 21.5)
        ax.legend(fontsize=7.2, ncol=2)

    ax = axes[1, 0]
    t = tr["md_ppo_asym_s42_head_t"]
    l1 = ax.plot(t, np.degrees(tr["md_ppo_asym_s42_head_cmd_head_yaw"]), "k--", label="目标转头角度(°)")
    l2 = ax.plot(t, np.degrees(tr["md_ppo_asym_s42_head_head_yaw"]), color="C2", label="实际转头角度(°)")
    ax2 = ax.twinx()
    l3 = ax2.plot(t, tr["md_ppo_asym_s42_head_vx"], color="C0", alpha=0.75, label="前进速度vx (m/s)")
    ax2.axhline(0.25, color="C0", linestyle=":", linewidth=0.9)
    ax.set_title("(c) 行走中±120°转头跟踪与前进速度", fontsize=9.5)
    ax.set_xlabel("时间(s)", fontsize=8.8)
    ax.set_ylabel("头部偏航角(°)", fontsize=8.8)
    ax2.set_ylabel("前进速度(m/s)", fontsize=8.8)
    style_ax(ax2)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.2, loc="lower left")

    ax_b = axes[1, 1]
    order = [
        ("classical_home_pd", "静止PD\n(无RL)"),
        ("classical_openloop_gait", "开环步态\n(无RL)"),
        ("md_ppo_asym_s42", "基准PPO"),
        ("md_ppo_mirror", "对称PPO"),
        ("md_awac_o2o", "AWAC\n离线转在线"),
        ("md_c51_sac_scratch", "SAC\n从零训练"),
    ]
    metrics = [
        ("平地全向", lambda d: d.get("flat_omni", {}).get("survive_rate", 0.0) * 100.0),
        ("侧推0.35m/s", lambda d: d.get("push_recovery", {}).get("push_0.35_surv", 0.0) * 100.0),
        ("崎岖地形", lambda d: d.get("rough_eval", {}).get("survive_rate", 0.0) * 100.0),
        ("±1°齿隙", lambda d: d.get("backlash_eval", {}).get("survive_rate", 0.0) * 100.0),
    ]
    x = np.arange(len(order))
    width = 0.19
    for i, (mname, fn) in enumerate(metrics):
        vals = [fn(pols[k]) for k, _ in order]
        ax_b.bar(x + (i - 1.5) * width, vals, width, label=mname)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax_b.set_ylabel("测试存活率(%)", fontsize=8.8)
    ax_b.set_ylim(0, 118)
    ax_b.set_title("(d) 多场景抗干扰测试存活率对比", fontsize=9.5)
    ax_b.legend(ncol=4, fontsize=7.2, loc="upper center")

    for a in axes.flat:
        style_ax(a)

    fig.tight_layout()
    fig.savefig(os.path.join(FDIR, "fig7_gait_and_robustness.png"))
    plt.close(fig)


def main() -> None:
    os.makedirs(FDIR, exist_ok=True)
    with open(os.path.join(RDIR, "eval", "eval_summary.json"), encoding="utf-8") as f:
        eval_data = json.load(f)

    fig1_pg_progression()
    fig2_ppo_training()
    fig3_param_compare()
    fig4_reward_compare()
    fig5_offpolicy_debug()
    fig6_offline_to_online(eval_data)
    fig7_gait_and_robustness(eval_data)
    print("[HW3-STYLE FIGURES READY]", sorted(os.listdir(FDIR)))


if __name__ == "__main__":
    main()
