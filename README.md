# RL-Experiment-Microduck

基于纯 PyTorch 手写强化学习算法完成的 **MicroDuck 15 自由度双足机器人** 运动与姿态控制实验代码库。物理仿真模型与地形环境复用开源项目 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)（`mjlab` + `MuJoCo Warp`），未调用其现成 RL 算法库（如 `rsl_rl`），所有强化学习算法、观测归一化、缓冲池、评测与绘图代码均基于 PyTorch 独立实现。

![MicroDuck 仿真外观](results/figures_planA/fig0_microduck_intro.png)

## 目录结构

```text
├── algos/                     # 纯 PyTorch 强化学习算法核心实现
│   ├── networks.py            # 高斯策略、Tanh 高斯策略与价值网络
│   ├── reinforce_a2c.py       # 完整回合 REINFORCE 与单轮 A2C
│   ├── ppo.py                 # 非对称 PPO-Clip、KL 自适应学习率与左右对称正则
│   ├── c51_critic.py          # 分段概率分布双 Q 网络（C51，101 区间）
│   ├── sac.py                 # Off-policy 连续动作 C51-SAC
│   └── awac.py                # 离线转在线优势加权 C51-AWAC
├── common/                    # 通用基础设施
│   ├── normalizer.py          # GPU 批量在线均值方差归一化
│   ├── rollout_buffer.py      # 并行轨迹缓冲与超时自举 GAE
│   ├── replay_buffer.py       # Off-policy 非对称经验回放池
│   ├── symmetry.py            # MicroDuck 65 维观测与 15 维动作左右镜像变换
│   └── logger.py              # CSV / JSONL 训练日志记录器
├── envs/
│   └── microduck_wrapper.py   # mjlab 统一封装（65D Actor / 80D Critic 观测与分项奖励）
├── scripts/
│   ├── train_onpolicy.py      # REINFORCE / A2C / 无裁剪 PG / PPO 及各项消融训练入口
│   ├── train_offpolicy.py     # C51-SAC / C51-AWAC 离策略与离线转在线训练入口
│   ├── collect_offline_dataset.py # 平地混合离线轨迹采集脚本（500k 转移）
│   ├── eval_and_render.py     # 多场景定量评测、ONNX 50Hz 延迟测试与 3D 离屏渲染
│   ├── plot_figures_planA.py  # 实验曲线绘图脚本（Python matplotlib 默认样式）
│   ├── probe_env.py           # GPU 物理环境与渲染自检探针
│   ├── run_pilot.sh           # 短程联调脚本
│   └── run_all_experiments.sh # 完整实验队列执行脚本
├── tests/
│   └── test_core_modules.py   # 核心算法与缓冲模块 CPU 单元测试
└── results/
    ├── eval/eval_summary.json # 多场景定量评测汇总结果
    ├── figures_planA/         # 训练、消融、三轮调试与步态分析图表
    └── renders/               # 3D 仿真动作连续帧故事板
```

## 环境准备

1. 安装 Python 3.12、支持 CUDA 的 PyTorch，以及开源物理仿真后端 `microduck_rl` 与 `mjlab`：
   ```bash
   git clone https://github.com/pollen-robotics/microduck_rl.git vendor/md_env
   cd vendor/md_env && uv sync
   ```
2. 运行核心模块 CPU 单元测试（无需 GPU）：
   ```bash
   python tests/test_core_modules.py
   ```

## 运行示例

```bash
# 1. 训练基准 PPO（65D Actor + 80D 仿真辅助 Critic，3000 轮）
python scripts/train_onpolicy.py --algo ppo --run-name md_ppo_asym_s42 --num-envs 2048 --max-iters 3000 --seed 42

# 2. 训练加左右对称约束的 PPO
python scripts/train_onpolicy.py --algo ppo --run-name md_ppo_mirror --num-envs 2048 --max-iters 3000 --mirror-loss-coef 0.5 --seed 42

# 3. On-policy 演进对照（REINFORCE / A2C / 5 轮无裁剪 PG）
python scripts/train_onpolicy.py --algo reinforce --run-name md_reinforce --num-envs 2048
python scripts/train_onpolicy.py --algo a2c --run-name md_a2c --num-envs 2048 --max-iters 1800
python scripts/train_onpolicy.py --algo ppo --run-name md_ppo_noclip_5ep --num-envs 2048 --max-iters 1800 --clip-param 1e9 --no-adaptive-lr

# 4. 采集平地混合离线数据集并运行崎岖地形 C51-AWAC 离线转在线微调
python scripts/collect_offline_dataset.py --expert-ckpt results/md_ppo_asym_s42/ckpt_final.pt --diverse-ckpt results/md_ppo_asym_s42/ckpt_mid.pt
python scripts/train_offpolicy.py --algo awac --task rough --offline-data results/offline_flat_500k.pt --run-name md_awac_o2o

# 5. 多场景定量评测、ONNX 50Hz 推理测速与 3D 连续帧渲染
python scripts/eval_and_render.py --results-dir results
```

## 主要实验结果

| 策略名称 | 平地全向存活 | 直行速度误差 (m/s) | 行走转头误差 (°) | 0.35 / 0.50 m/s 侧推存活 | 崎岖地形存活 / 步回报 | ±1° 齿隙存活 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 静止 PD（无 RL） | 25% | 0.219 | 22.6 | 2% / 2% | 14% / 0.0721 | 2% |
| 开环正弦步态 | 0% | 0.214 | 23.6 | 0% / 0% | 0% / 0.0348 | 0% |
| 基准 PPO（3 种子） | 97%–100% | 0.142–0.164 | 11.4–13.1 | 95%–97% / 81%–89% | 100% / 0.155–0.157 | 98% |
| 基准 PPO + 左右对称 | 100% | 0.153 | 11.3 | 95% / 89% | 98% / 0.1583 | 100% |
| AWAC 仅离线（0 步） | 95% | 0.164 | 11.5 | 91% / 81% | 97% / 0.1548 | — |
| AWAC 离线转在线 | 100% | 0.149 | 10.8 | 91% / 81% | 100% / 0.1556 | 100% |
| SAC 从零在线 | 100% | 0.200 | 8.2 | 100% / 91% | 100% / 0.1494 | 100% |

ONNX 单文件（795.6 KB）在单核 CPU 上的平均推理耗时为 `0.030 ms`（99 分位 `0.061 ms`），与 PyTorch 输出的最大绝对误差为 `4.77e-7`，满足 50 Hz（20 ms 周期）实时控制需求。

![基准 PPO 行走与转头连续帧](results/renders/flagship_walk_head_storyboard.png)
