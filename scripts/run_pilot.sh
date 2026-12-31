#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${ROOT}/vendor/md_env/.venv/bin/python"
export WARP_CACHE_PATH="${ROOT}/.cache/warp"
OUT="${ROOT}/results"
mkdir -p "${OUT}/pilots"

wait_for_idle_gpu() {
  while true; do
    GPU_ID=$("${PY}" - <<'EOF' || true
import subprocess, sys
gpus = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
    text=True,
).strip().splitlines()
busy = {l.split(",")[0].strip() for l in apps if l.strip()}
for l in gpus:
    idx, uuid, free_mib, util = [p.strip() for p in l.split(",")]
    if uuid not in busy and int(float(free_mib)) >= 16000 and int(float(util)) <= 20:
        print(idx)
        sys.exit(0)
sys.exit(1)
EOF
)
    if [[ -n "${GPU_ID}" ]]; then
      echo "${GPU_ID}"
      return 0
    fi
    echo "[PILOT-WAIT $(date '+%F %T')] Both RTX 4090s busy; sleeping 60s..." >&2
    sleep 60
  done
}

run_pilot_step() {
  local flag="$1"
  local label="$2"
  shift 2
  if [[ -f "${flag}" ]]; then
    echo "[SKIP] ${label} already done (${flag})"
    return 0
  fi
  local gpu_id
  gpu_id=$(wait_for_idle_gpu)
  echo "=== [START $(date '+%F %T')] ${label} on idle GPU ${gpu_id} ==="
  CUDA_VISIBLE_DEVICES="${gpu_id}" MUJOCO_GL="egl" "$@"
  echo "=== [DONE  $(date '+%F %T')] ${label} ==="
}

# Pilot 1: 250-iter Asymmetric PPO convergence sanity check (~3 min)
run_pilot_step "${OUT}/pilots/ppo_pilot_250/DONE.flag" "PILOT 1/4: Asymmetric PPO 250-iter" \
  "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 250 \
  --seed 42 --log-interval 25 --save-interval 500 \
  --out-dir "${OUT}/pilots/ppo_pilot_250"

# Pilot 1b: Smoke-verify eval_and_render.py (commands, push, ONNX 50Hz, close-up 3D render)
run_pilot_step "${OUT}/pilots/EVAL_SMOKE.flag" "PILOT 2/4: Eval + ONNX + Close-up Render Smoke" \
  env HW4_ROOT="${ROOT}" "${PY}" - <<'PYEOF'
import os, sys, json
ROOT = os.environ["HW4_ROOT"]
sys.path.insert(0, ROOT)
from scripts.eval_and_render import (
    load_policy_from_dir, make_classical_policies, run_eval_rollout,
    benchmark_onnx_50hz, render_video_and_storyboard
)
from envs.microduck_wrapper import MicroDuckVecEnv

pol = load_policy_from_dir("ppo_pilot_250", os.path.join(ROOT, "results/pilots/ppo_pilot_250"), "cuda:0")
assert pol is not None
cls_pols = make_classical_policies("cuda:0")

env = MicroDuckVecEnv(task="flat", num_envs=32, device="cuda:0", seed=2026, stationary_final_stage=True, disable_pushes=True)
m_walk, _ = run_eval_rollout(env, pol, steps=150, fixed_twist=(0.25, 0.0, 0.0), record_trace=True)
m_push, _ = run_eval_rollout(env, pol, steps=150, fixed_twist=(0.25, 0.0, 0.0), push_vel=0.35, push_step=60)
m_cls, _ = run_eval_rollout(env, cls_pols[1], steps=150, fixed_twist=(0.25, 0.0, 0.0))
env.close()

onnx_res = benchmark_onnx_50hz(pol.export_mod, os.path.join(ROOT, "results/pilots/pilot_actor.onnx"))
render_video_and_storyboard(
    pol, "flat", os.path.join(ROOT, "results/pilots/pilot_closeup"),
    "Pilot PPO 250-iter Close-up Check", device="cuda:0", steps=100, fixed_twist=(0.25, 0.0, 0.0)
)
res = {"pilot_walk": m_walk, "pilot_push035": m_push, "classical_openloop": m_cls, "onnx_50hz": onnx_res}
with open(os.path.join(ROOT, "results/pilots/eval_smoke.json"), "w") as f:
    json.dump(res, f, indent=2)
print("[EVAL-SMOKE PASS]", json.dumps(res, indent=2))
with open(os.path.join(ROOT, "results/pilots/EVAL_SMOKE.flag"), "w") as f:
    f.write("OK\n")
PYEOF

# Pilot 2: Scalar-MSE SAC short debugging baseline on stationary Rough (~5 min)
run_pilot_step "${OUT}/debug_scalar_q/DONE.flag" "PILOT 3/4: Scalar-MSE SAC Debug (Rough)" \
  "${PY}" "${ROOT}/scripts/train_offpolicy.py" \
  --algo c51_sac --use-scalar-q --task rough --num-envs 512 --eval-envs 64 \
  --total-online-steps 1500000 --warmup-steps 25000 --batch-size 2048 --updates-per-step 8 \
  --eval-interval-steps 300000 --log-interval-iters 100 --seed 42 \
  --out-dir "${OUT}/debug_scalar_q"

# Pilot 3: C51-101 Distributional SAC short debugging check on stationary Rough (~5 min)
run_pilot_step "${OUT}/debug_c51_q/DONE.flag" "PILOT 4/4: C51-101 SAC Debug (Rough)" \
  "${PY}" "${ROOT}/scripts/train_offpolicy.py" \
  --algo c51_sac --task rough --num-envs 512 --eval-envs 64 \
  --total-online-steps 1500000 --warmup-steps 25000 --batch-size 2048 --updates-per-step 8 \
  --eval-interval-steps 300000 --log-interval-iters 100 --seed 42 \
  --out-dir "${OUT}/debug_c51_q"

date '+%F %T' > "${OUT}/pilots/PILOT_DONE.flag"
echo "=== ALL 4 PILOTS PASSED at $(date) ==="
