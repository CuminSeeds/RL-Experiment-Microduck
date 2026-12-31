#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${ROOT}/vendor/md_env/.venv/bin/python"
OUT="${ROOT}/results"
LOG_DIR="${OUT}/logs"
mkdir -p "${OUT}" "${LOG_DIR}"
export WARP_CACHE_PATH="${ROOT}/.cache/warp"

MAX_SLOTS="${MAX_SLOTS:-2}"
MIN_FREE_MIB_EMPTY=16000
MIN_FREE_MIB_PACK=12000
MAX_UTIL_EMPTY=20
LOCK_FILE="${LOG_DIR}/.gpu_slot.lock"

pick_safe_gpu() {
  local max_per_gpu="${1:-${MAX_SLOTS}}"
  while true; do
    GPU_ID=$(HW4_ROOT="${ROOT}" MAX_PER_GPU="${max_per_gpu}" MIN_EMPTY="${MIN_FREE_MIB_EMPTY}" MIN_PACK="${MIN_FREE_MIB_PACK}" MAX_UTIL="${MAX_UTIL_EMPTY}" "${PY}" - <<'EOF' || true
import os, subprocess, sys

root = os.environ["HW4_ROOT"]
max_per_gpu = int(os.environ["MAX_PER_GPU"])
min_empty = int(os.environ["MIN_EMPTY"])
min_pack = int(os.environ["MIN_PACK"])
max_util = int(os.environ["MAX_UTIL"])

gpus = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
    text=True,
).strip().splitlines()

our_counts = {}
foreign_counts = {}
for line in apps:
    if not line.strip():
        continue
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        continue
    uuid, pid, pname = parts[0], parts[1], parts[2]
    is_ours = (root in pname)
    if not is_ours:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().decode("utf-8", errors="ignore")
            if root in cmd:
                is_ours = True
        except Exception:
            pass
    if is_ours:
        our_counts[uuid] = our_counts.get(uuid, 0) + 1
    else:
        foreign_counts[uuid] = foreign_counts.get(uuid, 0) + 1

parsed = []
for line in gpus:
    idx, uuid, free_mib, util = [p.strip() for p in line.split(",")]
    parsed.append((idx, uuid, int(float(free_mib)), int(float(util))))

# Priority 1: Pack onto an already-claimed GPU with ZERO foreign apps (stay polite on 1 card!)
if max_per_gpu > 1:
    for idx, uuid, free_mib, util in parsed:
        if foreign_counts.get(uuid, 0) == 0 and 0 < our_counts.get(uuid, 0) < max_per_gpu and free_mib >= min_pack:
            print(idx)
            sys.exit(0)

# Priority 2: Claim a completely idle GPU (0 foreign, 0 ours, >= min_empty, <= max_util)
for idx, uuid, free_mib, util in parsed:
    if foreign_counts.get(uuid, 0) == 0 and our_counts.get(uuid, 0) == 0 and free_mib >= min_empty and util <= max_util:
        print(idx)
        sys.exit(0)

sys.exit(1)
EOF
)
    if [[ -n "${GPU_ID}" ]]; then
      echo "${GPU_ID}"
      return 0
    fi
    echo "[GPU-WAIT $(date '+%F %T')] Waiting for safe GPU slot (0 foreign procs, max_slots=${max_per_gpu})..." >&2
    sleep 60
  done
}

# Track active background jobs in current wave
declare -a WAVE_PIDS=()
declare -a WAVE_NAMES=()
FAIL_COUNT=0

reap_finished() {
  local new_pids=()
  local new_names=()
  for i in "${!WAVE_PIDS[@]}"; do
    local pid="${WAVE_PIDS[$i]}"
    local name="${WAVE_NAMES[$i]}"
    if kill -0 "${pid}" 2>/dev/null; then
      new_pids+=("${pid}")
      new_names+=("${name}")
    else
      if wait "${pid}"; then
        echo "[DONE  $(date '+%F %T')] ${name} (pid=${pid}) exited cleanly."
      else
        echo "[FAIL  $(date '+%F %T')] ${name} (pid=${pid}) FAILED! See ${LOG_DIR}/run_${name}.log"
        FAIL_COUNT=$((FAIL_COUNT + 1))
      fi
    fi
  done
  if (( ${#new_pids[@]} > 0 )); then
    WAVE_PIDS=("${new_pids[@]}")
    WAVE_NAMES=("${new_names[@]}")
  else
    WAVE_PIDS=()
    WAVE_NAMES=()
  fi
}

wait_for_slot() {
  while (( ${#WAVE_PIDS[@]} >= MAX_SLOTS )); do
    sleep 10
    reap_finished
  done
}

wait_all_wave() {
  while (( ${#WAVE_PIDS[@]} > 0 )); do
    sleep 10
    reap_finished
  done
}

submit_job() {
  local name="$1"
  shift
  local flag="${OUT}/${name}/DONE.flag"
  if [[ -f "${flag}" ]]; then
    echo "[SKIP  $(date '+%F %T')] ${name} already complete."
    return 0
  fi

  wait_for_slot

  # Serialize GPU selection + 18s stagger so CUDA allocation registers before next slot checks
  local gpu_id=""
  exec 9>"${LOCK_FILE}"
  flock 9
  gpu_id=$(pick_safe_gpu "${MAX_SLOTS}")
  local run_log="${LOG_DIR}/run_${name}.log"
  echo "[START $(date '+%F %T')] ${name} -> GPU ${gpu_id} (slot $(( ${#WAVE_PIDS[@]} + 1 ))/${MAX_SLOTS}) | log=${run_log}"
  (
    CUDA_VISIBLE_DEVICES="${gpu_id}" MUJOCO_GL="egl" "$@"
  ) > "${run_log}" 2>&1 &
  local pid=$!
  WAVE_PIDS+=("${pid}")
  WAVE_NAMES+=("${name}")
  sleep 18
  flock -u 9
  exec 9>&-
}

echo "========================================================================"
echo "[SUITE START $(date '+%F %T')] HW4_MD v4 Full Queue | MAX_SLOTS=${MAX_SLOTS} | ROOT=${ROOT}"
echo "========================================================================"

# ==============================================================================
# WAVE A: All 15 On-Policy Runs (E2 Flagship -> E4 Mirror -> E1 -> E3 -> E4 -> E5)
# ==============================================================================
submit_job "md_ppo_asym_s42" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 3000 --seed 42 \
  --save-mid-iter 1000 --out-dir "${OUT}/md_ppo_asym_s42"

submit_job "md_ppo_asym_s43" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 3000 --seed 43 \
  --out-dir "${OUT}/md_ppo_asym_s43"

submit_job "md_ppo_asym_s44" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 3000 --seed 44 \
  --out-dir "${OUT}/md_ppo_asym_s44"

submit_job "md_ppo_mirror" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 3000 --mirror-loss-coef 0.5 --seed 42 \
  --out-dir "${OUT}/md_ppo_mirror"

submit_job "md_reinforce" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo reinforce --task flat --num-envs 2048 --reinforce-horizon 240 --max-total-steps 60000000 \
  --lr 3e-4 --seed 42 --out-dir "${OUT}/md_reinforce"

submit_job "md_a2c" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo a2c --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --lr 3e-4 --seed 42 \
  --out-dir "${OUT}/md_a2c"

submit_job "md_ppo_noclip_5ep" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --clip-param 1e9 \
  --no-value-clip --fixed-lr --lr 5e-4 --epochs 5 --minibatches 4 --seed 42 \
  --out-dir "${OUT}/md_ppo_noclip_5ep"

submit_job "md_ppo_td0" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --gae-lambda 0.0 --seed 42 \
  --out-dir "${OUT}/md_ppo_td0"

submit_job "md_ppo_nstep" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --gae-lambda 1.0 --seed 42 \
  --out-dir "${OUT}/md_ppo_nstep"

submit_job "md_ppo_sym_critic" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --symmetric-critic --seed 42 \
  --out-dir "${OUT}/md_ppo_sym_critic"

submit_job "md_ppo_fixed_lr" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --fixed-lr --lr 1e-3 --seed 42 \
  --out-dir "${OUT}/md_ppo_fixed_lr"

submit_job "md_ppo_gamma90" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --gamma 0.90 --seed 42 \
  --out-dir "${OUT}/md_ppo_gamma90"

submit_job "md_ppo_no_ent" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --entropy-coef 0.0 --seed 42 \
  --out-dir "${OUT}/md_ppo_no_ent"

submit_job "md_ppo_no_airtime" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --no-airtime --seed 42 \
  --out-dir "${OUT}/md_ppo_no_airtime"

submit_job "md_ppo_no_actrate" "${PY}" "${ROOT}/scripts/train_onpolicy.py" \
  --algo ppo --task flat --num-envs 2048 --horizon 24 --max-iters 1800 --no-action-rate --seed 42 \
  --out-dir "${OUT}/md_ppo_no_actrate"

wait_all_wave
echo "[WAVE A DONE $(date '+%F %T')] 15 on-policy runs finished (failures=${FAIL_COUNT})."

# ==============================================================================
# WAVE B: Collect Mixed Stationary Flat Offline Dataset (500k transitions)
# ==============================================================================
OFFLINE_PT="${OUT}/offline_flat_500k.pt"
if [[ ! -f "${OFFLINE_PT}" ]]; then
  gpu_id=$(pick_safe_gpu 1)
  echo "[START $(date '+%F %T')] Collecting 500k mixed stationary Flat offline dataset on GPU ${gpu_id}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" MUJOCO_GL="egl" "${PY}" "${ROOT}/scripts/collect_offline_dataset.py" \
    --expert-ckpt "${OUT}/md_ppo_asym_s42/final_model.pt" \
    --mid-ckpt "${OUT}/md_ppo_asym_s42/mid_iter1000.pt" \
    --task flat --num-envs 512 --total-samples 500000 --out-path "${OFFLINE_PT}" \
    > "${LOG_DIR}/run_collect_offline.log" 2>&1
  echo "[DONE  $(date '+%F %T')] Offline dataset collected -> ${OFFLINE_PT}"
fi

# ==============================================================================
# WAVE C: E6 Stationary Rough Off-Policy & Offline-to-Online (2-slot parallel!)
# ==============================================================================
submit_job "md_awac_o2o" "${PY}" "${ROOT}/scripts/train_offpolicy.py" \
  --algo c51_awac --task rough --num-envs 512 --eval-envs 64 \
  --offline-data "${OFFLINE_PT}" --offline-updates 25000 --offline-fraction 0.5 \
  --total-online-steps 10000000 --buffer-capacity 1000000 --batch-size 2048 --updates-per-step 8 \
  --beta 0.3 --max-weight 20.0 --eval-interval-steps 500000 --seed 42 \
  --out-dir "${OUT}/md_awac_o2o"

submit_job "md_c51_sac_scratch" "${PY}" "${ROOT}/scripts/train_offpolicy.py" \
  --algo c51_sac --task rough --num-envs 512 --eval-envs 64 \
  --total-online-steps 10000000 --warmup-steps 50000 --buffer-capacity 1000000 \
  --batch-size 2048 --updates-per-step 8 --eval-interval-steps 500000 --seed 42 \
  --out-dir "${OUT}/md_c51_sac_scratch"

wait_all_wave
echo "[WAVE C DONE $(date '+%F %T')] E6 off-policy runs finished (total failures=${FAIL_COUNT})."

# ==============================================================================
# WAVE D: E7 + E8 Standardized 6-Axis Evaluation, ONNX 50 Hz, 3D Renders & Plots
# ==============================================================================
if [[ ! -f "${OUT}/eval/EVAL_DONE.flag" ]]; then
  gpu_id=$(pick_safe_gpu 1)
  echo "[START $(date '+%F %T')] E7/E8 Evaluation, ONNX 50 Hz Benchmark & 3D Renders on GPU ${gpu_id}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" MUJOCO_GL="egl" "${PY}" "${ROOT}/scripts/eval_and_render.py" \
    --results-dir "${OUT}" --device cuda:0 --eval-envs 64 \
    > "${LOG_DIR}/run_eval_render.log" 2>&1
  date '+%F %T' > "${OUT}/eval/EVAL_DONE.flag"
  echo "[DONE  $(date '+%F %T')] E7/E8 Evaluation & 3D Renders finished."
fi

echo "[START $(date '+%F %T')] Generating 9 publication figures & refreshing 8 code cards..."
CUDA_VISIBLE_DEVICES="" "${PY}" "${ROOT}/scripts/plot_figures.py" --results-dir "${OUT}" \
  > "${LOG_DIR}/run_plot_figures.log" 2>&1
CUDA_VISIBLE_DEVICES="" "${PY}" "${ROOT}/scripts/render_code_snips.py" --root "${ROOT}" --out-dir "${OUT}/code_snips" \
  > "${LOG_DIR}/run_code_snips.log" 2>&1

if (( FAIL_COUNT == 0 )); then
  date '+%F %T' > "${OUT}/ALL_DONE.flag"
  echo "========================================================================"
  echo "[ALL v4 EXPERIMENTS COMPLETE $(date '+%F %T')] 0 failures!"
  echo "========================================================================"
else
  echo "[WARNING $(date '+%F %T')] Suite finished with FAIL_COUNT=${FAIL_COUNT}; ALL_DONE.flag not written."
  exit 1
fi
