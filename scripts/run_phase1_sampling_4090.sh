#!/usr/bin/env bash
# Phase 1B & 1C Pipeline on gpu4090:
#   - Serves 7B SFT v2 (BF16) via vLLM 0.12.0 with dynamic multi-user VRAM guard & trap cleanup EXIT
#   - Runs frozen N=16 Weak-Oracle cross-repo eval pool on cachetools (40) & colorama (40)
#   - Computes Phase 1 Test-Time Scaling baselines (Pass@1, Random@N, Maj@N, Weak-Filter, Oracle Pass@N)
#   - Optionally runs incremental Weak-Oracle Pass@4 (T=0.7/0.9) sampling on 14 train repos (392 tasks)
#
# Usage:
#   MODE=smoke bash scripts/run_phase1_sampling_4090.sh        # 5 val + 5 test x N=4 sanity check (~2 min)
#   MODE=eval_n16 bash scripts/run_phase1_sampling_4090.sh     # Full frozen N=16 on cachetools + colorama
#   MODE=train_k4 bash scripts/run_phase1_sampling_4090.sh     # Incremental Pass@4 on 14 train repos
#   MODE=full bash scripts/run_phase1_sampling_4090.sh         # Both eval_n16 + train_k4 in one vLLM session

set -uo pipefail

MODE="${MODE:-eval_n16}"
REPO_DIR="/data/lhy/CodePatch-Verifier"
WS="/data/lhy/rl_workspace"
VWS="${WS}/verifier"
EVAL_PY="${WS}/envs/eval_env/bin/python"
VLLM_BIN="/var/tmp/lhy-qwen-4090-20261105/env/bin/vllm"
MODEL_DIR="${POLICY_MODEL_DIR:-${WS}/runs/sft_qwen25_coder_7b_qlora_v2/final_merged}"
SERVED_NAME="${SERVED_MODEL_NAME:-qwen25-coder-7b-sft-v2}"
PORT="${VLLM_PORT:-18971}"
WORKERS="${ROLLOUT_WORKERS:-4}"
EXIT_FILE="${EXIT_FILE:-${VWS}/logs/phase1_${MODE}.exit}"
VLLM_LOG="${VWS}/logs/vllm_${MODE}.log"

mkdir -p "${VWS}/logs" "${VWS}/eval_pool_n16" "${VWS}/datasets" "${VWS}/cache/hf" "${VWS}/cache/pip"
export HF_HOME="${VWS}/cache/hf"
export PIP_CACHE_DIR="${VWS}/cache/pip"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[CLEANUP] Stopping vLLM pid=${VLLM_PID}"
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${VLLM_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup EXIT

compute_safe_vllm_util_7b() {
  "${EVAL_PY}" - <<'PY'
import subprocess, sys
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
free_mb, total_mb = [float(x.strip()) for x in out.split(",")]
# Leave >= 1.5 GB headroom for existing users & PyTorch overhead; 7B BF16 needs ~16.5-17.5 GB minimum
if free_mb < 17800:
    print(f"INSUFFICIENT:{int(free_mb)}", flush=True)
    sys.exit(2)
target = min(0.86, max(0.68, (free_mb - 1600.0) / total_mb))
print(f"{target:.2f}")
PY
}

start_vllm() {
  local util
  util="$(compute_safe_vllm_util_7b)" || {
    echo "[ABORT] Free VRAM too low for 7B BF16 vLLM (${util})"
    return 2
  }
  echo "[vLLM] Starting ${SERVED_NAME} (${MODEL_DIR}) port=${PORT} gpu_mem_util=${util}..."
  "${VLLM_BIN}" serve "${MODEL_DIR}" \
    --served-model-name "${SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs "${WORKERS}" \
    --gpu-memory-utilization "${util}" \
    --enable-prefix-caching \
    --enforce-eager \
    > "${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 120); do
    if curl -sS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "${SERVED_NAME}"; then
      echo "[vLLM] Ready after $((i*2))s"
      return 0
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM exited unexpectedly!"
      tail -n 40 "${VLLM_LOG}"
      return 1
    fi
    sleep 2
  done
  echo "[ERROR] vLLM timed out waiting for readiness."
  tail -n 40 "${VLLM_LOG}"
  return 1
}

cd "${REPO_DIR}"
echo "=== Phase 1 Sampling Pipeline | MODE=${MODE} | MODEL=${MODEL_DIR} ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv

start_vllm
RC_VLLM=$?
if [ "${RC_VLLM}" -ne 0 ]; then
  echo "${RC_VLLM}" > "${EXIT_FILE}"
  exit "${RC_VLLM}"
fi

RC=0
if [ "${MODE}" = "smoke" ]; then
  "${EVAL_PY}" -m data.sample_eval_n16 \
    --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
    --specs "${VWS}/datasets/val_weak_specs.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${SERVED_NAME}" \
    --n-samples 4 \
    --limit 5 \
    --workers "${WORKERS}" \
    --no-resume \
    --output "${VWS}/eval_pool_n16/smoke_val_n4.jsonl"
  RC=$((RC | $?))

  "${EVAL_PY}" -m data.sample_eval_n16 \
    --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
    --specs "${VWS}/datasets/test_weak_specs.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${SERVED_NAME}" \
    --n-samples 4 \
    --limit 5 \
    --workers "${WORKERS}" \
    --no-resume \
    --output "${VWS}/eval_pool_n16/smoke_test_n4.jsonl"
  RC=$((RC | $?))

  "${EVAL_PY}" -m eval.eval_tts_scaling \
    --pool "${VWS}/eval_pool_n16/smoke_val_n4.jsonl" \
    --pool "${VWS}/eval_pool_n16/smoke_test_n4.jsonl" \
    --n-values "1,2,4" \
    --bootstrap 500 \
    --output "${VWS}/eval_pool_n16/smoke_baselines.json"
  RC=$((RC | $?))
fi

if [ "${MODE}" = "eval_n16" ] || [ "${MODE}" = "full" ] || [ "${MODE}" = "full_and_build" ]; then
  echo "=== Sampling Frozen N=16 VAL Pool (cachetools, 40x16=640) ==="
  "${EVAL_PY}" -m data.sample_eval_n16 \
    --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
    --specs "${VWS}/datasets/val_weak_specs.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${SERVED_NAME}" \
    --n-samples 16 \
    --workers "${WORKERS}" \
    --output "${VWS}/eval_pool_n16/val_cachetools_n16.jsonl"
  RC=$((RC | $?))

  echo "=== Sampling Frozen N=16 UNSEEN TEST Pool (colorama, 40x16=640) ==="
  "${EVAL_PY}" -m data.sample_eval_n16 \
    --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
    --specs "${VWS}/datasets/test_weak_specs.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${SERVED_NAME}" \
    --n-samples 16 \
    --workers "${WORKERS}" \
    --output "${VWS}/eval_pool_n16/test_colorama_n16.jsonl"
  RC=$((RC | $?))

  echo "=== Computing Phase 1 Baselines on Frozen N=16 Cross-Repo Pool ==="
  "${EVAL_PY}" -m eval.eval_tts_scaling \
    --pool "${VWS}/eval_pool_n16/val_cachetools_n16.jsonl" \
    --pool "${VWS}/eval_pool_n16/test_colorama_n16.jsonl" \
    --n-values "1,2,4,8,16" \
    --bootstrap 2000 \
    --output "${VWS}/eval_pool_n16/phase1_baselines_n16.json"
  RC=$((RC | $?))
fi

if [ "${MODE}" = "train_k4" ] || [ "${MODE}" = "full" ] || [ "${MODE}" = "full_and_build" ]; then
  echo "=== Incremental Weak-Oracle Pass@4 on 14 Train Repos (392x4=1568) ==="
  "${EVAL_PY}" -m data.sample_train_rollouts \
    --tasks "${WS}/datasets/mini_repo_v3/train_tasks.jsonl" \
    --specs "${VWS}/datasets/train_weak_specs.jsonl" \
    --repos-root "${WS}/repos" \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${SERVED_NAME}" \
    --temperatures "0.7,0.7,0.9,0.9" \
    --workers "${WORKERS}" \
    --output "${VWS}/raw_sources/train_7b_sft_v2_weak_k4.jsonl"
  RC=$((RC | $?))
fi

cleanup

if [ "${MODE}" = "full_and_build" ] && [ "${RC}" -eq 0 ]; then
  echo "=== Chaining Phase 1D: Build & Annotate 14-Repo Verifier Training Pool ==="
  bash "${REPO_DIR}/scripts/run_phase1_build_pool_4090.sh"
  RC=$((RC | $?))
fi

echo "${RC}" > "${EXIT_FILE}"
echo "=== Phase 1 Sampling Complete | MODE=${MODE} | rc=${RC} ==="
exit "${RC}"
