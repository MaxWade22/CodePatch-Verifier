#!/usr/bin/env bash
# End-to-end Verifier Training & Cross-Repo Evaluation Pipeline on gpu4090 (RTX 4090 24GB):
#   Stage A (Phase 2):
#     1. Model 1: Pointwise Hard-Neg Weighted BCE ORM (execution_aware + diff_only ablation)
#        + Post-hoc Temperature Scaling strictly on train_cal
#     2. Model 2: Pairwise Bradley-Terry Margin RM (execution_aware + diff_only ablation)
#        using exact two-phase chain-rule backward (~10-12 GB peak VRAM)
#     3. Score frozen N=16 cross-repo pools (cachetools 640 + colorama 640 = 1280)
#     4. Evaluate AUROC / Tier-3 AUROC / ECE / FP Interception & N=1..16 TTS Scaling curves
#   Stage B (Phase 3):
#     5. Model 3: Generative Critique-RM QLoRA SFT -> lossless CPU BF16 merge
#     6. vLLM 0.12.0 Prefix-Caching Critique scoring at K=1 and K=4 (Policy N vs Verifier K ablation)
#     7. Generate all publication-grade figures via eval/plot_scaling_curves.py
#
# Usage:
#   STAGE=phase2 bash scripts/run_all_verifiers_4090.sh
#   STAGE=phase3 bash scripts/run_all_verifiers_4090.sh

set -uo pipefail

STAGE="${STAGE:-phase2}"
REPO_DIR="/data/lhy/CodePatch-Verifier"
WS="/data/lhy/rl_workspace"
VWS="${WS}/verifier"
TRAIN_PY="${WS}/envs/train_4090/bin/python"
EVAL_PY="${WS}/envs/eval_env/bin/python"
VLLM_BIN="/var/tmp/lhy-qwen-4090-20261105/env/bin/vllm"
PORT="${GRM_VLLM_PORT:-18972}"
EXIT_FILE="${EXIT_FILE:-${VWS}/logs/verifiers_${STAGE}.exit}"

VAL_POOL="${VWS}/eval_pool_n16/val_cachetools_n16.jsonl"
TEST_POOL="${VWS}/eval_pool_n16/test_colorama_n16.jsonl"
RES_DIR="${VWS}/eval_results"
mkdir -p "${RES_DIR}" "${VWS}/runs" "${VWS}/logs" "${VWS}/cache/hf" "${VWS}/cache/pip"

export HF_HOME="${VWS}/cache/hf"
export PIP_CACHE_DIR="${VWS}/cache/pip"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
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

eval_scalar_run() {
  local tag="$1"
  local ckpt_dir="$2"
  local scores_out="${RES_DIR}/scores_${tag}.jsonl"
  echo "=== [SCORE] ${tag} (${ckpt_dir}) ==="
  "${TRAIN_PY}" -m eval.score_candidates \
    --backend scalar \
    --pool "${VAL_POOL}" \
    --pool "${TEST_POOL}" \
    --checkpoint "${ckpt_dir}" \
    --output "${scores_out}" || return $?

  echo "=== [EVAL TTS] ${tag} ==="
  "${EVAL_PY}" -m eval.eval_tts_scaling \
    --pool "${VAL_POOL}" \
    --pool "${TEST_POOL}" \
    --scores "${scores_out}" \
    --n-values "1,2,4,8,16" \
    --bootstrap 2000 \
    --output "${RES_DIR}/tts_${tag}.json" || return $?

  echo "=== [EVAL CAL & FP] ${tag} ==="
  "${EVAL_PY}" -m eval.eval_calibration_fp \
    --pool "${VAL_POOL}" \
    --pool "${TEST_POOL}" \
    --scores "${scores_out}" \
    --output "${RES_DIR}/cal_${tag}.json" || return $?
}

cd "${REPO_DIR}"
RC=0

if [ "${STAGE}" = "phase2" ] || [ "${STAGE}" = "all" ]; then
  echo "========== [Phase 2.1] Pointwise ORM (Execution-Aware) =========="
  "${TRAIN_PY}" -m training.train_pointwise_orm \
    --config configs/orm_pointwise_7b.yaml \
    --prompt-mode execution_aware \
    --output-dir "${VWS}/runs/orm_pointwise_7b_exec_aware"
  RC=$((RC | $?))
  if [ "${RC}" -eq 0 ]; then
    eval_scalar_run "orm_exec_aware" "${VWS}/runs/orm_pointwise_7b_exec_aware/best_ckpt"
    RC=$((RC | $?))
  fi

  echo "========== [Phase 2.2] Pairwise Bradley-Terry RM (Execution-Aware) =========="
  "${TRAIN_PY}" -m training.train_pairwise_rm \
    --config configs/rm_pairwise_7b.yaml \
    --prompt-mode execution_aware \
    --output-dir "${VWS}/runs/rm_pairwise_7b_exec_aware"
  RC=$((RC | $?))
  if [ "${RC}" -eq 0 ]; then
    eval_scalar_run "btrm_exec_aware" "${VWS}/runs/rm_pairwise_7b_exec_aware/best_ckpt"
    RC=$((RC | $?))
  fi

  echo "========== [Phase 2.3] Ablation: Pointwise ORM (Diff-Only) =========="
  "${TRAIN_PY}" -m training.train_pointwise_orm \
    --config configs/orm_pointwise_7b.yaml \
    --prompt-mode diff_only \
    --output-dir "${VWS}/runs/orm_pointwise_7b_diff_only"
  RC=$((RC | $?))
  if [ "${RC}" -eq 0 ]; then
    eval_scalar_run "orm_diff_only" "${VWS}/runs/orm_pointwise_7b_diff_only/best_ckpt"
    RC=$((RC | $?))
  fi

  echo "========== [Phase 2.4] Ablation: Pairwise BT-RM (Diff-Only) =========="
  "${TRAIN_PY}" -m training.train_pairwise_rm \
    --config configs/rm_pairwise_7b.yaml \
    --prompt-mode diff_only \
    --output-dir "${VWS}/runs/rm_pairwise_7b_diff_only"
  RC=$((RC | $?))
  if [ "${RC}" -eq 0 ]; then
    eval_scalar_run "btrm_diff_only" "${VWS}/runs/rm_pairwise_7b_diff_only/best_ckpt"
    RC=$((RC | $?))
  fi
fi

if [ "${STAGE}" = "phase3" ] || [ "${STAGE}" = "all" ]; then
  GRM_DIR="${VWS}/runs/grm_critique_7b_exec_aware"
  GRM_MERGED="${GRM_DIR}/final_merged"
  if [ ! -f "${GRM_MERGED}/config.json" ]; then
    echo "========== [Phase 3.1] Train Generative Critique-RM (QLoRA -> BF16 Merge) =========="
    "${TRAIN_PY}" -m training.train_generative_rm \
      --config configs/grm_critique_7b.yaml \
      --output-dir "${GRM_DIR}"
    RC=$((RC | $?))
  fi

  if [ "${RC}" -eq 0 ]; then
    echo "========== [Phase 3.2] Serve Generative Critique-RM via vLLM (Prefix Caching) =========="
    UTIL="$("${EVAL_PY}" -c 'import subprocess,sys; f,t=[float(x) for x in subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],text=True).strip().splitlines()[0].split(",")]; sys.exit(2) if f<17800 else print(f"{min(0.86,max(0.68,(f-1600)/t)):.2f}")')"
    "${VLLM_BIN}" serve "${GRM_MERGED}" \
      --served-model-name "codepatch-grm-7b" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --dtype bfloat16 \
      --max-model-len 6144 \
      --max-num-seqs 12 \
      --max-logprobs 20 \
      --gpu-memory-utilization "${UTIL}" \
      --enable-prefix-caching \
      --enforce-eager \
      > "${VWS}/logs/vllm_grm_7b.log" 2>&1 &
    VLLM_PID=$!

    for i in $(seq 1 120); do
      if curl -sS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "codepatch-grm-7b"; then
        echo "[vLLM GRM] Ready after $((i*2))s"
        break
      fi
      sleep 2
    done

    for K in 1 4; do
      echo "=== [SCORE GRM K=${K}] ==="
      "${EVAL_PY}" -m eval.score_candidates \
        --backend critique_vllm \
        --pool "${VAL_POOL}" \
        --pool "${TEST_POOL}" \
        --base-url "http://127.0.0.1:${PORT}/v1" \
        --model "codepatch-grm-7b" \
        --prompt-mode execution_aware \
        --k-samples "${K}" \
        --workers 6 \
        --output "${RES_DIR}/scores_grm_exec_k${K}.jsonl"
      RC=$((RC | $?))

      "${EVAL_PY}" -m eval.eval_tts_scaling \
        --pool "${VAL_POOL}" \
        --pool "${TEST_POOL}" \
        --scores "${RES_DIR}/scores_grm_exec_k${K}.jsonl" \
        --n-values "1,2,4,8,16" \
        --bootstrap 2000 \
        --output "${RES_DIR}/tts_grm_exec_k${K}.json"
      RC=$((RC | $?))

      "${EVAL_PY}" -m eval.eval_calibration_fp \
        --pool "${VAL_POOL}" \
        --pool "${TEST_POOL}" \
        --scores "${RES_DIR}/scores_grm_exec_k${K}.jsonl" \
        --output "${RES_DIR}/cal_grm_exec_k${K}.json"
      RC=$((RC | $?))
    done
    cleanup
  fi
fi

echo "${RC}" > "${EXIT_FILE}"
echo "=== Verifiers Pipeline Complete | STAGE=${STAGE} | rc=${RC} ==="
exit "${RC}"
