#!/usr/bin/env bash
# Phase 1D: Aggregate ALL 14-repo train rollouts (existing + teacher + incremental Weak-Oracle),
# deduplicate by (task_id, sha256(diff)), replay Weak-Oracle, extract +/-40-line context,
# balance Tier-1 Easy Negatives <= 20%, and carve out internal repo-level train_cal fold.
# CPU-only (~2-4 minutes with 12 workers).

set -euo pipefail

REPO_DIR="/data/lhy/CodePatch-Verifier"
WS="/data/lhy/rl_workspace"
VWS="${WS}/verifier"
EVAL_PY="${WS}/envs/eval_env/bin/python"
EXIT_FILE="${VWS}/logs/phase1_build_pool.exit"

export PYTHONUNBUFFERED="1"
cd "${REPO_DIR}"

SOURCES=(
  --source "3b_sft_k8=${WS}/datasets/stage2_rollout/sft_rollout_k8.jsonl"
  --source "7b_sft_v1_k4=${WS}/datasets/stage2_7b_rollout/sft_rollout_k4.jsonl"
  --source "7b_grpo=${WS}/runs/grpo_qwen25_coder_7b_qlora/iter_*/rollouts.jsonl"
  --source "3b_grpo_v1=${WS}/runs/grpo_qwen25_coder_3b_lora/iter_*/rollouts.jsonl"
  --source "3b_grpo_v2=${WS}/runs/grpo_v2_qwen25_coder_3b_lora/iter_*/rollouts.jsonl"
  --source "teacher_v1=${VWS}/raw_sources/teacher_sft_v1_raw.jsonl"
  --source "teacher_v2_new=${VWS}/raw_sources/teacher_sft_v2_new_raw.jsonl"
)

if [ -f "${VWS}/raw_sources/train_7b_sft_v2_weak_k4.jsonl" ]; then
  SOURCES+=(--source "7b_sft_v2_weak_k4=${VWS}/raw_sources/train_7b_sft_v2_weak_k4.jsonl")
fi

"${EVAL_PY}" -m data.build_verifier_pool \
  --tasks "${WS}/datasets/mini_repo_v3/train_tasks.jsonl" \
  --specs "${VWS}/datasets/train_weak_specs.jsonl" \
  --repos-root "${WS}/repos" \
  "${SOURCES[@]}" \
  --calibration-repos "inflection,itsdangerous" \
  --max-easy-neg-frac 0.20 \
  --workers 12 \
  --seed 42 \
  --output-dir "${VWS}/datasets"

RC=$?
echo "${RC}" > "${EXIT_FILE}"
echo "=== Phase 1D Build Verifier Training Pool Complete | rc=${RC} ==="
exit "${RC}"
