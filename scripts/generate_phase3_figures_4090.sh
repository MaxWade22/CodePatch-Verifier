#!/usr/bin/env bash
# Generate all publication-grade Phase 3 ablation tables & figures on gpu4090.
set -euo pipefail

REPO_DIR="/data/lhy/CodePatch-Verifier"
VWS="/data/lhy/rl_workspace/verifier"
PLOT_PY="/data/lhy/rl_workspace/envs/train_4090/bin/python"
RES_DIR="${VWS}/eval_results"
FIG_DIR="${RES_DIR}/figures"
VAL_POOL="${VWS}/eval_pool_n16/val_cachetools_n16.jsonl"
TEST_POOL="${VWS}/eval_pool_n16/test_colorama_n16.jsonl"

mkdir -p "${FIG_DIR}"
cd "${REPO_DIR}"

echo "=== [1/4] Exp 3B: Policy N vs Verifier K Compute Allocation Pareto ==="
"${PLOT_PY}" -m eval.analyze_n_vs_k_pareto \
  --pool "${VAL_POOL}" \
  --pool "${TEST_POOL}" \
  --grm-k4-scores "${RES_DIR}/scores_grm_exec_k4.jsonl" \
  --grm-k1-scores "${RES_DIR}/scores_grm_exec_k1.jsonl" \
  --output-json "${RES_DIR}/pareto_n_vs_k.json" \
  --output-png "${FIG_DIR}/pareto_n_vs_k.png"

echo "=== [2/4] Exp 2: Test-Time Scaling Curves (Combined, cachetools, colorama) ==="
for SPLIT in combined cachetools colorama; do
  "${PLOT_PY}" -m eval.plot_scaling_curves \
    --split-key "${SPLIT}" \
    --tts-report "ORM Exec-Aware (BoN)::verifier_bon=${RES_DIR}/tts_orm_exec_aware.json" \
    --tts-report "BT-RM Exec-Aware (Hybrid Vote)::hybrid_weighted_voting=${RES_DIR}/tts_btrm_exec_aware.json" \
    --tts-report "ORM Diff-Only + Weak-Filter::weak_filter_hybrid_voting=${RES_DIR}/tts_orm_diff_only.json" \
    --tts-report "Critique-RM K=1 (Hybrid Vote)::hybrid_weighted_voting=${RES_DIR}/tts_grm_exec_k1.json" \
    --tts-report "Critique-RM K=4 (Hybrid Vote)::hybrid_weighted_voting=${RES_DIR}/tts_grm_exec_k4.json" \
    --output-dir "${FIG_DIR}"
done

echo "=== [3/4] Exp 1 & 3A: Reliability Diagrams + Weak-Oracle Anchoring Bias Ablation ==="
"${PLOT_PY}" -m eval.plot_scaling_curves \
  --split-key combined \
  --cal-report "ORM (Exec-Aware)=${RES_DIR}/cal_orm_exec_aware.json" \
  --cal-report "BT-RM (Exec-Aware)=${RES_DIR}/cal_btrm_exec_aware.json" \
  --cal-report "ORM (Diff-Only)=${RES_DIR}/cal_orm_diff_only.json" \
  --cal-report "BT-RM (Diff-Only)=${RES_DIR}/cal_btrm_diff_only.json" \
  --cal-report "Critique-RM (K=1)=${RES_DIR}/cal_grm_exec_k1.json" \
  --cal-report "Critique-RM (K=4)=${RES_DIR}/cal_grm_exec_k4.json" \
  --plot-ablation-bar \
  --output-dir "${FIG_DIR}"

echo "=== [4/4] Done! Generated Figures ==="
ls -lh "${FIG_DIR}"
