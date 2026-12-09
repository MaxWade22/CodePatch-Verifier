#!/usr/bin/env bash
# Phase 1A: Build frozen Weak-Oracle Specs for train (392), val (cachetools 40), and test (colorama 40) on gpu4090.
# CPU-only (~1 minute). Strictly writes under /data/lhy/rl_workspace/verifier/.

set -euo pipefail

REPO_DIR="/data/lhy/CodePatch-Verifier"
WS="/data/lhy/rl_workspace"
VWS="${WS}/verifier"
EVAL_PY="${WS}/envs/eval_env/bin/python"

mkdir -p "${VWS}/datasets" "${VWS}/eval_pool_n16" "${VWS}/raw_sources" "${VWS}/logs" "${VWS}/runs" "${VWS}/cache/hf" "${VWS}/cache/pip"
export HF_HOME="${VWS}/cache/hf"
export PIP_CACHE_DIR="${VWS}/cache/pip"
export PYTHONUNBUFFERED="1"

cd "${REPO_DIR}"

echo "=== [1/4] Verify unit tests on gpu4090 ==="
"${EVAL_PY}" -m pytest -v

echo "=== [2/4] Build frozen Weak-Oracle Specs: VAL (cachetools, 40) ==="
"${EVAL_PY}" -m data.simulate_weak_oracle \
  --mode build-specs \
  --tasks "${WS}/datasets/mini_repo_v2/val_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --output "${VWS}/datasets/val_weak_specs.jsonl" \
  --public-ratio 0.2 \
  --workers 12

echo "=== [3/4] Build frozen Weak-Oracle Specs: UNSEEN TEST (colorama, 40) ==="
"${EVAL_PY}" -m data.simulate_weak_oracle \
  --mode build-specs \
  --tasks "${WS}/datasets/mini_repo_v2/test_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --output "${VWS}/datasets/test_weak_specs.jsonl" \
  --public-ratio 0.2 \
  --workers 12

echo "=== [4/4] Build frozen Weak-Oracle Specs: TRAIN (14 repos, 392) ==="
"${EVAL_PY}" -m data.simulate_weak_oracle \
  --mode build-specs \
  --tasks "${WS}/datasets/mini_repo_v3/train_tasks.jsonl" \
  --repos-root "${WS}/repos" \
  --output "${VWS}/datasets/train_weak_specs.jsonl" \
  --public-ratio 0.2 \
  --workers 12

echo "=== Phase 1A Complete ==="
