#!/usr/bin/env bash
# Phase 4 (Bonus): Industrial verl (Ray + FSDP + vLLM Hybrid Engine) RLVR GRPO on RTX 4090 (24GB).
# Uses zero-write-to-/ overlay (/data/lhy/rl_workspace/envs/verl_4090_pkgs) + /var/tmp vllm 0.12 / ray 2.60 env.
# Strictly stores ALL caches, Ray tmpdirs, checkpoints, and logs under /data/lhy/rl_workspace/.

set -euo pipefail

REPO_DIR="/data/lhy/CodePatch-Verifier"
WS="/data/lhy/rl_workspace"
VWS="${WS}/verifier"
VERL_PY="/var/tmp/lhy-qwen-4090-20261105/env/bin/python"
PKGS="${WS}/envs/verl_4090_pkgs"
MODEL_DIR="${WS}/models/Qwen2.5-Coder-3B-Instruct"
DATA_DIR="${VWS}/verl_data"
RUN_DIR="${VWS}/verl_runs/grpo_3b_codefix_4090"
EXIT_FILE="${EXIT_FILE:-${VWS}/logs/phase4_verl_grpo_4090.exit}"

mkdir -p "${DATA_DIR}" "${RUN_DIR}" "${VWS}/logs" "${WS}/cache/ray_tmp" "${WS}/cache/hf" "${WS}/cache/pip" "${WS}/cache/tmp"

export HF_HOME="${WS}/cache/hf"
export PIP_CACHE_DIR="${WS}/cache/pip"
export TMPDIR="${WS}/cache/tmp"
export RAY_TMPDIR="${WS}/cache/ray_tmp"
export PYTHONPATH="${PKGS}:${REPO_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export HYDRA_FULL_ERROR="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

TOTAL_STEPS="${TOTAL_STEPS:-12}"
TRAIN_BS="${TRAIN_BS:-8}"
ROLLOUT_N="${ROLLOUT_N:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.42}"
MIN_FREE_MB="${MIN_FREE_MB:-19000}"

echo "=== [Pre-flight] Check GPU4090 VRAM & Disk Safety ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv
df -h / /data /dev/shm

FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${FREE_MB}" -lt "${MIN_FREE_MB}" ]; then
  echo "[ABORT] Free VRAM on gpu4090 is ${FREE_MB} MiB (< ${MIN_FREE_MB} MiB)."
  echo "2" > "${EXIT_FILE}"
  exit 2
fi

cd "${REPO_DIR}"

echo "=== [Launch] verl 0.10 GRPO (Ray + FSDP Offload + vLLM Hybrid Engine) on RTX 4090 24GB ==="
"${VERL_PY}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="${DATA_DIR}/verl_train.parquet" \
  data.val_files="${DATA_DIR}/verl_val.parquet" \
  data.train_batch_size="${TRAIN_BS}" \
  data.max_prompt_length=1536 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  actor_rollout_ref.model.path="${MODEL_DIR}" \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BS}" \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_from_logits_chunk_size=512 \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True \
  actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.multi_stage_wake_up=True \
  actor_rollout_ref.rollout.max_num_seqs=16 \
  actor_rollout_ref.rollout.max_model_len=2048 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  algorithm.use_kl_in_reward=False \
  reward.num_workers=4 \
  reward.custom_reward_function.path="${REPO_DIR}/verl_integration/reward_fn.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger='["console"]' \
  trainer.project_name='codepatch_verifier_rlvr' \
  trainer.experiment_name='qwen25_coder_3b_grpo_4090' \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=100 \
  trainer.test_freq=4 \
  trainer.val_before_train=True \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.default_local_dir="${RUN_DIR}"

RC=$?
echo "${RC}" > "${EXIT_FILE}"
echo "=== verl GRPO (4090) Complete | rc=${RC} ==="
exit "${RC}"
