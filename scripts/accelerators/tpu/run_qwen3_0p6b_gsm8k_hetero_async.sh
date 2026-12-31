#!/usr/bin/env bash
# Async heterogeneous GRPO on GSM8K (Qwen3-0.6B): GPU FSDP2 trainer + dedicated TPU (and/or GPU) vLLM samplers.
#
# Uses ``trainer.v1.trainer_mode=hetero_async`` (overlapping GPU training with rollout generation via
# ``parameter_sync_step`` and non-blocking ``return_after_d2h`` weight syncs over ``tpu-sync``).
#
# Example submission from the Ray head (VERL_PLATFORM=nvidia):
#
#   ray job submit --working-dir . --runtime-env-json '{
#     "py_modules": ["/path/to/verl-hardware-plugin/verl_hardware_plugin"],
#     "env_vars": {"VERL_USE_EXTERNAL_MODULES": "verl_hardware_plugin", "VERL_PLATFORM": "nvidia",
#                  "VERL_TPU_SYNC_GPU_LOCAL_SHARDS": "1"}}' -- \
#     env MODEL_PATH=/path/to/Qwen3-0.6B DATA_DIR=/path/to/gsm8k \
#     bash scripts/accelerators/tpu/run_qwen3_0p6b_gsm8k_hetero_async.sh
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen3-0.6B}"
DATA_DIR="${DATA_DIR:-${HOME}/data/gsm8k}"
TRAINER_GPUS="${TRAINER_GPUS:-2}"
TPU_REPLICAS="${TPU_REPLICAS:-2}"
TPU_TP="${TPU_TP:-4}"
GPU_REPLICAS="${GPU_REPLICAS:-0}"
GPU_TP="${GPU_TP:-1}"
BACKEND="${BACKEND:-$([ "${GPU_REPLICAS}" -gt 0 ] && echo ray-plasma-store || echo tpu-sync)}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
PARAMETER_SYNC_STEP="${PARAMETER_SYNC_STEP:-1}"
PPO_MINI_BATCH_SIZE=$((TRAIN_BATCH_SIZE / PARAMETER_SYNC_STEP))
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-1024}"
VERIFY_PARITY="${VERIFY_PARITY:-exact}"
RETURN_AFTER_D2H="${RETURN_AFTER_D2H:-True}"
EXP_NAME="${EXP_NAME:-qwen3_0p6b_gsm8k_hetero_async}"
LOG_ROOT="${LOG_ROOT:-${HOME}/outputs/${EXP_NAME}}"
MAX_MODEL_LEN=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))

EXTRA=()
if [ -n "${TQ_NODE_RESOURCE:-}" ]; then
  EXTRA+=(+transfer_queue.backend.SimpleStorage.required_node_resource="${TQ_NODE_RESOURCE}")
fi
if [ "${BACKEND}" = "tpu-sync" ]; then
  EXTRA+=(
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity="${VERIFY_PARITY}"
    ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.return_after_d2h="${RETURN_AFTER_D2H}"
  )
fi
mkdir -p "${LOG_ROOT}"

python3 -m verl.trainer.main_ppo \
    trainer.v1.trainer_mode=hetero_async \
    trainer.v1.separate_async.parameter_sync_step="${PARAMETER_SYNC_STEP}" \
    trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
    transfer_queue.enable=True \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.val_batch_size=64 \
    data.val_max_samples=128 \
    data.max_prompt_length="${MAX_PROMPT_LEN}" \
    data.max_response_length="${MAX_RESPONSE_LEN}" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.dataloader_num_workers=0 \
    data.seed=1 \
    +data.apply_chat_template_kwargs.enable_thinking=True \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=2e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LEN}" \
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LEN}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.checkpoint_engine.backend="${BACKEND}" \
    +hetero.tpu.num_replicas="${TPU_REPLICAS}" \
    +hetero.tpu.tensor_parallel_size="${TPU_TP}" \
    +hetero.tpu.gpu_memory_utilization=0.6 \
    +hetero.gpu.num_replicas="${GPU_REPLICAS}" \
    +hetero.gpu.tensor_parallel_size="${GPU_TP}" \
    +hetero.gpu.gpu_memory_utilization=0.8 \
    trainer.val_before_train=True \
    trainer.test_freq=10 \
    trainer.logger="${LOGGER:-['console','wandb']}" \
    trainer.project_name="${PROJECT_NAME:-verl_hetero}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.log_val_generations=4 \
    trainer.rollout_data_dir="${LOG_ROOT}/rollout" \
    trainer.validation_data_dir="${LOG_ROOT}/validation" \
    trainer.default_local_dir="${LOG_ROOT}/ckpt" \
    hydra.run.dir="${LOG_ROOT}/hydra" \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_epochs=10 \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="${TRAINER_GPUS}" \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    "$@"
