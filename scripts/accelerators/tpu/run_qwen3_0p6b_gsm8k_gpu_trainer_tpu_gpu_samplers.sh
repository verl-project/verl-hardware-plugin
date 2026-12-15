#!/usr/bin/env bash
# On-policy GRPO, Qwen3-0.6B on GSM8K: FSDP2 trainer on GPUs, with two kinds of samplers behind one load balancer:
# one vLLM (vllm-torchtpu) replica on TPU and one upstream vLLM replica on a spare GPU of the trainer's node. Weights are synced to
# both through the Ray object store (ray-plasma-store; GPU samplers have no tpu-sync receive path yet). See
# docs/accelerators/tpu/hetero.md for the cluster layout and node setup.
#
# Submit from a verl checkout on the Ray head, with the plugin as a py_module:
#
#   ray job submit --working-dir . --runtime-env-json '{
#     "py_modules": ["/path/to/verl_hardware_plugin"],
#     "env_vars": {"VERL_USE_EXTERNAL_MODULES": "verl_hardware_plugin", "VERL_PLATFORM": "nvidia"}}' -- \
#     bash /path/to/run_qwen3_0p6b_gsm8k_gpu_trainer_tpu_gpu_samplers.sh [verl overrides ...]
#
# The trainer (TRAINER_GPUS) and the GPU samplers (GPU_REPLICAS x GPU_TP) need that many GPUs in total.
# GPU-only baseline with the same trainer: TPU_REPLICAS=0 GPU_REPLICAS=2.
#
# Data: verl's examples/data_preprocess/gsm8k.py writes train.parquet / test.parquet into DATA_DIR.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen3-0.6B}"
DATA_DIR="${DATA_DIR:-${HOME}/data/gsm8k}"
TRAINER_GPUS="${TRAINER_GPUS:-2}"
TPU_REPLICAS="${TPU_REPLICAS:-1}"
TPU_TP="${TPU_TP:-4}"  # devices per TPU replica: 4 = two of the four chips of a TPU 7x 2x2x1 host
GPU_REPLICAS="${GPU_REPLICAS:-1}"
GPU_TP="${GPU_TP:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-1024}"
EXP_NAME="${EXP_NAME:-qwen3_0p6b_gsm8k_gpu_trainer_tpu_gpu_samplers}"
LOG_ROOT="${LOG_ROOT:-${HOME}/outputs/${EXP_NAME}}"
MAX_MODEL_LEN=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))

EXTRA=()
# Optional: pin TransferQueue storage to a node advertising this Ray resource (e.g. the head's).
if [ -n "${TQ_NODE_RESOURCE:-}" ]; then
  EXTRA+=(+transfer_queue.backend.SimpleStorage.required_node_resource="${TQ_NODE_RESOURCE}")
fi
mkdir -p "${LOG_ROOT}"

python3 -m verl.trainer.main_ppo \
    trainer.v1.trainer_mode=hetero_sync \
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
    actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}" \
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
    actor_rollout_ref.rollout.checkpoint_engine.backend=ray-plasma-store \
    +hetero.tpu.num_replicas="${TPU_REPLICAS}" \
    +hetero.tpu.tensor_parallel_size="${TPU_TP}" \
    +hetero.tpu.gpu_memory_utilization=0.6 \
    +hetero.gpu.num_replicas="${GPU_REPLICAS}" \
    +hetero.gpu.tensor_parallel_size="${GPU_TP}" \
    +hetero.gpu.gpu_memory_utilization=0.85 \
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
