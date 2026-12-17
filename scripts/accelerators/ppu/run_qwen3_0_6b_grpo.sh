#!/usr/bin/env bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# Qwen3-0.6B GSM8K GRPO on PPU. See docs/accelerators/ppu/quick_start.md.
set -euo pipefail

########################### user-adjustable ###########################
if (( $# != 1 )) || [[ ! $1 =~ ^(fsdp|megatron)$ ]]; then
    echo "Usage: bash $0 {fsdp|megatron}" >&2
    exit 2
fi
backend=$1
TRAIN_STEPS=${TRAIN_STEPS:-100}
RUN_TIMEOUT=${RUN_TIMEOUT:-4h}
[[ $TRAIN_STEPS =~ ^[1-9][0-9]*$ ]] || { echo 'TRAIN_STEPS must be a positive integer.' >&2; exit 2; }
: "${VERL_SOURCE:?Set VERL_SOURCE to the verl v0.9.1 checkout}"
: "${MODEL_DIR:?Set MODEL_DIR to the Qwen3-0.6B checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the GSM8K Parquet directory}"

########################### PPU runtime ###############################
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
VERL_SOURCE=$(realpath "$VERL_SOURCE")
MODEL_DIR=$(realpath "$MODEL_DIR")
DATA_DIR=$(realpath "$DATA_DIR")
export VERL_SOURCE MODEL_DIR DATA_DIR
for file in "$MODEL_DIR/config.json" "$MODEL_DIR/tokenizer.json" "$DATA_DIR/"{train,test}.parquet; do
    [[ -r $file ]] || { echo "Missing input: $file" >&2; exit 1; }
done

commit=1876b06d0a3e4e71e06230be10af14492ca8a75b
[[ $(git -C "$VERL_SOURCE" rev-parse HEAD) == "$commit" && -z $(git -C "$VERL_SOURCE" status --porcelain -- verl/) ]] || {
    echo "Expected an unmodified verl v0.9.1 checkout ($commit)." >&2; exit 2;
}
[[ ${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7} == 0,1,2,3,4,5,6,7 ]] || {
    echo 'Benchmark requires local devices 0 through 7.' >&2; exit 2;
}
[[ -z ${CHECKPOINT_DIR:-} || $CHECKPOINT_DIR == /* ]] || { echo 'Use an absolute CHECKPOINT_DIR.' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export VERL_LOGGING_LEVEL=INFO HYDRA_FULL_ERROR=1
unset BASH_ENV RAY_ADDRESS CUDA_DEVICE_MAX_CONNECTIONS
export PYTHONPATH="$root:$VERL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export VERL_PLATFORM=ppu VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin VERL_USE_EXTERNAL_PLUGINS=none VERL_USE_UV=0
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 RAY_USAGE_STATS_ENABLED=0
export NCCL_CUMEM_ENABLE=0 SGLANG_SAIL_FLA_CUDA=0 VEOMNI_VERBOSITY=ERROR
export SGLANG_MEMORY_SAVER_CUDA_GRAPH=${SGLANG_MEMORY_SAVER_CUDA_GRAPH:-false}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
RAY_NODE_IP=${RAY_NODE_IP:-$(getent ahostsv4 "$(hostname)" | awk 'NR == 1 { print $1 }')}
: "${RAY_NODE_IP:?Set RAY_NODE_IP to the local IPv4 address}"

########################### parameter arrays ##########################
DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=['$DATA_DIR/train.parquet']"
    "data.val_files=['$DATA_DIR/test.parquet']"
    data.train_batch_size=64
    data.max_prompt_length=1024
    data.max_response_length=1024
    data.filter_overlong_prompts=True
    data.truncation=error
    data.dataloader_num_workers=0
    +data.apply_chat_template_kwargs.enable_thinking=True
)

MODEL=(
    "actor_rollout_ref.model.path=$MODEL_DIR"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=16
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.n=5
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24576
    +actor_rollout_ref.rollout.enable_sleep_mode=False
    actor_rollout_ref.rollout.free_cache_engine=False
    actor_rollout_ref.rollout.enforce_eager=True
    +actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed=42
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_custom_all_reduce=True
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=4
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.top_k=20
)

REF=(
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24576
)

TRAINER=(
    global_profiler.tool=null
    +ray_kwargs.ray_init.include_dashboard=False
    +ray_kwargs.ray_init.address=local
    "+ray_kwargs.ray_init._node_ip_address=$RAY_NODE_IP"
    trainer.balance_batch=True
    trainer.nnodes=1
    trainer.n_gpus_per_node=8
    trainer.total_epochs=15
    "trainer.total_training_steps=$TRAIN_STEPS"
    trainer.save_freq=20
    trainer.test_freq=5
    trainer.resume_mode=disable
    trainer.project_name=verl_grpo_gsm8k_math
)

offload=fsdp_config
ENGINE=()
if [[ $backend == megatron ]]; then
    offload=megatron
    ENGINE=(
        model_engine=megatron
        actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2
        actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1
        actor_rollout_ref.actor.megatron.context_parallel_size=1
        actor_rollout_ref.actor.megatron.use_mbridge=True
        actor_rollout_ref.actor.megatron.vanilla_mbridge=False
        actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto
    )
fi
ENGINE+=(
    "actor_rollout_ref.actor.$offload.param_offload=True"
    "actor_rollout_ref.actor.$offload.optimizer_offload=True"
    "actor_rollout_ref.ref.$offload.param_offload=True"
)

if [[ -n ${OUTPUT_DIR:-} ]]; then
    mkdir -- "$OUTPUT_DIR"
else
    OUTPUT_DIR=$(mktemp -d "$PWD/ppu-$backend.XXXXXX")
fi
cd "$OUTPUT_DIR"
checkpoints=${CHECKPOINT_DIR:-$PWD/checkpoints}
mkdir -- "$checkpoints"
RAY_TMPDIR=$(mktemp -d /tmp/vr-grpo8.XXXXXX)
export RAY_TMPDIR
logger='[console]'
if [[ ${SWANLAB_MODE:-} == offline ]]; then
    unset SWANLAB_RUN_ID SWANLAB_RESUME SWANLAB_LOGDIR
    export SWANLAB_LOG_DIR="$PWD/swanlog"
    logger='[console,swanlab]'
fi
TRAINER+=(
    "trainer.logger=$logger"
    "trainer.default_local_dir=$checkpoints"
    "trainer.experiment_name=qwen3_0.6b_grpo_sglang_${backend}_ppu_810E_${TRAIN_STEPS}"
)

########################### launch ####################################
echo "Backend: $backend; log: $PWD/run.log; checkpoints: $checkpoints"
timeout --kill-after=60s "$RUN_TIMEOUT" python3 -m verl.trainer.main_ppo \
    "${ENGINE[@]}" \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" 2>&1 | tee run.log
