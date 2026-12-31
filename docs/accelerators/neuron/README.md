# Run verl on AWS Trainium

This experimental backend targets **verl v0.10.0 and the Neuron SDK 2.34 release sources**
(see [`compat/neuron.json`](../../../compat/neuron.json)) with native Neuron TorchTitan
training and vLLM-Neuron rollout, with token sampling on CPU. This guide covers
environment setup and a small GRPO example using Qwen3-0.6B and GSM8K on one
Trainium2 host.

## 1. Set up the environment

Use the [Neuron installer](../../../scripts/accelerators/neuron/setup_neuron_public.sh)
for this guide. It installs the plugin and selects the release sources from
[`compat/neuron.json`](../../../compat/neuron.json). Keep this environment separate
from environments that track the general verl main revision in `compat/verl-release.json`.

### Prepare the host

Start with an idle **Ubuntu 26.04 Trainium2 host** with EFA enabled. Use the SDK
2.34 driver, runtime, and collectives below; the complete updated combination has
not yet been hardware-validated. Run these commands on the host to install the
system dependencies:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  ca-certificates curl git gnupg libnuma-dev "linux-headers-$(uname -r)"

NEURON_SETUP_DIR=$(mktemp -d)

# Install the Neuron driver, runtime, collectives, and command-line tools.
curl -fsSL https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB \
  -o "$NEURON_SETUP_DIR/neuron.asc"
sudo gpg --dearmor --yes -o /usr/share/keyrings/aws-neuron.gpg \
  "$NEURON_SETUP_DIR/neuron.asc"
echo "deb [signed-by=/usr/share/keyrings/aws-neuron.gpg] https://apt.repos.neuron.amazonaws.com resolute main" \
  | sudo tee /etc/apt/sources.list.d/neuron.list
sudo apt-get update
sudo apt-get install -y \
  aws-neuronx-dkms=2.32.6.0 \
  aws-neuronx-runtime-lib=2.36.8.0-bc66b3e06 \
  aws-neuronx-collectives=2.36.0.0-b015ace79 \
  aws-neuronx-tools=2.34.29.0-c71b80fa5

# EFA 1.51.0 supplies libfabric 2.7.0amzn2.0 and the EFA kernel driver.
curl -fsSL https://efa-installer.amazonaws.com/aws-efa-installer-1.51.0.tar.gz \
  -o "$NEURON_SETUP_DIR/efa.tar.gz"
tar -xzf "$NEURON_SETUP_DIR/efa.tar.gz" -C "$NEURON_SETUP_DIR"
(
  cd "$NEURON_SETUP_DIR/aws-efa-installer"
  sudo bash efa_installer.sh --yes --skip-mpi --skip-plugin
)

# Install the CUDA 12 driver stub needed by NIXL, using NVIDIA's Ubuntu 24.04 repo.
curl -fsSL \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
  -o "$NEURON_SETUP_DIR/cuda-keyring.deb"
sudo dpkg -i "$NEURON_SETUP_DIR/cuda-keyring.deb"
sudo apt-get update
sudo apt-get install -y --no-install-recommends cuda-cudart-dev-12-6
sudo install -d /opt/aws/neuron/cuda-stubs
sudo ln -sfn /usr/local/cuda-12.6/targets/x86_64-linux/lib/stubs/libcuda.so \
  /opt/aws/neuron/cuda-stubs/libcuda.so.1

sudo modprobe neuron
cat /sys/module/neuron/version
/opt/amazon/efa/bin/fi_info --version
/opt/amazon/efa/bin/fi_info -p efa
```

The version checks should report Neuron driver `2.32.6.0` and libfabric
`2.7.0amzn2.0`, and `fi_info -p efa` should list an EFA provider. If an older
Neuron driver is still loaded after installation, reboot the host before
continuing.

### Install the Python dependencies

The [setup script](../../../scripts/accelerators/neuron/setup_neuron_public.sh)
creates one virtual environment with Python 3.12.13, PyTorch 2.13.0 (CPU wheel),
the fixed verl commit, Neuron TorchTitan, and vLLM-Neuron. All workers use this environment.

#### Source compatibility baseline

`compat/neuron.json` records release names and their immutable source revisions:

| Component | Release | Source commit |
| --- | --- | --- |
| verl | `v0.10.0` | `769b3e600203af5257caad7b7cdb4588b75e4e2e` |
| TorchTitan-Neuron | `release-2.34.0` (`0.2.2+neuron.2`) | `42818009f16592c758f4b55cd3e5681912674470` |
| vLLM-Neuron | `v0.32.0.1.3.0` | `a715d4a934a910f5b16f18bb44d58eb4d22e64f5` |

The installer uses the SDK 2.34 Python 3.12 wheel builds:

| Dependency | Version |
| --- | --- |
| PyTorch | `2.13.0+cpu` |
| torch-neuronx | `2.13.3.1.53673+12cb4e6` |
| libtorch-neuronx-lite | `2.13.0.1.0.4452+284c23a0` |
| neuronx-cc | `2.29.16866.0+afdc7c06` |
| NKI | `0.8.0+44686950052.g5b291982` |
| vLLM / TorchXLA / TorchVision | `0.32.0` / `2.13.0` / `0.28.0+cpu` |
| Transformers | `5.16.1` |

The [official SDK manifest](https://github.com/aws-neuron/aws-neuron-sdk/blob/master/src/helperscripts/n2-manifest.json)
provides both PyTorch 2.13 and 2.14 TorchNeuron families. This single-environment
candidate uses 2.13 because vLLM 0.32 and the matching lite runtime require it.
TorchTitan-Neuron's release notes advertise PyTorch 2.14: compatibility of its
released source with this combined 2.13 environment must be established by the
mandatory import/CPU checks and a renewed Trainium smoke run, not assumed from
the release labels. If it requires 2.14-only functionality, trainer and rollout
will need separate environments. The installer applies a narrow, fail-closed
scheduler import adaptation to a separate verl install tree; source checkouts
remain pristine.


The **Tests** job `neuron-engine-import` runs the Neuron CPU suite against the pinned
release. The daily **verl Main Compatibility** job `neuron_check` runs the installed
stack and engine tests against the upstream main revision under evaluation.
Both jobs require a successful engine import. CPU rollout tests use stand-ins
for the vLLM server and replica.

Advance these pins through reviewed PRs after the import and CPU engine tests
pass. A candidate passing CPU CI is not hardware certification: rerun the
Trainium smoke example, weight synchronization, and checkpoint save/restore
before calling a new combination hardware-validated. The original public
hardware recipe used verl 0.9.1; the SDK 2.34 release combination requires renewed
hardware validation. Keep the previous environment for rollback. Do not install
floating `main` in production or automatically promote the daily tracking job.


#### Run the installer

Run the following from the plugin checkout. Set `PUBLIC_ENV_ROOT` to an absolute,
writable path with room for the environment, model weights, and compiler caches.
Activate it once and keep using the same shell for the example below.

```bash
curl -fsSL https://astral.sh/uv/0.11.14/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

export PLUGIN_DIR="$PWD"
export PUBLIC_ENV_ROOT=/absolute/path/to/neuron-env
bash "$PLUGIN_DIR/scripts/accelerators/neuron/setup_neuron_public.sh" "$PUBLIC_ENV_ROOT"
source "$PUBLIC_ENV_ROOT/venv/bin/activate"

export VERL_NEURON_PYTHON="$VIRTUAL_ENV/bin/python"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:/opt/aws/neuron/lib:/opt/aws/neuron/cuda-stubs:/opt/amazon/efa/lib:/opt/amazon/efa/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Use controller settings for data preparation; the plugin resolves each Ray worker's role.
export VERL_PLATFORM=aws
export VERL_NEURON_PROCESS_ROLE=controller
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_PLUGINS=""

python "$PLUGIN_DIR/scripts/accelerators/neuron/check_neuron_environment.py" --hardware
```

Resolve any check failures before training. `VERL_NEURON_PYTHON` selects the same
interpreter directly through Ray's runtime environment for every worker. Caches
use their defaults, with NKI binaries stored in `$PUBLIC_ENV_ROOT/nki-cache`.

## 2. Run a minimal GRPO example

This example uses **four logical NeuronCores**: two for the actor and frozen
reference, and two for one rollout replica. Both use tensor parallelism of two.
On Trainium2, the launcher defaults to `NEURON_LOGICAL_NC_CONFIG=2`. Keep this
setting explicit when using vLLM-Neuron 0.32: its new default is LNC 1, which has
half the HBM per logical core and can require a different TP degree.
The verl fields named `n_gpus_per_node` count NeuronCores in this backend.

The run uses four prompts per step, two responses per prompt, and two training
steps. It is a smoke run for setup, generation, training, and weight
synchronization; it is too short to assess model quality.

### Prepare the model and dataset

Download Qwen3-0.6B and use the GSM8K preprocessing script from the pinned verl
release. The script creates the prompt and answer fields used by verl's built-in
GSM8K reward function.

```bash
export NEURON_EXAMPLE_DIR="$PUBLIC_ENV_ROOT/examples/gsm8k"
export MODEL_DIR="$NEURON_EXAMPLE_DIR/Qwen3-0.6B"
export DATA_DIR="$NEURON_EXAMPLE_DIR/data"
export CONFIG_PATH="$NEURON_EXAMPLE_DIR/config"
mkdir -p "$DATA_DIR" "$CONFIG_PATH"

hf download Qwen/Qwen3-0.6B --local-dir "$MODEL_DIR"
curl -fsSL \
  https://raw.githubusercontent.com/verl-project/verl/769b3e600203af5257caad7b7cdb4588b75e4e2e/examples/data_preprocess/gsm8k.py \
  -o "$NEURON_EXAMPLE_DIR/prepare_gsm8k.py"
python "$NEURON_EXAMPLE_DIR/prepare_gsm8k.py" \
  --local_save_dir "$DATA_DIR"
```

### Create the training configuration

This configuration extends verl's `ppo_trainer` defaults. The actor and reference
share the Neuron engine settings through a YAML anchor.

```bash
cat > "$CONFIG_PATH/neuron_gsm8k.yaml" <<'YAML'
defaults:
  - ppo_trainer
  - override model_engine: torchtitan
  - _self_

hydra:
  searchpath:
    - pkg://verl.trainer.config

data:
  train_files: ${oc.env:DATA_DIR}/train.parquet
  val_files: ${oc.env:DATA_DIR}/test.parquet
  train_max_samples: 32
  val_max_samples: 8
  train_batch_size: 4
  max_prompt_length: 512
  max_response_length: 512
  filter_overlong_prompts: true
  dataloader_num_workers: 0
  apply_chat_template_kwargs:
    enable_thinking: false

algorithm:
  adv_estimator: grpo

actor_rollout_ref:
  hybrid_engine: false
  model:
    path: ${oc.env:MODEL_DIR}
    use_remove_padding: false
    use_fused_kernels: false
  actor:
    ppo_mini_batch_size: 4
    ppo_micro_batch_size_per_gpu: 1
    use_dynamic_bsz: false
    use_kl_loss: true
    kl_loss_coef: 0.001
    optim:
      lr: 1.0e-6
    torchtitan: &neuron_engine
      _target_: verl_hardware_plugin.accelerators.neuron.engines.config.NeuronTorchtitanEngineConfig
      attn_type: sdpa
      spmd_backend: default
      dtype: bfloat16
      use_remove_padding: false
      activation_checkpoint: none
      max_seq_len: 1024
      tensor_parallel_size: 2
      data_parallel_size: 1
      data_parallel_replicate_size: 1
      data_parallel_shard_size: 1
      param_offload: false
      optimizer_offload: false
  ref:
    log_prob_micro_batch_size_per_gpu: 1
    log_prob_use_dynamic_bsz: false
    torchtitan:
      <<: *neuron_engine
      forward_only: true
  rollout:
    name: vllm
    nnodes: 1
    n_gpus_per_node: 2
    tensor_model_parallel_size: 2
    dtype: bfloat16
    load_format: auto
    n: 2
    temperature: 1.0
    top_k: -1
    top_p: 1.0
    max_model_len: 1024
    max_num_batched_tokens: 1024
    max_num_seqs: 4
    calculate_log_probs: true
    log_prob_micro_batch_size_per_gpu: 1
    log_prob_use_dynamic_bsz: false
    enable_sleep_mode: false
    free_cache_engine: false
    enable_prefix_caching: false
    enable_chunked_prefill: false
    agent:
      num_workers: 1
    checkpoint_engine:
      backend: neuron_nixl
      custom_backend_module: verl_hardware_plugin.accelerators.neuron.weight_sync.checkpoint_engine
      update_weights_bucket_megabytes: 64

reward:
  num_workers: 1

trainer:
  device: neuron
  use_v1: true
  nnodes: 1
  n_gpus_per_node: 2
  total_epochs: 1
  total_training_steps: 2
  project_name: neuron_gsm8k
  experiment_name: qwen3_0_6b_smoke
  logger: [console]
  val_before_train: false
  test_freq: -1
  save_freq: -1
  resume_mode: disable
  v1:
    trainer_mode: separate_async
    separate_async:
      parameter_sync_step: 1
YAML
```

The training sequence length is `512 + 512 = 1024`. Keep
`torchtitan.max_seq_len` equal to the prompt plus response limit and divisible by
512 when changing these values. This backend uses fixed micro-batches and padded
inputs. CP, EP, and PP remain one; packed inputs, offloading, MoE, quantization,
learned critics, multimodal inputs, colocated rollout, and a trainer or rollout
replica that spans hosts are outside the supported configuration. Running the
trainer and the rollout replicas on separate hosts is experimental; see
[Run the trainer and rollout on separate hosts](#run-the-trainer-and-rollout-on-separate-hosts-experimental).

We use CPU sampling because vLLM-Neuron's current on-device sampler limits
sampling to at most 256 candidates, even with `top_k: -1`.

For a TP8/FSDP8 actor placed on all 64 logical NeuronCores of a Trainium2
node, set `VERL_NEURON_ACTOR_CORE_ORDER=tp8_fsdp8` in every actor worker's
environment. Before selecting a device, each consecutive group of 64 actor
ranks checks its actual Ray node IDs and exclusive core leases. A 64-rank
group split across nodes or sharing those cores cannot enable this mapping.
Leave the variable unset for the example above and other partial-node allocations; each
worker then keeps the core assigned by Ray.

### Launch and inspect the run

```bash
export CONFIG_NAME=neuron_gsm8k
export RUN_DIR="$NEURON_EXAMPLE_DIR/runs/$(date +%Y%m%d-%H%M%S)"
bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh"
```

The launcher starts verl and writes logs to `$RUN_DIR/train.log`. It refuses an
existing Ray cluster unless `RAY_ADDRESS` points to it. Run the environment check in the setup section before
launching. Cold native compilation can take more than 15 minutes before training
starts. Preserve the NKI and vLLM caches at their original paths: compiled graphs
contain absolute paths to NKI binaries.

Look for two completed training steps and their console metrics. This example
disables evaluation and disk checkpoints; actor weights still synchronize to
rollout through `neuron_nixl`. For a longer run with evaluation, pass Hydra
overrides to the same launcher:

```bash
RUN_DIR="$NEURON_EXAMPLE_DIR/runs/longer-$(date +%Y%m%d-%H%M%S)" \
  bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
  data.train_max_samples=-1 data.val_max_samples=32 \
  trainer.total_training_steps=20 trainer.test_freq=5
```

### Run the trainer and rollout on separate hosts (experimental)

The trainer and each rollout replica still fit on one host each, but they can
sit on different Trainium2 hosts. `neuron_nixl` then writes every TP slice from
a trainer rank's HBM to the rollout HBM on the other host over EFA. Receivers
are assigned to trainer ranks round-robin, as on one host.

Prepare every host the same way, with the same absolute paths for
`PUBLIC_ENV_ROOT`, the model, the data, and the NKI cache: Ray starts every
worker with the interpreter and library paths of the host that launches the
job. The hosts' EFA interfaces must reach each other, for example through a
security group that allows all traffic to and from itself.

Start Ray from the activated environment, then launch on the head host with
`RAY_ADDRESS` set. The `neuron_cores` resource limits how many NeuronCores each
host offers; with two cores per host, the example's trainer and its rollout
replica land on different hosts:

```bash
# Head host
ray start --head --port=6379 --resources='{"neuron_cores": 2}'
# Second host
ray start --address=<head-host-ip>:6379 --resources='{"neuron_cores": 2}'
# Head host
export RAY_ADDRESS=<head-host-ip>:6379
bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh"
```

Without the resource limit, Ray places the trainer and the replicas wherever
NeuronCores are free; a trainer that takes all 64 cores of one host leaves the
replicas to the other hosts. `timing_s/neuron_nixl/send` and
`timing_s/neuron_nixl/receive` in the step metrics give the weight-sync time to
compare with a one-host run. A receiver that never connects, or an EFA path
that does not deliver, fails the sync with the replica, TP rank, and host of
that receiver.

To check the EFA path between two hosts without verl, run the opt-in NIXL
hardware test with the sender role on one host and the receiver role on the
other; start the sender first:

```bash
# Sender host
RUN_NEURON_NIXL_HOST_ROLE=sender NIXL_STORE_HOST=<sender-host-ip> NIXL_STORE_PORT=29600 \
  python -m pytest -s tests/accelerators/neuron/test_nixl_hardware.py -k across_hosts
# Receiver host
RUN_NEURON_NIXL_HOST_ROLE=receiver NIXL_STORE_HOST=<sender-host-ip> NIXL_STORE_PORT=29600 \
  python -m pytest -s tests/accelerators/neuron/test_nixl_hardware.py -k across_hosts
```

### Profile training and rollout

The plugin adds two `contents` values to verl's torch profiler. Both capture a
Neuron Runtime (NRT) profile in addition to the usual torch trace:

| Value | Captures | Cost |
| --- | --- | --- |
| `neuron` | System profile: NRT, host CPU and host memory events | Lightweight |
| `neuron_device` | The system profile and the device profile (hardware instructions of each graph) | About 5 GB of device memory per profiled core |

This example profiles step 2 on rank 0 of the actor and of the rollout. It
records one update mini-batch and rollout engine steps 32 to 96:

```bash
bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
  global_profiler.tool=torch 'global_profiler.steps=[2]' global_profiler.save_path="$RUN_DIR/profile" \
  actor_rollout_ref.actor.profiler.enable=True 'actor_rollout_ref.actor.profiler.ranks=[0]' \
  'actor_rollout_ref.actor.profiler.tool_config.torch.contents=[neuron,cpu]' \
  actor_rollout_ref.actor.profiler.tool_config.torch.discrete=True \
  actor_rollout_ref.actor.profiler.tool_config.torch.schedule.active=1 \
  actor_rollout_ref.actor.profiler.tool_config.torch.schedule.repeat=1 \
  actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_start=32 \
  actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_end=96
```

The rollout inherits the actor's `enable`, `ranks` and `contents`. Training
sessions go to `$RUN_DIR/profile/neuron/<role>_step<k>_rank<r>/`, and rollout
sessions go to `$RUN_DIR/profile/agent_loop_rollout_replica_<r>/`. Open a session with
`neuron-explorer view -d <session>`, or print its per-graph summary with
`--output-format summary-json`. Each process sees its own logical core as core 0.
`NEURON_PROFILE_CAPTURE_NC` (default `0,1`, the two physical cores of the logical
core at LNC=2) selects the captured cores. `NEURON_PROFILE_NEFF_CACHE_DIR` points
the training profile at the NEFF cache, which `neuron-explorer` needs to resolve
the device profile.

## 3. Train LoRA adapters

The same example trains LoRA adapters on a frozen base with three overrides:

```bash
RUN_DIR="$NEURON_EXAMPLE_DIR/runs/lora-$(date +%Y%m%d-%H%M%S)" \
  bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
  actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.model.target_modules=all-linear
```

- The actor wraps the target linears with TorchTitan's `LoRAConverter`. Only the
  adapters are trainable, so the optimizer and the policy snapshots hold only
  adapter state. `all-linear` covers `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj` and `down_proj`. TorchTitan fuses `q_proj`, `k_proj`
  and `v_proj` into one linear, so a target list names all three or none.
- With LoRA, verl computes reference log-probabilities on the actor with its
  adapters disabled, so no separate reference engine starts.
- `neuron_nixl` sends only the adapters (`<module>.lora_A.weight` and
  `<module>.lora_B.weight`, with `lora_alpha / lora_rank` folded into B). The
  actor gathers all of them at once on the NeuronCores, with one tiled sum per
  training mesh axis instead of one collective per tensor. The
  pinned vLLM-Neuron has no LoRA support for Qwen3, so each rollout TP worker
  keeps a device copy of the base weights that LoRA changes and computes
  `W0 + B @ A` for its own shard on the NeuronCore, writing it into the
  resident tensors. The tensors keep their storage, so the compiled rollout
  graphs do not change. The base copy costs one extra copy of the adapted
  weights' shard in device memory per TP worker, and the first update compiles
  one small merge graph per resident weight layout.
- The rollout must load the base checkpoint (`rollout.load_format: auto`).
  `lora_adapter_path`, `exclude_modules` and `target_parameters` are not
  supported yet.
