# Qwen3-0.6B on GSM8K: GRPO reward alignment

The [hardware acceptance baseline](../../../development.md#acceptance-baseline-for-new-hardware-adaptation)
uses `critic/rewards/mean` over the first 100 training steps. On eight PPU-ZW810E
devices, both FSDP and Megatron show an early rise followed by rewards near 0.8.

## Matched SGLang runs

Both platforms used Qwen3-0.6B, full GSM8K, verl `v0.9.1` and SGLang `0.5.12`
with TP 1. Each step used 64 prompts and five responses per prompt. The mini-batch
size was 16, the learning rate was `1e-6`, and the KL coefficient was `0.001`.
Prompt and response limits were 1,024 tokens each.

![Training reward over 100 steps with FSDP and Megatron](../images/qwen3_0_6b_gsm8k_grpo/810E/training-reward-comparison.png)

Thin lines show per-step rewards; thick lines show trailing 10-step means.
The table compares the 100 per-step values against the same backend on eight
NVIDIA H20 GPUs. Run IDs refer to the [PPU SwanLab project](https://swanlab.cn/@zyfzjsc988/verl_ppu/v1/ai802p/runs).

| Backend | PPU run | Pearson correlation | Mean absolute error |
| --- | --- | ---: | ---: |
| FSDP | `lerv6fct` | 0.981 | 0.017 |
| Megatron | `dmwy0jjv` | 0.967 | 0.023 |

## Repository reference

The [repository reference](https://swanlab.cn/@heavyrain/verl_grpo_gsm8k_math/runs/8h196r8o/chart)
uses FSDP with vLLM. Rewards rise early in both the reference and the PPU runs,
but the curves diverge later in the first 100 steps. The quantitative comparison
above uses SGLang on both PPU and H20 to keep the rollout engine consistent.

## Long-run training stability

In separate runs on eight PPU-ZW810E devices, both training backends completed
all 1,740 GRPO steps with Qwen3-0.6B on GSM8K using SGLang rollout.

| Training backend | Steps completed | Training log |
| --- | ---: | --- |
| FSDP | 1,740 / 1,740 | [SwanLab](https://swanlab.cn/@zyfzjsc988/verl_ppu/runs/uhpfbh71/chart) |
| Megatron | 1,740 / 1,740 | [SwanLab](https://swanlab.cn/@zyfzjsc988/verl_ppu/runs/gkjzaa0m/chart) |

To inspect training and validation over the full schedule, see
`critic/rewards/mean` and `val-core/openai/gsm8k/acc/mean@4` in each log.
The H20 comparison above covers only the matched 100-step runs.

## Reproduce the matched PPU runs

Follow the [quick start](../quick_start.md) to prepare the model and full GSM8K
dataset and run `fsdp` or `megatron` on local devices 0–7. Leave `TRAIN_STEPS` at its
default of 100 for the comparison. A shorter run (e.g. `TRAIN_STEPS=2`) uses
the same eight devices and is not comparable to the 100-step curves.

The [launcher](../../../../scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh) starts
from the base model with resume disabled. The two backends use the [repository GRPO baseline](../../../../scripts/baseline_grpo_gsm8k.sh)
training settings and the following SGLang settings:

| Setting | Value |
| --- | --- |
| Actor | FSDP or Megatron TP 2, PP 1, CP 1 with MBridge |
| Rollout | Thinking enabled, eager execution, Triton attention, seed 42 |
| Validation | Every 5 steps, 4 samples per prompt, temperature 0.6, top-p 0.95, top-k 20 |
| Checkpoints | Every 20 steps, a fresh directory per run |

Compare `critic/rewards/mean` in the printed `run.log` for each backend with
the curves above. Sampling can vary across runs.

The launcher creates a fresh directory under the working directory by default.
Use `OUTPUT_DIR` for a new run path and `CHECKPOINT_DIR` for a new absolute
checkpoint path on separate storage. `SWANLAB_MODE=offline` enables local
SwanLab logging. `RUN_TIMEOUT` defaults to `4h` per backend.
