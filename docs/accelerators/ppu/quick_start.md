# Qwen3-0.6B GRPO on eight PPUs

Follow the [installation guide](install_guidance.md) and allocate devices 0–7 on
one PPU-ZW810E host. Run the commands below from the plugin root. In the image,
run `cd /opt/verl-ppu/plugin` first.

## Prepare the model and dataset

```bash
export VERL_SOURCE=${VERL_SOURCE:-/path/to/verl-v0.9.1}
export MODEL_DIR=/models/Qwen3-0.6B
export DATA_DIR=/data/gsm8k
```

If the model and GSM8K Parquet files are not already staged, prepare them on a
host with network access:

```bash
hf download Qwen/Qwen3-0.6B --local-dir "$MODEL_DIR"
python3 "$VERL_SOURCE/examples/data_preprocess/gsm8k.py" --local_save_dir "$DATA_DIR"
```

## Run GRPO

Choose one backend. Each run uses eight PPUs and SGLang for 100 steps by default.

```bash
bash scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh fsdp
# Or use Megatron:
bash scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh megatron
```

Compare `critic/rewards/mean` in `run.log` with the [reference curves](benchmarks/qwen3_0_6b_gsm8k_grpo.md).
