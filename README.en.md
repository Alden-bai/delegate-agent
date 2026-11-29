# delegate-agent — Post-training for multi-step personal assistant tasks in apps

## Run a CPU training check

On Linux, install Python 3.12 and uv. From the repository root, run:

```bash
git submodule update --init --recursive
bash scripts/setup_training.sh cpu
.venv-training/bin/python -m harness_awm.training.smoke --output runs/cpu-smoke
```

The check creates a small model locally and runs supervised fine-tuning (SFT) and GRPO. It runs offline after installation and requires no API key. Use a new output directory for each run.

## Start supervised fine-tuning on GPUs

This example uses four RTX 4090 GPUs and an NVIDIA driver that supports CUDA 12.8. Place the encoded SFT dataset in `data/sft/`, including `train.jsonl` and `report.json`. From the repository root, run:

```bash
bash scripts/setup_training.sh cu128-kernels
.venv-training/bin/python scripts/download_training_model.py --weights
.venv-training/bin/accelerate launch \
  --config_file configs/training/fsdp2-4x4090.yaml \
  -m harness_awm.training.sft \
  --model models/Qwen3.5-2B --data data/sft --output runs/sft
```
