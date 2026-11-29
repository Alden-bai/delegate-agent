# delegate-agent：面向个人助手的多步应用任务后训练

## 在 CPU 上跑通训练

在 Linux 上准备 Python 3.12 和 uv，在仓库根目录运行：

```bash
git submodule update --init --recursive
bash scripts/setup_training.sh cpu
.venv-training/bin/python -m harness_awm.training.smoke --output runs/cpu-smoke
```

这条命令使用内置小模型依次运行监督微调（SFT）和 GRPO，无需下载模型或配置 API 密钥。再次运行时换一个新的输出目录。

## 在 GPU 上启动监督微调

以下命令适用于 4 张 RTX 4090 和支持 CUDA 12.8 的驱动。将已编码的 SFT 数据包放在 `data/sft/`（包含 `train.jsonl` 和 `report.json`），然后运行：

```bash
bash scripts/setup_training.sh cu128-kernels
.venv-training/bin/python scripts/download_training_model.py --weights
.venv-training/bin/accelerate launch \
  --config_file configs/training/fsdp2-4x4090.yaml \
  -m harness_awm.training.sft \
  --model models/Qwen3.5-2B --data data/sft --output runs/sft
```
