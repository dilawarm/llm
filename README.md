## llm

Train a U‑Net Transformer on OpenWebText using PyTorch. Data is pretokenized to `.npy` arrays.

### Architecture
- 16‑layer hybrid U‑Net Transformer (d_model=1024, 8 heads, seq_len=512)
- U‑Net skip connections: layers 1–8 mix into 9–16 with learned gates
- Attention: sliding‑window MHA (early layers, window=256), MQA (later layers), RoPE
- FFN: Squared‑ReLU with learned exponent, adaptive width (4× → 2.5×)
- Training: Muon optimizer, cosine LR+warmup, AMP (bfloat16), FP8 attention, gradient checkpointing, `torch.compile`
- Logging: Weights & Biases (opt‑out)

### Quickstart
Python 3.13. Use `uv` or your own environment.

1) Install
```bash
uv sync --all-extras
```

2) Put your text files here (or point to your own):
```
training_data/
  owt_train.txt
  owt_valid.txt
```

3) Pretokenize -> `.npy`
```bash
# Defaults: training_data/*.txt -> cache/*.npy
uv run pretokenize-owt

4) Train
```bash
# Uses cache/owt_train.npy and cache/owt_valid.npy by default
uv run python -m llm.cli.train \
  --vocab-size 50257 \
  --seq-len 512 \
  --d-model 1024 \
  --n-heads 8 \
  --n-layers 16

# Or pass arrays directly
uv run python -m llm.cli.train \
  --train-arrays cache/owt_train.npy \
  --valid-arrays cache/owt_valid.npy \
  --vocab-size 50257
```

Notes:
- AMP (bfloat16), gradient checkpointing, and `torch.compile` are enabled by default
- FP8 attention requires `transformer-engine` (Linux, supported GPU); falls back to standard kernels otherwise
- Disable W&B: `WANDB_DISABLED=true`
- Toggle compilation: `--no-compile`

### Tests
```bash
uv run pytest -q
```

### Tips
- Use a GPU. CPU works but is slow.
- If you hit OOM, lower `--tokens-per-batch` (gradient checkpointing is already on by default).
- Resume training: `--resume path/to/checkpoint.pt`
