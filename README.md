## llm

Train a transformer on OpenWebText using PyTorch. Data is pretokenized to `.npy` arrays.

### Features
- Tokenization to fixed‑length sequences (`.npy`) with GPT‑2 BPE (falls back to a simple tokenizer if HF isn’t installed)
- Model: RoPE, sliding‑window attention (early layers), multi‑query attention (later layers), skip connections with learned gates
- Training: label smoothing, optional stochastic depth, cosine LR+warmup, gradient clipping, optional FP8 attention, optional `torch.compile`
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

# Or explicitly
uv run python -m llm.cli.pretokenize \
  --files training_data/owt_train.txt training_data/owt_valid.txt \
  --sequence-length 512 --output-dir cache
```

4) Train
```bash
# Uses cache/owt_train.npy and cache/owt_valid.npy if present
uv run python -m llm.cli.train \
  --use-amp \
  --vocab-size 50257 \
  --seq-len 512 \
  --d-model 1024 --n-heads 8 --n-layers 16

# Or pass arrays directly
uv run python -m llm.cli.train \
  --train-arrays cache/owt_train.npy \
  --valid-arrays cache/owt_valid.npy
```

Notes:
- Disable W&B with `WANDB_DISABLED=true`.
- FP8 attention needs `transformer-engine` (Linux, supported GPU). Otherwise standard kernels are used.
- Toggle compilation with `--no-compile`; enable grad checkpointing with `--gradient-checkpointing`.

### Tests
```bash
uv run pytest -q
```

### Layout
- `llm/cli/`: `pretokenize.py`, `train.py`
- `llm/data/`: `tokenizer.py`, `pipeline.py`, `prepare.py`
- `llm/model/`: `attention.py`, `transformer.py`, `ffn.py`, `rope.py`, `layernorm.py`
- `llm/train/`: `loop.py`, `optim.py`, `losses.py`, `logging.py`

### Tips
- Use a GPU. CPU works but is slow.
- If you hit OOM, lower `--tokens-per-batch` or enable `--gradient-checkpointing`.
- Resume with `--resume path/to/checkpoint.pt`.
