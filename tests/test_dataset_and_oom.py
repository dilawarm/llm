from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch

from llm.data.prepare import tokenize_and_pack_to_npy
from llm.data.tokenizer import SimpleBPETokenizer
from llm.train.loop import NpyMemmapDataset, Trainer, TrainingConfig


def _tiny_lines() -> list[str]:
    return [
        "Hello world! This is a tiny test.",
        "Another line; with punctuation... and numbers 12345.",
        "Newlines and unicode ✓ — emojis 😀 are fine.",
    ]


def test_memmap_dataset_tensor_conversion_emits_no_warning(tmp_path: Path) -> None:
    # Create a tiny .npy via the same pipeline the CLI uses
    txt = tmp_path / "tiny.txt"
    txt.write_text("\n".join(_tiny_lines()), encoding="utf-8")
    tok = SimpleBPETokenizer(vocab_size=1024)
    npy_paths = tokenize_and_pack_to_npy([str(txt)], tok, sequence_length=16, output_dir=str(tmp_path))
    assert npy_paths

    ds = NpyMemmapDataset(npy_paths)

    # Converting a memmap row to a tensor should not raise the non-writable warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        t = ds[0]

    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.long
    assert t.numel() == 16


def test_oom_auto_recovers_by_reducing_tokens_per_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Prepare tiny arrays to keep runtime light; we will simulate OOM via monkeypatch
    txt = tmp_path / "tiny.txt"
    txt.write_text("\n".join(_tiny_lines() * 100), encoding="utf-8")
    tok = SimpleBPETokenizer(vocab_size=512)
    arrays = tokenize_and_pack_to_npy([str(txt)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"))

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=4,
        max_steps=3,
        validate_every=10,
        tokens_per_batch=128,  # BS=4 initially
        use_amp=False,
        train_arrays=arrays,
        valid_arrays=arrays,
        compile_model=False,
    )
    tr = Trainer(cfg)

    # Simulate first call raising CUDA OOM, second call succeeding
    calls: dict[str, int] = {"n": 0}

    def _oom_then_ok(self: Trainer) -> dict[str, float]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory simulated")
        # Minimal valid scalars for train() loop
        return {
            "loss_total": 1.0,
            "loss_main": 1.0,
            "loss_aux": 0.0,
            "num_dropped_blocks": 0.0,
            "batch_tokens_per_sec": 1.0,
            "mem/allocated_gb": 0.0,
            "mem/reserved_gb": 0.0,
            "micro_steps": 1.0,
        }

    monkeypatch.setattr(Trainer, "_train_one_step", _oom_then_ok, raising=True)

    before = tr.current_tokens_per_batch
    state = tr.train()
    after = tr.current_tokens_per_batch

    assert state["global_step"] == cfg.max_steps
    assert after < before  # trainer reduced tokens_per_batch after OOM
