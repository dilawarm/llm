from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from llm.train.loop import Trainer, TrainingConfig


def _write_tiny_memmaps(tmpdir: Path, vocab_size: int, seq_len: int, rows: int = 256) -> tuple[list[str], list[str]]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    tr = tmpdir / "train.npy"
    va = tmpdir / "valid.npy"
    rng = np.random.default_rng(0)
    train_arr = rng.integers(low=0, high=vocab_size, size=(rows, seq_len), dtype=np.int64)
    valid_arr = rng.integers(low=0, high=vocab_size, size=(rows // 4, seq_len), dtype=np.int64)
    np.save(tr, train_arr)
    np.save(va, valid_arr)
    return [str(tr)], [str(va)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for perf flags")
def test_dataloader_perf_flags_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, valids = _write_tiny_memmaps(tmp_path, vocab_size=1024, seq_len=64)

    # Disable wandb
    monkeypatch.setenv("WANDB_DISABLED", "true")

    cfg = TrainingConfig(
        vocab_size=1024,
        sequence_length=64,
        d_model=128,
        n_heads=4,
        n_layers=4,
        max_steps=1,
        validate_every=10,
        tokens_per_batch=64 * 8,
        use_amp=True,
        train_arrays=trains,
        valid_arrays=valids,
        compile_model=False,
        # new perf fields
        dataloader_num_workers=8,
        prefetch_batches=4,
        pin_memory=True,
        persistent_workers=True,
        auto_scale_batch=False,
    )
    tr = Trainer(cfg)
    loader = tr.train_loader
    assert getattr(loader, "_prefetch_factor", 0) >= 4
    assert getattr(loader, "pin_memory", False)
    # DataLoader exposes num_workers and persistent_workers attributes
    assert getattr(loader, "num_workers", 0) == 8
    assert getattr(loader, "persistent_workers", False) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for auto scaling test")
def test_auto_scale_batch_increases_when_memory_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, valids = _write_tiny_memmaps(tmp_path, vocab_size=1024, seq_len=64)

    # Disable wandb
    monkeypatch.setenv("WANDB_DISABLED", "true")

    cfg = TrainingConfig(
        vocab_size=1024,
        sequence_length=64,
        d_model=128,
        n_heads=4,
        n_layers=2,
        max_steps=6,
        validate_every=100,
        tokens_per_batch=64 * 8,
        use_amp=True,
        train_arrays=trains,
        valid_arrays=valids,
        compile_model=False,
        dataloader_num_workers=4,
        prefetch_batches=4,
        auto_scale_batch=True,
        auto_scale_interval=2,
        target_mem_fraction=0.95,
        scale_up_factor=1.2,
    )

    tr = Trainer(cfg)

    # Monkeypatch memory stats to simulate low utilization (< target), so we scale up
    def fake_mem_stats() -> tuple[float, float, float]:
        # allocated_gb, reserved_gb, total_gb
        return (10.0, 20.0, 94.0)

    monkeypatch.setattr(tr, "_memory_stats_gb", fake_mem_stats, raising=True)

    before = tr.current_tokens_per_batch
    tr.train()  # will run 6 steps and trigger autoscale at steps 2,4,6
    after = tr.current_tokens_per_batch
    assert after > before
