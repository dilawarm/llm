from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm.train.loop import Trainer, TrainingConfig
from llm.train.losses import cross_entropy_with_label_smoothing


def test_ce_without_smoothing_matches_torch() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 8, 32, dtype=torch.float32)
    targets = torch.randint(0, 32, (4, 8), dtype=torch.long)

    ours = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.0)
    torch_ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    assert torch.allclose(ours, torch_ce, atol=1e-6)


@pytest.mark.parametrize("smoothing", [0.05, 0.1, 0.2])
def test_ce_with_smoothing_matches_torch(smoothing: float) -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 64, dtype=torch.float32)
    targets = torch.randint(0, 64, (3, 5), dtype=torch.long)

    ours = cross_entropy_with_label_smoothing(logits, targets, smoothing=smoothing)
    torch_ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        label_smoothing=smoothing,
    )
    assert torch.allclose(ours, torch_ce, atol=1e-6)


def test_ce_does_not_allocate_dense_true_dist(monkeypatch: pytest.MonkeyPatch) -> None:
    # Guard against accidental use of torch.zeros_like inside the CE helper
    called: dict[str, int] = {"zeros_like": 0}

    original = torch.zeros_like

    def _wrapped(*args: Any, **kwargs: Any):  # type: ignore[no-untyped-def]
        called["zeros_like"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", _wrapped)

    logits = torch.randn(2, 3, 128)
    targets = torch.randint(0, 128, (2, 3))
    _ = cross_entropy_with_label_smoothing(logits, targets, smoothing=0.1)

    # Implementation should not rely on zeros_like to build a dense target
    assert called["zeros_like"] == 0


def _write_small_npy(tmp_path: Path, seq_len: int = 32, rows: int = 64) -> list[str]:
    arr = np.random.randint(0, 1000, size=(rows, seq_len), dtype=np.int64)
    out = tmp_path / "arr.npy"
    np.save(out, arr)
    return [str(out)]


def test_trainer_recovers_after_cuda_oom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train = _write_small_npy(tmp_path)
    valid = _write_small_npy(tmp_path)

    cfg = TrainingConfig(
        vocab_size=1000,
        sequence_length=32,
        d_model=64,
        n_heads=4,
        n_layers=4,
        max_steps=2,
        validate_every=1,
        tokens_per_batch=32 * 8,  # initial batch size 8
        scale_tokens_after=None,
        use_amp=False,
        gradient_accumulation_steps=1,
        compile_model=False,
        project="test",
        run_name="oom-recover",
        train_arrays=train,
        valid_arrays=valid,
        gradient_checkpointing=False,
        checkpoint_every=1000,
        log_hist_every=0,
        use_fp8_attention=False,
        prefer_muon_even_if_single_process=True,
    )

    tr = Trainer(cfg)

    calls: dict[str, int] = {"count": 0}

    def maybe_oom_once(self: Trainer) -> dict[str, float]:
        calls["count"] += 1
        if calls["count"] == 1:
            raise torch.OutOfMemoryError("simulated")
        return {
            "loss_total": 1.0,
            "loss_main": 1.0,
            "loss_aux": 1.0,
            "num_dropped_blocks": 0.0,
            "batch_tokens_per_sec": 1.0,
            "mem/allocated_gb": 0.0,
            "mem/reserved_gb": 0.0,
            "micro_steps": 1.0,
        }

    monkeypatch.setattr(Trainer, "_train_one_step", maybe_oom_once, raising=True)

    before = tr.current_tokens_per_batch
    state = tr.train()
    after = tr.current_tokens_per_batch

    assert state["global_step"] >= 1
    assert after < before  # halved upon OOM
