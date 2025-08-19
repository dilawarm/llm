from __future__ import annotations

import sys
import types
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch

from llm.train.loop import Trainer, TrainingConfig
from llm.train.optim import CosineWithWarmup


def test_scheduler_warmup_and_cosine() -> None:
    # Create a dummy optimizer with a single param group
    param = torch.nn.Parameter(torch.randn(()))
    opt = torch.optim.SGD([{"params": [param], "lr": 1.0}])
    sched = CosineWithWarmup(optimizer=opt, warmup_steps=5, total_steps=20, min_lr_scale=0.1)

    lrs: list[float] = []
    for _ in range(12):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    # During warmup lr increases
    assert all(x2 >= x1 for x1, x2 in pairwise(lrs[:5]))
    # After warmup, cosine should eventually decrease
    assert lrs[6] < lrs[5]


def _write_tiny_memmaps(tmpdir: Path, vocab_size: int, seq_len: int, rows: int = 128) -> tuple[list[str], list[str]]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    tr = tmpdir / "train.npy"
    va = tmpdir / "valid.npy"
    rng = np.random.default_rng(0)
    train_arr = rng.integers(low=0, high=vocab_size, size=(rows, seq_len), dtype=np.int64)
    valid_arr = rng.integers(low=0, high=vocab_size, size=(rows // 4, seq_len), dtype=np.int64)
    np.save(tr, train_arr)
    np.save(va, valid_arr)
    return [str(tr)], [str(va)]


def test_stochastic_depth_can_be_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, valids = _write_tiny_memmaps(tmp_path, vocab_size=256, seq_len=16, rows=64)

    # Fake wandb module to avoid external calls
    class FakeRun:
        def log(self, data, step=None):
            pass

        def finish(self):
            pass

    fake_wandb = types.SimpleNamespace(init=lambda *a, **k: FakeRun())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)  # type: ignore[arg-type]

    cfg = TrainingConfig(
        vocab_size=256,
        sequence_length=16,
        d_model=64,
        n_heads=4,
        n_layers=4,
        max_steps=1,
        validate_every=1,
        tokens_per_batch=16 * 16,
        scale_tokens_after=None,
        scale_tokens_factor=1.0,
        use_amp=False,
        stochastic_depth_drop=0.0,
        stochastic_depth_drop_final=0.0,
        aux_loss_weight=0.0,
        label_smoothing=0.0,
        grad_clip_norm=1.0,
        per_param_clip_norm=None,
        lr=1e-3,
        warmup_steps=0,
        min_lr_scale=0.1,
        use_advanced_optimizer=False,
        gradient_accumulation_steps=1,
        compile_model=False,
        device="cpu",
        use_fp8_attention=False,
        prefer_muon_even_if_single_process=False,
        checkpoint_dir=str(tmp_path / "ckpt"),
        resume_from=None,
        project="test",
        run_name="disable-sd",
        train_arrays=trains,
        valid_arrays=valids,
        gradient_checkpointing=False,
        checkpoint_every=1000,
        log_hist_every=0,
    )
    trainer = Trainer(cfg)
    mask = trainer._maybe_stochastic_depth_mask()
    assert not any(mask)


def test_per_param_clip_logging_and_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, valids = _write_tiny_memmaps(tmp_path, vocab_size=256, seq_len=16, rows=64)

    # Capture logs
    calls: list[dict] = []

    class FakeRun:
        def log(self, data, step=None):
            calls.append(data)

        def finish(self):
            pass

    fake_wandb = types.SimpleNamespace(init=lambda *a, **k: FakeRun())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)  # type: ignore[arg-type]

    clip_val = 0.25
    cfg = TrainingConfig(
        vocab_size=256,
        sequence_length=16,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_steps=2,
        validate_every=10,
        tokens_per_batch=16 * 16,
        scale_tokens_after=None,
        scale_tokens_factor=1.0,
        use_amp=False,
        stochastic_depth_drop=0.0,
        stochastic_depth_drop_final=0.0,
        aux_loss_weight=0.0,
        label_smoothing=0.0,
        grad_clip_norm=1.0,
        per_param_clip_norm=clip_val,
        lr=1e-3,
        warmup_steps=0,
        min_lr_scale=0.1,
        use_advanced_optimizer=False,
        gradient_accumulation_steps=1,
        compile_model=False,
        device="cpu",
        use_fp8_attention=False,
        prefer_muon_even_if_single_process=False,
        checkpoint_dir=str(tmp_path / "ckpt"),
        resume_from=None,
        project="test",
        run_name="per-param-clip",
        train_arrays=trains,
        valid_arrays=valids,
        gradient_checkpointing=False,
        checkpoint_every=1000,
        log_hist_every=0,
    )
    trainer = Trainer(cfg)
    trainer.train()

    # Find last log dict that contains gradient metrics
    grad_logs = [d for d in calls if any(k.startswith("grad/") for k in d.keys())]
    assert grad_logs, "No gradient logs found"
    last = grad_logs[-1]
    assert "grad/per_param_max" in last
    assert last["grad/per_param_max"] <= clip_val + 1e-5


def test_logs_include_loss_ema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trains, valids = _write_tiny_memmaps(tmp_path, vocab_size=256, seq_len=16, rows=64)

    calls: list[dict] = []

    class FakeRun:
        def log(self, data, step=None):
            calls.append(data)

        def finish(self):
            pass

    fake_wandb = types.SimpleNamespace(init=lambda *a, **k: FakeRun())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)  # type: ignore[arg-type]

    cfg = TrainingConfig(
        vocab_size=256,
        sequence_length=16,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_steps=3,
        validate_every=10,
        tokens_per_batch=16 * 16,
        scale_tokens_after=None,
        scale_tokens_factor=1.0,
        use_amp=False,
        stochastic_depth_drop=0.0,
        stochastic_depth_drop_final=0.0,
        aux_loss_weight=0.0,
        label_smoothing=0.0,
        grad_clip_norm=1.0,
        per_param_clip_norm=0.5,
        lr=1e-3,
        warmup_steps=0,
        min_lr_scale=0.1,
        use_advanced_optimizer=False,
        gradient_accumulation_steps=1,
        compile_model=False,
        device="cpu",
        use_fp8_attention=False,
        prefer_muon_even_if_single_process=False,
        checkpoint_dir=str(tmp_path / "ckpt"),
        resume_from=None,
        project="test",
        run_name="ema-logs",
        train_arrays=trains,
        valid_arrays=valids,
        gradient_checkpointing=False,
        checkpoint_every=1000,
        log_hist_every=0,
    )
    trainer = Trainer(cfg)
    trainer.train()

    # Ensure at least one log entry contains the EMA loss
    ema_logs = [d for d in calls if "train/loss_ema" in d]
    assert ema_logs, "EMA loss not logged"
