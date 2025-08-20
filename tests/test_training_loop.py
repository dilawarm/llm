from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from llm.data.prepare import tokenize_and_pack_to_npy
from llm.data.tokenizer import SimpleBPETokenizer
from llm.train.loop import Trainer, TrainingConfig, compute_batch_size


def _write_corpus(path: Path) -> None:
    texts = [
        "Hello world! This is a tiny test.",
        "Another line; with punctuation... and numbers 12345.",
        "Newlines and unicode ✓ — emojis 😀 are fine.",
    ]
    path.write_text("\n".join(texts * 100), encoding="utf-8")


def test_pretokenize_and_cache_npy(tmp_path: Path) -> None:
    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)

    out_dir = tmp_path / "cache"
    tok = SimpleBPETokenizer(vocab_size=2048)
    npy_paths = tokenize_and_pack_to_npy(
        text_files=[str(corpus)],
        tokenizer=tok,
        sequence_length=16,
        output_dir=str(out_dir),
    )

    assert npy_paths, "No .npy files produced"
    for p in npy_paths:
        arr = np.load(p, mmap_mode="r")
        assert arr.dtype == np.int64
        assert arr.ndim == 2 and arr.shape[1] == 16

        st = Path(p).stat()
        assert st.st_size < 10 * 1024 * 1024


def test_dynamic_batch_size_from_tokens_per_batch() -> None:
    assert compute_batch_size(tokens_per_batch=64, sequence_length=32) == 2
    assert compute_batch_size(tokens_per_batch=1, sequence_length=128) == 1


def test_training_loop_end_to_end_small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {"logs": []}

    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            calls["logs"].append((step, data))

        def finish(self) -> None:
            """No-op"""

    fake_wandb = type("NS", (), {"init": lambda *a, **k: FakeRun()})()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    train_txt = tmp_path / "train.txt"
    valid_txt = tmp_path / "valid.txt"
    _write_corpus(train_txt)
    _write_corpus(valid_txt)

    cache_dir = tmp_path / "cache"
    tok = SimpleBPETokenizer(vocab_size=2048)
    train_arrays = tokenize_and_pack_to_npy([str(train_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "train"))
    valid_arrays = tokenize_and_pack_to_npy([str(valid_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "valid"))
    assert train_arrays and valid_arrays

    cfg = TrainingConfig(
        vocab_size=2048,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=6,
        validate_every=2,
        tokens_per_batch=128,
        use_amp=False,
        stochastic_depth_drop=0.0,
        aux_loss_weight=0.1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        train_arrays=train_arrays,
        valid_arrays=valid_arrays,
        compile_model=False,
    )
    trainer = Trainer(cfg)
    state = trainer.train()

    assert state["global_step"] == cfg.max_steps
    assert state["best_val_loss"] > 0.0
    flat = {k for _step, d in calls["logs"] for k in d.keys()}
    assert {"train/loss", "batch/tokens_per_sec", "batch/size"}.issubset(flat)
    assert any("val/loss" in d for _s, d in calls["logs"])


def test_time_budget_triggers_final_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int | None, dict[str, Any]]] = []

    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            calls.append((step, data))

        def finish(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda *a, **k: FakeRun()))

    train_txt = tmp_path / "train.txt"
    valid_txt = tmp_path / "valid.txt"
    _write_corpus(train_txt)
    _write_corpus(valid_txt)
    tok = SimpleBPETokenizer(vocab_size=512)
    cache_dir = tmp_path / "cache"
    train_arrays = tokenize_and_pack_to_npy([str(train_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "train"))
    valid_arrays = tokenize_and_pack_to_npy([str(valid_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "valid"))

    times = [0.0, 0.01, 10.0]

    def fake_time() -> float:
        return times.pop(0) if times else 10.0

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=64,
        n_heads=4,
        n_layers=4,
        max_steps=1000,
        validate_every=99999,
        tokens_per_batch=64,
        use_amp=False,
        stochastic_depth_drop=0.0,
        aux_loss_weight=0.0,
        checkpoint_dir=str(tmp_path / "ckpts"),
        train_arrays=train_arrays,
        valid_arrays=valid_arrays,
        compile_model=False,
        max_duration_seconds=1.0,
    )
    trainer = Trainer(cfg)
    trainer._time = fake_time
    state = trainer.train()

    assert state["global_step"] < cfg.max_steps
    assert any("val/loss" in d for _s, d in calls)
    assert any("time/elapsed_min" in d for _s, d in calls)


def test_auxiliary_loss_and_stochastic_depth_reporting(tmp_path: Path) -> None:
    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)
    tok = SimpleBPETokenizer(vocab_size=512)
    arrays = tokenize_and_pack_to_npy([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"))

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=1,
        validate_every=100,
        tokens_per_batch=64,
        use_amp=False,
        stochastic_depth_drop=1.0,
        aux_loss_weight=0.1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        train_arrays=arrays,
        valid_arrays=arrays,
        compile_model=False,
    )
    trainer = Trainer(cfg)
    scalars = trainer._train_one_step()
    assert scalars["loss_aux"] >= 0.0
    assert scalars["num_dropped_blocks"] >= 1
    assert torch.isclose(
        torch.tensor(scalars["loss_total"]),
        torch.tensor(scalars["loss_main"]) + cfg.aux_loss_weight * torch.tensor(scalars["loss_aux"]),
        atol=1e-6,
    )


def test_checkpoint_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            pass

        def finish(self) -> None:
            pass

    fake_wandb = type("NS", (), {"init": lambda *a, **k: FakeRun()})()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)
    tok = SimpleBPETokenizer(vocab_size=512)
    arrays = tokenize_and_pack_to_npy([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"))

    ckpt_dir = tmp_path / "ckpts"
    cfg1 = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=3,
        validate_every=10,
        tokens_per_batch=64,
        use_amp=False,
        stochastic_depth_drop=0.0,
        aux_loss_weight=0.1,
        checkpoint_dir=str(ckpt_dir),
        train_arrays=arrays,
        valid_arrays=arrays,
        compile_model=False,
    )
    trainer1 = Trainer(cfg1)
    trainer1.train()

    latest = sorted(ckpt_dir.glob("step_*.pt"))[-1]
    cfg2 = TrainingConfig(**{**cfg1.__dict__, "max_steps": 5, "resume_from": str(latest)})
    trainer2 = Trainer(cfg2)
    state2 = trainer2.train()
    assert state2["global_step"] == 5
