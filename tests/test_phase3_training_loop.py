from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from llm.data.prepare import tokenize_and_pack_to_shards
from llm.data.tokenizer import SimpleBPETokenizer
from llm.train.loop import Trainer, TrainingConfig, compute_batch_size


def _write_corpus(path: Path) -> None:
    texts = [
        "Hello world! This is a tiny test.",
        "Another line; with punctuation... and numbers 12345.",
        "Newlines and unicode ✓ — emojis 😀 are fine.",
    ]
    path.write_text("\n".join(texts * 100), encoding="utf-8")


def test_pretokenize_and_cache_shards(tmp_path: Path) -> None:
    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)

    out_dir = tmp_path / "cache"
    tok = SimpleBPETokenizer(vocab_size=2048)
    shard_paths = tokenize_and_pack_to_shards(
        text_files=[str(corpus)],
        tokenizer=tok,
        sequence_length=16,
        output_dir=str(out_dir),
        shard_rows=64,
    )

    assert shard_paths, "No shards produced"
    for p in shard_paths:
        t = torch.load(p)
        assert isinstance(t, torch.Tensor)
        assert t.dtype == torch.long
        assert t.ndim == 2 and t.shape[1] == 16
        # sanity: shard file should be reasonably small (not hundreds of MB) for tiny test corpus
        st = Path(p).stat()
        assert st.st_size < 10 * 1024 * 1024, "Shard file unexpectedly large; likely saved a view with huge storage"


def test_dynamic_batch_size_from_tokens_per_batch() -> None:
    # 64 tokens/batch with seq_len 32 -> batch size 2
    assert compute_batch_size(tokens_per_batch=64, sequence_length=32) == 2
    # Minimum 1
    assert compute_batch_size(tokens_per_batch=1, sequence_length=128) == 1


def test_training_loop_end_to_end_small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake wandb to capture logs
    calls: dict[str, Any] = {"logs": []}

    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            calls["logs"].append((step, data))

        def finish(self) -> None:
            """No-op"""

    fake_wandb = type("NS", (), {"init": lambda *a, **k: FakeRun()})()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    # Prepare tiny cached shards for train and valid
    train_txt = tmp_path / "train.txt"
    valid_txt = tmp_path / "valid.txt"
    _write_corpus(train_txt)
    _write_corpus(valid_txt)

    cache_dir = tmp_path / "cache"
    tok = SimpleBPETokenizer(vocab_size=2048)
    train_shards = tokenize_and_pack_to_shards([str(train_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "train"), shard_rows=64)
    valid_shards = tokenize_and_pack_to_shards([str(valid_txt)], tok, sequence_length=32, output_dir=str(cache_dir / "valid"), shard_rows=64)
    assert train_shards and valid_shards

    cfg = TrainingConfig(
        vocab_size=2048,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=6,
        validate_every=2,
        tokens_per_batch=128,  # batch size 4
        use_amp=False,
        stochastic_depth_drop=0.0,
        aux_loss_weight=0.1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        train_shards=train_shards,
        valid_shards=valid_shards,
        compile_model=False,
        device="cuda",
    )
    trainer = Trainer(cfg)
    state = trainer.train()

    assert state["global_step"] == cfg.max_steps
    assert state["best_val_loss"] > 0.0
    # Ensure logs captured core metrics
    flat = {k for _step, d in calls["logs"] for k in d.keys()}
    assert {"train/loss", "batch/tokens_per_sec", "batch/size"}.issubset(flat)
    assert any("val/loss" in d for _s, d in calls["logs"])  # some validation logs


def test_auxiliary_loss_and_stochastic_depth_reporting(tmp_path: Path) -> None:
    # Create tiny shards
    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)
    tok = SimpleBPETokenizer(vocab_size=512)
    shards = tokenize_and_pack_to_shards([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"), shard_rows=64)

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=1,
        validate_every=100,
        tokens_per_batch=64,  # batch size 2
        use_amp=False,
        stochastic_depth_drop=1.0,  # force dropping
        aux_loss_weight=0.1,
        checkpoint_dir=str(tmp_path / "ckpts"),
        train_shards=shards,
        valid_shards=shards,
        compile_model=False,
        device="cuda",
    )
    trainer = Trainer(cfg)
    # Run a single step and capture returned scalars
    scalars = trainer._train_one_step()
    assert scalars["loss_aux"] >= 0.0
    assert scalars["num_dropped_blocks"] >= 1
    # Weighted total loss calculation
    assert torch.isclose(
        torch.tensor(scalars["loss_total"]),
        torch.tensor(scalars["loss_main"]) + cfg.aux_loss_weight * torch.tensor(scalars["loss_aux"]),
        atol=1e-6,
    )


def test_checkpoint_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake wandb to avoid network
    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            pass

        def finish(self) -> None:
            pass

    fake_wandb = type("NS", (), {"init": lambda *a, **k: FakeRun()})()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    # Shards
    corpus = tmp_path / "tiny.txt"
    _write_corpus(corpus)
    tok = SimpleBPETokenizer(vocab_size=512)
    shards = tokenize_and_pack_to_shards([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"), shard_rows=64)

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
        train_shards=shards,
        valid_shards=shards,
        compile_model=False,
        device="cuda",
    )
    trainer1 = Trainer(cfg1)
    trainer1.train()

    # Resume
    latest = sorted(ckpt_dir.glob("step_*.pt"))[-1]
    cfg2 = TrainingConfig(**{**cfg1.__dict__, "max_steps": 5, "resume_from": str(latest)})
    trainer2 = Trainer(cfg2)
    state2 = trainer2.train()
    assert state2["global_step"] == 5
