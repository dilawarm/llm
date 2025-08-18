from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from llm.data.prepare import tokenize_and_pack_to_npy
from llm.data.tokenizer import SimpleBPETokenizer
from llm.train.loop import Trainer, TrainingConfig


def _make_single_batch_arrays(tmp_path: Path, seq_len: int, batch_size: int) -> tuple[list[str], np.ndarray]:
    # Create a small text and pack to npy
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("hello world\n" * 1000, encoding="utf-8")
    tok = SimpleBPETokenizer(vocab_size=512)
    paths = tokenize_and_pack_to_npy([str(corpus)], tok, sequence_length=seq_len, output_dir=str(tmp_path / "cache"))
    assert paths, "Expected at least one npy file"
    # Load first npy and construct an array with exactly `batch_size` rows by repeating the first row
    arr = np.load(paths[0], mmap_mode="r")
    assert arr.shape[1] == seq_len
    first = np.array(arr[0:1], copy=True)
    single_batch = np.repeat(first, repeats=batch_size, axis=0)
    out_path = tmp_path / "single_batch.npy"
    np.save(out_path, single_batch.astype(np.int64, copy=False))
    return [str(out_path)], single_batch


def test_single_minibatch_overfit_training_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake wandb to record logs
    calls: list[tuple[int | None, dict[str, Any]]] = []

    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            calls.append((step, data))

        def finish(self) -> None:
            """No-op"""

    class FakeWandb:
        def init(self, *args: Any, **kwargs: Any) -> FakeRun:  # type: ignore[override]
            return FakeRun()

    # Enable wandb by default
    monkeypatch.setitem(sys.modules, "wandb", FakeWandb())  # type: ignore[arg-type]
    monkeypatch.delenv("WANDB_DISABLED", raising=False)

    torch.manual_seed(0)
    seq_len = 64
    batch_size = 4
    train_arrays, _ = _make_single_batch_arrays(tmp_path, seq_len=seq_len, batch_size=batch_size)

    cfg = TrainingConfig(
        vocab_size=512,
        sequence_length=seq_len,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=600,
        validate_every=10_000,  # avoid validation cost
        tokens_per_batch=seq_len * batch_size,  # ensures batch_size rows consumed per step
        use_amp=False,  # CLI default is off unless flag provided
        stochastic_depth_drop=0.0,
        aux_loss_weight=0.0,  # hyperparameter override for overfit
        label_smoothing=0.0,  # hyperparameter override for overfit
        grad_clip_norm=1.0,
        compile_model=True,  # match train.py default (compile on; fallback safe)
        checkpoint_dir=str(tmp_path / "ckpt"),
        train_arrays=train_arrays,
        valid_arrays=train_arrays,
        use_advanced_optimizer=True,  # match train.py default
        use_fp8_attention=True,  # match feature toggle; gated internally on availability
        # keep prefer_muon_even_if_single_process default (False) like CLI unless flag passed
    )
    trainer = Trainer(cfg)
    state = trainer.train()
    assert state["global_step"] == cfg.max_steps

    # Inspect last logged training loss
    train_losses = [d["train/loss"] for _s, d in calls if "train/loss" in d]
    assert train_losses, "No training loss logged"
    final_loss = train_losses[-1]
    assert final_loss < 0.02, f"Final loss not near zero: {final_loss}"

    # Verify feature flags were logged (compile, fp8, optimizer kind)
    feature_logs = [d for _s, d in calls if any(k.startswith("features/") for k in d.keys())]
    assert feature_logs, "No feature usage logs found"
    merged: dict[str, Any] = {}
    for entry in feature_logs:
        merged.update(entry)
    assert "features/compile_model" in merged
    assert "features/use_fp8_attention" in merged
    assert "features/advanced_optimizer" in merged

    assert merged["features/compile_model"] is True
    assert merged["features/use_fp8_attention"] is True
    assert merged["features/advanced_optimizer"] is True
