from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llm.cli.train import main as train_main
from llm.data.prepare import tokenize_and_pack_to_npy
from llm.data.tokenizer import SimpleBPETokenizer
from llm.train.loop import Trainer, TrainingConfig


def _tiny_corpus(path: Path) -> None:
    texts = [
        "Hello world! This is a tiny test.",
        "Another line; with punctuation... and numbers 12345.",
        "Newlines and unicode ✓ — emojis 😀 are fine.",
    ]
    path.write_text("\n".join(texts * 100), encoding="utf-8")


def test_cli_train_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Prepare cached arrays
    train_txt = tmp_path / "train.txt"
    valid_txt = tmp_path / "valid.txt"
    _tiny_corpus(train_txt)
    _tiny_corpus(valid_txt)
    tok = SimpleBPETokenizer(vocab_size=2048)
    train_arrays = tokenize_and_pack_to_npy([str(train_txt)], tok, sequence_length=32, output_dir=str(tmp_path / "cache" / "train"))
    valid_arrays = tokenize_and_pack_to_npy([str(valid_txt)], tok, sequence_length=32, output_dir=str(tmp_path / "cache" / "valid"))

    # Fake wandb module with Histogram support
    calls: list[tuple[int | None, dict[str, Any]]] = []

    class FakeRun:
        def log(self, data: dict[str, Any], step: int | None = None) -> None:
            calls.append((step, data))

        def finish(self) -> None:
            """No-op"""

    class FakeWandb:
        def __init__(self) -> None:
            """Provide minimal Histogram and init APIs"""

        def init(self, *a, **k) -> FakeRun:  # type: ignore[override]
            return FakeRun()

        class Histogram:  # type: ignore[override]
            def __init__(self, values: np.ndarray, num_bins: int = 64) -> None:
                self.values = values
                self.num_bins = num_bins

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb())  # type: ignore[arg-type]
    monkeypatch.setenv("WANDB_DISABLED", "false")

    code = train_main(
        [
            "--train-arrays",
            *train_arrays,
            "--valid-arrays",
            *valid_arrays,
            "--vocab-size",
            "2048",
            "--seq-len",
            "32",
            "--d-model",
            "128",
            "--n-heads",
            "4",
            "--n-layers",
            "8",
            "--max-steps",
            "4",
            "--validate-every",
            "2",
            "--tokens-per-batch",
            "128",
            "--grad-accum",
            "2",
            "--no-compile",
            "--log-hist-every",
            "2",
        ]
    )
    assert code == 0
    # Ensure histogram logs occurred at least once
    has_hist = any(any(k.startswith("hist/") for k in d.keys()) for _s, d in calls)
    assert has_hist


def test_gradient_accumulation_and_dynamic_scaling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Disable wandb
    monkeypatch.setenv("WANDB_DISABLED", "true")
    corpus = tmp_path / "tiny.txt"
    _tiny_corpus(corpus)
    tok = SimpleBPETokenizer(vocab_size=1024)
    arrays = tokenize_and_pack_to_npy([str(corpus)], tok, sequence_length=32, output_dir=str(tmp_path / "cache"))

    cfg = TrainingConfig(
        vocab_size=1024,
        sequence_length=32,
        d_model=128,
        n_heads=4,
        n_layers=8,
        max_steps=3,
        validate_every=10,
        tokens_per_batch=64,  # BS=2
        scale_tokens_after=2,
        scale_tokens_factor=2.0,
        gradient_accumulation_steps=2,
        use_amp=False,
        train_arrays=arrays,
        valid_arrays=arrays,
        compile_model=False,
    )
    tr = Trainer(cfg)
    # Before training
    bs_before = tr.train_loader.batch_size
    state = tr.train()
    bs_after = tr.train_loader.batch_size
    assert state["global_step"] == 3
    assert bs_before == 2
    # After scaling by factor 2, tokens_per_batch doubles -> batch size doubles
    assert bs_after == 4
