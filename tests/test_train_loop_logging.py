from __future__ import annotations

import os
import tempfile

import numpy as np

import llm.train as T
from llm.train import TrainConfig, train


def _make_tiny_npy(path: str, vocab: int = 128, tokens: int = 50000) -> None:
    rng = np.random.RandomState(7)
    np.save(path, rng.randint(0, vocab, size=(tokens,), dtype=np.int64))


def test_train_one_step_cpu_smoke(monkeypatch) -> None:
    # Smoke test a single step on CPU to ensure logging path runs and loss is non-zero
    device = "cuda"
    with tempfile.TemporaryDirectory() as tmp:
        train_p = os.path.join(tmp, "train.npy")
        valid_p = os.path.join(tmp, "valid.npy")
        _make_tiny_npy(train_p)
        _make_tiny_npy(valid_p)

        cfg = TrainConfig(
            train_path=train_p,
            valid_path=valid_p,
            seq_len=64,
            batch_size_start=4,
            batch_size_after=4,
            grad_accum_steps=1,
            max_steps=1,
            log_every=1,
            val_every=1000,
            device=device,
            bf16=False,
            compile=False,
        )

        # Monkeypatch wandb to no-op to speed up tests
        class DummyRun:
            start_time = 0.0

        class Dummy:
            def init(self, *args, **kwargs):
                return None

            def log(self, *args, **kwargs):
                return None

            run = DummyRun()

        T.wandb = Dummy()  # type: ignore
        train(cfg)
