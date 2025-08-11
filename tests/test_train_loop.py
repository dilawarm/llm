from __future__ import annotations

import os
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

import llm.data as data_mod
import llm.train as train_mod
from llm.model import GatedUNetTransformer
from llm.train import TrainConfig, train


def test_train_one_step_cpu_fast() -> None:
    # Tiny synthetic dataset
    with tempfile.TemporaryDirectory() as td:
        train_path = os.path.join(td, "train.npy")
        valid_path = os.path.join(td, "valid.npy")
        np.save(train_path, np.random.randint(0, 128, size=(512,), dtype=np.int64))
        np.save(valid_path, np.random.randint(0, 128, size=(512,), dtype=np.int64))

        # Monkeypatch wandb to no-op for speed
        class _NoOpWandb:
            def __init__(self) -> None:
                self.run = SimpleNamespace(start_time=time.time())

            def init(self, *args: object, **kwargs: object) -> _NoOpWandb:
                self.run = SimpleNamespace(start_time=time.time())
                return self

            def log(self, *args: object, **kwargs: object) -> None:
                return None

        train_mod.wandb = _NoOpWandb()  # type: ignore[assignment]

        # Monkeypatch model+opts to a very small CPU model
        def _small_create_model_and_opt(_: TrainConfig) -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.optim.Optimizer]:
            m = GatedUNetTransformer(num_layers=16, num_heads=4, hidden_size=64, ffn_hidden_size=256, max_seq_len=16)
            m.vocab_size = 128
            m.token_embedding = torch.nn.Embedding(m.vocab_size, m.hidden_size)
            m.lm_head.linear = torch.nn.Linear(m.hidden_size, m.vocab_size, bias=False)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
            return m, opt, opt

        train_mod.create_model_and_opt = _small_create_model_and_opt  # type: ignore[assignment]

        # Monkeypatch dataloader to avoid multiprocessing
        def _dl(
            path: str,
            batch_size: int,
            packing: data_mod.PackingConfig,
            num_workers: int = 0,
            pin_memory: bool = False,
        ) -> data_mod.DataLoader[tuple[torch.Tensor, torch.Tensor]]:
            return data_mod.create_dataloader(path, batch_size=batch_size, packing=packing, num_workers=0, pin_memory=False)

        train_mod.create_dataloader = _dl  # type: ignore[assignment]

        cfg = TrainConfig(
            train_path=train_path,
            valid_path=valid_path,
            seq_len=16,
            batch_size_start=2,
            batch_size_after=2,
            grad_accum_steps=1,
            max_steps=1,
            log_every=1,
            val_every=100,
            save_every=1000,
            device="cuda",
            bf16=False,
            compile=False,
        )

        # Should run a couple of steps on CPU quickly
        train(cfg)
