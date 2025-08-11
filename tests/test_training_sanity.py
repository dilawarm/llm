from __future__ import annotations

import numpy as np
import torch
from torch import nn, optim

from llm.model import GatedUNetTransformer


def make_tiny_batch(vocab_size: int = 128, seq_len: int = 32, batch: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(123)
    toks = rng.randint(0, vocab_size, size=(batch, seq_len + 1), dtype=np.int64)
    x = torch.from_numpy(toks[:, :-1].copy())
    y = torch.from_numpy(toks[:, 1:].copy())
    return x, y


def test_forward_backward_step_cpu() -> None:
    device = torch.device("cuda")
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=256, ffn_hidden_size=512, max_seq_len=64)
    model.resize_vocab(128)
    model.to(device)
    model.train()

    x, y = make_tiny_batch(vocab_size=128, seq_len=32, batch=2)
    x = x.to(device)
    y = y.to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    logits, _ = model(x)
    loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    assert float(total_norm) > 0.0 and torch.isfinite(total_norm), f"Grad norm should be finite and >0, got {total_norm}"
    opt.step()


def test_overfit_single_minibatch_cpu() -> None:
    device = torch.device("cuda")
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=256, ffn_hidden_size=512, max_seq_len=64)
    model.resize_vocab(64)
    model.to(device)
    model.train()

    x, y = make_tiny_batch(vocab_size=64, seq_len=32, batch=2)
    x = x.to(device)
    y = y.to(device)
    opt = optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    initial_loss = None
    last_loss = None
    for _ in range(100):
        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if initial_loss is None:
            initial_loss = float(loss.item())
        last_loss = float(loss.item())
    assert initial_loss is not None and last_loss is not None
    # Should have decreased substantially
    assert last_loss < initial_loss * 0.9, f"Expected >90% loss drop, got {initial_loss} -> {last_loss}"
