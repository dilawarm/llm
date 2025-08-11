from __future__ import annotations

import numpy as np
import torch
from torch import nn, optim

from llm.model import GatedUNetTransformer


def _rand_batch(vocab: int = 128, seq: int = 32, batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(42)
    toks = rng.randint(0, vocab, size=(batch, seq + 1), dtype=np.int64)
    x = torch.from_numpy(toks[:, :-1].copy())
    y = torch.from_numpy(toks[:, 1:].copy())
    return x, y


def test_model_loss_is_finite_and_positive_cpu() -> None:
    device = torch.device("cuda")
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=256, ffn_hidden_size=512, max_seq_len=64)
    model.resize_vocab(128)
    model.to(device)
    x, y = _rand_batch(128, 32, 2)
    x = x.to(device)
    y = y.to(device)
    crit = nn.CrossEntropyLoss()
    logits, _ = model(x)
    loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    assert torch.isfinite(loss), f"loss should be finite, got {loss}"
    assert float(loss) > 0.0, f"loss should be > 0, got {loss}"


def test_grads_nonzero_for_key_params_cpu() -> None:
    device = torch.device("cuda")
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=256, ffn_hidden_size=512, max_seq_len=64)
    model.resize_vocab(128)
    model.to(device)
    model.train()
    x, y = _rand_batch(128, 32, 2)
    x = x.to(device)
    y = y.to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    logits, _ = model(x)
    loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    # Key params: embedding and lm_head
    emb_grad = model.token_embedding.weight.grad
    head_linear = getattr(model.lm_head, "linear", None)
    head_grad = head_linear.weight.grad if head_linear is not None else None
    assert emb_grad is not None and torch.isfinite(emb_grad).all() and emb_grad.abs().sum() > 0, "embedding grad should be nonzero and finite"
    assert head_grad is not None and torch.isfinite(head_grad).all() and head_grad.abs().sum() > 0, "lm_head grad should be nonzero and finite"
