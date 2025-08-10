from __future__ import annotations

import torch
from torch import nn

from llm.model import GatedUNetTransformer


def test_model_forward_cpu_shapes() -> None:
    torch.manual_seed(0)
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=256, ffn_hidden_size=1024, max_seq_len=64)
    # reduce size for CPU test speed
    model.vocab_size = 128
    model.token_embedding = nn.Embedding(model.vocab_size, model.hidden_size)
    # lm_head has a SpectralScaledLinear; replace its inner linear for CPU test
    model.lm_head.linear = nn.Linear(model.hidden_size, model.vocab_size, bias=False)

    bsz, seqlen = 2, 32
    x = torch.randint(0, model.vocab_size, (bsz, seqlen), dtype=torch.long)
    logits, entropy = model(x)
    assert logits.shape == (bsz, seqlen, model.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(entropy)


def test_model_backward_small_batch() -> None:
    torch.manual_seed(0)
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=128, ffn_hidden_size=512, max_seq_len=32)
    model.vocab_size = 64
    model.token_embedding = nn.Embedding(model.vocab_size, model.hidden_size)
    model.lm_head.linear = nn.Linear(model.hidden_size, model.vocab_size, bias=False)

    bsz, seqlen = 2, 16
    x = torch.randint(0, model.vocab_size, (bsz, seqlen), dtype=torch.long)
    y = torch.randint(0, model.vocab_size, (bsz, seqlen), dtype=torch.long)
    logits, _ = model(x)
    loss = nn.CrossEntropyLoss()(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    # ensure some gradients exist
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
