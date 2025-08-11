from __future__ import annotations

import torch

from llm.model import ALiBiBias, Attention, RoPE


def test_attention_forward_shapes() -> None:
    b, s, hsz, heads = 2, 64, 256, 8
    head_dim = hsz // heads
    rope = RoPE(head_dim, max_seq_len=64)
    alibi = ALiBiBias(heads)
    attn = Attention(hsz, heads, rope, alibi, window_size=None, use_sigma_reparam=True)
    x = torch.randn(b, s, hsz)
    y, ent = attn(x)
    assert y.shape == (b, s, hsz)
    assert ent.ndim == 0
