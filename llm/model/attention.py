from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .rope import RotaryPositionalEmbedding


def _causal_mask(t: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, sliding_window: int | None = None) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(dim=self.head_dim)
        self.sliding_window = sliding_window

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope.apply_rope(q, k)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        causal = _causal_mask(t, x.device)
        attn_scores = attn_scores.masked_fill(~causal, float("-inf"))
        if self.sliding_window is not None:
            idx = torch.arange(t, device=x.device)
            sw_mask = (idx[None, :] - idx[:, None]).abs() <= self.sliding_window
            attn_scores = attn_scores.masked_fill(~sw_mask, float("-inf"))
        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(~attn_mask, float("-inf"))

        attn = F.softmax(attn_scores, dim=-1)
        y: torch.Tensor = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        out: torch.Tensor = self.out(y)
        return out


class MultiQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.head_dim)
        self.v_proj = nn.Linear(d_model, self.head_dim)
        self.out = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(dim=self.head_dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).unsqueeze(1).expand(b, self.num_heads, t, self.head_dim)
        v = self.v_proj(x).unsqueeze(1).expand(b, self.num_heads, t, self.head_dim)
        q, k = self.rope.apply_rope(q, k)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        causal = _causal_mask(t, x.device)
        attn_scores = attn_scores.masked_fill(~causal, float("-inf"))
        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(~attn_mask, float("-inf"))
        attn = F.softmax(attn_scores, dim=-1)
        y: torch.Tensor = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        out: torch.Tensor = self.out(y)
        return out
