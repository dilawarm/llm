from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as ckpt

from .attention import MultiHeadAttention, MultiQueryAttention
from .ffn import SquaredReLUFFN
from .layernorm import Fp32LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_index: int, use_fp8_attention: bool = False) -> None:
        super().__init__()
        self.ln1 = Fp32LayerNorm(d_model)
        self.ln2 = Fp32LayerNorm(d_model)
        if layer_index < 8:
            self.attn: MultiHeadAttention | MultiQueryAttention = MultiHeadAttention(
                d_model=d_model,
                num_heads=n_heads,
                sliding_window=256,
                enable_flash=True,
                use_fp8=use_fp8_attention,
            )
            expansion = 4.0
        else:
            self.attn = MultiQueryAttention(d_model=d_model, num_heads=n_heads, enable_flash=True, use_fp8=use_fp8_attention)
            expansion = 2.5
        self.ffn: nn.Module = SquaredReLUFFN(d_model=d_model, expansion=expansion)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        attn_out: torch.Tensor = self.attn(self.ln1(x), attn_mask)
        h = x + attn_out
        ffn_out: torch.Tensor = self.ffn(self.ln2(h))
        h = h + ffn_out
        return h


class HybridUNetTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        seq_len: int,
        gradient_checkpointing: bool = False,
        checkpoint_every: int = 1,
        use_fp8_attention: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.use_fp8_attention = use_fp8_attention
        self.gradient_checkpointing = gradient_checkpointing
        self.checkpoint_every = max(1, int(checkpoint_every))

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model=d_model, n_heads=n_heads, layer_index=i, use_fp8_attention=use_fp8_attention) for i in range(n_layers)]
        )

        # Mixers with named gate parameters so tests can find '.gate'
        class GatedMixer(nn.Module):
            def __init__(self, d_model: int) -> None:
                super().__init__()
                self.gate = nn.Parameter(torch.full((1, 1, d_model), 0.1))

            def forward(self, skip: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
                gate_t = cast(torch.Tensor, self.gate)
                out: torch.Tensor = gate_t * skip + (1 - gate_t) * current
                return out

        self.mixers = nn.ModuleList([GatedMixer(d_model) for _ in range(n_layers // 2)])
        self.ln_f = Fp32LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.lm_head.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        h = self.tok_emb(x)
        attn_mask = None
        skip: list[torch.Tensor] = []
        # Down path: layers 1-8 store
        for i in range(8):
            if self.gradient_checkpointing and (i % self.checkpoint_every == 0):
                h = ckpt(lambda inp: self.blocks[i](inp, attn_mask), h, use_reentrant=False)
            else:
                h = self.blocks[i](h, attn_mask)
            skip.append(h)
        # Up path: layers 9-16 mix with reverse skips via learned gates
        for i in range(8, len(self.blocks)):
            if self.gradient_checkpointing and (i % self.checkpoint_every == 0):
                h = ckpt(lambda inp: self.blocks[i](inp, attn_mask), h, use_reentrant=False)
            else:
                h = self.blocks[i](h, attn_mask)
            mixer_out = self.mixers[i - 8](skip[len(self.blocks) - 1 - i], h)
            h = cast(torch.Tensor, mixer_out)
        h = self.ln_f(h)
        logits: torch.Tensor = self.lm_head(h)
        return logits
