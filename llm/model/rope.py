from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RotaryPositionalEmbedding:
    dim: int
    base: int = 10_000

    def _get_sin_cos(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.dim // 2
        inv_freq = 1.0 / (self.base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
        t = torch.arange(seq_len, device=device, dtype=dtype)
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # (T, half)
        sinusoid = torch.cat([freqs, freqs], dim=-1)  # (T, dim)
        sin = sinusoid.sin()[None, None, :, :]
        cos = sinusoid.cos()[None, None, :, :]
        return sin, cos

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Shapes: (B, H, T, D)
        assert q.shape == k.shape
        _, _, t, d = q.shape
        device, dtype = q.device, q.dtype
        assert d == self.dim
        sin, cos = self._get_sin_cos(t, device, dtype)

        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., : self.dim // 2]
            x2 = x[..., self.dim // 2 :]
            return torch.cat([-x2, x1], dim=-1)

        def apply(x: torch.Tensor) -> torch.Tensor:
            x_rot = rotate_half(x)
            return (x * cos) + (x_rot * sin)

        return apply(q), apply(k)
