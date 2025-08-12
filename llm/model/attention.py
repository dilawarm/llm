from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .fp8_utils import is_fp8_available
from .rope import RotaryPositionalEmbedding


def _causal_mask(t: int, device: torch.device) -> torch.Tensor:
    return torch.tril(torch.ones((t, t), device=device, dtype=torch.bool))


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        sliding_window: int | None = None,
        enable_flash: bool = True,
        use_fp8: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(dim=self.head_dim)
        self.sliding_window = sliding_window
        self.enable_flash = enable_flash
        self.use_fp8 = use_fp8 and is_fp8_available()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        input_dtype = x.dtype
        x_proj = x if x.dtype == self.qkv.weight.dtype else x.to(self.qkv.weight.dtype)
        qkv = self.qkv(x_proj)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope.apply_rope(q, k)

        if self.use_fp8:
            y = _fp8_attention_self(q, k, v, attn_mask)
        elif self.sliding_window is not None:
            # Build sliding window mask combined with causal; SDPA bool mask uses True to mask
            idx = torch.arange(t, device=x.device)
            sw_mask_2d = (idx[None, :] - idx[:, None]).abs() <= self.sliding_window
            causal = _causal_mask(t, x.device)
            keep = sw_mask_2d & causal
            keep_b = keep.view(1, 1, t, t)
            sdpa_bool_mask = ~keep_b if attn_mask is None else (~keep_b | (~attn_mask))
            # FlashAttention does not support arbitrary masks; force math kernel
            y = _sdpa(q, k, v, attn_mask=sdpa_bool_mask, is_causal=False, enable_flash=False)
        else:
            # If an external mask is provided, disable flash to ensure kernel availability
            use_flash = self.enable_flash and (attn_mask is None)
            y = _sdpa(q, k, v, attn_mask=attn_mask, is_causal=True, enable_flash=use_flash)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        out: torch.Tensor = self.out(y)
        if out.dtype != input_dtype:
            out = out.to(input_dtype)
        return out


class MultiQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, enable_flash: bool = True, use_fp8: bool = False) -> None:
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
        self.enable_flash = enable_flash
        self.use_fp8 = use_fp8 and is_fp8_available()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        input_dtype = x.dtype
        x_proj = x if x.dtype == self.q_proj.weight.dtype else x.to(self.q_proj.weight.dtype)
        q = self.q_proj(x_proj).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_proj).unsqueeze(1).expand(b, self.num_heads, t, self.head_dim)
        v = self.v_proj(x_proj).unsqueeze(1).expand(b, self.num_heads, t, self.head_dim)
        q, k = self.rope.apply_rope(q, k)

        if self.use_fp8:
            y = _fp8_attention_self(q, k, v, attn_mask)
        else:
            use_flash = self.enable_flash and (attn_mask is None)
            y = _sdpa(q, k, v, attn_mask=attn_mask, is_causal=True, enable_flash=use_flash)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        out: torch.Tensor = self.out(y)
        if out.dtype != input_dtype:
            out = out.to(input_dtype)
        return out


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    enable_flash: bool,
) -> torch.Tensor:
    """
    Call scaled_dot_product_attention with deterministic kernel selection.

    On CUDA, toggle kernels via torch.nn.attention.sdpa_kernel:
    - enable_flash=True: FlashAttention kernel on, math off
    - enable_flash=False: Flash off, math on
    On CPU, just call SDPA normally.
    """
    if q.is_cuda:
        # Ensure supported dtype for flash kernel
        original_dtype = q.dtype
        needs_cast = enable_flash and original_dtype not in (torch.float16, torch.bfloat16)
        if needs_cast:
            target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            q, k, v = q.to(target_dtype), k.to(target_dtype), v.to(target_dtype)

        # Select backend explicitly for type-safe control
        backend = SDPBackend.FLASH_ATTENTION if enable_flash else SDPBackend.MATH
        with sdpa_kernel(backend):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal)
        if needs_cast:
            out = out.to(original_dtype)
        return out
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal)


def _fp8_attention_self(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    """
    FP8 attention via NVIDIA Transformer Engine if available.

    Expects q, k, v shaped (B, H, T, D). Returns (B, H, T, D).
    Falls back to SDPA math kernel if TE is unavailable.
    """
    if not is_fp8_available():
        return _sdpa(q, k, v, attn_mask=attn_mask, is_causal=True, enable_flash=False)

    # Import guarded at module top in fp8_utils
    import transformer_engine.pytorch as te  # type: ignore  # noqa: PLC0415

    # Convert to (B, T, H, D)
    q_bthd = q.transpose(1, 2).contiguous()
    k_bthd = k.transpose(1, 2).contiguous()
    v_bthd = v.transpose(1, 2).contiguous()

    attn = te.FusedAttention(num_heads=q.shape[1], dropout=0.0, attention_type="self")
    with te.fp8_autocast(enabled=True):
        out_bthd: torch.Tensor = attn(q_bthd, k_bthd, v_bthd, attn_mask)
    return out_bthd.transpose(1, 2).contiguous()
