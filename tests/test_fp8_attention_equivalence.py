from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from llm.model.attention import MultiHeadAttention, MultiQueryAttention
from llm.model.fp8_utils import is_fp8_available


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.skipif(not is_fp8_available(), reason="FP8 not available on this device or TE missing")
@pytest.mark.parametrize("batch,seq,d_model,heads", [(2, 64, 256, 4), (1, 32, 128, 8)])
def test_te_mha_matches_sdpa_reference_outputs(batch: int, seq: int, d_model: int, heads: int) -> None:
    torch.manual_seed(0)
    device = _device()

    x = torch.randn(batch, seq, d_model, device=device, dtype=torch.float32)

    mha = MultiHeadAttention(d_model=d_model, num_heads=heads, use_fp8=True).to(device)
    assert getattr(mha, "_te_mha") is not None, "TE MHA was not initialized"
    te_mha = getattr(mha, "_te_mha")

    with torch.no_grad():
        y_te = mha(x)

    hidden_states = x.transpose(0, 1).contiguous()  # [S, B, D]
    q_lin = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "query_weight"),
        getattr(te_mha.qkv, "query_bias"),
    )
    k_lin = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "key_weight"),
        getattr(te_mha.qkv, "key_bias"),
    )
    v_lin = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "value_weight"),
        getattr(te_mha.qkv, "value_bias"),
    )
    q, k, v = q_lin, k_lin, v_lin
    head_dim = d_model // heads
    q = q.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()  # [B, H, S, Hd]
    k = k.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    v = v.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    y_ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)  # [B,H,S,Hd]
    y_ctx = y_ctx.permute(2, 0, 1, 3).contiguous().view(seq, batch, d_model)  # [S,B,D]
    y_ref = F.linear(y_ctx, te_mha.proj.weight, te_mha.proj.bias).transpose(0, 1).contiguous()  # [B,S,D]

    assert y_te.shape == y_ref.shape
    assert torch.allclose(y_te, y_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not is_fp8_available(), reason="FP8 not available on this device or TE missing")
def test_te_mha_input_grad_matches_sdpa_reference() -> None:
    torch.manual_seed(1)
    device = _device()
    batch, seq, d_model, heads = 2, 64, 256, 4

    x = torch.randn(batch, seq, d_model, device=device, dtype=torch.float32, requires_grad=True)
    mha = MultiHeadAttention(d_model=d_model, num_heads=heads, use_fp8=True).to(device)
    assert getattr(mha, "_te_mha") is not None
    te_mha = getattr(mha, "_te_mha")

    y_te = mha(x)
    loss_te = y_te.sum()
    loss_te.backward()
    assert x.grad is not None
    dx_te = x.grad.detach().clone()

    assert x.grad is not None
    x.grad.zero_()

    hidden_states = x.transpose(0, 1).contiguous()
    q = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "query_weight"),
        getattr(te_mha.qkv, "query_bias"),
    )
    k = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "key_weight"),
        getattr(te_mha.qkv, "key_bias"),
    )
    v = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "value_weight"),
        getattr(te_mha.qkv, "value_bias"),
    )
    head_dim = d_model // heads
    q = q.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    k = k.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    v = v.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    y_ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
    y_ctx = y_ctx.permute(2, 0, 1, 3).contiguous().view(seq, batch, d_model)
    y_ref = F.linear(y_ctx, te_mha.proj.weight, te_mha.proj.bias).transpose(0, 1).contiguous()
    loss_ref = y_ref.sum()
    loss_ref.backward()  # type: ignore[no-untyped-call]
    assert x.grad is not None
    dx_ref = x.grad.detach().clone()

    assert torch.allclose(dx_te, dx_ref, atol=5e-1, rtol=5e-1)


@pytest.mark.skipif(not is_fp8_available(), reason="FP8 not available on this device or TE missing")
@pytest.mark.parametrize("batch,seq,d_model,heads", [(2, 64, 256, 4)])
def test_te_mqa_matches_sdpa_reference_outputs(batch: int, seq: int, d_model: int, heads: int) -> None:
    """Validate MQA (GQA with 1 group): keys/values shared across heads."""
    torch.manual_seed(123)
    device = _device()

    x = torch.randn(batch, seq, d_model, device=device, dtype=torch.float32)
    mqa = MultiQueryAttention(d_model=d_model, num_heads=heads, use_fp8=True).to(device)
    assert getattr(mqa, "_te_mha") is not None
    te_mha = getattr(mqa, "_te_mha")

    with torch.no_grad():
        y_te = mqa(x)

    hidden_states = x.transpose(0, 1).contiguous()
    q = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "query_weight"),
        getattr(te_mha.qkv, "query_bias"),
    )
    k_shared = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "key_weight"),
        getattr(te_mha.qkv, "key_bias"),
    )
    v_shared = F.linear(
        hidden_states,
        getattr(te_mha.qkv, "value_weight"),
        getattr(te_mha.qkv, "value_bias"),
    )
    head_dim = d_model // heads
    q = q.view(seq, batch, heads, head_dim).permute(1, 2, 0, 3).contiguous()
    k = k_shared.view(seq, batch, 1, head_dim).permute(1, 2, 0, 3).expand(batch, heads, seq, head_dim).contiguous()
    v = v_shared.view(seq, batch, 1, head_dim).permute(1, 2, 0, 3).expand(batch, heads, seq, head_dim).contiguous()
    y_ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
    y_ctx = y_ctx.permute(2, 0, 1, 3).contiguous().view(seq, batch, d_model)
    y_ref = F.linear(y_ctx, te_mha.proj.weight, te_mha.proj.bias).transpose(0, 1).contiguous()

    assert y_te.shape == y_ref.shape
    assert torch.allclose(y_te, y_ref, atol=7.5e-2, rtol=7.5e-2)
