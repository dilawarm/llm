from __future__ import annotations

import time

import pytest
import torch

from llm.model.attention import MultiHeadAttention
from llm.model.fp8_utils import is_fp8_available
from llm.model.transformer import HybridUNetTransformer
from llm.train.losses import cross_entropy_with_label_smoothing


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("batch,seq,d_model,heads", [(2, 128, 256, 4)])
def test_flash_attention_equivalence(batch: int, seq: int, d_model: int, heads: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(batch, seq, d_model)

    # Same-weights comparison between math/flash backends
    mha_ref = MultiHeadAttention(d_model=d_model, num_heads=heads, sliding_window=None, enable_flash=False)
    mha_sdpa = MultiHeadAttention(d_model=d_model, num_heads=heads, sliding_window=None, enable_flash=True)
    mha_sdpa.load_state_dict(mha_ref.state_dict())

    y_ref = mha_ref(x)
    y_sdpa = mha_sdpa(x)

    assert y_ref.shape == y_sdpa.shape
    # Allow small numeric diffs due to kernel differences
    assert torch.allclose(y_ref, y_sdpa, atol=5e-3, rtol=5e-3)


def test_flash_attention_speed_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Speed smoke tested only on CUDA")

    torch.manual_seed(0)
    device = _device()
    x = torch.randn(8, 512, 1024, device=device, dtype=torch.bfloat16)

    # Warmup and timing
    mha_eager = MultiHeadAttention(d_model=1024, num_heads=8, sliding_window=None, enable_flash=False).to(device)
    mha_flash = MultiHeadAttention(d_model=1024, num_heads=8, sliding_window=None, enable_flash=True).to(device)

    for _ in range(3):
        mha_eager(x)
        mha_flash(x)

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        mha_eager(x)
    torch.cuda.synchronize()
    t_eager = time.time() - t0

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        mha_flash(x)
    torch.cuda.synchronize()
    t_flash = time.time() - t0

    # Flash should not be slower than eager by a large margin; allow equal or faster
    assert t_flash <= t_eager * 1.10


def test_mixed_precision_training_loop() -> None:
    if not torch.cuda.is_available():
        pytest.skip("AMP is validated on CUDA with bf16 support")

    torch.manual_seed(0)
    device = _device()
    model = HybridUNetTransformer(vocab_size=1024, d_model=256, n_heads=4, n_layers=8, seq_len=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randint(0, 1024, (4, 128), device=device)
    y = x.clone()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = cross_entropy_with_label_smoothing(logits, y, smoothing=0.1)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    assert not torch.isnan(loss).any()


@pytest.mark.skipif(not is_fp8_available(), reason="FP8 not available on this device or TE missing")
def test_fp8_attention_smoke() -> None:
    device = _device()
    if device.type != "cuda":
        pytest.skip("CUDA required for FP8 smoke test")

    x = torch.randn(2, 64, 256, device=device)
    mha = MultiHeadAttention(d_model=256, num_heads=4, sliding_window=None, enable_flash=True, use_fp8=True).to(device)
    y = mha(x)
    assert y.shape == x.shape
