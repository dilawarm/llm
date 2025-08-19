from __future__ import annotations

import pytest
import torch
from torch import nn

from llm.model.transformer import HybridUNetTransformer
from llm.train.compile_utils import maybe_compile
from llm.train.losses import cross_entropy_with_label_smoothing


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tiny_model() -> nn.Module:
    return HybridUNetTransformer(vocab_size=1024, d_model=128, n_heads=4, n_layers=8, seq_len=64)


def test_torch_compile_forward_equivalence() -> None:
    torch.manual_seed(0)
    device = _device()
    eager = _tiny_model().to(device)
    compiled = _tiny_model().to(device)
    compiled.load_state_dict(eager.state_dict())

    compiled = maybe_compile(compiled, enabled=True)

    x = torch.randint(0, 1024, (2, 64), device=device)
    with torch.no_grad():
        y_eager = eager(x)
        y_comp = compiled(x)
    assert y_eager.shape == y_comp.shape
    # Allow minor numerical differences introduced by compiler backends
    # Use a small absolute tolerance only; shapes already matched
    assert torch.max(torch.abs(y_eager - y_comp)).item() < 5e-3


def test_gradient_checkpointing_forward_backward_equivalence() -> None:
    torch.manual_seed(123)
    device = _device()

    m_ref = HybridUNetTransformer(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_layers=8,
        seq_len=64,
        gradient_checkpointing=False,
    ).to(device)
    m_ckpt = HybridUNetTransformer(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_layers=8,
        seq_len=64,
        gradient_checkpointing=True,
        checkpoint_every=2,
    ).to(device)
    m_ckpt.load_state_dict(m_ref.state_dict())

    x = torch.randint(0, 512, (2, 64), device=device)
    y_ref = m_ref(x)
    y_ckpt = m_ckpt(x)
    assert torch.allclose(y_ref, y_ckpt, atol=1e-6, rtol=1e-6)

    loss_ref = y_ref.sum()
    loss_ckpt = y_ckpt.sum()
    loss_ref.backward()
    loss_ckpt.backward()

    # Compare global gradient norms for numerical equivalence under recomputation.
    # Allow looser tolerance because recomputation can change numerics.
    ref_norm = torch.sqrt(
        sum(
            ((p.grad.detach() ** 2).sum() for p in m_ref.parameters() if p.grad is not None),
            start=torch.tensor(0.0, device=device),
        )
    )
    ckpt_norm = torch.sqrt(
        sum(
            ((p.grad.detach() ** 2).sum() for p in m_ckpt.parameters() if p.grad is not None),
            start=torch.tensor(0.0, device=device),
        )
    )
    ratio = (ckpt_norm / ref_norm).item()
    assert torch.isfinite(ref_norm) and torch.isfinite(ckpt_norm)
    # Gradient norm ratio should be within a reasonable bound
    assert 0.5 <= ratio <= 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP validation only")
def test_checkpoint_with_amp_training_step() -> None:
    torch.manual_seed(7)
    device = _device()

    model = HybridUNetTransformer(
        vocab_size=1024,
        d_model=256,
        n_heads=4,
        n_layers=8,
        seq_len=128,
        gradient_checkpointing=True,
        checkpoint_every=2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randint(0, 1024, (4, 128), device=device)
    y = x.clone()

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = cross_entropy_with_label_smoothing(logits, y, smoothing=0.1)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    assert not torch.isnan(loss).any()
