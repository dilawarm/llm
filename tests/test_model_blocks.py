import torch


def _toy_inputs(batch: int = 2, seq: int = 32, d_model: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randint(0, 1000, (batch, seq), dtype=torch.long)
    attn_mask = torch.ones((batch, 1, seq, seq), dtype=torch.bool)
    return x, attn_mask


from llm.model.attention import MultiHeadAttention, MultiQueryAttention
from llm.model.ffn import SquaredReLUFFN
from llm.model.rope import RotaryPositionalEmbedding
from llm.model.transformer import HybridUNetTransformer
from llm.train.losses import cross_entropy_with_label_smoothing


def test_rope_embeddings_shapes_and_rotation() -> None:
    d = 64
    rope = RotaryPositionalEmbedding(dim=d)
    q = torch.randn(2, 4, 16, d)
    k = torch.randn(2, 4, 16, d)
    q2, k2 = rope.apply_rope(q, k)
    assert q2.shape == q.shape and k2.shape == k.shape
    # Norms should be preserved by rotation
    assert torch.allclose(q.norm(dim=-1), q2.norm(dim=-1), atol=1e-5, rtol=1e-4)
    assert torch.allclose(k.norm(dim=-1), k2.norm(dim=-1), atol=1e-5, rtol=1e-4)


def test_mha_and_mqa_api() -> None:
    batch, seq, d_model, heads = 2, 32, 128, 4
    x = torch.randn(batch, seq, d_model)
    attn_mask = torch.ones((batch, 1, seq, seq), dtype=torch.bool)
    mha = MultiHeadAttention(d_model=d_model, num_heads=heads, sliding_window=16)
    mqa = MultiQueryAttention(d_model=d_model, num_heads=heads)
    y_mha = mha(x, attn_mask)
    y_mqa = mqa(x, attn_mask)
    assert y_mha.shape == x.shape
    assert y_mqa.shape == x.shape


def test_squared_relu_ffn_backward() -> None:
    d_model = 128
    ffn = SquaredReLUFFN(d_model=d_model, expansion=4.0)
    x = torch.randn(4, 16, d_model, requires_grad=True)
    y = ffn(x).sum()
    y.backward()
    # Ensure gradients flow and alpha is learnable
    assert x.grad is not None
    assert hasattr(ffn, "alpha") and ffn.alpha.requires_grad


def test_unet_skip_connections_and_gating() -> None:
    model = HybridUNetTransformer(
        vocab_size=50257,
        d_model=256,
        n_heads=4,
        n_layers=16,
        seq_len=64,
    )
    x = torch.randint(0, 100, (2, 64))
    logits = model(x)
    assert logits.shape == (2, 64, 50257)

    # Check gates initialized near 0.1
    gates = [p for n, p in model.named_parameters() if n.endswith(".gate")]
    assert len(gates) == 8
    for g in gates:
        assert torch.allclose(g.detach(), torch.full_like(g, 0.1), atol=1e-3)


def test_single_batch_overfit() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridUNetTransformer(
        vocab_size=512,
        d_model=128,
        n_heads=4,
        n_layers=8,
        seq_len=64,
    ).to(device)

    batch_size = 4
    seq_len = 64
    x = torch.randint(0, 512, (batch_size, seq_len), device=device)
    y = x.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for _ in range(600):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        # No label smoothing for overfit test so the minimum loss can approach zero
        loss = cross_entropy_with_label_smoothing(logits, y, smoothing=0.0)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    assert loss.item() < 0.05
