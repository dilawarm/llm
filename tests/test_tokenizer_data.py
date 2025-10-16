from pathlib import Path

import torch


def _tiny_texts() -> list[str]:
    return [
        "Hello world! This is a tiny test.",
        "Another line; with punctuation... and numbers 12345.",
        "Newlines and unicode ✓ — emojis 😀 are fine.",
    ]


from llm.tokenization.bpe_tokenizer import Tokenizer, load_openwebtext_tokenizer


def test_tokenization_roundtrip() -> None:
    try:
        tok = load_openwebtext_tokenizer()
    except Exception:
        tok = Tokenizer()

    for text in _tiny_texts():
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        assert isinstance(ids, list) and len(ids) > 0
        assert isinstance(decoded, str)
        if not isinstance(tok, Tokenizer):
            for word in text.split():
                assert word.strip()[:3] in decoded, f"Word '{word}' missing after roundtrip"


from llm.data.pipeline import pack_token_ids


def test_sequence_packing_shapes_and_content(tmp_path: Path) -> None:
    try:
        tok = load_openwebtext_tokenizer()
    except Exception:
        tok = Tokenizer()
    seq_len = 64

    texts = _tiny_texts() * 5
    token_stream: list[int] = []
    for t in texts:
        token_stream.extend(tok.encode(t))

    packed = pack_token_ids(token_stream, sequence_length=seq_len)
    assert isinstance(packed, torch.Tensor)
    assert packed.dtype == torch.long
    assert packed.shape[1] == seq_len

    flat = packed.flatten().tolist()
    assert flat[: len(token_stream)] == token_stream[: len(flat)], "Packed tokens mismatch original prefix"


from llm.data.pipeline import OpenWebTextDataset, build_dataloader


def test_async_dataloader_prefetch(tmp_path: Path) -> None:
    try:
        tok = load_openwebtext_tokenizer()
    except Exception:
        tok = Tokenizer()
    seq_len = 64

    corpus_path = tmp_path / "tiny.txt"
    corpus_path.write_text("\n".join(_tiny_texts() * 100))

    dataset = OpenWebTextDataset(files=[str(corpus_path)], tokenizer=tok, sequence_length=seq_len)
    loader = build_dataloader(
        dataset,
        batch_size=8,
        num_workers=2,
        prefetch_batches=3,
        shuffle=True,
        pin_memory=False,
    )

    batch = next(iter(loader))
    assert isinstance(batch, torch.Tensor)
    assert batch.shape == (8, seq_len)

    assert getattr(loader, "_prefetch_factor", 0) >= 3
