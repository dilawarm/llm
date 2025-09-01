from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from llm.tokenization.bpe_tokenizer import load_openwebtext_tokenizer
from llm.tokenization.encode_dataset import encode_openwebtext_to_npy
from llm.train.loop import NpyMemmapDataset


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _owt_paths() -> tuple[Path, Path, Path, Path]:
    root = _repo_root()
    vocab = root / "output" / "openwebtext_vocab.json"
    merges = root / "output" / "openwebtext_merges.pkl"
    train_txt = root / "training_data" / "owt_train.txt"
    valid_txt = root / "training_data" / "owt_valid.txt"
    return vocab, merges, train_txt, valid_txt


@pytest.mark.skipif(not (_repo_root() / "output" / "openwebtext_vocab.json").exists(), reason="OWT vocab not found")
def test_load_openwebtext_bpe_tokenizer_has_expected_size() -> None:
    tok = load_openwebtext_tokenizer()

    assert len(tok.vocab) == 32_000

    assert set(tok.vocab.keys()) == set(range(32_000))

    ids = tok.encode("hello<|endoftext|>world")
    assert any(i == tok.vocab_reverse.get(b"<|endoftext|>") for i in ids)


@pytest.mark.skipif(not (_repo_root() / "output" / "openwebtext_vocab.json").exists(), reason="OWT vocab not found")
def test_encode_decode_roundtrip_simple_ascii() -> None:
    tok = load_openwebtext_tokenizer()

    for text in [
        "hello world",
        "The quick brown fox jumps over 13 lazy dogs.",
        "URL: https://example.com?q=1",
    ]:
        ids = tok.encode(text)
        assert ids, "Expected some token ids"
        decoded = tok.decode(ids)

        assert all(ch in decoded for ch in text), f"Decoded text missing parts: {decoded}"


@pytest.mark.skipif(
    not ((_repo_root() / "output" / "openwebtext_vocab.json").exists() and (_repo_root() / "training_data" / "owt_train.txt").exists()),
    reason="OWT assets not found",
)
def test_encode_openwebtext_to_npy_with_limits(tmp_path: Path) -> None:
    out_dir = tmp_path / "cache"
    seq_len = 64
    result = encode_openwebtext_to_npy(output_dir=str(out_dir), sequence_length=seq_len, limit_bytes=50_000)

    assert "train_arrays" in result and "valid_arrays" in result
    train_paths = result["train_arrays"]
    valid_paths = result["valid_arrays"]
    assert train_paths and valid_paths

    for p in [*train_paths, *valid_paths]:
        arr = np.load(p, mmap_mode="r")
        assert arr.dtype == np.int64
        assert arr.ndim == 2 and arr.shape[1] == seq_len
        assert arr.shape[0] >= 1

    ds = NpyMemmapDataset(train_paths)
    assert len(ds) >= 1
    first = ds[0]

    assert isinstance(first, torch.Tensor) and first.dtype == torch.long and first.numel() == seq_len
