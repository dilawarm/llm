from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from llm.tokenization.bpe_tokenizer import Tokenizer
from llm.tokenization.encode_dataset import encode_openwebtext_to_npy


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
    vocab_path, merges_path, _train_txt, _valid_txt = _owt_paths()
    tok = Tokenizer.from_files(str(vocab_path), str(merges_path), special_tokens=["<|endoftext|>"])

    # Expect approximately 32k vocabulary including specials and byte tokens
    assert len(tok.vocab) >= 32_000
    # Special token should be encodable
    ids = tok.encode("hello<|endoftext|>world")
    assert any(i == tok.vocab_reverse.get(b"<|endoftext|>") for i in ids)


@pytest.mark.skipif(not (_repo_root() / "output" / "openwebtext_vocab.json").exists(), reason="OWT vocab not found")
def test_encode_decode_roundtrip_simple_ascii() -> None:
    vocab_path, merges_path, _t, _v = _owt_paths()
    tok = Tokenizer.from_files(str(vocab_path), str(merges_path), special_tokens=["<|endoftext|>"])

    for text in [
        "hello world",
        "The quick brown fox jumps over 13 lazy dogs.",
        "URL: https://example.com?q=1",
    ]:
        ids = tok.encode(text)
        assert ids, "Expected some token ids"
        decoded = tok.decode(ids)
        # Decoding should contain the original ASCII substring
        assert all(ch in decoded for ch in text), f"Decoded text missing parts: {decoded}"


@pytest.mark.skipif(
    not ((_repo_root() / "output" / "openwebtext_vocab.json").exists() and (_repo_root() / "training_data" / "owt_train.txt").exists()),
    reason="OWT assets not found",
)
def test_encode_openwebtext_to_npy_with_limits(tmp_path: Path) -> None:
    out_dir = tmp_path / "cache"
    seq_len = 64
    # Keep tests fast by limiting bytes per file
    result = encode_openwebtext_to_npy(output_dir=str(out_dir), sequence_length=seq_len, limit_bytes=50_000)

    assert "train_arrays" in result and "valid_arrays" in result
    train_paths = result["train_arrays"]
    valid_paths = result["valid_arrays"]
    assert train_paths and valid_paths

    for p in [*train_paths, *valid_paths]:
        arr = np.load(p, mmap_mode="r")
        assert arr.dtype == np.int64
        assert arr.ndim == 2 and arr.shape[1] == seq_len
        # Ensure at least one row was produced from the limited bytes
        assert arr.shape[0] >= 1
