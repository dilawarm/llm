from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from llm.tokenization.bpe_tokenizer import load_openwebtext_tokenizer


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (_repo_root() / "owt_cache" / "owt_train.npy").exists(), reason="owt_cache not found")
def test_owt_cache_exists_and_shapes() -> None:
    root = _repo_root()
    train = root / "owt_cache" / "owt_train.npy"
    valid = root / "owt_cache" / "owt_valid.npy"
    for p in (train, valid):
        assert p.exists(), f"Missing {p}"
        arr = np.load(p, mmap_mode="r")
        assert arr.dtype == np.int64 and arr.ndim == 2 and arr.shape[1] > 0
        assert arr.shape[0] >= 1


@pytest.mark.skipif(not (_repo_root() / "owt_cache" / "owt_train.npy").exists(), reason="owt_cache not found")
def test_token_id_range_within_vocab_bounds() -> None:
    root = _repo_root()
    train = np.load(root / "owt_cache" / "owt_train.npy", mmap_mode="r")
    valid = np.load(root / "owt_cache" / "owt_valid.npy", mmap_mode="r")

    def sample_ids(arr: np.memmap, max_rows: int = 1024) -> np.ndarray:
        rows = min(int(arr.shape[0]), max_rows)
        return arr[:rows].reshape(-1)

    ids = np.concatenate([sample_ids(train), sample_ids(valid)])
    assert ids.size > 0
    tok = load_openwebtext_tokenizer()
    assert len(tok.vocab) == 32_000
    assert ids.min() >= 0 and ids.max() <= 31_999

    coverage = len(set(map(int, ids.tolist()))) / 32_000.0
    assert coverage >= 0.5, f"Token coverage too low: {coverage:.2%}"
