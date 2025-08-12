from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

try:  # pragma: no cover - tested indirectly by fallback path
    import transformers as _transformers
except Exception:  # pragma: no cover - import error is surfaced by tests
    _transformers = None  # type: ignore[assignment]


class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


@dataclass
class SimpleBPETokenizer:
    """
    Fallback whitespace tokenizer when HF is unavailable.

    Only for tests to run in minimal environments.
    """

    vocab_size: int = 50257

    def encode(self, text: str) -> list[int]:
        """Whitespace split to integer ids modulo vocab size."""
        return [abs(hash(tok)) % self.vocab_size for tok in text.split()]

    def decode(self, ids: list[int]) -> str:
        """Join token ids as placeholders; not reversible."""
        return " ".join(f"<tok_{i}>" for i in ids)


def get_gpt2_tokenizer() -> TokenizerProtocol:
    """
    Return GPT-2 BPE tokenizer if available, else a simple fallback.

    Tests assert approximate round-trip properties, not exact string equality.
    """
    if _transformers is None:
        return SimpleBPETokenizer()

    # Treat as Any at runtime to avoid strict optional import typing issues
    hf_mod: Any = _transformers
    tok = hf_mod.GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 1_000_000
    return cast(TokenizerProtocol, tok)
