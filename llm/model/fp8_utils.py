from __future__ import annotations

import torch

try:  # optional dependency; allow import-time failure
    import transformer_engine.pytorch as te  # type: ignore
except Exception:  # pragma: no cover - TE is optional
    te = None


def is_fp8_available() -> bool:
    if not torch.cuda.is_available():
        return False
    # Hopper (sm_90) and above generally provide FP8 support
    try:
        major, _minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    if major < 9:
        return False
    # Ensure required TE APIs are present (newer builds may omit FusedAttention)
    if te is None:
        return False
    if not hasattr(te, "fp8_autocast"):
        return False
    if not hasattr(te, "MultiheadAttention"):
        return False
    return True
