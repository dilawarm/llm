from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

import torch

TModule = TypeVar("TModule", bound=torch.nn.Module)


def maybe_compile(model: TModule, enabled: bool = True, mode: str = "reduce-overhead", **kwargs: Any) -> TModule:
    """
    Compile the model with torch.compile when available.

    Falls back to the original model if compilation is disabled or unsupported.
    """
    if not enabled:
        return model
    CompileFn = Callable[..., torch.nn.Module]
    compile_fn: CompileFn | None = getattr(torch, "compile", None)
    if compile_fn is None:
        return model
    try:
        compiled = compile_fn(model, mode=mode, fullgraph=False, dynamic=True, **kwargs)
    except Exception:
        # Gracefully degrade if compilation fails (e.g., older torch or backend missing)
        return model
    # torch.compile may return the same instance; still return it for call sites.
    return cast(TModule, compiled)
