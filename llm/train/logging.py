from __future__ import annotations

import os
import sys
from importlib import import_module
from typing import Any


class WandbLogger:
    def __init__(self, project: str, run_name: str | None = None) -> None:
        # Honor explicit disable flag from environment
        if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
            self._wandb = None
            self._run = None
            self._enabled = False
            return

        # Resolve wandb dynamically to allow tests to monkeypatch sys.modules
        wb = sys.modules.get("wandb")
        if wb is None:
            try:
                wb = import_module("wandb")
            except Exception:  # pragma: no cover - optional dep
                wb = None

        if wb is not None:
            self._wandb = wb
            try:
                # defer attribute typing to runtime
                self._run = self._wandb.init(project=project, name=run_name)
                self._enabled = True
            except Exception:
                # If init fails (e.g., missing API key/no-tty), fall back to disabled no-op
                self._wandb = None
                self._run = None
                self._enabled = False
        else:  # pragma: no cover - used only when wandb is unavailable
            self._wandb = None
            self._run = None
            self._enabled = False

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        if self._enabled and self._run is not None:
            self._run.log(data, step=step)

    def log_histogram(self, name: str, values: Any, step: int | None = None, bins: int = 64) -> None:
        # Optional; only logs if wandb provides Histogram
        if not self._enabled or self._run is None:
            return
        try:
            Histogram = getattr(self._wandb, "Histogram", None)  # type: ignore[attr-defined]
            if Histogram is None:
                return
            hist = Histogram(values=values, num_bins=bins)
            self._run.log({name: hist}, step=step)
        except Exception:
            return

    def finish(self) -> None:
        if self._enabled and self._run is not None:
            self._run.finish()
