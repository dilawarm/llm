from __future__ import annotations

import sys
from importlib import import_module
from typing import Any


class WandbLogger:
    def __init__(self, project: str, run_name: str | None = None) -> None:
        # Resolve wandb dynamically to allow tests to monkeypatch sys.modules
        wb = sys.modules.get("wandb")
        if wb is None:
            try:
                wb = import_module("wandb")
            except Exception:  # pragma: no cover - optional dep
                wb = None

        if wb is not None:
            self._wandb: Any = wb
            # defer attribute typing to runtime
            self._run: Any = self._wandb.init(project=project, name=run_name)
            self._enabled = True
        else:  # pragma: no cover - used only when wandb is unavailable
            self._wandb = None
            self._run = None
            self._enabled = False

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        if self._enabled and self._run is not None:
            self._run.log(data, step=step)

    def finish(self) -> None:
        if self._enabled and self._run is not None:
            self._run.finish()
