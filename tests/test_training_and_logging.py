import sys
import types

import pytest

from llm.model.transformer import HybridUNetTransformer
from llm.train.logging import WandbLogger
from llm.train.optim import build_layerwise_optimizers


def test_layerwise_optimizers_grouping() -> None:
    model = HybridUNetTransformer(vocab_size=1000, d_model=128, n_heads=4, n_layers=16, seq_len=64)
    opt_dict = build_layerwise_optimizers(model)
    # Validate keys and lr assignments
    assert {"embeddings", "layers_1_8", "layers_9_16", "lm_head"} == set(opt_dict.keys())

    # Extract lrs
    lrs = {k: v.param_groups[0]["lr"] for k, v in opt_dict.items()}
    assert lrs["embeddings"] == pytest.approx(2e-3)
    assert lrs["layers_1_8"] == pytest.approx(8e-4)
    assert lrs["layers_9_16"] == pytest.approx(6e-4)
    assert lrs["lm_head"] == pytest.approx(4e-4)


def test_wandb_logging_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide a fake wandb module via sys.modules
    calls: dict[str, dict[str, float]] = {}

    class FakeRun:
        def log(self, data: dict[str, float], step: int | None = None) -> None:
            calls["log"] = data

        def finish(self) -> None:
            """No-op"""

    fake_wandb = types.SimpleNamespace(init=lambda *a, **k: FakeRun())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    logger = WandbLogger(project="test", run_name="ci")
    logger.log({"loss": 1.23}, step=1)
    logger.finish()
    assert "loss" in calls.get("log", {})
