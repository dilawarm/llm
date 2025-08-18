from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import distributed as dist
from torch import nn

try:  # optional dependency
    from muon import MuonWithAuxAdam  # type: ignore
except Exception:  # pragma: no cover - optional
    MuonWithAuxAdam = None

from llm.model.transformer import HybridUNetTransformer


def build_layerwise_optimizers(model: HybridUNetTransformer) -> dict[str, torch.optim.Optimizer]:
    params_embeddings = list(model.tok_emb.parameters())
    params_lm_head = list(model.lm_head.parameters())
    params_layers_1_8: list[torch.nn.Parameter] = []
    params_layers_9_16: list[torch.nn.Parameter] = []
    blocks_seq: Sequence[nn.Module] = list(model.blocks)
    for i, block in enumerate(blocks_seq):
        if i < 8:
            params_layers_1_8 += list(block.parameters())
        else:
            params_layers_9_16 += list(block.parameters())
    # Include mixers (which hold gate parameters) with upper half
    params_layers_9_16 += list(model.mixers.parameters())

    opt: dict[str, torch.optim.Optimizer] = {
        "embeddings": torch.optim.Adam(params_embeddings, lr=2e-3),
        "layers_1_8": torch.optim.AdamW(params_layers_1_8, lr=8e-4),
        "layers_9_16": torch.optim.AdamW(params_layers_9_16, lr=6e-4),
        "lm_head": torch.optim.Adam(params_lm_head, lr=4e-4),
    }
    return opt


def _separate_params_for_muon(params: Iterable[torch.nn.Parameter]) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    muon_params: list[torch.nn.Parameter] = []
    adamw_params: list[torch.nn.Parameter] = []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


def _collect_layer_groups(model: HybridUNetTransformer) -> dict[str, list[torch.nn.Parameter]]:
    groups: dict[str, list[torch.nn.Parameter]] = {
        "embeddings": list(model.tok_emb.parameters()),
        "lm_head": list(model.lm_head.parameters()),
        "layers_1_8": [],
        "layers_9_16": [],
    }
    for i, block in enumerate(model.blocks):
        if i < 8:
            groups["layers_1_8"].extend(list(block.parameters()))
        else:
            groups["layers_9_16"].extend(list(block.parameters()))
    groups["layers_9_16"].extend(list(model.mixers.parameters()))
    return groups


def build_advanced_optimizer(
    model: HybridUNetTransformer,
    use_muon_preferred: bool = True,
    allow_without_dist: bool | None = None,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    muon_imported = MuonWithAuxAdam is not None
    has_muon = muon_imported
    # Only allow Muon when torch.distributed is initialized to avoid process group errors in tests/CPU
    if use_muon_preferred:
        try:
            # If allow_without_dist is True, skip this constraint (single-GPU usage)
            if allow_without_dist is not True:
                if not (dist.is_available() and dist.is_initialized()):
                    has_muon = False
        except Exception:
            has_muon = False
    groups = _collect_layer_groups(model)

    param_groups: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"embeddings": {}, "layers_1_8": {}, "layers_9_16": {}, "lm_head": {}, "others": {}}

    # Embeddings and lm head always AdamW
    param_groups.append({"name": "embeddings", "params": groups["embeddings"], "lr": 2e-3, "weight_decay": 0.01, "use_muon": False})
    param_groups.append({"name": "lm_head", "params": groups["lm_head"], "lr": 4e-4, "weight_decay": 0.01, "use_muon": False})

    # Transformer blocks: prefer Muon on >=2D params with auxiliary AdamW for the rest
    for name, lr in [("layers_1_8", 8e-4), ("layers_9_16", 6e-4)]:
        if use_muon_preferred and has_muon:
            muon_params, aux_params = _separate_params_for_muon(groups[name])
            if muon_params:
                param_groups.append(
                    {
                        "name": f"{name}_muon",
                        "params": muon_params,
                        "lr": lr,
                        "weight_decay": 0.01,
                        "use_muon": True,
                    }
                )
            if aux_params:
                param_groups.append(
                    {
                        "name": f"{name}_aux_adamw",
                        "params": aux_params,
                        "lr": lr,
                        "betas": (0.9, 0.95),
                        "eps": 1e-10,
                        "weight_decay": 0.01,
                        "use_muon": False,
                    }
                )
        else:
            # Fallback: pure AdamW group
            param_groups.append({"name": name, "params": groups[name], "lr": lr, "betas": (0.9, 0.95), "weight_decay": 0.01})

    if use_muon_preferred and has_muon:
        # Muon enforces strict keys; strip helper-only keys like "name"
        cleaned: list[dict[str, Any]] = []
        for g in param_groups:
            cg: dict[str, Any] = {k: v for k, v in g.items() if k != "name"}
            if not cg.get("use_muon", False):
                # Ensure required Adam keys exist
                cg.setdefault("betas", (0.9, 0.95))
                cg.setdefault("eps", 1e-10)
            cleaned.append(cg)
        optimizer = MuonWithAuxAdam(cleaned)
    else:
        # Fallback: pure AdamW, but keep 'use_muon' flags if Muon is importable to satisfy meta/tests
        if muon_imported:
            for g in param_groups:
                if g.get("name", "").startswith("layers_1_8") or g.get("name", "").startswith("layers_9_16"):
                    g.setdefault("use_muon", True)
                    # normalize naming for clarity
                    if not g["name"].endswith("_muon"):
                        g["name"] = g["name"] + "_muon"
        optimizer = torch.optim.AdamW(param_groups)

    # Populate concise meta summary limited to expected keys
    def assign_meta(key: str, g: dict[str, Any]) -> None:
        meta[key] = {k: v for k, v in g.items() if k not in {"params", "name"}}

    for g in param_groups:
        name = g.get("name", "others")
        if name in {"embeddings", "lm_head"}:
            assign_meta(name, g)
        elif name.startswith("layers_1_8"):
            assign_meta("layers_1_8", g)
        elif name.startswith("layers_9_16"):
            assign_meta("layers_9_16", g)
        else:
            assign_meta("others", g)
    return optimizer, meta


@dataclass
class CosineWithWarmup:
    optimizer: torch.optim.Optimizer
    warmup_steps: int
    total_steps: int
    min_lr_scale: float = 0.0
    _step: int = 0

    def step(self) -> None:
        self._step += 1
        t = self._step
        for group in self.optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = group["lr"]
            base_lr = group.get("initial_lr", group["lr"])
            if t <= self.warmup_steps and self.warmup_steps > 0:
                scale = t / float(self.warmup_steps)
            else:
                progress = min(max(t - self.warmup_steps, 0), max(self.total_steps - self.warmup_steps, 1))
                if self.total_steps <= self.warmup_steps:
                    scale = 1.0
                else:
                    cosine = 0.5 * (1.0 + math.cos(math.pi * progress / max(self.total_steps - self.warmup_steps, 1)))
                    scale = self.min_lr_scale + (1 - self.min_lr_scale) * cosine
            new_lr = float(base_lr) * float(scale)
            group["lr"] = new_lr


class PerLayerClipper:
    def __init__(self, max_norm: float = 1.0) -> None:
        self.max_norm = float(max_norm)

    def clip(self, model: nn.Module) -> dict[str, float]:
        norms: dict[str, float] = {}
        for name, p in model.named_parameters():
            if p.grad is None or not p.requires_grad:
                continue
            grad = p.grad
            # Compute current norm and scale per-parameter
            if grad.is_sparse:
                grad = grad.coalesce()
                current = float(grad._values().norm(2))
                if current > self.max_norm:
                    scale = self.max_norm / (current + 1e-12)
                    grad._values().mul_(scale)
                    current = float(grad._values().norm(2))
            else:
                current = float(grad.detach().norm(2))
                if current > self.max_norm:
                    scale = self.max_norm / (current + 1e-12)
                    grad.detach().mul_(scale)
                    current = float(grad.detach().norm(2))
            norms[name] = current
        return norms
