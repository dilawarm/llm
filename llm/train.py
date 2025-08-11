from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import cast

import torch

import wandb

try:
    from muon import Muon as _Muon  # type: ignore[import-untyped]
except Exception:
    _Muon = None
from torch import _dynamo, nn, optim
from torch.amp import GradScaler, autocast

from .data import PackingConfig, create_dataloader
from .model import GatedUNetTransformer
from .optimizers import group_parameters_for_hybrid_optim


def configure_torch_compile() -> None:
    try:
        config = torch._inductor.config
        # Conservative settings for CUDA graphs stability
        config.conv_1x1_as_mm = True
        config.epilogue_fusion = False
        config.disable_progress = False
        config.triton.unique_kernel_names = True
        config.triton.cudagraphs = False
    except Exception:
        pass
    # Help avoid graph breaks on scalar extractions
    try:
        _dynamo.config.capture_scalar_outputs = True
    except Exception:
        pass


@dataclass
class TrainConfig:
    train_path: str
    valid_path: str
    seq_len: int = 512
    batch_size_start: int = 192
    batch_size_after: int = 224
    grad_accum_steps: int = 1
    max_steps: int = 20000
    log_every: int = 20
    val_every: int = 500
    save_every: int = 2000
    warmup_steps: int = 1000
    min_lr: float = 1e-5
    muon_lr: float = 3e-4
    adam_emb_lr: float = 1e-3
    adam_head_lr: float = 5e-4
    weight_decay: float = 0.01
    dropout_start: float = 0.3
    dropout_end: float = 0.1
    temp_start: float = 1.2
    temp_end: float = 1.0
    temp_anneal_portion: float = 0.25
    device: str = "cuda"
    bf16: bool = True
    compile: bool = True
    gpu_peak_flops_tflops: float = 989.0  # H100 ~ 989 TFLOPS BF16 theoretical (approx)


def linear_schedule(step: int, total: int, start: float, end: float) -> float:
    t = min(step / max(1, total), 1.0)
    return start + (end - start) * t


def cosine_lr(step: int, warmup: int, max_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, (max_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


def create_model_and_opt(cfg: TrainConfig) -> tuple[GatedUNetTransformer, optim.Optimizer, optim.Optimizer]:
    # Increase width for 94GB if seq_len large
    hidden_size = 1152 if cfg.seq_len >= 512 else 1024
    model = GatedUNetTransformer(num_layers=16, num_heads=8, hidden_size=hidden_size, ffn_hidden_size=4096, max_seq_len=cfg.seq_len)
    model.tie_weights()

    muon_groups, adam_groups = group_parameters_for_hybrid_optim(model, num_layers=16, base_muon_lr=cfg.muon_lr, deeper_multiplier=1.5)

    try:
        if _Muon is None:
            raise RuntimeError("Muon not available")
        muon_opt = _Muon(muon_groups, lr=cfg.muon_lr, weight_decay=cfg.weight_decay)
        # Reduce Newton-Schulz steps: cap at 4 for deeper layers
        if hasattr(muon_opt, "set_ns_steps"):
            for idx, g in enumerate(muon_opt.param_groups):
                if "ns_steps" in g:
                    ns = min(int(g["ns_steps"]), 4)
                    muon_opt.set_ns_steps(idx, ns)
    except Exception:
        # Fallback to AdamW if Muon not present
        muon_opt = optim.AdamW(muon_groups, lr=cfg.muon_lr, weight_decay=cfg.weight_decay)

    # Separate Adam optimizers for embeddings/lm head etc.
    adam_opt = optim.Adam(adam_groups, lr=cfg.adam_emb_lr)

    return model, muon_opt, adam_opt


def train(cfg: TrainConfig) -> None:
    # Allow CPU for tests, but encourage CUDA for real runs
    if cfg.device == "cuda":
        assert torch.cuda.is_available(), "CUDA GPU is required"
    device = torch.device(cfg.device)

    configure_torch_compile()

    model, muon_opt, adam_opt = create_model_and_opt(cfg)
    model.to(device)

    # CUDA backend stability flags
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception:
        pass
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch._inductor.config.triton.cudagraphs = False
    except Exception:
        pass

    # Compile model conservatively for speed
    if cfg.compile and hasattr(torch, "compile"):
        try:
            compiled = torch.compile(model, mode="default", fullgraph=False)
            model = cast(GatedUNetTransformer, compiled)
        except Exception:
            pass

    scaler = GradScaler(enabled=cfg.bf16 is False)  # not needed for bf16

    packing = PackingConfig(seq_len=cfg.seq_len, short_seq_len=768, short_ratio=0.2)
    # Start conservatively on memory; increase after 200 steps automatically if headroom
    start_bs = min(cfg.batch_size_start, 160)
    train_loader = create_dataloader(cfg.train_path, batch_size=start_bs, packing=packing, num_workers=8)
    valid_loader = create_dataloader(cfg.valid_path, batch_size=start_bs, packing=packing, num_workers=4)

    wandb.init(
        project="owt-unet-transformer",
        config={
            "seq_len": cfg.seq_len,
            "batch_size_start": cfg.batch_size_start,
            "batch_size_after": cfg.batch_size_after,
            "grad_accum_steps": cfg.grad_accum_steps,
            "dropout_start": cfg.dropout_start,
            "dropout_end": cfg.dropout_end,
            "temp_start": cfg.temp_start,
            "temp_end": cfg.temp_end,
            "muon_lr": cfg.muon_lr,
            "adam_emb_lr": cfg.adam_emb_lr,
            "adam_head_lr": cfg.adam_head_lr,
        },
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    global_step = 0
    best_val = float("inf")
    start_time = time.time()

    model.train()

    # Warmup phase can use smaller compiled attention; we rely on compile(model) above.
    tokens_since_log = 0

    data_iter = iter(train_loader)
    while global_step < cfg.max_steps:
        # Dynamic batch size tuning: try increasing if utilization < 80% and stable
        current_bs = int(train_loader.batch_size or cfg.batch_size_start)
        target_bs = cfg.batch_size_after if global_step > max(200, (cfg.max_steps // 2)) else cfg.batch_size_start
        if current_bs < target_bs:
            # attempt increase by small step to avoid OOM spikes
            step_up = 16
            new_bs = min(target_bs, current_bs + step_up)
            try:
                _ = create_dataloader(cfg.train_path, batch_size=new_bs, packing=packing, num_workers=2)
                train_loader = create_dataloader(cfg.train_path, batch_size=new_bs, packing=packing, num_workers=8)
                data_iter = iter(train_loader)
            except Exception:
                pass

        # Dynamic dropout schedule
        dropout_p = linear_schedule(global_step, cfg.max_steps, cfg.dropout_start, cfg.dropout_end)
        model.set_dropout(dropout_p)

        # Attention temperature annealing over first portion
        t_total = int(cfg.temp_anneal_portion * cfg.max_steps)
        attn_temp = linear_schedule(min(global_step, t_total), t_total, cfg.temp_start, cfg.temp_end)
        model.set_attention_temperature(attn_temp)

        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)

        accum_loss = 0.0
        skipped_for_nan = False
        iter_start = time.time()
        tokens_iter = 0

        for micro in range(cfg.grad_accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Sanity check labels within vocab range to avoid device-side assert
            with torch.no_grad():
                if hasattr(model, "vocab_size"):
                    vocab_size = int(getattr(model, "vocab_size"))
                    y_max = int(y.max().item())
                    if y_max >= vocab_size:
                        # Skip this batch if labels are out of range
                        skipped_for_nan = True
                        break

            try:
                with autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.bf16):
                    logits, entropy = model(x)
                    # causal mask is implicit due to autoregressive labels; model uses causal inside attention
                    loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                    loss = loss / cfg.grad_accum_steps
            except torch.cuda.OutOfMemoryError:
                # Reduce batch size and/or long-seq ratio to recover
                torch.cuda.empty_cache()
                try:
                    current_bs = train_loader.batch_size or cfg.batch_size_start
                except Exception:
                    current_bs = cfg.batch_size_start
                new_bs = max(64, int(current_bs) - 16)
                # reduce long seq ratio to ease memory
                packing.short_ratio = max(0.05, packing.short_ratio * 0.5)
                train_loader = create_dataloader(cfg.train_path, batch_size=new_bs, packing=packing, num_workers=8)
                data_iter = iter(train_loader)
                skipped_for_nan = True
                break

            accum_loss += loss.item()
            tokens_iter += int(x.shape[0] * x.shape[1])

            # Early NaN check to avoid bad backward
            if not math.isfinite(loss.item()):
                skipped_for_nan = True
                break

            if cfg.bf16:
                loss.backward()
            else:
                scaler.scale(loss).backward()

        # Adaptive gradient clipping
        if not skipped_for_nan:
            if cfg.bf16:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            else:
                # Only unscale once per optimizer per update
                scaler.unscale_(muon_opt)
                if adam_opt is not muon_opt:
                    scaler.unscale_(adam_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # NaN detection (grads and loss)
        found_nan = False
        with torch.no_grad():
            if not math.isfinite(accum_loss):
                found_nan = True
            else:
                for p in model.parameters():
                    if p.grad is not None:
                        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                            found_nan = True
                            break

        if found_nan or skipped_for_nan:
            muon_opt.zero_grad(set_to_none=True)
            adam_opt.zero_grad(set_to_none=True)
            # Reset optimizer states to recover from bad step
            try:
                muon_opt.state.clear()
            except Exception:
                pass
            try:
                adam_opt.state.clear()
            except Exception:
                pass
            if not cfg.bf16:
                scaler = GradScaler()  # reset scaler
            skipped_for_nan = True
        elif cfg.bf16:
            muon_opt.step()
            adam_opt.step()
        else:
            scaler.step(muon_opt)
            scaler.step(adam_opt)
            scaler.update()

        # Tokens processed this iteration
        tokens_since_log += tokens_iter

        # Step LR via adjusting param_group lr with cosine schedule
        muon_lr_base = cosine_lr(global_step, cfg.warmup_steps, cfg.max_steps, cfg.muon_lr, cfg.min_lr)
        adam_emb_lr_base = cosine_lr(global_step, cfg.warmup_steps, cfg.max_steps, cfg.adam_emb_lr, cfg.min_lr)
        adam_head_lr_base = cosine_lr(global_step, cfg.warmup_steps, cfg.max_steps, cfg.adam_head_lr, cfg.min_lr)

        for g in muon_opt.param_groups:
            # preserve per-layer scale if _base_lr provided
            if "_base_lr" in g:
                scale = g["_base_lr"] / max(cfg.muon_lr, 1e-12)
                g["lr"] = muon_lr_base * scale
            else:
                g["lr"] = muon_lr_base
        for g in adam_opt.param_groups:
            grp = g.get("group", "embeddings")
            if grp == "lm_head":
                g["lr"] = adam_head_lr_base
            else:
                g["lr"] = adam_emb_lr_base

        global_step += 1

        if global_step % cfg.log_every == 0:
            elapsed = time.time() - start_time
            toks_per_s = tokens_since_log / max(1e-6, elapsed)
            # MFU estimate (PaLM-like): flops_per_token = 6*N + 12*L*H*Q*T; flops_per_fwdbwd = flops_per_token * T
            iter_time = time.time() - iter_start
            N = float(sum(p.numel() for p in model.parameters()))
            L = 16.0
            H = 8.0
            # head_dim estimate depends on hidden size; use model.hidden_size
            Q = float(getattr(model, "hidden_size", 1024)) / H
            # Use average sequence length for this iter from tokens_iter/current_bs/grad_accum
            denom = max(current_bs * cfg.grad_accum_steps, 1)
            T = max(tokens_iter / denom, 1)
            flops_per_token_iter = 6.0 * N + 12.0 * L * H * Q * T
            flops_per_fwdbwd = flops_per_token_iter * T
            fwdbwd_per_iter = current_bs * cfg.grad_accum_steps
            flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
            achieved_tflops = (flops_per_iter / max(iter_time, 1e-6)) / 1e12
            mfu = achieved_tflops / cfg.gpu_peak_flops_tflops
            # gradient norm for monitoring
            total_norm = 0.0
            with torch.no_grad():
                norms = []
                for p in model.parameters():
                    if p.grad is not None:
                        norms.append(p.grad.data.norm(2).item())
                if norms:
                    total_norm = float(sum(n * n for n in norms) ** 0.5)
            # memory monitoring
            try:
                allocated = torch.cuda.memory_allocated(device) / 1e9
                total_mem = torch.cuda.get_device_properties(device).total_memory / 1e9
                mem_util = 100.0 * allocated / max(1e-6, total_mem)
            except Exception:
                mem_util = 0.0

            wandb.log(
                {
                    "train/loss": accum_loss,
                    "train/entropy": float(getattr(model, "last_attn_entropy", torch.tensor(0.0)).item()),
                    "lr/muon": muon_lr_base,
                    "lr/adam_emb": adam_emb_lr_base,
                    "lr/adam_head": adam_head_lr_base,
                    "dropout": dropout_p,
                    "attn_temp": attn_temp,
                    "speed/tokens_per_s": toks_per_s,
                    "speed/achieved_tflops": achieved_tflops,
                    "speed/mfu": mfu,
                    "grad/total_norm": total_norm,
                    "stability/skipped_for_nan": int(skipped_for_nan),
                    "mem/util_percent": mem_util,
                    "compile/mode": "default",
                },
                step=global_step,
            )
            start_time = time.time()
            iter_start = time.time()
            tokens_since_log = 0

        if global_step % cfg.val_every == 0:
            # synchronize before and after validation for stability
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model.eval()
            val_loss = 0.0
            n_batches = 0
            with torch.no_grad():
                for _ in range(40):  # limit validation batches for speed
                    try:
                        x, y = next(iter(valid_loader))
                    except StopIteration:
                        break
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.bf16):
                        logits, _ = model(x)
                        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                    val_loss += loss.item()
                    n_batches += 1
            if n_batches > 0:
                val_loss /= n_batches
                best_val = min(best_val, val_loss)
                wandb.log({"val/loss": val_loss, "val/best": best_val}, step=global_step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model.train()

        if global_step % cfg.save_every == 0:
            ckpt = {
                "model": model.state_dict(),
                "muon_opt": muon_opt.state_dict(),
                "adam_opt": adam_opt.state_dict(),
                "step": global_step,
            }
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(ckpt, f"checkpoints/ckpt_{global_step}.pt")

        # Hard time limit: 1.5 hours
        run = wandb.run
        if run is not None and (time.time() - float(run.start_time)) > 5400:
            break


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default="training_data/owt_train_tokens.npy")
    parser.add_argument("--valid", type=str, default="training_data/owt_valid_tokens.npy")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=20000)
    args = parser.parse_args()

    cfg = TrainConfig(train_path=args.train, valid_path=args.valid, seq_len=args.seq_len, max_steps=args.max_steps)
    train(cfg)
