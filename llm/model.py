from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize as nn_parametrize
from torch.utils.checkpoint import checkpoint


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.eps) * self.weight


class SpectralScaledLinear(nn.Module):
    """
    Linear layer with spectral normalization and a learned scalar scale parameter.
    We attach torch's spectral_norm parametrization and multiply output by a learnable scalar.
    This achieves "spectral normalization with learned scalar parameters" while staying fast.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        base = nn.Linear(in_features, out_features, bias=bias)
        # Attach spectral normalization parametrization
        self.linear: nn.Module = nn.utils.parametrizations.spectral_norm(base)
        # Learned scalar scale (initialized to 1.0)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = cast(torch.Tensor, self.linear(x))
        return out * self.scale


class RoPE(nn.Module):
    """Rotary position embeddings with per-layer learned scaling."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.inv_freq: torch.Tensor
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Learned scaling factor per layer is provided externally; keep a multiplier here
        self.scale = nn.Parameter(torch.ones(1))

    def get_embed(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq) * self.scale
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)
        # Shape (seq_len, head_dim/2)
        return cos, sin

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (b, s, h, d)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        cos = cos.unsqueeze(0).unsqueeze(2)  # (1, s, 1, d/2)
        sin = sin.unsqueeze(0).unsqueeze(2)
        xr1 = x1 * cos - x2 * sin
        xr2 = x1 * sin + x2 * cos
        x_rot = torch.stack([xr1, xr2], dim=-1)
        x_rot = x_rot.flatten(-2)
        return x_rot


class ALiBiBias(nn.Module):
    """ALiBi distance bias per head for better length extrapolation."""

    def __init__(self, num_heads: int):
        super().__init__()

        # Slopes per head, initialized per paper heuristic
        # Use decreasing slopes for successive heads
        def _get_slopes(n: int) -> torch.Tensor:
            def get_slopes_power_of_2(n_: int) -> list[float]:
                start = 2 ** (-(2 ** -(math.log2(n_) - 3)))
                return [start * (start**i) for i in range(n_)]

            if math.log2(n).is_integer():
                slopes = get_slopes_power_of_2(n)
            else:
                closest_power_of_2 = 2 ** math.floor(math.log2(n))
                slopes = get_slopes_power_of_2(closest_power_of_2)
                extra = get_slopes_power_of_2(2 * closest_power_of_2)
                slopes += extra[0::2][: n - closest_power_of_2]
            return torch.tensor(slopes)

        slopes = _get_slopes(num_heads)
        self.slopes: torch.Tensor
        self.register_buffer("slopes", slopes.view(1, num_heads, 1, 1), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        # bias[b,h,i,j] = -|i-j| * slope_h; we only need shape (1, h, s, s)
        arange = torch.arange(seq_len, device=device)
        distance = (arange.view(-1, 1) - arange.view(1, -1)).abs().float()
        bias = -distance.view(1, 1, seq_len, seq_len)
        return bias * self.slopes


class SquaredReLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class SquaredReLUTempered(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.temperature.clamp(min=0.25, max=4.0)
        y = F.relu(x / t).square() * (t * t)
        return y


class MLPBlock(nn.Module):
    def __init__(self, hidden_size: int, ffn_hidden_size: int, tempered: bool):
        super().__init__()
        self.w1 = SpectralScaledLinear(hidden_size, ffn_hidden_size, bias=True)
        self.w2 = SpectralScaledLinear(ffn_hidden_size, hidden_size, bias=True)
        self.act = SquaredReLUTempered() if tempered else SquaredReLU()
        self.dropout = nn.Dropout(0.1)

    def set_dropout(self, p: float) -> None:
        self.dropout.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = cast(torch.Tensor, self.w1(x))
        a = self.act(h1)
        a = self.dropout(a)
        h2 = cast(torch.Tensor, self.w2(a))
        return h2


class Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        rope: RoPE,
        alibi: ALiBiBias,
        window_size: int | None,
        use_sigma_reparam: bool,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.rope = rope
        self.alibi = alibi
        self.window_size = window_size
        self.use_sigma_reparam = use_sigma_reparam

        # Separate Q, K, V parameters (no combined projections)
        self.q_proj = SpectralScaledLinear(hidden_size, hidden_size, bias=False)
        self.k_proj = SpectralScaledLinear(hidden_size, hidden_size, bias=False)
        self.v_proj = SpectralScaledLinear(hidden_size, hidden_size, bias=False)
        self.out_proj = SpectralScaledLinear(hidden_size, hidden_size, bias=False)

        self.dropout = nn.Dropout(0.1)

        # Learned per-layer attention temperature (annealed externally)
        self.attn_temp: torch.Tensor
        self.register_buffer("attn_temp", torch.tensor(1.0), persistent=False)

        # Sigma reparameterization: learnable scale on logits to prevent entropy collapse
        if use_sigma_reparam:
            self.sigma = nn.Parameter(torch.tensor(1.0))
        else:
            self.register_parameter("sigma", None)

    def set_dropout(self, p: float) -> None:
        self.dropout.p = p

    def set_attention_temperature(self, t: float) -> None:
        # In-place update to avoid reassigning the buffer attribute
        self.attn_temp.copy_(torch.tensor(float(t), dtype=self.attn_temp.dtype, device=self.attn_temp.device))

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        return x.view(b, s, self.num_heads, self.head_dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))

        # Apply RoPE to q and k
        cos, sin = self.rope.get_embed(seqlen, x.device)
        q = RoPE.apply_rotary(q, cos, sin)
        k = RoPE.apply_rotary(k, cos, sin)

        # Compute attention scores
        # Scale by sqrt(d)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.einsum("bshd,bthd->bhst", q, k) * scale  # (b,h,s,t)

        # Apply ALiBi distance bias
        scores = scores + self.alibi(seqlen, x.device)

        # Causal mask (bool to avoid dtype drift in checkpoint recompute)
        causal_bool = torch.triu(torch.ones((seqlen, seqlen), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal_bool.view(1, 1, seqlen, seqlen), float("-inf"))

        # Sliding window attention for deeper layers
        if self.window_size is not None and self.window_size < seqlen:
            idxs = torch.arange(seqlen, device=x.device)
            dist = idxs.view(-1, 1) - idxs.view(1, -1)
            local_mask = dist.abs() > self.window_size
            scores = scores.masked_fill(local_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask

        # Sigma reparameterization on logits
        if self.sigma is not None:
            # constrain sigma to reasonable range for stability
            sigma = self.sigma.clamp(min=0.5, max=2.0)
            scores = scores / sigma

        # Apply attention temperature (annealed externally) without .item() to avoid graph breaks
        temp = self.attn_temp.clamp(min=0.8, max=1.4)
        scores = scores / temp

        attn = F.softmax(scores, dim=-1)
        # Compute average entropy for monitoring
        with torch.no_grad():
            logp = scores.log_softmax(-1)
            entropy_map = -(attn * logp).sum(dim=-1)
            entropy = torch.nan_to_num(entropy_map, nan=0.0, posinf=0.0, neginf=0.0).mean()

        attn = self.dropout(attn)
        out = torch.einsum("bhst,bthd->bshd", attn, v)
        out = out.reshape(bsz, seqlen, self.hidden_size)
        out = self.out_proj(out)
        return out, entropy


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_heads: int,
        rope: RoPE,
        alibi: ALiBiBias,
        window_size: int | None,
        tempered_ffn: bool,
        use_sigma_reparam: bool,
    ) -> None:
        super().__init__()
        self.attn = Attention(hidden_size, num_heads, rope, alibi, window_size, use_sigma_reparam)
        self.attn_norm = RMSNorm(hidden_size)
        self.ffn = MLPBlock(hidden_size, ffn_hidden_size, tempered=tempered_ffn)
        self.ffn_norm = RMSNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def set_dropout(self, p: float) -> None:
        self.dropout.p = p
        self.attn.set_dropout(p)
        self.ffn.set_dropout(p)

    def set_attention_temperature(self, t: float) -> None:
        self.attn.set_attention_temperature(t)

    def forward_attn(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x_norm = self.attn_norm(x)
        attn_out, entropy = self.attn(x_norm, attn_mask)
        x = residual + self.dropout(attn_out)
        return x, entropy

    def forward_ffn(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.ffn_norm(x)
        x = residual + self.dropout(self.ffn(x_norm))
        return x

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x, entropy = self.forward_attn(x, attn_mask)
        x = self.forward_ffn(x)
        return x, entropy


@dataclass
class UNetGates:
    skip_gates: nn.ParameterList
    multi_scale_4_12: nn.Parameter
    multi_scale_6_10: nn.Parameter


class GatedUNetTransformer(nn.Module):
    def __init__(
        self,
        num_layers: int = 16,
        num_heads: int = 8,
        hidden_size: int = 1024,
        ffn_hidden_size: int = 4096,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        assert num_layers == 16, "Model is configured for 16 layers per spec"
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.num_heads = num_heads
        # Keep off by default; trainer will enable on CUDA. Prevents CPU test issues.
        self.use_gradient_checkpointing = False

        # Token embedding and LM head tied
        self.vocab_size = 50257  # default GPT-2 vocab size, can be overridden at runtime
        self.token_embedding = nn.Embedding(self.vocab_size, hidden_size)
        self.pos_dropout = nn.Dropout(0.1)

        # Per-layer RoPE and shared ALiBi
        self.ropes = nn.ModuleList([RoPE(hidden_size // num_heads, max_seq_len) for _ in range(num_layers)])
        self.alibi = ALiBiBias(num_heads)

        blocks: list[TransformerBlock] = []
        for i in range(num_layers):
            window = None if i < 8 else 256
            tempered_ffn = i >= 8
            block = TransformerBlock(
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden_size,
                num_heads=num_heads,
                rope=cast(RoPE, self.ropes[i]),
                alibi=self.alibi,
                window_size=window,
                tempered_ffn=tempered_ffn,
                use_sigma_reparam=True,
            )
            blocks.append(block)
        # Keep a typed Python list for mypy-friendly iteration
        self.block_list: list[TransformerBlock] = blocks
        self.blocks = nn.ModuleList(blocks)

        # U-Net learned gates for skip connections (1-8 -> 16-9)
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size)) for _ in range(8)])
        # Multi-scale connections (4->12, 6->10)
        self.ms_gate_4_12 = nn.Parameter(torch.zeros(hidden_size))
        self.ms_gate_6_10 = nn.Parameter(torch.zeros(hidden_size))

        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = SpectralScaledLinear(hidden_size, self.vocab_size, bias=False)

        # For monitoring
        self.register_buffer("last_attn_entropy", torch.tensor(0.0), persistent=False)

    def set_dropout(self, p: float) -> None:
        self.pos_dropout.p = p
        for b in self.block_list:
            b.set_dropout(p)

    def set_attention_temperature(self, t: float) -> None:
        for b in self.block_list:
            b.set_attention_temperature(t)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # input_ids: (b, s)
        x = self.token_embedding(input_ids)
        x = self.pos_dropout(x)

        hidden_states: list[torch.Tensor] = []
        attn_entropies: list[torch.Tensor] = []

        for i in range(16):
            if self.training and self.use_gradient_checkpointing:
                # Only checkpoint the activations path; exclude auxiliary entropy from graph
                def run_block_x(inp: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
                    out_pair = self.block_list[i](inp, mask)
                    out = cast(torch.Tensor, out_pair[0])
                    return out

                with torch.utils.checkpoint.set_checkpoint_debug_enabled(False):
                    # Do not preserve RNG state; pass mask explicitly as None to avoid metadata drift
                    x = checkpoint(run_block_x, x, None, use_reentrant=False, preserve_rng_state=False)
                # Provide a placeholder entropy for logging; avoid graph involvement
                entropy = torch.zeros((), device=x.device, dtype=torch.float32)
            else:
                x, entropy = self.block_list[i](x, attn_mask)
            attn_entropies.append(entropy)
            if i < 8:
                hidden_states.append(x)
            # Multi-scale injections at 10 and 12 (0-indexed layers: 9 and 11)
            if i == 9:  # layer 10 receives from layer 6
                gate = torch.sigmoid(self.ms_gate_6_10)
                x = x + (hidden_states[5] * gate).clone()
            if i == 11:  # layer 12 receives from layer 4
                gate = torch.sigmoid(self.ms_gate_4_12)
                x = x + (hidden_states[3] * gate).clone()

        # U-Net reverse blending from layers 8..1 into 16..9
        for j in range(8):
            gate = torch.sigmoid(self.gates[j])
            x = x + hidden_states[7 - j] * gate

        x = self.final_norm(x)
        logits = self.lm_head(x)
        mean_entropy = torch.stack(attn_entropies).mean()
        self.last_attn_entropy = mean_entropy.detach()
        return logits, mean_entropy

    def tie_weights(self) -> None:
        # Tie lm_head to embedding. If parametrized (spectral_norm), copy data.
        linear = getattr(self.lm_head, "linear", None)
        if isinstance(linear, nn.Linear):
            try:
                with torch.no_grad():
                    linear.weight.copy_(self.token_embedding.weight)
            except Exception:
                linear.weight = self.token_embedding.weight

    def bake_spectral_norm(self) -> None:
        """
        Remove spectral_norm parametrizations by baking them into weights.
        This avoids in-graph spectral norm computations that can conflict with CUDA Graphs.
        """
        for module in self.modules():
            if isinstance(module, SpectralScaledLinear):
                base = getattr(module, "linear", None)
                if base is not None:
                    try:
                        nn_parametrize.remove_parametrizations(base, "weight", leave_parametrized=True)
                    except Exception:
                        pass


def generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.view(1, 1, seq_len, seq_len)
