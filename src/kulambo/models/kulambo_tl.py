"""Compact Kulambo-TL architecture, exact WIS pinball loss, and ONNX opset-17 parity check.

Guards `torch` and `onnxruntime` imports cleanly so tier specs, analytic parameter
counts, and reference loss helpers remain usable in pure stdlib Python locally.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kulambo.config import HORIZONS_PRIMARY, HORIZONS_SECONDARY, QUANTILES

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local stdlib environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

DEFAULT_HORIZON = len(HORIZONS_PRIMARY) + len(HORIZONS_SECONDARY)
NUM_QUANTILES = len(QUANTILES)

# Parameter-budgeted tiers (verified analytically for in_channels=12, num_entities=32, H=8):
# - tiny:  ~54K params  (target 45K-60K)
# - small: ~174K params (target 160K-200K)
# - base:  ~417K params (target 400K-480K)
KULAMBO_TL_TIERS: dict[str, dict[str, int]] = {
    "tiny": {
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 1,
        "ff_dim": 128,
        "emb_dim": 8,
        "head_hidden": 96,
    },
    "small": {
        "d_model": 80,
        "n_heads": 4,
        "n_layers": 2,
        "ff_dim": 256,
        "emb_dim": 16,
        "head_hidden": 160,
    },
    "base": {
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 2,
        "ff_dim": 384,
        "emb_dim": 24,
        "head_hidden": 256,
    },
}


@dataclass(frozen=True)
class KulamboTLConfig:
    """Configuration for Kulambo-TL."""

    tier: str = "small"
    in_channels: int = 12
    horizon: int = DEFAULT_HORIZON
    num_entities: int = 32
    use_entity_embedding: bool = True
    entity_dropout: float = 0.2
    dropout: float = 0.1
    case_channel_idx: int = 0
    revin_eps: float = 1e-4
    revin_min_std: float = 0.1
    log_clip_max: float = 12.0


def resolve_tier_spec(tier: str) -> dict[str, int]:
    """Return architecture dimensions for a named Kulambo-TL tier."""
    if tier not in KULAMBO_TL_TIERS:
        raise ValueError(f"Unknown Kulambo-TL tier={tier!r}; expected {tuple(KULAMBO_TL_TIERS)}")
    return dict(KULAMBO_TL_TIERS[tier])


def count_kulambo_tl_params_analytic(
    tier: str = "small",
    in_channels: int = 12,
    num_entities: int = 32,
    horizon: int = DEFAULT_HORIZON,
    use_entity_embedding: bool = True,
) -> int:
    """Compute exact KulamboTL parameter count using pure stdlib arithmetic."""
    spec = resolve_tier_spec(tier)
    d = spec["d_model"]
    ff = spec["ff_dim"]
    n_layers = spec["n_layers"]
    emb = spec["emb_dim"]
    hh = spec["head_hidden"]
    half_d = d // 2
    # Multi-scale causal Conv1d stem: k=3 and k=5 branches + LayerNorm
    conv_stem = (in_channels * half_d * 3 + half_d) + (in_channels * (d - half_d) * 5 + (d - half_d))
    stem_norm = 2 * d
    # Optional entity embedding + linear projection to d_model
    ent_params = (num_entities * emb + emb * d + d) if use_entity_embedding else 0
    # TransformerEncoderLayer (norm_first=True, MultiheadAttention q/k/v/out + bias + FFN + 2 LayerNorms)
    mha_per_layer = (3 * d * d + 3 * d) + (d * d + d)
    ffn_per_layer = (d * ff + ff) + (ff * d + d)
    ln_per_layer = 4 * d
    enc_params = n_layers * (mha_per_layer + ffn_per_layer + ln_per_layer)
    # Temporal attention pooling score Linear(d, 1)
    attn_pool = d + 1
    # Quantile head MLP: Linear(2*d, hh) -> GELU -> Linear(hh, horizon * 5)
    out_dim = horizon * NUM_QUANTILES
    head_params = (2 * d * hh + hh) + (hh * out_dim + out_dim)
    return conv_stem + stem_norm + ent_params + enc_params + attn_pool + head_params


def require_torch() -> None:
    """Raise a clear ImportError when PyTorch is unavailable."""
    if not HAS_TORCH:
        raise ImportError(
            "This operation requires optional dependency 'torch' (installed on Colab L4)."
        )


def wis_pinball_loss_reference(
    y_true: list[list[float]],
    q_pred: list[list[list[float]]],
    primary_weight: float = 1.0,
    secondary_weight: float = 0.25,
) -> float:
    """Pure-stdlib exact weighted Bracher WIS / 5-quantile pinball loss for parity tests."""
    b_size = len(y_true)
    if b_size == 0 or b_size != len(q_pred):
        raise ValueError("y_true and q_pred must be non-empty with equal batch size.")
    horizon = len(y_true[0])
    h_weights = [primary_weight if h < 4 else secondary_weight for h in range(horizon)]
    w_sum = sum(h_weights)
    if w_sum <= 0.0:
        raise ValueError("Horizon weights must sum to a positive value.")

    total = 0.0
    for b in range(b_size):
        row_loss = 0.0
        for h in range(horizon):
            y = float(y_true[b][h])
            qs = q_pred[b][h]
            pb_sum = 0.0
            for j, q_lvl in enumerate(QUANTILES):
                diff = y - float(qs[j])
                pb_sum += max(q_lvl * diff, (q_lvl - 1.0) * diff)
            wis_bh = (2.0 / 5.0) * pb_sum
            row_loss += h_weights[h] * wis_bh
        total += row_loss / w_sum
    return total / b_size


def wis_pinball_loss(
    y_true: Any,
    q_pred: Any,
    primary_weight: float = 1.0,
    secondary_weight: float = 0.25,
) -> Any:
    """Differentiable exact Bracher WIS / 5-quantile pinball loss.

    Args:
        y_true: Tensor of shape `(B, H)`.
        q_pred: Tensor of shape `(B, H, 5)` ordered `(q05, q10, q50, q90, q95)`.
        primary_weight: Weight applied to horizons `h = 1..4` (`idx 0..3`).
        secondary_weight: Weight applied to horizons `h = 5..H` (`idx >= 4`).
    """
    require_torch()
    if y_true.ndim != 2 or q_pred.ndim != 3 or q_pred.shape[-1] != NUM_QUANTILES:
        raise ValueError(
            f"Expected y_true (B, H) and q_pred (B, H, 5), got {tuple(y_true.shape)} and {tuple(q_pred.shape)}"
        )
    horizon = y_true.shape[1]
    q_levels = torch.tensor(QUANTILES, dtype=q_pred.dtype, device=q_pred.device).view(1, 1, NUM_QUANTILES)
    diff = y_true.unsqueeze(-1) - q_pred
    pinball = torch.maximum(q_levels * diff, (q_levels - 1.0) * diff)
    # Exact identity for K=2 central intervals: WIS = (1 / 2.5) * sum_{q} pinball_q
    wis_bh = (2.0 / 5.0) * pinball.sum(dim=-1)

    h_weights = torch.tensor(
        [primary_weight if h < 4 else secondary_weight for h in range(horizon)],
        dtype=q_pred.dtype,
        device=q_pred.device,
    )
    h_weights = h_weights / h_weights.sum()
    return (wis_bh * h_weights.view(1, horizon)).sum(dim=-1).mean()


def _revin_normalize_case_channel(
    x: Any,
    case_channel_idx: int,
    revin_eps: float,
    revin_min_std: float,
) -> tuple[Any, Any, Any]:
    """Causal per-window RevIN on the `log1p(case_count)` input channel only."""
    case_in = x[:, :, case_channel_idx : case_channel_idx + 1]
    mu = case_in.mean(dim=1, keepdim=True)
    var = ((case_in - mu) * (case_in - mu)).mean(dim=1, keepdim=True)
    std = torch.sqrt(var + revin_eps).clamp(min=revin_min_std)
    case_norm = (case_in - mu) / std
    if case_channel_idx == 0:
        x_norm = torch.cat([case_norm, x[:, :, 1:]], dim=-1) if x.shape[-1] > 1 else case_norm
    elif case_channel_idx == x.shape[-1] - 1:
        x_norm = torch.cat([x[:, :, :-1], case_norm], dim=-1)
    else:
        x_norm = torch.cat(
            [x[:, :, :case_channel_idx], case_norm, x[:, :, case_channel_idx + 1 :]],
            dim=-1,
        )
    return x_norm, mu, std


def _decode_noncrossing_quantiles(
    raw: Any,
    mu: Any,
    std: Any,
    horizon: int,
    log_clip_max: float = 12.0,
) -> Any:
    """Map raw `(B, H*5)` logits to non-negative, non-crossing `(B, H, 5)` quantiles."""
    b_size = raw.shape[0]
    p = raw.view(b_size, horizon, NUM_QUANTILES)
    q50_n = p[:, :, 0]
    d1 = F.softplus(p[:, :, 1])
    d2 = F.softplus(p[:, :, 2])
    d3 = F.softplus(p[:, :, 3])
    d4 = F.softplus(p[:, :, 4])

    q10_n = q50_n - d1
    q05_n = q10_n - d2
    q90_n = q50_n + d3
    q95_n = q90_n + d4
    q_norm = torch.stack([q05_n, q10_n, q50_n, q90_n, q95_n], dim=-1)
    q_log = q_norm * std + mu
    return torch.clamp(torch.exp(torch.clamp(q_log, max=log_clip_max)) - 1.0, min=0.0)


if HAS_TORCH:

    class _SharedEntityDropoutEmbedding(nn.Module):
        """Entity embedding where index 0 is `<UNK>` with training-time dropout."""

        def __init__(
            self,
            num_entities: int,
            emb_dim: int,
            out_dim: int,
            entity_dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.embedding = nn.Embedding(num_entities, emb_dim)
            self.proj = nn.Linear(emb_dim, out_dim)
            self.entity_dropout = float(entity_dropout)

        def forward(self, entity_idx: torch.Tensor) -> torch.Tensor:
            if self.training and self.entity_dropout > 0.0:
                drop_mask = torch.rand(entity_idx.shape, device=entity_idx.device) < self.entity_dropout
                idx = torch.where(drop_mask, torch.zeros_like(entity_idx), entity_idx)
            else:
                idx = entity_idx
            return self.proj(self.embedding(idx))


    class _NonCrossingQuantileHead(nn.Module):
        """Temporal attention pooling + last-step concat + Softplus non-crossing head."""

        def __init__(self, d_model: int, head_hidden: int, horizon: int, log_clip_max: float = 12.0) -> None:
            super().__init__()
            self.horizon = horizon
            self.log_clip_max = float(log_clip_max)
            self.attn_score = nn.Linear(d_model, 1)
            self.mlp = nn.Sequential(
                nn.Linear(2 * d_model, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, horizon * NUM_QUANTILES),
            )

        def forward(self, h: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
            weights = torch.softmax(self.attn_score(h).squeeze(-1), dim=1)
            pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
            last_step = h[:, -1, :]
            raw = self.mlp(torch.cat([pooled, last_step], dim=-1))
            return _decode_noncrossing_quantiles(raw, mu, std, self.horizon, self.log_clip_max)


    class KulamboTL(nn.Module):
        """Compact causal Conv1d + Transformer forecaster with RevIN and non-crossing quantiles."""

        def __init__(
            self,
            tier: str = "small",
            in_channels: int = 12,
            horizon: int = DEFAULT_HORIZON,
            num_entities: int = 32,
            use_entity_embedding: bool = True,
            entity_dropout: float = 0.2,
            dropout: float = 0.1,
            case_channel_idx: int = 0,
            revin_eps: float = 1e-4,
            revin_min_std: float = 0.1,
            log_clip_max: float = 12.0,
        ) -> None:
            super().__init__()
            spec = resolve_tier_spec(tier)
            self.tier = tier
            self.in_channels = in_channels
            self.horizon = horizon
            self.num_entities = num_entities
            self.use_entity_embedding = use_entity_embedding
            self.case_channel_idx = case_channel_idx
            self.revin_eps = float(revin_eps)
            self.revin_min_std = float(revin_min_std)

            d_model = spec["d_model"]
            half_d = d_model // 2
            other_d = d_model - half_d

            self.conv_k3 = nn.Conv1d(in_channels, half_d, kernel_size=3, padding=0)
            self.conv_k5 = nn.Conv1d(in_channels, other_d, kernel_size=5, padding=0)
            self.stem_norm = nn.LayerNorm(d_model)
            self.stem_act = nn.GELU()

            self.entity_module: _SharedEntityDropoutEmbedding | None = (
                _SharedEntityDropoutEmbedding(
                    num_entities=num_entities,
                    emb_dim=spec["emb_dim"],
                    out_dim=d_model,
                    entity_dropout=entity_dropout,
                )
                if use_entity_embedding
                else None
            )

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=spec["n_heads"],
                dim_feedforward=spec["ff_dim"],
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer,
                num_layers=spec["n_layers"],
                enable_nested_tensor=False,
            )
            self.head = _NonCrossingQuantileHead(
                d_model=d_model,
                head_hidden=spec["head_hidden"],
                horizon=horizon,
                log_clip_max=log_clip_max,
            )

        def forward(
            self,
            x_seq: torch.Tensor,
            entity_idx: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x_norm, mu, std = _revin_normalize_case_channel(
                x_seq,
                case_channel_idx=self.case_channel_idx,
                revin_eps=self.revin_eps,
                revin_min_std=self.revin_min_std,
            )
            x_t = x_norm.transpose(1, 2)  # (B, C, L)
            h3 = self.conv_k3(F.pad(x_t, (2, 0)))
            h5 = self.conv_k5(F.pad(x_t, (4, 0)))
            h = torch.cat([h3, h5], dim=1).transpose(1, 2)  # (B, L, d_model)
            h = self.stem_act(self.stem_norm(h))

            if self.entity_module is not None:
                if entity_idx is None:
                    entity_idx = torch.zeros(x_seq.shape[0], dtype=torch.long, device=x_seq.device)
                h = h + self.entity_module(entity_idx).unsqueeze(1)

            h = self.encoder(h)
            return self.head(h, mu, std)

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

else:

    class KulamboTL:  # type: ignore[no-redef]
        """Stub raised when torch is absent in stdlib-only local environments."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()


def build_kulambo_tl(config: KulamboTLConfig) -> KulamboTL:
    """Instantiate KulamboTL from a KulamboTLConfig."""
    require_torch()
    return KulamboTL(
        tier=config.tier,
        in_channels=config.in_channels,
        horizon=config.horizon,
        num_entities=config.num_entities,
        use_entity_embedding=config.use_entity_embedding,
        entity_dropout=config.entity_dropout,
        dropout=config.dropout,
        case_channel_idx=config.case_channel_idx,
        revin_eps=config.revin_eps,
        revin_min_std=config.revin_min_std,
        log_clip_max=config.log_clip_max,
    )


def export_to_onnx_and_verify(
    model: Any,
    sample_x: Any,
    sample_entity_idx: Any,
    onnx_path: str | Path,
    opset: int = 17,
    atol: float = 1e-4,
    n_bench_runs: int = 50,
) -> dict[str, Any]:
    """Export model to ONNX opset 17, verify ORT parity < atol, and benchmark CPU latency."""
    require_torch()
    import inspect
    import numpy as np
    import onnxruntime as ort

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = bool(model.training)
    orig_device = next(model.parameters()).device
    model.eval()
    model_cpu = model.to("cpu")
    x_cpu = sample_x.detach().to("cpu", dtype=torch.float32)
    e_cpu = sample_entity_idx.detach().to("cpu", dtype=torch.long)

    with torch.no_grad():
        pt_out = model_cpu(x_cpu, e_cpu).numpy()

    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["x_seq", "entity_idx"],
        "output_names": ["quantiles"],
        "dynamic_axes": {
            "x_seq": {0: "batch"},
            "entity_idx": {0: "batch"},
            "quantiles": {0: "batch"},
        },
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, (x_cpu, e_cpu), str(out_path), **export_kwargs)

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_inputs = {"x_seq": x_cpu.numpy(), "entity_idx": e_cpu.numpy()}
    ort_out = session.run(["quantiles"], ort_inputs)[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    if max_abs_diff >= atol:
        raise AssertionError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6e} >= atol={atol:.6e}"
        )

    # CPU latency benchmark (batch=1 single-origin inference)
    b1_inputs = {"x_seq": x_cpu[:1].numpy(), "entity_idx": e_cpu[:1].numpy()}
    for _ in range(5):
        session.run(["quantiles"], b1_inputs)
    timings_ms: list[float] = []
    for _ in range(max(1, n_bench_runs)):
        t0 = time.perf_counter()
        session.run(["quantiles"], b1_inputs)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    timings_ms.sort()
    mean_ms = sum(timings_ms) / len(timings_ms)
    median_ms = timings_ms[len(timings_ms) // 2]

    # Restore original device and training flag.
    model.to(orig_device)
    model.train(was_training)

    size_bytes = out_path.stat().st_size
    return {
        "onnx_path": str(out_path),
        "opset": opset,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "max_abs_diff": max_abs_diff,
        "atol": atol,
        "parity_ok": True,
        "cpu_latency_ms_mean": round(mean_ms, 4),
        "cpu_latency_ms_median": round(median_ms, 4),
        "bench_runs": max(1, n_bench_runs),
    }
