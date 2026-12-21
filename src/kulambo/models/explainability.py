"""Neural associative attribution (Input x Gradient) for Kulambo Phase 2 models.

Guarded for optional PyTorch so importing module metadata works in stdlib Python.
Outputs are explicitly tagged as associative, never causal.
"""

from __future__ import annotations

from typing import Any

from kulambo.models.kulambo_tl import HAS_TORCH, require_torch

ATTRIBUTION_DISCLAIMER = "Neural Input x Gradient associative attribution (q50); NOT causal effects."

if HAS_TORCH:
    import torch


def compute_input_x_gradient(
    model: Any,
    x_batch: Any,
    entity_idx: Any,
    feature_names: tuple[str, ...] | list[str],
    horizon_idx: int = 0,
    quantile_idx: int = 2,
    top_k: int = 15,
) -> dict[str, Any]:
    """Compute Input x Gradient attribution over `(L, C)` aggregated by channel and lag.

    Args:
        model: Trained `KulamboTL` or `BiLSTMQuantile` module.
        x_batch: Input tensor of shape `(B, L, C)`.
        entity_idx: Entity index tensor of shape `(B,)`.
        feature_names: Ordered channel names of length `C`.
        horizon_idx: 0-based forecast horizon index (`0` => `h=1`).
        quantile_idx: 0-based quantile index (`2` => `q50`).
        top_k: Number of top `(feature, lag)` entries to include.
    """
    require_torch()
    if x_batch.ndim != 3:
        raise ValueError(f"Expected x_batch of shape (B, L, C), got {tuple(x_batch.shape)}")
    _, seq_len, n_ch = x_batch.shape
    if len(feature_names) != n_ch:
        raise ValueError(f"feature_names length {len(feature_names)} != channels {n_ch}")

    was_training = bool(model.training)
    device = next(model.parameters()).device
    model.eval()
    model.zero_grad(set_to_none=True)

    x_inp = x_batch.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)
    e_inp = entity_idx.detach().to(device=device, dtype=torch.long)

    out = model(x_inp, e_inp)
    target = out[:, horizon_idx, quantile_idx].sum()
    target.backward()

    if x_inp.grad is None:
        raise RuntimeError("Gradient wrt input tensor is None during Input x Gradient.")

    attr = (x_inp * x_inp.grad).detach().cpu()  # (B, L, C)
    mean_abs_lc = attr.abs().mean(dim=0)  # (L, C)
    mean_signed_lc = attr.mean(dim=0)  # (L, C)
    mean_abs_c = mean_abs_lc.mean(dim=0)  # (C,)
    mean_signed_c = mean_signed_lc.mean(dim=0)  # (C,)

    channel_summary = [
        {
            "feature": str(feature_names[c]),
            "mean_abs_attr": round(float(mean_abs_c[c].item()), 6),
            "mean_signed_attr": round(float(mean_signed_c[c].item()), 6),
        }
        for c in range(n_ch)
    ]
    channel_summary.sort(key=lambda d: d["mean_abs_attr"], reverse=True)

    lag_entries: list[dict[str, Any]] = []
    for t in range(seq_len):
        lag = seq_len - t  # lag=1 is the most recent observed timestep in the window
        for c in range(n_ch):
            lag_entries.append({
                "feature": str(feature_names[c]),
                "lag": int(lag),
                "mean_abs_attr": round(float(mean_abs_lc[t, c].item()), 6),
                "mean_signed_attr": round(float(mean_signed_lc[t, c].item()), 6),
            })
    lag_entries.sort(key=lambda d: d["mean_abs_attr"], reverse=True)

    model.zero_grad(set_to_none=True)
    model.train(was_training)

    return {
        "attribution_disclaimer": ATTRIBUTION_DISCLAIMER,
        "method": "input_x_gradient",
        "horizon": int(horizon_idx + 1),
        "quantile_idx": int(quantile_idx),
        "n_samples": int(x_batch.shape[0]),
        "context_length": int(seq_len),
        "by_channel": channel_summary,
        "top_channel_lags": lag_entries[: max(1, top_k)],
    }
