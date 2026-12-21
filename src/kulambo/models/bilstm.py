"""Controlled BiLSTMQuantile baseline matching Kulambo-TL's small-tier budget.

Shares the exact causal RevIN + `log1p`, `<UNK>` entity dropout embedding,
temporal attention pooling, non-crossing 5-quantile head, and WIS pinball loss
so architecture vs. transfer-data effects stay cleanly isolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kulambo.models.kulambo_tl import (
    DEFAULT_HORIZON,
    HAS_TORCH,
    NUM_QUANTILES,
    _revin_normalize_case_channel,
    require_torch,
)

if HAS_TORCH:
    import torch
    import torch.nn as nn

    from kulambo.models.kulambo_tl import (
        _NonCrossingQuantileHead,
        _SharedEntityDropoutEmbedding,
    )

BILSTM_DEFAULT_SPEC: dict[str, int] = {
    "hidden_size": 64,
    "num_layers": 2,
    "emb_dim": 16,
    "head_hidden": 128,
}


@dataclass(frozen=True)
class BiLSTMConfig:
    """Configuration for BiLSTMQuantile (~180K params matching Kulambo-TL small tier)."""

    in_channels: int = 12
    horizon: int = DEFAULT_HORIZON
    num_entities: int = 32
    hidden_size: int = BILSTM_DEFAULT_SPEC["hidden_size"]
    num_layers: int = BILSTM_DEFAULT_SPEC["num_layers"]
    emb_dim: int = BILSTM_DEFAULT_SPEC["emb_dim"]
    head_hidden: int = BILSTM_DEFAULT_SPEC["head_hidden"]
    use_entity_embedding: bool = True
    entity_dropout: float = 0.2
    dropout: float = 0.1
    case_channel_idx: int = 0
    revin_eps: float = 1e-4
    revin_min_std: float = 0.1
    log_clip_max: float = 12.0


def count_bilstm_params_analytic(
    in_channels: int = 12,
    num_entities: int = 32,
    horizon: int = DEFAULT_HORIZON,
    hidden_size: int = BILSTM_DEFAULT_SPEC["hidden_size"],
    num_layers: int = BILSTM_DEFAULT_SPEC["num_layers"],
    emb_dim: int = BILSTM_DEFAULT_SPEC["emb_dim"],
    head_hidden: int = BILSTM_DEFAULT_SPEC["head_hidden"],
    use_entity_embedding: bool = True,
) -> int:
    """Compute exact BiLSTMQuantile parameter count using pure stdlib arithmetic."""
    h = hidden_size
    d_bi = 2 * h
    lstm_params = 0
    for layer in range(num_layers):
        in_dim = in_channels if layer == 0 else d_bi
        # PyTorch bidirectional LSTM has weight_ih, weight_hh, bias_ih, bias_hh per direction
        lstm_params += 2 * 4 * (in_dim * h + h * h + h + h)
    ent_params = (num_entities * emb_dim + emb_dim * d_bi + d_bi) if use_entity_embedding else 0
    attn_pool = d_bi + 1
    out_dim = horizon * NUM_QUANTILES
    head_params = (2 * d_bi * head_hidden + head_hidden) + (head_hidden * out_dim + out_dim)
    return lstm_params + ent_params + attn_pool + head_params


if HAS_TORCH:

    class BiLSTMQuantile(nn.Module):
        """Bidirectional LSTM over a strictly causal past window with RevIN & non-crossing quantiles."""

        def __init__(
            self,
            in_channels: int = 12,
            horizon: int = DEFAULT_HORIZON,
            num_entities: int = 32,
            hidden_size: int = BILSTM_DEFAULT_SPEC["hidden_size"],
            num_layers: int = BILSTM_DEFAULT_SPEC["num_layers"],
            emb_dim: int = BILSTM_DEFAULT_SPEC["emb_dim"],
            head_hidden: int = BILSTM_DEFAULT_SPEC["head_hidden"],
            use_entity_embedding: bool = True,
            entity_dropout: float = 0.2,
            dropout: float = 0.1,
            case_channel_idx: int = 0,
            revin_eps: float = 1e-4,
            revin_min_std: float = 0.1,
            log_clip_max: float = 12.0,
        ) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.horizon = horizon
            self.num_entities = num_entities
            self.use_entity_embedding = use_entity_embedding
            self.case_channel_idx = case_channel_idx
            self.revin_eps = float(revin_eps)
            self.revin_min_std = float(revin_min_std)

            d_bi = 2 * hidden_size
            self.lstm = nn.LSTM(
                input_size=in_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.entity_module: _SharedEntityDropoutEmbedding | None = (
                _SharedEntityDropoutEmbedding(
                    num_entities=num_entities,
                    emb_dim=emb_dim,
                    out_dim=d_bi,
                    entity_dropout=entity_dropout,
                )
                if use_entity_embedding
                else None
            )
            self.head = _NonCrossingQuantileHead(
                d_model=d_bi,
                head_hidden=head_hidden,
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
            if x_norm.device.type == "cpu":
                # Avoid PyTorch CPU oneDNN primitive error at eval batch_size=1 on Apple Silicon.
                prev_mkldnn = torch.backends.mkldnn.enabled
                torch.backends.mkldnn.enabled = False
                try:
                    h, _ = self.lstm(x_norm)
                finally:
                    torch.backends.mkldnn.enabled = prev_mkldnn
            else:
                h, _ = self.lstm(x_norm)
            if self.entity_module is not None:
                if entity_idx is None:
                    entity_idx = torch.zeros(x_seq.shape[0], dtype=torch.long, device=x_seq.device)
                h = h + self.entity_module(entity_idx).unsqueeze(1)
            return self.head(h, mu, std)

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

else:

    class BiLSTMQuantile:  # type: ignore[no-redef]
        """Stub raised when torch is absent in stdlib-only local environments."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()


def build_bilstm_quantile(config: BiLSTMConfig) -> BiLSTMQuantile:
    """Instantiate BiLSTMQuantile from a BiLSTMConfig."""
    require_torch()
    return BiLSTMQuantile(
        in_channels=config.in_channels,
        horizon=config.horizon,
        num_entities=config.num_entities,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        emb_dim=config.emb_dim,
        head_hidden=config.head_hidden,
        use_entity_embedding=config.use_entity_embedding,
        entity_dropout=config.entity_dropout,
        dropout=config.dropout,
        case_channel_idx=config.case_channel_idx,
        revin_eps=config.revin_eps,
        revin_min_std=config.revin_min_std,
        log_clip_max=config.log_clip_max,
    )
