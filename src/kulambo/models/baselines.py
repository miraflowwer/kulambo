"""Baseline forecasting models for Kulambo (Phase 1).

Provides:
- `SeasonalNaive52`: pure stdlib 52-week seasonal naive with past-only residual quantiles
- `RidgeQuantile`: pure stdlib regularized linear model + past-only residual quantiles
- `LightGBMQuantile`: clean optional LightGBM 5-quantile wrapper + TreeSHAP hook
- `XGBoostQuantile`: clean optional XGBoost 5-quantile wrapper + TreeSHAP hook
- `Chronos2Wrapper`: Colab-ready interface for amazon/chronos-2 (zero-shot & FT)
"""

from __future__ import annotations

import math
from typing import Any

from kulambo.config import QUANTILES
from kulambo.models.evaluation import clip_and_sort_quantiles


def _empirical_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


class SeasonalNaive52:
    """52-week seasonal naive baseline with empirical past-only residual quantiles."""

    def __init__(self, season_length: int = 52) -> None:
        self.season_length = season_length
        self.residual_quantiles_: list[float] = [0.0] * 5
        self.last_series_: list[float] = []

    def fit(self, y_train: list[float]) -> SeasonalNaive52:
        if len(y_train) <= self.season_length:
            raise ValueError(f"Need > {self.season_length} observations to fit SeasonalNaive52.")
        self.last_series_ = [float(v) for v in y_train]
        residuals = [
            float(y_train[t]) - float(y_train[t - self.season_length])
            for t in range(self.season_length, len(y_train))
        ]
        self.residual_quantiles_ = [_empirical_quantile(residuals, q) for q in QUANTILES]
        return self

    def predict_quantiles(self, horizon: int) -> list[list[float]]:
        if not self.last_series_:
            raise RuntimeError("Model must be fit before predicting.")
        preds: list[list[float]] = []
        n = len(self.last_series_)
        for h in range(1, horizon + 1):
            idx = n - self.season_length + (h - 1)
            point = self.last_series_[idx % n]
            raw_q = [point + rq for rq in self.residual_quantiles_]
            preds.append(clip_and_sort_quantiles(raw_q))
        return preds


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for r in range(col + 1, n):
            factor = mat[r][col] / diag
            for c in range(col, n + 1):
                mat[r][c] -= factor * mat[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = mat[r][n] - sum(mat[r][c] * x[c] for c in range(r + 1, n))
        denom = mat[r][r] if abs(mat[r][r]) >= 1e-12 else 1e-12
        x[r] = s / denom
    return x


def _fit_ridge_params(
    x_rows: list[list[float]],
    y_rows: list[float],
    alpha: float,
) -> tuple[list[float], float]:
    """Fit centered L2-regularized linear weights and intercept (pure stdlib)."""
    n = len(x_rows)
    p = len(x_rows[0])
    y_mean = sum(y_rows) / n
    x_means = [sum(row[j] for row in x_rows) / n for j in range(p)]

    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        xc = [x_rows[i][j] - x_means[j] for j in range(p)]
        yc = y_rows[i] - y_mean
        for j in range(p):
            xty[j] += xc[j] * yc
            for k in range(p):
                xtx[j][k] += xc[j] * xc[k]
    for j in range(p):
        xtx[j][j] += alpha

    weights = _solve_linear_system(xtx, xty)
    intercept = y_mean - sum(weights[j] * x_means[j] for j in range(p))
    return weights, intercept


class RidgeQuantile:
    """L2-regularized linear forecaster with past-only expanding-window OOF intervals."""

    def __init__(self, alpha: float = 1.0, min_oof_train_size: int | None = None) -> None:
        self.alpha = alpha
        self.min_oof_train_size = min_oof_train_size
        self.weights_: list[float] = []
        self.intercept_: float = 0.0
        self.oof_residuals_: list[float] = []
        self.residual_quantiles_: list[float] = [0.0] * 5

    def fit(self, x_train: list[list[float]], y_train: list[float]) -> RidgeQuantile:
        n = len(x_train)
        if n < 2 or n != len(y_train):
            raise ValueError("x_train and y_train must have length >= 2 and equal length.")
        p = len(x_train[0])
        if self.min_oof_train_size is not None:
            start_idx = max(1, min(int(self.min_oof_train_size), n - 1))
        else:
            start_idx = max(1, min(max(p + 2, n // 3), n - 1))

        # Strictly past-only chronological expanding-window OOF residuals
        oof_residuals: list[float] = []
        for t in range(start_idx, n):
            w_t, b_t = _fit_ridge_params(x_train[:t], y_train[:t], self.alpha)
            pred_t = b_t + sum(w * x for w, x in zip(w_t, x_train[t], strict=True))
            oof_residuals.append(float(y_train[t]) - pred_t)

        self.weights_, self.intercept_ = _fit_ridge_params(x_train, y_train, self.alpha)
        self.oof_residuals_ = oof_residuals
        self.residual_quantiles_ = [_empirical_quantile(oof_residuals, q) for q in QUANTILES]
        return self

    def _predict_one(self, x_row: list[float]) -> float:
        return self.intercept_ + sum(w * x for w, x in zip(self.weights_, x_row, strict=True))

    def predict_quantiles(self, x_rows: list[list[float]]) -> list[list[float]]:
        if not self.weights_:
            raise RuntimeError("RidgeQuantile must be fit before predicting.")
        return [
            clip_and_sort_quantiles([self._predict_one(xr) + rq for rq in self.residual_quantiles_])
            for xr in x_rows
        ]


class LightGBMQuantile:
    """Optional LightGBM 5-quantile wrapper with TreeSHAP hook (Colab/ML env)."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = dict(params or {})
        self.models_: dict[float, Any] = {}

    def fit(self, x_train: Any, y_train: Any) -> LightGBMQuantile:
        import lightgbm as lgb  # optional dependency

        self.models_ = {}
        for q in QUANTILES:
            cfg = {"objective": "quantile", "alpha": q, "verbose": -1, "random_state": 42}
            cfg.update(self.params)
            model = lgb.LGBMRegressor(**cfg)
            model.fit(x_train, y_train)
            self.models_[q] = model
        return self

    def predict_quantiles(self, x_rows: Any) -> list[list[float]]:
        cols = [list(self.models_[q].predict(x_rows)) for q in QUANTILES]
        n = len(cols[0])
        return [clip_and_sort_quantiles([cols[j][i] for j in range(5)]) for i in range(n)]

    def explain_treeshap(self, x_rows: Any, quantile: float = 0.50) -> Any:
        import shap  # optional dependency

        explainer = shap.TreeExplainer(self.models_[quantile])
        return explainer.shap_values(x_rows)


class XGBoostQuantile:
    """Optional XGBoost 5-quantile wrapper with TreeSHAP hook (Colab/ML env)."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = dict(params or {})
        self.models_: dict[float, Any] = {}

    def fit(self, x_train: Any, y_train: Any) -> XGBoostQuantile:
        import xgboost as xgb  # optional dependency

        self.models_ = {}
        for q in QUANTILES:
            cfg = {
                "objective": "reg:quantileerror",
                "quantile_alpha": q,
                "random_state": 42,
                "verbosity": 0,
            }
            cfg.update(self.params)
            model = xgb.XGBRegressor(**cfg)
            model.fit(x_train, y_train)
            self.models_[q] = model
        return self

    def predict_quantiles(self, x_rows: Any) -> list[list[float]]:
        cols = [list(self.models_[q].predict(x_rows)) for q in QUANTILES]
        n = len(cols[0])
        return [clip_and_sort_quantiles([cols[j][i] for j in range(5)]) for i in range(n)]

    def explain_treeshap(self, x_rows: Any, quantile: float = 0.50) -> Any:
        import shap  # optional dependency

        explainer = shap.TreeExplainer(self.models_[quantile])
        return explainer.shap_values(x_rows)


class Chronos2Wrapper:
    """Colab-ready interface for amazon/chronos-2 zero-shot & fine-tuned forecasting.

    Document pre-training corpus contamination audit before including scores in
    the final holdout comparison.
    """

    def __init__(self, model_id: str = "amazon/chronos-2", device_map: str = "auto") -> None:
        self.model_id = model_id
        self.device_map = device_map
        self.pipeline_: Any = None

    def load(self) -> Chronos2Wrapper:
        from chronos import Chronos2Pipeline  # optional Colab dependency

        self.pipeline_ = Chronos2Pipeline.from_pretrained(self.model_id, device_map=self.device_map)
        return self

    def predict_zero_shot(
        self,
        context_df: Any,
        prediction_length: int = 4,
        id_column: str = "item_id",
        timestamp_column: str = "timestamp",
        target: str = "target",
    ) -> Any:
        if self.pipeline_ is None:
            raise RuntimeError("Call load() before predict_zero_shot().")
        return self.pipeline_.predict_df(
            context_df,
            prediction_length=prediction_length,
            quantile_levels=list(QUANTILES),
            id_column=id_column,
            timestamp_column=timestamp_column,
            target=target,
        )
