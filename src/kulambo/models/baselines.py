"""Baseline forecasting models for Kulambo (Phase 1).

Provides:
- `SeasonalNaive52`: pure stdlib 52-week seasonal naive with past-only residual quantiles
- `RidgeQuantile`: pure stdlib regularized linear model + past-only residual quantiles
- `ETSQuantile`: optional statsmodels ExponentialSmoothing wrapper + residual quantiles
- `LightGBMQuantile`: clean optional LightGBM 5-quantile wrapper + TreeSHAP hook
- `XGBoostQuantile`: clean optional XGBoost 5-quantile wrapper + TreeSHAP hook
- `Chronos2Wrapper`: Colab-ready interface for amazon/chronos-2 (zero-shot & FT)
"""

from __future__ import annotations

import math
import sys
import warnings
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


try:
    import numpy as _NUMPY  # type: ignore[import-not-found]
except ImportError:
    _NUMPY = None


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b using NumPy when installed, else stdlib Gaussian elimination."""
    if _NUMPY is not None:
        mat_a = _NUMPY.asarray(a, dtype=_NUMPY.float64)
        vec_b = _NUMPY.asarray(b, dtype=_NUMPY.float64)
        try:
            return _NUMPY.linalg.solve(mat_a, vec_b).tolist()
        except _NUMPY.linalg.LinAlgError:
            pass
    # Pure stdlib Gaussian elimination with partial pivoting (fallback).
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
            xcj = xc[j]
            xty[j] += xcj * yc
            row_j = xtx[j]
            for k in range(j, p):
                row_j[k] += xcj * xc[k]
    for j in range(p):
        xtx[j][j] += alpha
        for k in range(j + 1, p):
            xtx[k][j] = xtx[j][k]

    weights = _solve_linear_system(xtx, xty)
    intercept = y_mean - sum(weights[j] * x_means[j] for j in range(p))
    return weights, intercept


def _fit_ridge_from_sums(
    s_xx: list[list[float]],
    s_xy: list[float],
    s_x: list[float],
    s_y: float,
    m: int,
    alpha: float,
) -> tuple[list[float], float]:
    """Exact centered L2 ridge fit from cumulative uncentered sufficient statistics."""
    p = len(s_x)
    inv_m = 1.0 / m
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for j in range(p):
        sxj = s_x[j]
        xty[j] = s_xy[j] - sxj * s_y * inv_m
        s_xx_j = s_xx[j]
        row_j = xtx[j]
        for k in range(j, p):
            val = s_xx_j[k] - sxj * s_x[k] * inv_m
            row_j[k] = val
            xtx[k][j] = val
        xtx[j][j] += alpha

    weights = _solve_linear_system(xtx, xty)
    intercept = (s_y - sum(weights[j] * s_x[j] for j in range(p))) * inv_m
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

    def fit(
        self,
        x_train: list[list[float]],
        y_train: list[float],
        embargo: int = 0,
    ) -> RidgeQuantile:
        n = len(x_train)
        if n < 2 or n != len(y_train):
            raise ValueError("x_train and y_train must have length >= 2 and equal length.")
        if embargo < 0:
            raise ValueError(f"embargo must be >= 0, got {embargo}")
        p = len(x_train[0])
        if self.min_oof_train_size is not None:
            base_start = max(1, min(int(self.min_oof_train_size), n - 1))
        else:
            base_start = max(1, min(max(p + 2, n // 3), n - 1))
        start_idx = max(base_start, embargo + 1)

        # Strictly past-only chronological expanding-window OOF residuals.
        # For multi-step horizon h, callers pass embargo = h - 1 so index t trains
        # strictly on x_train[:t - embargo] and y_train[:t - embargo] (zero target overlap).
        s_xx = [[0.0] * p for _ in range(p)]
        s_xy = [0.0] * p
        s_x = [0.0] * p
        s_y = 0.0
        added_up_to = 0

        def _advance_sums(target_end: int) -> None:
            nonlocal s_y, added_up_to
            while added_up_to < target_end:
                xr = x_train[added_up_to]
                yv = float(y_train[added_up_to])
                s_y += yv
                for j in range(p):
                    xj = xr[j]
                    s_x[j] += xj
                    s_xy[j] += xj * yv
                    row_j = s_xx[j]
                    for k in range(j, p):
                        row_j[k] += xj * xr[k]
                added_up_to += 1

        oof_residuals: list[float] = []
        for t in range(start_idx, n):
            train_end = t - embargo
            if train_end < 1:
                continue
            _advance_sums(train_end)
            w_t, b_t = _fit_ridge_from_sums(s_xx, s_xy, s_x, s_y, train_end, self.alpha)
            pred_t = b_t + sum(w * x for w, x in zip(w_t, x_train[t], strict=True))
            oof_residuals.append(float(y_train[t]) - pred_t)

        _advance_sums(n)
        self.weights_, self.intercept_ = _fit_ridge_from_sums(s_xx, s_xy, s_x, s_y, n, self.alpha)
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


class ETSQuantile:
    """Optional statsmodels ExponentialSmoothing wrapper with residual quantiles."""

    def __init__(
        self,
        season_length: int = 52,
        trend: str | None = "add",
        seasonal: str | None = "add",
        damped_trend: bool = True,
    ) -> None:
        self.season_length = season_length
        self.trend = trend
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self.model_fit_: Any = None
        self.residual_quantiles_: list[float] = [0.0] * 5
        self._fallback_point_: float | None = None
        self.fit_mode_: str = "unfit"

    def fit(self, y_train: list[float]) -> ETSQuantile:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing  # optional dependency
        except ImportError as exc:
            raise ImportError(
                "ETSQuantile requires optional dependency 'statsmodels'. "
                "Install it via `pip install statsmodels` (Colab/ML env)."
            ) from exc

        if len(y_train) < 8:
            raise ValueError("Need >= 8 observations to fit ETSQuantile.")
        y_vals = [float(v) for v in y_train]
        finite_y = [v for v in y_vals if math.isfinite(v)]
        last_finite = finite_y[-1] if finite_y else 0.0
        use_seasonal = self.seasonal if len(y_vals) >= 2 * self.season_length else None

        candidates: list[tuple[str, str | None, bool, str | None]] = [
            ("primary", self.trend, self.damped_trend if self.trend is not None else False, use_seasonal),
        ]
        if self.trend is not None and self.damped_trend:
            candidates.append(("non_damped", self.trend, False, use_seasonal))
        if use_seasonal is not None or self.trend is not None:
            candidates.append(("ses_fallback", None, False, None))

        fitted_ok = False
        for mode, tr, damped, seas in candidates:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ExponentialSmoothing(
                        y_vals,
                        trend=tr,
                        damped_trend=damped,
                        seasonal=seas,
                        seasonal_periods=self.season_length if seas is not None else None,
                        initialization_method="estimated",
                    )
                    fit_obj = model.fit(optimized=True)
                    residuals = [float(r) for r in fit_obj.resid if math.isfinite(float(r))]
                    probe = [float(v) for v in fit_obj.forecast(1)]
                if residuals and probe and all(math.isfinite(v) for v in probe):
                    self.model_fit_ = fit_obj
                    self._fallback_point_ = last_finite
                    self.residual_quantiles_ = [_empirical_quantile(residuals, q) for q in QUANTILES]
                    self.fit_mode_ = mode
                    fitted_ok = True
                    break
            except Exception:
                continue

        if not fitted_ok:
            # Ultimate finite fallback: random-walk level + finite first-difference residuals.
            self.model_fit_ = None
            self._fallback_point_ = last_finite
            diffs = [
                y_vals[t] - y_vals[t - 1]
                for t in range(1, len(y_vals))
                if math.isfinite(y_vals[t]) and math.isfinite(y_vals[t - 1])
            ]
            self.residual_quantiles_ = [_empirical_quantile(diffs, q) for q in QUANTILES]
            self.fit_mode_ = "rw_fallback"
        return self

    def predict_quantiles(self, horizon: int) -> list[list[float]]:
        if self.fit_mode_ == "unfit":
            raise RuntimeError("ETSQuantile must be fit before predicting.")
        fallback = 0.0 if self._fallback_point_ is None else self._fallback_point_
        if self.model_fit_ is None:
            forecasts = [fallback] * horizon
        else:
            try:
                raw_fc = [float(v) for v in self.model_fit_.forecast(horizon)]
            except Exception:
                raw_fc = [fallback] * horizon
            forecasts = [v if math.isfinite(v) else fallback for v in raw_fc]
        preds: list[list[float]] = []
        for h_idx, point in enumerate(forecasts, start=1):
            scale = math.sqrt(float(h_idx))
            raw_q = [point + rq * scale for rq in self.residual_quantiles_]
            preds.append(clip_and_sort_quantiles(raw_q))
        return preds


class LightGBMQuantile:
    """Optional LightGBM 5-quantile wrapper with TreeSHAP hook (Colab/ML env)."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = dict(params or {})
        self.models_: dict[float, Any] = {}

    def fit(self, x_train: Any, y_train: Any) -> LightGBMQuantile:
        import lightgbm as lgb  # optional dependency
        import numpy as np  # optional dependency

        x_arr = np.asarray(x_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.float32)
        self.models_ = {}
        for q in QUANTILES:
            cfg = {
                "objective": "quantile",
                "alpha": q,
                "n_estimators": 100,
                "num_leaves": 15,
                "max_depth": 4,
                "min_child_samples": 15,
                "n_jobs": 1 if sys.platform == "darwin" else -1,
                "verbose": -1,
                "force_col_wise": True,
                "random_state": 42,
            }
            cfg.update(self.params)
            model = lgb.LGBMRegressor(**cfg)
            model.fit(x_arr, y_arr)
            self.models_[q] = model
        return self

    def predict_quantiles(self, x_rows: Any) -> list[list[float]]:
        import numpy as np  # optional dependency

        x_arr = np.asarray(x_rows, dtype=np.float32)
        cols = [list(self.models_[q].predict(x_arr)) for q in QUANTILES]
        n = len(cols[0])
        return [clip_and_sort_quantiles([float(cols[j][i]) for j in range(5)]) for i in range(n)]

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
        import numpy as np  # optional dependency
        import xgboost as xgb  # optional dependency

        x_arr = np.asarray(x_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.float32)
        self.models_ = {}
        for q in QUANTILES:
            cfg = {
                "objective": "reg:quantileerror",
                "quantile_alpha": q,
                "n_estimators": 100,
                "max_depth": 4,
                "tree_method": "hist",
                "n_jobs": 1 if sys.platform == "darwin" else -1,
                "verbosity": 0,
                "random_state": 42,
            }
            cfg.update(self.params)
            model = xgb.XGBRegressor(**cfg)
            model.fit(x_arr, y_arr)
            self.models_[q] = model
        return self

    def predict_quantiles(self, x_rows: Any) -> list[list[float]]:
        import numpy as np  # optional dependency

        x_arr = np.asarray(x_rows, dtype=np.float32)
        cols = [list(self.models_[q].predict(x_arr)) for q in QUANTILES]
        n = len(cols[0])
        return [clip_and_sort_quantiles([float(cols[j][i]) for j in range(5)]) for i in range(n)]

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

    @staticmethod
    def extract_chronos2_quantiles(pred_df: Any) -> list[list[float]]:
        """Extract ordered 5-quantile rows from a Chronos-2 prediction frame.

        Resolves quantile column names robustly whether named ``"0.1"``, ``"0.10"``,
        or float ``0.1`` (matching ``QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)``),
        and projects every row through ``clip_and_sort_quantiles``.
        """
        if isinstance(pred_df, list):
            if not pred_df:
                return []
            cols = list(pred_df[0].keys())
            col_getter = lambda c: [row[c] for row in pred_df]  # noqa: E731
        else:
            cols = list(pred_df.columns)
            col_getter = lambda c: list(pred_df[c])  # noqa: E731

        parsed_cols: list[tuple[float, Any]] = []
        for col in cols:
            try:
                parsed_cols.append((float(str(col).strip()), col))
            except (TypeError, ValueError):
                continue

        resolved: list[Any] = []
        for q in QUANTILES:
            match = next((raw_col for val, raw_col in parsed_cols if abs(val - q) < 1e-9), None)
            if match is None:
                raise KeyError(
                    f"Missing Chronos-2 quantile column for q={q:.2f}; available columns={cols}"
                )
            resolved.append(match)

        series_by_q = [col_getter(col) for col in resolved]
        n = len(series_by_q[0])
        return [clip_and_sort_quantiles([series_by_q[j][i] for j in range(5)]) for i in range(n)]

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
