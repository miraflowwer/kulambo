"""Holdout and error metrics for the v0.6 milestone.

Splits respect chronology: the fit window always ends before the test
window starts. Only stdlib plus numpy are used.
"""

from __future__ import annotations

import math
from typing import Iterator, Sequence


def temporal_holdout_split(n_weeks: int, n_hold: int) -> tuple[list, list]:
    """Split week indexes into (train, test). Test is the last n_hold weeks.

    Raises ValueError unless 0 < n_hold < n_weeks.
    """
    try:
        nw = int(n_weeks)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_weeks must be an integer, got {n_weeks!r}") from exc
    try:
        nh = int(n_hold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_hold must be an integer, got {n_hold!r}") from exc
    if nw != n_weeks or nw < 2:
        raise ValueError(f"n_weeks must be an integer >= 2, got {n_weeks!r}")
    if nh != n_hold or nh < 1 or nh >= nw:
        raise ValueError(f"n_hold must satisfy 0 < n_hold < n_weeks, got {n_hold!r}")
    return list(range(nw - nh)), list(range(nw - nh, nw))


def rolling_origin(
    weeks, min_train: int, step: int = 1
) -> Iterator[tuple[list, list]]:
    """Yield (train_idx, test_idx) expanding-window folds over weeks.

    weeks is a week count or a sequence of weeks. Each fold trains on weeks
    [0, end) and tests on the single next week [end]. step sets the stride
    of end. Raises ValueError on bad min_train or step.
    """
    if isinstance(weeks, (int, float)):
        try:
            n = int(weeks)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"weeks must be a count or sequence, got {weeks!r}") from exc
        if n != weeks or n < 2:
            raise ValueError(f"weeks count must be an integer >= 2, got {weeks!r}")
    else:
        try:
            n = len(list(weeks))
        except TypeError as exc:
            raise ValueError(f"weeks must be a count or sequence, got {weeks!r}") from exc
        if n < 2:
            raise ValueError("weeks sequence must hold at least 2 weeks")
    try:
        mt = int(min_train)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_train must be an integer, got {min_train!r}") from exc
    try:
        st = int(step)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"step must be an integer, got {step!r}") from exc
    if mt != min_train or mt < 1 or mt >= n:
        raise ValueError(f"min_train must satisfy 1 <= min_train < n_weeks, got {min_train!r}")
    if st != step or st < 1:
        raise ValueError(f"step must be an integer >= 1, got {step!r}")
    for end in range(mt, n, st):
        yield list(range(end)), [end]


def _overlap(observed: Sequence, expected: Sequence) -> tuple[list, list]:
    """Return (obs, exp) float pairs skipping missing observed entries."""
    obs = list(observed)
    exp = list(expected)
    if len(obs) != len(exp):
        raise ValueError(f"length mismatch: {len(obs)} observed vs {len(exp)} expected")
    o_out: list[float] = []
    e_out: list[float] = []
    for o, e in zip(obs, exp):
        if o is None:
            continue
        try:
            of = float(o)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"observed values must be numbers or None, got {o!r}") from exc
        if not math.isfinite(of):
            if math.isnan(of):
                continue
            raise ValueError(f"observed values must be finite or None, got {o!r}")
        if of < 0.0:
            raise ValueError(f"observed values must be >= 0, got {o!r}")
        if e is None:
            raise ValueError("expected values must not be None")
        try:
            ef = float(e)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"expected values must be numbers, got {e!r}") from exc
        if not math.isfinite(ef) or ef < 0.0:
            raise ValueError(f"expected values must be finite and >= 0, got {e!r}")
        o_out.append(of)
        e_out.append(ef)
    if not o_out:
        raise ValueError("no overlapping non-missing weeks")
    return o_out, e_out


def _ranks(vals: Sequence[float]) -> list[float]:
    """Return average-tie ranks (1-based) for vals."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Spearman rank correlation without scipy.

    Returns 1.0 when both series are constant and identical, 0.0 when only
    one side is constant and they differ.
    """
    ra = _ranks(list(a))
    rb = _ranks(list(b))
    n = len(ra)
    ma = sum(ra) / n
    mb = sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0.0 or vb == 0.0:
        return 1.0 if list(a) == list(b) else 0.0
    return cov / math.sqrt(va * vb)


def metrics(observed: Sequence, expected: Sequence) -> dict:
    """Return forecast error metrics over overlapping non-missing weeks.

    Keys: mae and rmse in cases per week, total_ratio (sum expected over
    sum observed), peak_week_error in weeks (pred peak minus true peak),
    peak_magnitude_error in cases, spearman rank correlation, n weeks used.
    A perfect forecast gives mae 0, rmse 0, ratio 1, peak errors 0.
    """
    o, e = _overlap(observed, expected)
    n = len(o)
    err = [x - y for x, y in zip(e, o)]
    mae = sum(abs(v) for v in err) / n
    rmse = math.sqrt(sum(v * v for v in err) / n)
    tot_o = sum(o)
    tot_e = sum(e)
    if tot_o == 0.0:
        ratio = 1.0 if tot_e == 0.0 else math.inf
    else:
        ratio = tot_e / tot_o
    peak_o = max(range(n), key=lambda i: o[i])
    peak_e = max(range(n), key=lambda i: e[i])
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "total_ratio": float(ratio),
        "peak_week_error": int(peak_e - peak_o),
        "peak_magnitude_error": float(e[peak_e] - o[peak_o]),
        "spearman": float(_spearman(o, e)),
        "n": int(n),
    }


def mean_forecast(train: Sequence, n: int) -> list[float]:
    """Return a constant baseline forecast of length n at the train mean.

    Missing train entries (None or NaN) are ignored. Raises ValueError when
    no usable train value exists or n < 1.
    """
    vals: list[float] = []
    for v in list(train):
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"train values must be numbers or None, got {v!r}") from exc
        if math.isnan(f):
            continue
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"train values must be finite and >= 0, got {v!r}")
        vals.append(f)
    if not vals:
        raise ValueError("train must hold at least one non-missing value")
    try:
        k = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n must be an integer, got {n!r}") from exc
    if k != n or k < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    mean = sum(vals) / len(vals)
    return [float(mean)] * k


def residuals(observed: Sequence, expected: Sequence) -> list[float]:
    """Return observed minus expected per week, skipping missing weeks."""
    o, e = _overlap(observed, expected)
    return [float(x - y) for x, y in zip(o, e)]
