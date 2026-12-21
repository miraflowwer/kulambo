"""Origin-specific causal PIDSR Alert/Epidemic thresholds & episode metrics.

At forecast origin year Y, thresholds for morbidity block b use strictly prior
years {Y-5, ..., Y-1} (with optional COVID-year exclusion for 2020-2021).
- Alert threshold:    mu(b) + 1 * sigma(b)
- Epidemic threshold: mu(b) + 2 * sigma(b)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kulambo.config import MIN_USEFUL_LEAD_WEEKS, PIDSR_COOLDOWN_WEEKS


@dataclass(frozen=True)
class ThresholdChannel:
    origin_year: int
    block: int
    mean: float
    sd: float
    alert_threshold: float
    epidemic_threshold: float
    reference_years: tuple[int, ...]


def compute_pidsr_thresholds(
    history_rows: list[dict[str, Any]],
    origin_year: int,
    block: int,
    window_years: int = 5,
    exclude_years: frozenset[int] = frozenset(),
) -> ThresholdChannel:
    """Compute causal rolling PIDSR thresholds using strictly years < origin_year.

    Rows with YR >= origin_year are ALWAYS ignored.
    If `exclude_years` is provided (e.g., {2020, 2021}), those years are skipped
    while scanning backwards to collect up to `window_years` prior years.
    """
    if window_years < 2:
        raise ValueError("window_years must be >= 2 for sample SD.")

    by_year: dict[int, float] = {}
    for r in history_rows:
        yr = int(r["YR"])
        if yr >= origin_year or yr in exclude_years:
            continue
        if int(r["WN"]) != block:
            continue
        val = r.get("case_count")
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        by_year[yr] = float(val)

    selected_years = sorted(by_year.keys(), reverse=True)[:window_years]
    if len(selected_years) < 2:
        raise ValueError(
            f"Need >= 2 prior years for origin_year={origin_year}, block={block}; got {selected_years}"
        )
    vals = [by_year[y] for y in selected_years]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)  # sample SD
    sd = math.sqrt(var)
    return ThresholdChannel(
        origin_year=origin_year,
        block=block,
        mean=mean,
        sd=sd,
        alert_threshold=mean + sd,
        epidemic_threshold=mean + 2.0 * sd,
        reference_years=tuple(sorted(selected_years)),
    )


def compute_pr_auc(y_true_binary: list[int], scores: list[float]) -> float:
    """Compute tie-invariant step Precision-Recall AUC using pure stdlib.

    Aggregates all tied score values together at each unique threshold before
    updating TP/FP so the result is 100% invariant to input ordering of ties.
    """
    if len(y_true_binary) != len(scores):
        raise ValueError("y_true_binary and scores must have identical length.")
    n_pos = sum(1 for y in y_true_binary if y == 1)
    if n_pos == 0 or not y_true_binary:
        return 0.0

    by_score: dict[float, list[int]] = {}
    for score, y in zip(scores, y_true_binary, strict=True):
        s_key = float(score)
        bucket = by_score.get(s_key)
        if bucket is None:
            bucket = [0, 0]
            by_score[s_key] = bucket
        if y == 1:
            bucket[0] += 1
        else:
            bucket[1] += 1

    tp = 0
    fp = 0
    prev_recall = 0.0
    auc = 0.0
    for s_key in sorted(by_score.keys(), reverse=True):
        d_tp, d_fp = by_score[s_key]
        tp += d_tp
        fp += d_fp
        recall = tp / n_pos
        precision = tp / (tp + fp)
        auc += (recall - prev_recall) * precision
        prev_recall = recall
    return auc


def detect_episodes(exceeds: list[bool], cooldown_weeks: int = PIDSR_COOLDOWN_WEEKS) -> list[tuple[int, int]]:
    """Group consecutive exceedance flags into (start_idx, end_idx) episodes.

    Adjacent exceedances separated by <= cooldown_weeks non-exceedance steps are
    merged into the same outbreak episode.
    """
    episodes: list[tuple[int, int]] = []
    start: int | None = None
    last_true: int | None = None
    for i, flag in enumerate(exceeds):
        if flag:
            if start is None:
                start = i
                last_true = i
            elif last_true is not None and (i - last_true - 1) <= cooldown_weeks:
                last_true = i
            else:
                episodes.append((start, last_true))
                start = i
                last_true = i
    if start is not None and last_true is not None:
        episodes.append((start, last_true))
    return episodes


def evaluate_outbreak_alerts(
    observed_exceed: list[bool],
    alert_prob: list[float],
    prob_threshold: float = 0.5,
    weeks_per_year: float = 52.0,
    cooldown_weeks: int = PIDSR_COOLDOWN_WEEKS,
    min_useful_lead_weeks: int = MIN_USEFUL_LEAD_WEEKS,
    alignment: str = "target_period_end",
    horizon: int | None = None,
) -> dict[str, Any]:
    """Compute episode-level Recall, False Alarms/year, PR-AUC, and Median Lead Time.

    Index alignment contract:
    - ``alignment="target_period_end"`` (default): ``observed_exceed[i]`` and
      ``alert_prob[i]`` are already aligned on the same ``target_period_end`` step.
    - ``alignment="forecast_origin"``: ``alert_prob[t]`` was issued at origin ``t``
      for target ``t + horizon``. Requires explicit ``horizon >= 1`` and shifts cleanly
      onto ``target_period_end`` via ``obs = observed_exceed[horizon:]`` and
      ``prob = alert_prob[:-horizon]`` so ``lead_times`` are never silently off by ``h``.
    """
    n_raw = len(observed_exceed)
    if n_raw != len(alert_prob) or n_raw == 0:
        raise ValueError("observed_exceed and alert_prob must be non-empty and equal length.")
    if alignment not in {"target_period_end", "forecast_origin"}:
        raise ValueError(f"alignment must be 'target_period_end' or 'forecast_origin', got {alignment!r}")
    if alignment == "forecast_origin":
        if horizon is None or horizon < 1:
            raise ValueError("alignment='forecast_origin' requires an explicit horizon >= 1.")
        if horizon >= n_raw:
            raise ValueError(f"horizon ({horizon}) must be < series length ({n_raw}).")
        obs_aligned = observed_exceed[horizon:]
        prob_aligned = alert_prob[:-horizon]
        lead_offset = horizon
    else:
        if horizon is not None and horizon < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon}")
        obs_aligned = observed_exceed
        prob_aligned = alert_prob
        lead_offset = horizon if horizon is not None else 0

    n = len(obs_aligned)
    true_episodes = detect_episodes(obs_aligned, cooldown_weeks=cooldown_weeks)
    pred_flags = [p >= prob_threshold for p in prob_aligned]
    years = max(n / weeks_per_year, 1e-9)

    lead_times: list[int] = []
    recalled = 0
    matched_alert_indices: set[int] = set()
    for ep_start, ep_end in true_episodes:
        # Look for alerts fired from (ep_start - 8) through ep_end
        search_start = max(0, ep_start - 8)
        hits = [i for i in range(search_start, ep_end + 1) if pred_flags[i]]
        if hits:
            recalled += 1
            first_hit = hits[0]
            lead_times.append((ep_start - first_hit) + lead_offset)
            matched_alert_indices.update(hits)

    # Count distinct false-alarm clusters (with cooldown)
    unmatched_flags = [pred_flags[i] and (i not in matched_alert_indices) for i in range(n)]
    false_alarm_episodes = detect_episodes(unmatched_flags, cooldown_weeks=cooldown_weeks)

    recall = (recalled / len(true_episodes)) if true_episodes else None
    sorted_leads = sorted(lead_times)
    if not sorted_leads:
        median_lead = None
    elif len(sorted_leads) % 2 == 1:
        median_lead = float(sorted_leads[len(sorted_leads) // 2])
    else:
        m = len(sorted_leads) // 2
        median_lead = 0.5 * (sorted_leads[m - 1] + sorted_leads[m])

    useful_recall = (
        sum(1 for lt in lead_times if lt >= min_useful_lead_weeks) / len(true_episodes)
        if true_episodes else None
    )

    return {
        "n_steps": n,
        "alignment": alignment,
        "horizon": horizon,
        "n_true_episodes": len(true_episodes),
        "n_recalled_episodes": recalled,
        "episode_recall": recall,
        "useful_lead_recall_ge_min": useful_recall,
        "false_alarms_total": len(false_alarm_episodes),
        "false_alarms_per_year": len(false_alarm_episodes) / years,
        "median_lead_weeks": median_lead,
        "pr_auc": compute_pr_auc([1 if x else 0 for x in obs_aligned], prob_aligned),
        "min_useful_lead_weeks": min_useful_lead_weeks,
        "cooldown_weeks": cooldown_weeks,
    }
