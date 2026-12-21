"""Deterministic bilingual (English + Tagalog) LGU situation brief generator.

Pure Python stdlib. Includes a lightweight YAML subset loader for
`policy/ph_health_guidance.yaml` so zero third-party installs are required.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kulambo.config import REPO_ROOT

DEFAULT_POLICY_PATH = REPO_ROOT / "policy" / "ph_health_guidance.yaml"
MANILA_TZ = timezone(timedelta(hours=8))


def _unquote_yaml_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def load_health_guidance(policy_path: Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    """Load `policy/ph_health_guidance.yaml` using PyYAML if available or stdlib parser."""
    text = policy_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        pass

    data: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            data[current_list_key].append(_unquote_yaml_scalar(stripped[2:]))
            continue
        if ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val == "":
                data[key] = []
                current_list_key = key
            else:
                data[key] = _unquote_yaml_scalar(val)
                current_list_key = None
    return data


def _is_archive_expired(valid_until: str, as_of_date: str | None = None) -> bool:
    if as_of_date is not None:
        today_str = as_of_date
    else:
        today_str = datetime.now(MANILA_TZ).date().isoformat()
    try:
        return date.fromisoformat(today_str) > date.fromisoformat(valid_until)
    except ValueError:
        return True


def _format_num(value: float) -> str:
    return f"{float(value):.1f}"


def generate_deterministic_brief(
    snapshot: dict[str, Any],
    *,
    lang: str = "en",
    model_key: str = "lightgbm",
    pidsr_mode: str = "standard_5yr",
    replay_context: dict[str, Any] | None = None,
    as_of_date: str | None = None,
    policy: dict[str, Any] | None = None,
) -> str:
    """Generate a grounded, non-causal bilingual situation brief from a snapshot."""
    if lang not in ("en", "tl"):
        raise ValueError(f"Unsupported lang={lang!r}; expected 'en' or 'tl'.")
    if pidsr_mode not in ("standard_5yr", "covid_excl"):
        raise ValueError(f"Unsupported pidsr_mode={pidsr_mode!r}; expected 'standard_5yr' or 'covid_excl'.")

    guidance = policy if policy is not None else load_health_guidance()
    model_block = snapshot["models"][model_key]
    regime = str(model_block["regime"])
    model_id = f"{model_key}@{regime}"
    data_cutoff = str(snapshot["data_cutoff"])
    valid_until = str(snapshot["valid_until"])
    is_retro = bool(snapshot.get("is_retrospective_backtest", True))
    is_expired = _is_archive_expired(valid_until, as_of_date=as_of_date)

    thr_key = "pidsr_standard_5yr" if pidsr_mode == "standard_5yr" else "pidsr_covid_excl_2020_2021"
    thr_by_h = {int(row["horizon"]): row[thr_key] for row in snapshot["causal_pidsr_thresholds"]}
    primary_rows = [row for row in model_block["forecasts"] if int(row["horizon"]) in (1, 2, 3, 4)]

    p_alert_key = "prob_exceed_alert_std" if pidsr_mode == "standard_5yr" else "prob_exceed_alert_covid_excl"
    p_epi_key = "prob_exceed_epidemic_std" if pidsr_mode == "standard_5yr" else "prob_exceed_epidemic_covid_excl"

    if lang == "en":
        lines = [
            "QUEZON CITY DENGUE SITUATION BRIEF (ENGLISH)",
            f"Status: {'RETROSPECTIVE ARCHIVE / EXPIRED' if is_expired else 'RETROSPECTIVE BACKTEST'} "
            f"(not a live operational warning).",
            f"Model: {model_id} | Data cutoff: {data_cutoff} | Valid until: {valid_until} | "
            f"Retrospective flag: {str(is_retro).lower()}.",
            f"PIDSR baseline window: {'standard 5-year rolling' if pidsr_mode == 'standard_5yr' else '2020-2021 excluded'}.",
            "",
            "Primary 4-week probabilistic forecast (h = 1 to 4):",
        ]
        for row in primary_rows:
            h = int(row["horizon"])
            thr = thr_by_h[h]
            lines.append(
                f"- h={h} ({row['target_yr']} W{int(row['target_wn']):02d}, "
                f"{row['target_period_start']} to {row['target_period_end']}): "
                f"median {_format_num(row['q50'])}, "
                f"80% PI {_format_num(row['q10'])} to {_format_num(row['q90'])}, "
                f"90% PI {_format_num(row['q05'])} to {_format_num(row['q95'])}; "
                f"Alert threshold {_format_num(thr['alert_threshold'])} "
                f"(prob {_format_num(float(row[p_alert_key]) * 100.0)}%), "
                f"Epidemic threshold {_format_num(thr['epidemic_threshold'])} "
                f"(prob {_format_num(float(row[p_epi_key]) * 100.0)}%)."
            )
        if replay_context:
            lines.append("")
            lines.append(
                f"Historical context only: {replay_context['label']} recorded "
                f"{_format_num(float(replay_context['actual_cases']))} cases "
                f"(display context only, not used as a policy or event feature)."
            )
        lines.extend([
            "",
            "General DOH and QCESD public-health guidance (not causal model predictions):",
            "Warning signs requiring prompt medical evaluation:",
        ])
        for item in guidance["warning_signs_en"]:
            lines.append(f"- {item}")
        lines.append(f"Referral: {guidance['referral_guidance_en']}")
        lines.append("Community vector-control reminder (4S/5S):")
        for item in guidance["vector_control_4s_en"]:
            lines.append(f"- {item}")
        lines.append("Scope note: This brief summarizes statistical forecast quantiles only and does not claim causal intervention effects.")
        return "\n".join(lines)

    # Tagalog ('tl')
    lines = [
        "ULAT SA SITWASYON NG DENGUE SA QUEZON CITY (TAGALOG)",
        f"Katayuan: {'RETROSPECTIVE ARCHIVE / EXPIRED' if is_expired else 'RETROSPECTIVE BACKTEST'} "
        f"(hindi ito live na babala sa operasyon).",
        f"Modelo: {model_id} | Data cutoff: {data_cutoff} | Valid until: {valid_until} | "
        f"Retrospective flag: {str(is_retro).lower()}.",
        f"PIDSR batayan: {'karaniwang 5-taong window' if pidsr_mode == 'standard_5yr' else 'hindi kasama ang 2020-2021'}.",
        "",
        "Pangunahing 4-linggong probabilistic na forecast para sa mga kaso ng dengue (h = 1 hanggang 4):",
    ]
    for row in primary_rows:
        h = int(row["horizon"])
        thr = thr_by_h[h]
        lines.append(
            f"- h={h} ({row['target_yr']} W{int(row['target_wn']):02d}, "
            f"{row['target_period_start']} hanggang {row['target_period_end']}): "
            f"median {_format_num(row['q50'])}, "
            f"80% PI {_format_num(row['q10'])} hanggang {_format_num(row['q90'])}, "
            f"90% PI {_format_num(row['q05'])} hanggang {_format_num(row['q95'])}; "
            f"Alert threshold {_format_num(thr['alert_threshold'])} "
            f"(tsansa {_format_num(float(row[p_alert_key]) * 100.0)}%), "
            f"Epidemic threshold {_format_num(thr['epidemic_threshold'])} "
            f"(tsansa {_format_num(float(row[p_epi_key]) * 100.0)}%)."
        )
    if replay_context:
        lines.append("")
        lines.append(
            f"Makasaysayang datos lamang: sa {replay_context['label']} ay naitala ang "
            f"{_format_num(float(replay_context['actual_cases']))} na kaso "
            f"(konteksto lamang, hindi ginamit na feature ng modelo)."
        )
    lines.extend([
        "",
        "Pangkalahatang gabay ng DOH at QCESD sa kalusugan (hindi causal na hula ng modelo):",
        "Mga babala na nangangailangan ng agarang pagsusuri:",
    ])
    for item in guidance["warning_signs_tl"]:
        lines.append(f"- {item}")
    lines.append(f"Referral: {guidance['referral_guidance_tl']}")
    lines.append("Paalala para sa komunidad (4S/5S):")
    for item in guidance["vector_control_4s_tl"]:
        lines.append(f"- {item}")
    lines.append("Tandaan: Ang ulat na ito ay batay lamang sa forecast quantiles at hindi nagsasabi ng sanhi o epekto ng interbensyon.")
    return "\n".join(lines)
