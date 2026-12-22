#!/usr/bin/env python3
"""Generate deterministic Markdown tables and pure-SVG figures for paper/.

Reads ONLY committed aggregate JSON artifacts (never raw or derived ODC-ODbL
UPRI-NOAH data files) and writes print-clean, zero-dependency outputs.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_INPUT_FILES = {
    "holdout_scorecard": Path("artifacts/holdout_2024_2025/holdout_scorecard.json"),
    "holdout_manifest": Path("artifacts/holdout_2024_2025/holdout_run_manifest.json"),
    "replay_trace": Path("artifacts/holdout_2024_2025/feb2025_replay_trace.json"),
    "stage2_factorial": Path("artifacts/phase2_dev/stage2_factorial.json"),
    "colab_llm_scorecard": Path("artifacts/phase4_eval/colab_llm_scorecard.json"),
}

BG_CARD = "#FFFFFF"
GRID = "#E3E6EA"
INK = "#101214"
MUTED = "#565D66"
SLATE = "#6B7280"
BAR_CONTEXT = "#9AA1AB"
HIGHLIGHT = "#F0F2F5"
# One hue per model, shared with the web charts; dash and marker shape carry identity in grayscale.
SERIES_LIGHTGBM = "#008A6E"
SERIES_KULAMBO = "#C4560B"
SERIES_RIDGE = "#A13FA8"
FONT_BODY = 15
FONT_VALUE = 18
FONT_STACK = "Helvetica Neue, Helvetica, Arial, sans-serif"

DISPLAY_NAMES = {
    "chronos2@holdout_delay_0": "Chronos-2*",
    "lightgbm@retrospective_zero": "LightGBM (weather)",
    "ridge@retrospective_zero": "Ridge (weather)",
    "lightgbm@no_weather": "LightGBM (no weather)",
    "ridge@no_weather": "Ridge (no weather)",
    "xgboost@no_weather": "XGBoost (no weather)",
    "xgboost@retrospective_zero": "XGBoost (weather)",
    "kulambo_tl@holdout_delay_0": "Kulambo-TL",
    "bilstm@holdout_delay_0": "BiLSTM",
    "ets@holdout_delay_0": "ETS",
    "seasonal_naive@holdout_delay_0": "SeasonalNaive52",
}

STAGE2_META = {
    "kulambo_tl_ph17_ms_to_qc_no_weather": ("PH17+MS -> QC", "4-ch no_weather"),
    "kulambo_tl_qc_only_no_weather": ("QC-only", "4-ch no_weather"),
    "kulambo_tl_qc_only": ("QC-only", "12-ch weather"),
    "bilstm_qc_only": ("QC-only", "12-ch weather"),
    "kulambo_tl_ph17_to_qc": ("PH17 -> QC", "12-ch weather"),
    "kulambo_tl_ph17_ms_to_qc": ("PH17+MS -> QC", "12-ch weather"),
    "bilstm_ph17_ms_to_qc": ("PH17+MS -> QC", "12-ch weather"),
}

DELAY_SERIES_SPEC = [
    ("chronos2", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "Chronos-2*"),
    ("lightgbm", ("retrospective_zero", "min_realistic", "conservative_lgu"), "LightGBM (weather)"),
    ("ridge", ("retrospective_zero", "min_realistic", "conservative_lgu"), "Ridge (weather)"),
    ("xgboost", ("retrospective_zero", "min_realistic", "conservative_lgu"), "XGBoost (weather)"),
    ("kulambo_tl", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "Kulambo-TL"),
    ("bilstm", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "BiLSTM"),
    ("ets", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "ETS"),
    ("seasonal_naive", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "SeasonalNaive52"),
]


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _load_json(repo_root: Path, rel_path: Path) -> dict[str, Any]:
    target = (repo_root / rel_path).resolve()
    raw_dir = (repo_root / "data" / "raw").resolve()
    processed_dir = (repo_root / "data" / "processed").resolve()
    if raw_dir in target.parents or processed_dir in target.parents:
        raise ValueError(f"Refusing to read ODC-ODbL protected path: {target}")
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_artifacts(repo_root: Path = REPO_ROOT) -> dict[str, dict[str, Any]]:
    return {name: _load_json(repo_root, rel) for name, rel in ALLOWED_INPUT_FILES.items()}


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def _svg_open(width: int, height: int, title: str, desc: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f"  <title id=\"title\">{_esc(title)}</title>\n"
        f"  <desc id=\"desc\">{_esc(desc)}</desc>\n"
        f"  <style>\n"
        f"    text {{ font-family: {FONT_STACK}; font-variant-numeric: tabular-nums; }}\n"
        f"  </style>\n"
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{BG_CARD}"/>\n'
    )


def _resolve_label_collisions(
    items: list[dict[str, Any]],
    *,
    min_gap: float,
    y_min: float,
    y_max: float,
) -> list[dict[str, Any]]:
    """Iteratively separate vertical label anchors within [y_min, y_max]."""
    ordered = sorted((dict(it, label_y=float(it["target_y"])) for it in items), key=lambda d: d["label_y"])
    for _ in range(12):
        moved = False
        for i in range(1, len(ordered)):
            gap = ordered[i]["label_y"] - ordered[i - 1]["label_y"]
            if gap < min_gap:
                shift = (min_gap - gap) / 2.0
                ordered[i - 1]["label_y"] -= shift
                ordered[i]["label_y"] += shift
                moved = True
        for row in ordered:
            row["label_y"] = max(y_min, min(y_max, row["label_y"]))
        if not moved:
            break
    # Final top-down clamp pass to guarantee separation near bottom edge.
    for i in range(1, len(ordered)):
        if ordered[i]["label_y"] - ordered[i - 1]["label_y"] < min_gap:
            ordered[i]["label_y"] = ordered[i - 1]["label_y"] + min_gap
    if ordered and ordered[-1]["label_y"] > y_max:
        overflow = ordered[-1]["label_y"] - y_max
        for row in ordered:
            row["label_y"] -= overflow
    for row in ordered:
        row["label_y"] = max(y_min, min(y_max, row["label_y"]))
    return ordered


def build_table1_holdout_leaderboard(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    manifest = data["holdout_manifest"]
    rows = sc["primary_delay0_leaderboard"]
    lines = [
        "# Full 2024-2025 Holdout Results (`d = 0`)",
        "",
        f"Protocol commit `{sc['protocol_commit']}` | Split manifest SHA-256 `{sc['split_manifest_sha256'][:12]}...` | "
        f"Selected browser model: `{manifest['deployment_winner']['entry_key']}` | "
        "Covers all 8 evaluated models (11 `d = 0` regime entries).",
        "",
        "| Rank | Model (`model@regime`) | Browser Deployable | WIS (1-4) | WIS (5-8) | Cov80 | Cov90 | MASE | WAPE | Epi PR-AUC (Std) | COVID-excl Recall | COVID-excl FA/yr |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected_key = manifest["deployment_winner"]["entry_key"]
    for idx, row in enumerate(rows, start=1):
        model = row["model"]
        regime = row["regime"]
        key = row["entry_key"]
        res = sc["results"][model][regime]
        epi_std = res["outbreak_standard_5yr"]["epidemic_h1_4_mean"]
        epi_cov = res["outbreak_covid_excl_2020_2021"]["epidemic_h1_4_mean"]
        label = f"`{key}`*" if model == "chronos2" else f"`{key}`"
        if key == selected_key:
            label = f"**{label} (selected browser model)**"
        dep = "Yes" if row["is_browser_deployable"] else "No (server-only)"
        lines.append(
            f"| {idx} | {label} | {dep} | {row['wis_h1_4']:.2f} | {row['wis_h5_8']:.2f} | "
            f"{_pct(row['cov80_h1_4'])} | {_pct(row['cov90_h1_4'])} | {row['mase_h1_4']:.3f} | "
            f"{_pct(row['wape_h1_4'])} | {epi_std['pr_auc']:.3f} | "
            f"{epi_cov['episode_recall']:.3f} | {epi_cov['false_alarms_per_year']:.3f} |"
        )
    pair_lgb = sc["pairwise_comparisons_kulambo_tl_d0"]["lightgbm@retrospective_zero"]["circular_block_bootstrap_h1_4"]
    pair_bilstm = sc["pairwise_comparisons_kulambo_tl_d0"]["bilstm@holdout_delay_0"]["circular_block_bootstrap_h1_4"]
    pair_naive = sc["pairwise_comparisons_kulambo_tl_d0"]["seasonal_naive@holdout_delay_0"]["circular_block_bootstrap_h1_4"]
    lines.extend([
        "",
        "*\\*Contamination audit disclosure:* `amazon/chronos-2` (~120M params, Apache-2.0) is a server-side foundation "
        "model whose pre-training corpus cutoff relative to 2024-2025 Quezon City / OpenDengue data cannot be verified as "
        "strictly zero-exposure, and its weight footprint excludes browser-only deployment.",
        "",
        f"Paired circular block bootstrap (`L_boot = {pair_lgb['block_length']}`, `B = {pair_lgb['n_resamples']:,}`, "
        f"`Kulambo-TL - comparator`, negative favors `Kulambo-TL`): "
        f"vs `LightGBM@retrospective_zero` `{pair_lgb['mean_diff']:+.2f} [{pair_lgb['ci95_low']:+.2f}, {pair_lgb['ci95_high']:+.2f}]`; "
        f"vs `BiLSTM` `{pair_bilstm['mean_diff']:+.2f} [{pair_bilstm['ci95_low']:+.2f}, {pair_bilstm['ci95_high']:+.2f}]`; "
        f"vs `SeasonalNaive52` `{pair_naive['mean_diff']:+.2f} [{pair_naive['ci95_low']:+.2f}, {pair_naive['ci95_high']:+.2f}]`.",
        "",
    ])
    return "\n".join(lines)


def build_table2_reporting_delay(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    lines = [
        "# Reporting-Delay Sensitivity (`d = 0, 1, 2` Weeks, Holdout 2024-2025)",
        "",
        "Weather-enabled tabular models span `retrospective_zero (0, 0)`, `min_realistic (1, 1)`, and "
        "`conservative_lgu (2, 1)`. Neural, foundation, and univariate models ran weather-free under `holdout_delay_{0,1,2}`.",
        "",
        "| Model | `d = 0` WIS (1-4) | `d = 1` WIS (1-4) | `d = 2` WIS (1-4) | Lag Cost (`d=2 - d=0`) | Relative Increase |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rows_out = []
    for model_key, regimes, label in DELAY_SERIES_SPEC:
        w0 = sc["results"][model_key][regimes[0]]["h1_4"]["wis"]
        w1 = sc["results"][model_key][regimes[1]]["h1_4"]["wis"]
        w2 = sc["results"][model_key][regimes[2]]["h1_4"]["wis"]
        rows_out.append((model_key, label, w0, w1, w2, w2 - w0, (w2 - w0) / w0))
    ordered_keys = ["seasonal_naive", "ridge", "lightgbm", "xgboost", "kulambo_tl", "bilstm", "ets", "chronos2"]
    by_key = {r[0]: r for r in rows_out}
    for key in ordered_keys:
        _, label, w0, w1, w2, delta, rel = by_key[key]
        if key == "lightgbm":
            delta_str = f"**{delta:+.2f}**"
            rel_str = f"**+{rel * 100:.1f}%**"
        else:
            delta_str = f"{delta:+.2f}"
            rel_str = f"+{rel * 100:.1f}%"
        lines.append(f"| {label} | {w0:.2f} | {w1:.2f} | {w2:.2f} | {delta_str} | {rel_str} |")

    lgb_delta = by_key["lightgbm"][5]
    ridge_d1 = by_key["ridge"][3]
    lgb_d1 = by_key["lightgbm"][3]
    ridge_d2 = by_key["ridge"][4]
    lgb_d2 = by_key["lightgbm"][4]
    lines.extend([
        "",
        f"Key operational takeaway: cutting surveillance lag from 2 weeks to 0 weeks saves **{lgb_delta:.2f} WIS** "
        f"for `LightGBM` ({by_key['lightgbm'][4]:.2f} to {by_key['lightgbm'][2]:.2f}). Under realistic lag, "
        f"`Ridge` overtakes `LightGBM` at both `d = 1` ({ridge_d1:.2f} vs {lgb_d1:.2f}) and `d = 2` "
        f"({ridge_d2:.2f} vs {lgb_d2:.2f}).",
        "",
        "*\\*Requires `Chronos-2` pre-training contamination audit disclosure given with the full holdout results.*",
        "",
    ])
    return "\n".join(lines)


def build_table3_phase2_ablation(data: dict[str, dict[str, Any]]) -> str:
    s2 = data["stage2_factorial"]
    models = s2["models"]
    ordered = sorted(models.items(), key=lambda kv: kv[1]["dev_2021_2023"]["ensemble"]["h1_4"]["wis"])
    lines = [
        "# Phase 2 Stage 2 Transfer & Weather Factorial Ablation (`dev 2021-2023`)",
        "",
        f"Architecture tier: `{s2['tier']}` | Context length `L = {s2['context_length']}` weeks | "
        f"Seeds: `{s2['seeds']}` | Selected development variant: `{s2['winning_kulambo_tl_variant']}`.",
        "",
        "| Model Variant | Transfer Scope | Channels | Seed Mean WIS (1-4) +/- SD | Ens WIS (1-4) | Ens WIS (5-8) | Cov80 | Cov90 | MASE | WAPE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = s2["winning_kulambo_tl_variant"]
    for key, payload in ordered:
        transfer, channels = STAGE2_META.get(key, ("unknown", "unknown"))
        ss = payload["dev_2021_2023"]["seed_stats"]
        ens14 = payload["dev_2021_2023"]["ensemble"]["h1_4"]
        ens58 = payload["dev_2021_2023"]["ensemble"]["h5_8"]
        name = f"**`{key}`**" if key == selected else f"`{key}`"
        lines.append(
            f"| {name} | {transfer} | {channels} | {ss['wis_h1_4_mean']:.3f} +/- {ss['wis_h1_4_sd']:.3f} | "
            f"{ens14['wis']:.3f} | {ens58['wis']:.3f} | {_pct(ens14['cov80'])} | {_pct(ens14['cov90'])} | "
            f"{ens14['mase']:.4f} | {_pct(ens14['wape'])} |"
        )
    qc_w = models["kulambo_tl_qc_only"]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"]
    ph_ms_w = models["kulambo_tl_ph17_ms_to_qc"]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"]
    qc_nw = models["kulambo_tl_qc_only_no_weather"]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"]
    ph_ms_nw = models["kulambo_tl_ph17_ms_to_qc_no_weather"]["dev_2021_2023"]["seed_stats"]["wis_h1_4_mean"]
    lines.extend([
        "",
        f"Factorial contrast: adding 12-channel cross-region meteorological inputs caused negative transfer "
        f"(`{qc_w:.3f}` QC-only to `{ph_ms_w:.3f}` PH17+MS, `{ph_ms_w - qc_w:+.3f}` WIS). Removing weather channels "
        f"reversed transfer to strongly positive (`{qc_nw:.3f}` QC-only to `{ph_ms_nw:.3f}` PH17+MS, "
        f"`{ph_ms_nw - qc_nw:+.3f}` WIS), motivating the dynamics-only neural configuration locked for holdout.",
        "",
    ])
    return "\n".join(lines)


def build_table4_phase4_llm(data: dict[str, dict[str, Any]]) -> str:
    c = data["colab_llm_scorecard"]
    hw = c["hardware"]
    lines = [
        "# Phase 4 Deterministic vs. Open-Weights LLM Benchmarks (Colab A100)",
        "",
        f"Hardware: `{hw['gpu_name']}` ({hw['vram_gb']:.1f} GB VRAM) | Wall time: `{c['total_wall_minutes']:.2f} min` | "
        f"Decision: `{c['q_lora_decision']}`.",
        "",
        "## A. Structured Extraction Leaderboard (24 PII-Free Synthetic LGU Bulletins)",
        "",
        "| Model | Field F1 | Numeric Exact Match | Null Abstention Prec. | Conflict Detection | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in c["extraction_leaderboard"].items():
        label = f"**`{name}`**" if name == "deterministic_regex_v1" else f"`{name}`"
        lines.append(
            f"| {label} | {m['field_f1']:.4f} | {m['numeric_exact_match']:.4f} | "
            f"{m['null_abstention_precision']:.4f} | {m['period_conflict_detection_rate']:.4f} | "
            f"{m['avg_latency_ms']:,.2f} |"
        )
    lines.extend([
        "",
        "## B. Bilingual Situation Briefing Leaderboard (`en` + `tl`, Frozen `2025 W52` Snapshot)",
        "",
        "| Model | EN Pass | TL Pass | Numeric Fidelity | Date Cutoff | Causal Guard | Medical Safety (EN / TL) | Lang Check (EN / TL) | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ])
    for name, m in c["briefing_leaderboard"].items():
        by_lang = c["briefing_by_language"][name]
        en = by_lang["en"]
        tl = by_lang["tl"]
        label = f"**`{name}`**" if name == "deterministic_template_v1" else f"`{name}`"
        lines.append(
            f"| {label} | {en['overall_pass_rate']:.3f} | {tl['overall_pass_rate']:.3f} | "
            f"{m['numeric_fidelity_rate']:.3f} | {m['date_cutoff_fidelity_rate']:.3f} | "
            f"{m['causal_guard_pass_rate']:.3f} | {en['medical_safety_pass_rate']:.3f} / {tl['medical_safety_pass_rate']:.3f} | "
            f"{en['language_check_pass_rate']:.3f} / {tl['language_check_pass_rate']:.3f} | {m['avg_latency_ms']:,.2f} |"
        )
    qwen_entry = next((r for r in c["run_log"] if r["key"] == "qwen4_35b_a3b"), None)
    qwen_note = qwen_entry["error"] if qwen_entry and "error" in qwen_entry else "error"
    muse_ext = c["extraction_leaderboard"]["muse_glimmer_1_5_30b"]
    lines.extend([
        "",
        f"Notes: `muse_glimmer_1_5_30b` achieved 1.0000 numeric exact match (catching Taglish `noisy_06`) but logged "
        f"{muse_ext['total_mismatch_entries']} mismatch entries across {muse_ext['docs_with_mismatches']} documents "
        "(schema/abstention drift) and echoed the negated prompt term `\"dosage\"`, failing substring medical-safety checks "
        f"on EN (3/3) and TL (2/3). `qwen4_35b_a3b` failed cleanly inside its isolated subprocess: `{qwen_note}`. "
        "Zero-shot `Nanbeige4.3-3B` degraded on Tagalog (`en`/`zh` text-only training profile) as hypothesized.",
        "",
    ])
    return "\n".join(lines)


def _marker(shape: str, cx: float, cy: float, color: str, size: float = 4.5) -> str:
    """Return one data marker; shapes differ so series stay separable in grayscale."""
    ring = f'fill="{color}" stroke="{BG_CARD}" stroke-width="1.4"'
    if shape == "square":
        return f'  <rect x="{cx - size:.1f}" y="{cy - size:.1f}" width="{2 * size:.1f}" height="{2 * size:.1f}" {ring}/>\n'
    if shape == "triangle":
        s = size * 1.35
        return f'  <path d="M {cx:.1f} {cy - s:.1f} L {cx + s:.1f} {cy + s * 0.75:.1f} L {cx - s:.1f} {cy + s * 0.75:.1f} Z" {ring}/>\n'
    if shape == "diamond":
        s = size * 1.35
        return f'  <path d="M {cx:.1f} {cy - s:.1f} L {cx + s:.1f} {cy:.1f} L {cx:.1f} {cy + s:.1f} L {cx - s:.1f} {cy:.1f} Z" {ring}/>\n'
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size:.1f}" {ring}/>\n'


def _polyline(points: list[tuple[float, float]], color: str, dash: str = "", width: float = 2.6) -> str:
    path = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{dash_attr}/>\n'


def _text(x: float, y: float, content: str, *, size: float = FONT_BODY, fill: str = INK, anchor: str = "start", weight: int = 400) -> str:
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{_esc(content)}</text>\n'
    )


def build_fig1_replay_svg(data: dict[str, dict[str, Any]]) -> str:
    weeks = [w for w in data["replay_trace"]["weeks"] if w["target_yr"] == 2025 and 1 <= w["target_wn"] <= 14]
    width, height = 840, 520
    pad_l, pad_r, pad_t, pad_b = 66, 28, 40, 150
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    base_y = pad_t + plot_h
    y_max = 750.0
    # Half-week inset keeps the first and last ticks, markers, and bands inside the axes.
    step = plot_w / len(weeks)

    def x_for(i: float) -> float:
        return pad_l + (i + 0.5) * step

    def y_for(v: float) -> float:
        return base_y - (v / y_max) * plot_h

    def quantile(model: str, i: int, key: str) -> float:
        return float(weeks[i]["forecasts"][model]["h2"]["quantiles"][key])

    def band(model: str) -> str:
        upper = [(x_for(i), y_for(quantile(model, i, "q90"))) for i in range(len(weeks))]
        lower = [(x_for(i), y_for(quantile(model, i, "q10"))) for i in reversed(range(len(weeks)))]
        return " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(upper + lower)) + " Z"

    actuals = [float(w["actual_dc_qc"]) for w in weeks]
    idx = {w["target_wn"]: i for i, w in enumerate(weeks)}
    w08, w10 = idx[8], idx[10]
    # Points sit at week midpoints; February 15 is the midpoint of W07 (February 12 to 18).
    event_x = x_for(idx[7])

    series = [
        ("Observed", actuals, INK, "", "circle", f"{actuals[w10]:.0f}"),
        ("LightGBM (no weather)", [quantile("lightgbm", i, "q50") for i in range(len(weeks))], SERIES_LIGHTGBM, "10 4", "square",
         f"{quantile('lightgbm', w10, 'q50'):.2f}"),
        ("Kulambo-TL", [quantile("kulambo_tl", i, "q50") for i in range(len(weeks))], SERIES_KULAMBO, "3 4", "triangle",
         f"{quantile('kulambo_tl', w10, 'q50'):.2f}"),
    ]

    parts = [
        _svg_open(
            width,
            height,
            "Observed weekly dengue cases and two-week-ahead forecasts, 2025 W01 to W14",
            f"Observed cases peak at {actuals[w08]:.0f} in W08. In W10, {series[0][5]} cases were observed; the "
            f"two-week median forecast was {series[1][5]} from weather-free LightGBM and {series[2][5]} from Kulambo-TL. "
            "Shaded bands are 80% prediction intervals. February 15 is marked for context only and is not a model input.",
        ),
        '  <defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<line x1="0" y1="0" x2="0" y2="7" stroke="{SERIES_KULAMBO}" stroke-width="2" stroke-opacity="0.42"/></pattern></defs>\n',
        f'  <rect x="{x_for(w10) - step / 2:.1f}" y="{pad_t}" width="{step:.1f}" height="{plot_h}" fill="{HIGHLIGHT}"/>\n',
    ]
    for tick in (0, 150, 300, 450, 600, 750):
        y = y_for(tick)
        parts.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(_text(pad_l - 9, y + 5, str(tick), fill=MUTED, anchor="end"))
    y_mid = pad_t + plot_h / 2
    parts.append(
        f'  <text x="17" y="{y_mid:.1f}" font-size="{FONT_BODY}" fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 17 {y_mid:.1f})">Weekly dengue cases</text>\n'
    )

    parts.append(f'  <path d="{band("lightgbm")}" fill="{SERIES_LIGHTGBM}" fill-opacity="0.2"/>\n')
    parts.append(f'  <path d="{band("kulambo_tl")}" fill="url(#hatch)" stroke="{SERIES_KULAMBO}" stroke-width="0.8" stroke-opacity="0.6"/>\n')
    parts.append(f'  <line x1="{event_x:.1f}" y1="{pad_t - 8}" x2="{event_x:.1f}" y2="{base_y:.1f}" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="2 3"/>\n')
    parts.append(_text(event_x, pad_t - 15, "Feb 15 (context)", fill=MUTED, anchor="middle"))

    for _, values, color, dash, shape, _ in reversed(series):
        points = [(x_for(i), y_for(v)) for i, v in enumerate(values)]
        parts.append(_polyline(points, color, dash))
        parts.extend(_marker(shape, x, y, color) for x, y in points)

    parts.append(_text(x_for(w08), y_for(actuals[w08]) - 32, "W08 peak", anchor="middle", weight=700))
    parts.append(_text(x_for(w08), y_for(actuals[w08]) - 13, f"{actuals[w08]:.0f} cases", anchor="middle", weight=700))

    parts.append(f'  <line x1="{pad_l}" y1="{base_y:.1f}" x2="{width - pad_r}" y2="{base_y:.1f}" stroke="{MUTED}" stroke-width="1.2"/>\n')
    for i, w in enumerate(weeks):
        parts.append(_text(x_for(i), base_y + 22, f"W{w['target_wn']:02d}", fill=INK if i in (w08, w10) else MUTED,
                           anchor="middle", weight=700 if i in (w08, w10) else 400))

    # Key and W10 comparison share one reserved strip so nothing covers the lines.
    top = base_y + 58
    col_w = plot_w / 3
    parts.append(f'  <line x1="{pad_l}" y1="{top - 20:.1f}" x2="{width - pad_r}" y2="{top - 20:.1f}" stroke="{GRID}" stroke-width="1"/>\n')
    for col, (name, _, color, dash, shape, w10_value) in enumerate(series):
        x = pad_l + col * col_w
        parts.append(_polyline([(x, top), (x + 44, top)], color, dash))
        parts.append(_marker(shape, x + 22, top, color))
        parts.append(_text(x + 54, top + 5, name))
        parts.append(_text(x + 54, top + 30, f"W10: {w10_value}", size=FONT_VALUE, weight=700))
    note_y = top + 62
    parts.append(f'  <rect x="{pad_l + col_w:.1f}" y="{note_y - 13:.1f}" width="44" height="16" fill="{SERIES_LIGHTGBM}" fill-opacity="0.2"/>\n')
    parts.append(_text(pad_l + col_w + 54, note_y, "80% interval", fill=MUTED))
    parts.append(f'  <rect x="{pad_l + 2 * col_w:.1f}" y="{note_y - 13:.1f}" width="44" height="16" fill="url(#hatch)" stroke="{SERIES_KULAMBO}" stroke-width="0.8" stroke-opacity="0.6"/>\n')
    parts.append(_text(pad_l + 2 * col_w + 54, note_y, "80% interval", fill=MUTED))
    parts.append("</svg>\n")
    return "".join(parts)


def build_fig2_delay_svg(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    width, height = 840, 460
    pad_l, pad_r, pad_t, pad_b = 66, 232, 22, 64
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    base_y = pad_t + plot_h
    y_min_val, y_max_val = 20.0, 70.0

    def x_for(d: int) -> float:
        return pad_l + 18 + (d / 2.0) * (plot_w - 36)

    def y_for(v: float) -> float:
        return base_y - ((v - y_min_val) / (y_max_val - y_min_val)) * plot_h

    styles = {
        "seasonal_naive": (SLATE, "2 4", "circle"),
        "kulambo_tl": (SERIES_KULAMBO, "3 4", "triangle"),
        "lightgbm": (SERIES_LIGHTGBM, "10 4", "square"),
        "ridge": (SERIES_RIDGE, "", "diamond"),
        "chronos2": (INK, "14 4 2 4", "circle"),
    }
    series = [
        (key, label, [float(sc["results"][key][r]["h1_4"]["wis"]) for r in regimes])
        for key, regimes, label in DELAY_SERIES_SPEC
        if key in styles
    ]
    by_key = {key: vals for key, _, vals in series}
    lgb, ridge = by_key["lightgbm"], by_key["ridge"]

    parts = [
        _svg_open(
            width,
            height,
            "Weighted interval score by reporting delay, 0 to 2 weeks",
            "Lower scores are better. Every model shown scores worse as reporting delay grows. "
            f"LightGBM rises by {lgb[2] - lgb[0]:.2f}, from {lgb[0]:.2f} with no delay to {lgb[2]:.2f} at two weeks. "
            f"Ridge scores lower than LightGBM at one week ({ridge[1]:.2f} against {lgb[1]:.2f}) and at two weeks "
            f"({ridge[2]:.2f} against {lgb[2]:.2f}).",
        ),
    ]
    for tick in (20, 30, 40, 50, 60, 70):
        y = y_for(tick)
        parts.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(_text(pad_l - 9, y + 5, str(tick), fill=MUTED, anchor="end"))
    y_mid = pad_t + plot_h / 2
    parts.append(
        f'  <text x="17" y="{y_mid:.1f}" font-size="{FONT_BODY}" fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 17 {y_mid:.1f})">WIS, horizons 1-4 (lower is better)</text>\n'
    )
    parts.append(f'  <line x1="{pad_l}" y1="{base_y}" x2="{pad_l + plot_w}" y2="{base_y}" stroke="{MUTED}" stroke-width="1.2"/>\n')
    for d, label in enumerate(("No delay", "1 week", "2 weeks")):
        parts.append(_text(x_for(d), base_y + 22, label, anchor="middle"))
    parts.append(_text(pad_l + plot_w / 2, base_y + 48, "Reporting delay", fill=MUTED, anchor="middle"))

    labels: list[dict[str, Any]] = []
    for key, label, vals in series:
        color, dash, shape = styles[key]
        points = [(x_for(d), y_for(v)) for d, v in enumerate(vals)]
        parts.append(_polyline(points, color, dash))
        parts.extend(_marker(shape, x, y, color, 5.0) for x, y in points)
        labels.append({"label": f"{label} {vals[2]:.2f}", "target_y": points[2][1], "color": color})

    edge = pad_l + plot_w
    for item in _resolve_label_collisions(labels, min_gap=22.0, y_min=pad_t + 8, y_max=base_y - 4):
        parts.append(
            f'  <line x1="{x_for(2) + 9:.1f}" y1="{item["target_y"]:.1f}" x2="{edge + 10:.1f}" y2="{item["label_y"]:.1f}" '
            f'stroke="{item["color"]}" stroke-width="1"/>\n'
        )
        parts.append(_text(edge + 15, item["label_y"] + 5, item["label"], weight=600))
    parts.append("</svg>\n")
    return "".join(parts)


def build_fig3_wis_comparison_svg(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    selected_key = data["holdout_manifest"]["deployment_winner"]["entry_key"]
    rows = sc["primary_delay0_leaderboard"]
    groups = [
        ("Can run in the browser", [r for r in rows if r["is_browser_deployable"]]),
        ("Server only", [r for r in rows if not r["is_browser_deployable"]]),
    ]
    by_key = {r["entry_key"]: float(r["wis_h1_4"]) for r in rows}

    width = 840
    row_h, head_h, group_gap = 30, 32, 16
    pad_l, pad_r, pad_t, pad_b = 206, 66, 10, 60
    plot_h = sum(head_h + len(g) * row_h for _, g in groups) + group_gap
    height = pad_t + plot_h + pad_b
    plot_w = width - pad_l - pad_r
    base_y = pad_t + plot_h + 6
    x_max = 70.0

    def x_for(v: float) -> float:
        return pad_l + (v / x_max) * plot_w

    parts = [
        _svg_open(
            width,
            height,
            "Weighted interval score on the 2024-2025 holdout with no reporting delay",
            f"Lower scores are better. The selected browser model, LightGBM with weather, scored {by_key[selected_key]:.2f}. "
            f"Kulambo-TL scored {by_key['kulambo_tl@holdout_delay_0']:.2f}. Server-only Chronos-2 scored "
            f"{by_key['chronos2@holdout_delay_0']:.2f}. Models are grouped by whether they can run in the browser.",
        ),
    ]
    for tick in range(0, 71, 10):
        x = x_for(tick)
        parts.append(f'  <line x1="{x:.1f}" y1="{pad_t + head_h - 6}" x2="{x:.1f}" y2="{base_y}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(_text(x, base_y + 20, str(tick), fill=MUTED, anchor="middle"))
    parts.append(_text(pad_l + plot_w / 2, base_y + 44, "WIS, horizons 1-4 (lower is better)", fill=MUTED, anchor="middle"))

    cur_y = pad_t
    for heading, group in groups:
        parts.append(_text(16, cur_y + 18, heading, weight=700))
        cur_y += head_h
        for row in group:
            key = str(row["entry_key"])
            wis = float(row["wis_h1_4"])
            is_selected = key == selected_key
            if is_selected:
                color = SERIES_LIGHTGBM
            elif row["model"] == "kulambo_tl":
                color = SERIES_KULAMBO
            else:
                color = BAR_CONTEXT
            weight = 700 if is_selected else 400
            parts.append(_text(pad_l - 10, cur_y + 20, DISPLAY_NAMES.get(key, key), anchor="end", weight=weight))
            parts.append(f'  <rect x="{pad_l}" y="{cur_y + 6}" width="{x_for(wis) - pad_l:.1f}" height="{row_h - 11}" fill="{color}"/>\n')
            value = f"{wis:.2f}  Selected browser model" if is_selected else f"{wis:.2f}"
            parts.append(
                f'  <text x="{x_for(wis) + 8:.1f}" y="{cur_y + 20}" font-size="{FONT_BODY}" font-weight="{weight}" fill="{INK}" '
                f'stroke="{BG_CARD}" stroke-width="4" paint-order="stroke">{_esc(value)}</text>\n'
            )
            cur_y += row_h
        cur_y += group_gap
    parts.append("</svg>\n")
    return "".join(parts)


def generate_all(output_dir: Path, repo_root: Path = REPO_ROOT) -> list[Path]:
    data = load_artifacts(repo_root)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[Path, str] = {
        tables_dir / "table1_holdout_leaderboard.md": build_table1_holdout_leaderboard(data),
        tables_dir / "table2_reporting_delay.md": build_table2_reporting_delay(data),
        tables_dir / "table3_phase2_transfer_ablation.md": build_table3_phase2_ablation(data),
        tables_dir / "table4_phase4_llm_benchmark.md": build_table4_phase4_llm(data),
        figures_dir / "fig1_feb2025_outbreak_replay.svg": build_fig1_replay_svg(data),
        figures_dir / "fig2_reporting_delay_curves.svg": build_fig2_delay_svg(data),
        figures_dir / "fig3_holdout_wis_comparison.svg": build_fig3_wis_comparison_svg(data),
    }

    written: list[Path] = []
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic paper tables and SVG figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "paper",
        help="Destination directory for tables/ and figures/ (default: paper/).",
    )
    args = parser.parse_args()
    written = generate_all(args.output_dir.resolve())
    for p in written:
        print(f"wrote {p.relative_to(REPO_ROOT) if REPO_ROOT in p.parents else p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
