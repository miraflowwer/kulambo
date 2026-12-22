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

# Editorial palette matching web/src/index.css
BG_CANVAS = "#F7F5F0"
BG_CARD = "#FFFFFF"
BORDER = "#E4E0D8"
GRID = "#EAE6DE"
INK = "#171A1C"
MUTED = "#57606A"
TEAL = "#0F5C5C"
TEAL_SOFT = "#3B7E7E"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
CRIMSON = "#B91C1C"
SLATE = "#6B7280"
PURPLE_MUTED = "#5B4B8A"
FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

DISPLAY_NAMES = {
    "chronos2@holdout_delay_0": "Chronos-2*",
    "lightgbm@retrospective_zero": "LightGBM (weather)",
    "ridge@retrospective_zero": "Ridge (weather)",
    "lightgbm@no_weather": "LightGBM (no weather)",
    "ridge@no_weather": "Ridge (no weather)",
    "xgboost@no_weather": "XGBoost (no weather)",
    "xgboost@retrospective_zero": "XGBoost (weather)",
    "kulambo_tl@holdout_delay_0": "Kulambo-TL (5-seed)",
    "bilstm@holdout_delay_0": "BiLSTM (5-seed)",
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
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1"/>\n'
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
        "# Table 1: Single-Shot 2024-2025 Holdout Leaderboard (`d = 0`)",
        "",
        f"Protocol commit `{sc['protocol_commit']}` | Split manifest SHA-256 `{sc['split_manifest_sha256'][:12]}...` | "
        f"Binding local deployment winner: `{manifest['deployment_winner']['entry_key']}` | "
        "Covers all 8 evaluated models (11 `d = 0` regime entries).",
        "",
        "| Rank | Model (`model@regime`) | Browser Deployable | WIS (1-4) | WIS (5-8) | Cov80 | Cov90 | MASE | WAPE | Epi PR-AUC (Std) | COVID-excl Recall | COVID-excl FA/yr |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    winner_key = manifest["deployment_winner"]["entry_key"]
    for idx, row in enumerate(rows, start=1):
        model = row["model"]
        regime = row["regime"]
        key = row["entry_key"]
        res = sc["results"][model][regime]
        epi_std = res["outbreak_standard_5yr"]["epidemic_h1_4_mean"]
        epi_cov = res["outbreak_covid_excl_2020_2021"]["epidemic_h1_4_mean"]
        label = f"`{key}`*" if model == "chronos2" else f"`{key}`"
        if key == winner_key:
            label = f"**{label} (winner)**"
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
        "# Table 2: Reporting-Delay Sensitivity (`d = 0, 1, 2` Weeks, Holdout 2024-2025)",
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
        "*\\*Requires `Chronos-2` pre-training contamination audit disclosure (see Table 1).*",
        "",
    ])
    return "\n".join(lines)


def build_table3_phase2_ablation(data: dict[str, dict[str, Any]]) -> str:
    s2 = data["stage2_factorial"]
    models = s2["models"]
    ordered = sorted(models.items(), key=lambda kv: kv[1]["dev_2021_2023"]["ensemble"]["h1_4"]["wis"])
    lines = [
        "# Table 3: Phase 2 Stage 2 Transfer & Weather Factorial Ablation (`dev 2021-2023`)",
        "",
        f"Architecture tier: `{s2['tier']}` | Context length `L = {s2['context_length']}` weeks | "
        f"Seeds: `{s2['seeds']}` | Dev winning variant: `{s2['winning_kulambo_tl_variant']}`.",
        "",
        "| Model Variant | Transfer Scope | Channels | Seed Mean WIS (1-4) +/- SD | Ens WIS (1-4) | Ens WIS (5-8) | Cov80 | Cov90 | MASE | WAPE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    winner = s2["winning_kulambo_tl_variant"]
    for key, payload in ordered:
        transfer, channels = STAGE2_META.get(key, ("unknown", "unknown"))
        ss = payload["dev_2021_2023"]["seed_stats"]
        ens14 = payload["dev_2021_2023"]["ensemble"]["h1_4"]
        ens58 = payload["dev_2021_2023"]["ensemble"]["h5_8"]
        name = f"**`{key}`**" if key == winner else f"`{key}`"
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
        "# Table 4: Phase 4 Deterministic vs. Open-Weights LLM Benchmarks (Colab A100)",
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


def build_fig1_replay_svg(data: dict[str, dict[str, Any]]) -> str:
    trace = data["replay_trace"]
    weeks = [w for w in trace["weeks"] if w["target_yr"] == 2025 and 1 <= w["target_wn"] <= 14]
    width, height = 840, 420
    pad_l, pad_r, pad_t, pad_b = 64, 38, 76, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    y_max = 760.0
    n = len(weeks)

    def x_for(i: float) -> float:
        return pad_l + (i / (n - 1)) * plot_w

    def y_for(v: float) -> float:
        return pad_t + plot_h - (v / y_max) * plot_h

    def poly_band(model: str, lo_key: str, hi_key: str) -> str:
        hi = [f"{'M' if i == 0 else 'L'} {x_for(i):.1f} {y_for(w['forecasts'][model]['h2']['quantiles'][hi_key]):.1f}" for i, w in enumerate(weeks)]
        lo = [f"L {x_for(i):.1f} {y_for(weeks[i]['forecasts'][model]['h2']['quantiles'][lo_key]):.1f}" for i in range(n - 1, -1, -1)]
        return " ".join(hi + lo) + " Z"

    def line_path(vals: list[float]) -> str:
        return " ".join(f"{'M' if i == 0 else 'L'} {x_for(i):.1f} {y_for(v):.1f}" for i, v in enumerate(vals))

    actuals = [float(w["actual_dc_qc"]) for w in weeks]
    lgb_q50 = [float(w["forecasts"]["lightgbm"]["h2"]["quantiles"]["q50"]) for w in weeks]
    ktl_q50 = [float(w["forecasts"]["kulambo_tl"]["h2"]["quantiles"]["q50"]) for w in weeks]

    w08_idx = next(i for i, w in enumerate(weeks) if w["target_wn"] == 8)
    w10_idx = next(i for i, w in enumerate(weeks) if w["target_wn"] == 10)
    w07_idx = next(i for i, w in enumerate(weeks) if w["target_wn"] == 7)
    # Feb 15, 2025 falls between W06 (end Feb 11) and W07 (end Feb 18).
    marker_x = x_for(w07_idx - 0.43)

    w08_act = actuals[w08_idx]
    w10_act = actuals[w10_idx]
    w10_lgb = lgb_q50[w10_idx]
    w10_ktl = ktl_q50[w10_idx]

    parts = [
        _svg_open(
            width,
            height,
            "Figure 1: February 2025 Outbreak Replay (h = 2 weeks ahead)",
            f"2025 W01 to W14 actual cases vs LightGBM and Kulambo-TL h=2 q50 predictions. "
            f"Peak W08 actual is {w08_act:.0f}. At W10 actual is {w10_act:.0f}, "
            f"Kulambo-TL h=2 q50 is {w10_ktl:.2f}, LightGBM h=2 q50 is {w10_lgb:.2f}.",
        ),
        f'  <text x="{pad_l}" y="28" font-size="15.5" font-weight="700" fill="{INK}">Figure 1. February 2025 Outbreak Replay (2025 W01-W14, h = 2 weeks)</text>\n',
        f'  <text x="{pad_l}" y="46" font-size="11.5" fill="{MUTED}">Observed DC_QC vs. LightGBM (no_weather) and Kulambo-TL 5-seed median q50 with 80% PI bands. Event date is display-only.</text>\n',
    ]

    for tick in [0, 150, 300, 450, 600, 750]:
        y = y_for(tick)
        parts.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(f'  <text x="{pad_l - 10}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{tick}</text>\n')

    # Y-axis rotated title
    y_mid = pad_t + plot_h / 2
    parts.append(f'  <text x="18" y="{y_mid:.1f}" font-size="11.5" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 18 {y_mid:.1f})">Weekly Dengue Cases</text>\n')

    # 80% PI shaded bands
    parts.append(f'  <path d="{poly_band("kulambo_tl", "q10", "q90")}" fill="{AMBER}" fill-opacity="0.11"/>\n')
    parts.append(f'  <path d="{poly_band("lightgbm", "q10", "q90")}" fill="{TEAL}" fill-opacity="0.13"/>\n')

    # Feb 15, 2025 reference marker
    parts.append(f'  <line x1="{marker_x:.1f}" y1="{pad_t}" x2="{marker_x:.1f}" y2="{pad_t + plot_h}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="5 4"/>\n')
    parts.append(f'  <rect x="{marker_x - 76:.1f}" y="{pad_t - 22}" width="152" height="19" rx="3" fill="{BG_CANVAS}" stroke="{CRIMSON}" stroke-opacity="0.45" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{marker_x:.1f}" y="{pad_t - 9}" font-size="10.2" font-weight="600" fill="{CRIMSON}" text-anchor="middle">2025-02-15 outbreak (display)</text>\n')

    # Series paths
    parts.append(f'  <path d="{line_path(ktl_q50)}" fill="none" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="6 3"/>\n')
    parts.append(f'  <path d="{line_path(lgb_q50)}" fill="none" stroke="{TEAL}" stroke-width="2.4"/>\n')
    parts.append(f'  <path d="{line_path(actuals)}" fill="none" stroke="{INK}" stroke-width="2.4"/>\n')

    # X-axis baseline & week labels
    parts.append(f'  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="{BORDER}" stroke-width="1.2"/>\n')
    for i, w in enumerate(weeks):
        x = x_for(i)
        parts.append(f'  <line x1="{x:.1f}" y1="{pad_t + plot_h}" x2="{x:.1f}" y2="{pad_t + plot_h + 4}" stroke="{MUTED}" stroke-width="0.8"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{pad_t + plot_h + 18}" font-size="10.2" fill="{MUTED}" text-anchor="middle">W{w["target_wn"]:02d}</text>\n')

    # Data points
    for i in range(n):
        cx = x_for(i)
        parts.append(f'  <circle cx="{cx:.1f}" cy="{y_for(actuals[i]):.1f}" r="3.0" fill="{INK}" stroke="{BG_CARD}" stroke-width="1"/>\n')
        if i in (w08_idx, w10_idx):
            parts.append(f'  <circle cx="{cx:.1f}" cy="{y_for(ktl_q50[i]):.1f}" r="4.2" fill="{AMBER}" stroke="{BG_CARD}" stroke-width="1.2"/>\n')
            parts.append(f'  <circle cx="{cx:.1f}" cy="{y_for(lgb_q50[i]):.1f}" r="4.2" fill="{TEAL}" stroke="{BG_CARD}" stroke-width="1.2"/>\n')

    # Non-overlapping callout annotations for W08 peak and W10 overshoot
    w08_x, w08_y = x_for(w08_idx), y_for(w08_act)
    parts.append(f'  <line x1="{w08_x:.1f}" y1="{w08_y - 4:.1f}" x2="{w08_x - 36:.1f}" y2="{w08_y - 24:.1f}" stroke="{INK}" stroke-width="0.9"/>\n')
    parts.append(f'  <rect x="{w08_x - 134:.1f}" y="{w08_y - 41:.1f}" width="102" height="20" rx="3" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{w08_x - 83:.1f}" y="{w08_y - 27:.1f}" font-size="10.2" font-weight="600" fill="{INK}" text-anchor="middle">W08 peak: {w08_act:.0f}</text>\n')

    w10_x = x_for(w10_idx)
    ktl_y = y_for(w10_ktl)
    lgb_y = y_for(w10_lgb)
    act_y = y_for(w10_act)
    parts.append(f'  <line x1="{w10_x + 5:.1f}" y1="{ktl_y:.1f}" x2="{w10_x + 28:.1f}" y2="{ktl_y - 10:.1f}" stroke="{AMBER}" stroke-width="1"/>\n')
    parts.append(f'  <rect x="{w10_x + 28:.1f}" y="{ktl_y - 27:.1f}" width="150" height="31" rx="3" fill="{AMBER_BG}" stroke="{AMBER}" stroke-opacity="0.55" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{w10_x + 35:.1f}" y="{ktl_y - 14:.1f}" font-size="10" font-weight="700" fill="{AMBER}">W10 Kulambo-TL: {w10_ktl:.2f}</text>\n')
    parts.append(f'  <text x="{w10_x + 35:.1f}" y="{ktl_y - 2:.1f}" font-size="9.5" fill="{MUTED}">log-RevIN post-peak overshoot</text>\n')

    parts.append(f'  <line x1="{w10_x + 5:.1f}" y1="{lgb_y:.1f}" x2="{w10_x + 28:.1f}" y2="{lgb_y + 10:.1f}" stroke="{TEAL}" stroke-width="1"/>\n')
    parts.append(f'  <rect x="{w10_x + 28:.1f}" y="{lgb_y + 1:.1f}" width="128" height="19" rx="3" fill="{BG_CANVAS}" stroke="{TEAL}" stroke-opacity="0.5" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{w10_x + 35:.1f}" y="{lgb_y + 14:.1f}" font-size="10" font-weight="600" fill="{TEAL}">W10 LightGBM: {w10_lgb:.2f}</text>\n')

    parts.append(f'  <line x1="{w10_x - 5:.1f}" y1="{act_y + 3:.1f}" x2="{w10_x + 28:.1f}" y2="{act_y + 42:.1f}" stroke="{INK}" stroke-width="0.9"/>\n')
    parts.append(f'  <rect x="{w10_x + 28:.1f}" y="{act_y + 32:.1f}" width="102" height="19" rx="3" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{w10_x + 35:.1f}" y="{act_y + 45:.1f}" font-size="10" font-weight="600" fill="{INK}">W10 actual: {w10_act:.0f}</text>\n')

    # Legend row at bottom
    ly = height - 20
    parts.append(f'  <line x1="{pad_l}" y1="{ly - 4}" x2="{pad_l + 22}" y2="{ly - 4}" stroke="{INK}" stroke-width="2.4"/>\n')
    parts.append(f'  <text x="{pad_l + 28}" y="{ly}" font-size="10.8" fill="{INK}">Actual DC_QC</text>\n')
    parts.append(f'  <line x1="{pad_l + 130}" y1="{ly - 4}" x2="{pad_l + 152}" y2="{ly - 4}" stroke="{TEAL}" stroke-width="2.4"/>\n')
    parts.append(f'  <text x="{pad_l + 158}" y="{ly}" font-size="10.8" fill="{INK}">LightGBM h=2 q50 (80% PI)</text>\n')
    parts.append(f'  <line x1="{pad_l + 328}" y1="{ly - 4}" x2="{pad_l + 350}" y2="{ly - 4}" stroke="{AMBER}" stroke-width="2.2" stroke-dasharray="6 3"/>\n')
    parts.append(f'  <text x="{pad_l + 356}" y="{ly}" font-size="10.8" fill="{INK}">Kulambo-TL h=2 q50 (80% PI)</text>\n')
    parts.append(f'  <text x="{width - pad_r}" y="{ly}" font-size="9.8" fill="{MUTED}" text-anchor="end">Source: feb2025_replay_trace.json</text>\n')
    parts.append("</svg>\n")
    return "".join(parts)


def build_fig2_delay_svg(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    width, height = 820, 410
    pad_l, pad_r, pad_t, pad_b = 68, 224, 72, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    y_min_val, y_max_val = 20.0, 68.0

    def x_for(d: int) -> float:
        return pad_l + (d / 2.0) * plot_w

    def y_for(v: float) -> float:
        return pad_t + plot_h - ((v - y_min_val) / (y_max_val - y_min_val)) * plot_h

    selected = [
        ("seasonal_naive", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "SeasonalNaive52", SLATE, "3 3"),
        ("kulambo_tl", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "Kulambo-TL", AMBER, "6 3"),
        ("lightgbm", ("retrospective_zero", "min_realistic", "conservative_lgu"), "LightGBM (weather)", TEAL, ""),
        ("ridge", ("retrospective_zero", "min_realistic", "conservative_lgu"), "Ridge (weather)", PURPLE_MUTED, ""),
        ("chronos2", ("holdout_delay_0", "holdout_delay_1", "holdout_delay_2"), "Chronos-2* (server)", CRIMSON, "8 4"),
    ]

    lgb_vals = [sc["results"]["lightgbm"][r]["h1_4"]["wis"] for r in ("retrospective_zero", "min_realistic", "conservative_lgu")]
    lgb_pen = lgb_vals[2] - lgb_vals[0]

    parts = [
        _svg_open(
            width,
            height,
            "Figure 2: Reporting-Delay Sensitivity Curves (d = 0, 1, 2 weeks)",
            f"WIS(1-4) increases monotonically with surveillance delay across models. "
            f"LightGBM degrades by +{lgb_pen:.2f} WIS from d=0 ({lgb_vals[0]:.2f}) to d=2 ({lgb_vals[2]:.2f}), "
            f"and Ridge overtakes LightGBM at d>=1.",
        ),
        f'  <text x="{pad_l}" y="28" font-size="15.5" font-weight="700" fill="{INK}">Figure 2. Reporting-Delay Sensitivity on Holdout (d = 0, 1, 2 weeks)</text>\n',
        f'  <text x="{pad_l}" y="46" font-size="11.5" fill="{MUTED}">Horizon-averaged WIS (1-4; lower is better). Faster reporting cuts LightGBM error by {lgb_pen:.2f} WIS.</text>\n',
    ]

    for tick in [20, 30, 40, 50, 60]:
        y = y_for(tick)
        parts.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(f'  <text x="{pad_l - 10}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{tick}</text>\n')

    for d, lbl in [(0, "d = 0 wk (retrospective)"), (1, "d = 1 wk (min realistic)"), (2, "d = 2 wk (conservative LGU)")]:
        x = x_for(d)
        parts.append(f'  <line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="{GRID}" stroke-width="0.9" stroke-dasharray="2 3"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{pad_t + plot_h + 20}" font-size="10.8" fill="{MUTED}" text-anchor="middle">{_esc(lbl)}</text>\n')

    y_mid = pad_t + plot_h / 2
    parts.append(f'  <text x="20" y="{y_mid:.1f}" font-size="11.5" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 20 {y_mid:.1f})">WIS (h = 1..4, lower is better)</text>\n')
    parts.append(f'  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="{BORDER}" stroke-width="1.2"/>\n')

    # Shaded penalty bracket for LightGBM d=0 -> d=2
    x0, x2 = x_for(0), x_for(2)
    y0_lgb, y2_lgb = y_for(lgb_vals[0]), y_for(lgb_vals[2])
    parts.append(f'  <line x1="{x0 + 6:.1f}" y1="{y0_lgb:.1f}" x2="{x0 + 6:.1f}" y2="{y2_lgb:.1f}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="3 2" opacity="0.65"/>\n')
    parts.append(f'  <line x1="{x0 + 6:.1f}" y1="{y2_lgb:.1f}" x2="{x2 - 6:.1f}" y2="{y2_lgb:.1f}" stroke="{TEAL}" stroke-width="1.1" stroke-dasharray="3 2" opacity="0.5"/>\n')
    parts.append(f'  <rect x="{x0 + 14:.1f}" y="{y2_lgb - 22:.1f}" width="166" height="20" rx="3" fill="{BG_CANVAS}" stroke="{TEAL}" stroke-opacity="0.45" stroke-width="0.8"/>\n')
    parts.append(f'  <text x="{x0 + 21:.1f}" y="{y2_lgb - 9:.1f}" font-size="10.2" font-weight="700" fill="{TEAL}">LightGBM lag cost: +{lgb_pen:.2f} WIS</text>\n')

    label_items: list[dict[str, Any]] = []
    for model_key, regimes, label, color, dash in selected:
        vals = [sc["results"][model_key][r]["h1_4"]["wis"] for r in regimes]
        d_path = " ".join(f"{'M' if i == 0 else 'L'} {x_for(i):.1f} {y_for(v):.1f}" for i, v in enumerate(vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <path d="{d_path}" fill="none" stroke="{color}" stroke-width="2.5"{dash_attr}/>\n')
        for i, v in enumerate(vals):
            parts.append(f'  <circle cx="{x_for(i):.1f}" cy="{y_for(v):.1f}" r="4.0" fill="{color}" stroke="{BG_CARD}" stroke-width="1.2"/>\n')
        label_items.append({
            "label": f"{label}: {vals[2]:.2f}",
            "target_y": y_for(vals[2]),
            "color": color,
        })

    resolved = _resolve_label_collisions(label_items, min_gap=20.0, y_min=pad_t + 8, y_max=pad_t + plot_h - 4)
    rx = pad_l + plot_w
    for item in resolved:
        ty = item["target_y"]
        ly = item["label_y"]
        if abs(ly - ty) > 1.5:
            parts.append(f'  <line x1="{rx + 5:.1f}" y1="{ty:.1f}" x2="{rx + 16:.1f}" y2="{ly:.1f}" stroke="{item["color"]}" stroke-width="0.9" opacity="0.7"/>\n')
        else:
            parts.append(f'  <line x1="{rx + 5:.1f}" y1="{ty:.1f}" x2="{rx + 16:.1f}" y2="{ty:.1f}" stroke="{item["color"]}" stroke-width="0.9" opacity="0.7"/>\n')
        parts.append(f'  <text x="{rx + 21:.1f}" y="{ly + 4:.1f}" font-size="11.0" font-weight="600" fill="{item["color"]}">{_esc(item["label"])}</text>\n')

    # Crossover note
    ridge_d1 = sc["results"]["ridge"]["min_realistic"]["h1_4"]["wis"]
    lgb_d1 = lgb_vals[1]
    parts.append(
        f'  <text x="{pad_l}" y="{height - 18}" font-size="9.9" fill="{MUTED}">'
        f'Ridge overtakes LightGBM at d=1 ({ridge_d1:.2f} vs {lgb_d1:.2f}) and d=2 ({sc["results"]["ridge"]["conservative_lgu"]["h1_4"]["wis"]:.2f} vs {lgb_vals[2]:.2f}). '
        f'*Chronos-2 requires contamination disclosure.</text>\n'
    )
    parts.append("</svg>\n")
    return "".join(parts)


def build_fig3_wis_comparison_svg(data: dict[str, dict[str, Any]]) -> str:
    sc = data["holdout_scorecard"]
    manifest = data["holdout_manifest"]
    rows = sc["primary_delay0_leaderboard"]
    winner_key = manifest["deployment_winner"]["entry_key"]
    pair_lgb = sc["pairwise_comparisons_kulambo_tl_d0"]["lightgbm@retrospective_zero"]["circular_block_bootstrap_h1_4"]

    browser_rows = [r for r in rows if r["is_browser_deployable"]]
    server_rows = [r for r in rows if not r["is_browser_deployable"]]

    width = 840
    row_h = 28
    group_gap = 26
    pad_l, pad_r, pad_t, pad_b = 212, 108, 80, 62
    n_rows = len(browser_rows) + len(server_rows)
    height = pad_t + n_rows * row_h + group_gap + 44 + pad_b
    plot_w = width - pad_l - pad_r
    x_max = 70.0

    def x_for(v: float) -> float:
        return pad_l + (v / x_max) * plot_w

    parts = [
        _svg_open(
            width,
            height,
            "Figure 3: Holdout WIS (1-4) Comparison by Deployment Tier",
            f"Single-shot 2024-2025 holdout WIS(1-4) across 8 models (11 d=0 entries), grouped by "
            f"browser-deployable vs server-only. Binding local winner: {winner_key} "
            f"({manifest['best_deployable_local_baseline']['wis_h1_4']:.2f}).",
        ),
        f'  <text x="28" y="28" font-size="15.5" font-weight="700" fill="{INK}">Figure 3. Holdout WIS (1-4) at d = 0, Grouped by Deployment Tier</text>\n',
        f'  <text x="28" y="46" font-size="11.5" fill="{MUTED}">Lower is better. Kulambo-TL vs LightGBM bootstrap dWIS = {pair_lgb["mean_diff"]:+.2f} [{pair_lgb["ci95_low"]:+.2f}, {pair_lgb["ci95_high"]:+.2f}] (95% CI includes 0).</text>\n',
    ]

    grid_bottom = pad_t + n_rows * row_h + group_gap + 38
    for tick in [0, 10, 20, 30, 40, 50, 60, 70]:
        x = x_for(tick)
        parts.append(f'  <line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{grid_bottom}" stroke="{GRID}" stroke-width="1"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{grid_bottom + 18}" font-size="10.8" fill="{MUTED}" text-anchor="middle">{tick}</text>\n')
    parts.append(f'  <text x="{pad_l + plot_w / 2:.1f}" y="{grid_bottom + 36}" font-size="11" fill="{MUTED}" text-anchor="middle">Horizon-Averaged WIS (h = 1..4)</text>\n')

    # Group 1: Browser-deployable
    cur_y = pad_t
    parts.append(f'  <text x="28" y="{cur_y + 12}" font-size="10.5" font-weight="700" fill="{TEAL}">BROWSER-DEPLOYABLE LOCAL MODELS ({len(browser_rows)} ENTRIES)</text>\n')
    cur_y += 20
    for row in browser_rows:
        key = str(row["entry_key"])
        wis = float(row["wis_h1_4"])
        label = DISPLAY_NAMES.get(key, key)
        is_winner = key == winner_key
        is_ktl = row["model"] == "kulambo_tl"
        bar_color = TEAL if is_winner else (AMBER if is_ktl else TEAL_SOFT)
        if is_winner:
            parts.append(f'  <rect x="22" y="{cur_y + 1}" width="{width - 44}" height="{row_h - 2}" rx="3" fill="{TEAL}" fill-opacity="0.08"/>\n')
        parts.append(f'  <text x="{pad_l - 10}" y="{cur_y + 18}" font-size="11.2" font-weight="{"700" if is_winner else "500"}" fill="{INK}" text-anchor="end">{_esc(label)}</text>\n')
        parts.append(f'  <rect x="{pad_l}" y="{cur_y + 5}" width="{max(2.0, x_for(wis) - pad_l):.1f}" height="{row_h - 10}" rx="3" fill="{bar_color}"/>\n')
        suffix = " (winner)" if is_winner else ""
        parts.append(f'  <text x="{x_for(wis) + 7:.1f}" y="{cur_y + 18}" font-size="11.0" font-weight="{"700" if is_winner else "500"}" fill="{bar_color if is_winner else INK}">{wis:.2f}{suffix}</text>\n')
        cur_y += row_h

    # Group 2: Server-only / non-deployable
    cur_y += group_gap
    parts.append(f'  <text x="28" y="{cur_y + 10}" font-size="10.5" font-weight="700" fill="{MUTED}">SERVER-ONLY / NON-BROWSER-DEPLOYABLE ({len(server_rows)} ENTRIES)</text>\n')
    cur_y += 18
    for row in server_rows:
        key = str(row["entry_key"])
        wis = float(row["wis_h1_4"])
        label = DISPLAY_NAMES.get(key, key)
        bar_color = CRIMSON if row["model"] == "chronos2" else SLATE
        parts.append(f'  <text x="{pad_l - 10}" y="{cur_y + 18}" font-size="11.2" fill="{INK}" text-anchor="end">{_esc(label)}</text>\n')
        parts.append(f'  <rect x="{pad_l}" y="{cur_y + 5}" width="{max(2.0, x_for(wis) - pad_l):.1f}" height="{row_h - 10}" rx="3" fill="{bar_color}" fill-opacity="0.78"/>\n')
        suffix = " (audit*)" if row["model"] == "chronos2" else ""
        parts.append(f'  <text x="{x_for(wis) + 7:.1f}" y="{cur_y + 18}" font-size="11.0" fill="{INK}">{wis:.2f}{suffix}</text>\n')
        cur_y += row_h

    parts.append(
        f'  <text x="28" y="{height - 14}" font-size="9.8" fill="{MUTED}">'
        f'*Chronos-2 (~120M params): pre-training corpus overlap with 2024-2025 surveillance cannot be verified as zero-exposure. '
        f'Source: holdout_scorecard.json.</text>\n'
    )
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
