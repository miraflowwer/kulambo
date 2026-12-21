import { useMemo, useState } from "react";
import type { HoldoutScorecard } from "../../types/data.ts";
import { DelayChart, type DelaySeries } from "../DelayChart.tsx";

interface BenchmarkTabProps {
  scorecard: HoldoutScorecard;
}

type SortKey = "wis_h1_4" | "wis_h5_8" | "cov80_h1_4" | "cov90_h1_4" | "mase_h1_4" | "epi_fa_per_yr_std";

const MODEL_SERIES_CONFIG: Array<{
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  regimes: [string, string, string];
}> = [
  {
    id: "chronos2",
    label: "Chronos-2*",
    color: "#374151",
    dashed: true,
    regimes: ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"],
  },
  {
    id: "lightgbm",
    label: "LightGBM (weather)",
    color: "#0f5c5c",
    regimes: ["retrospective_zero", "min_realistic", "conservative_lgu"],
  },
  {
    id: "ridge",
    label: "Ridge (weather)",
    color: "#2563eb",
    regimes: ["retrospective_zero", "min_realistic", "conservative_lgu"],
  },
  {
    id: "xgboost",
    label: "XGBoost (weather)",
    color: "#b45309",
    regimes: ["retrospective_zero", "min_realistic", "conservative_lgu"],
  },
  {
    id: "kulambo_tl",
    label: "Kulambo-TL",
    color: "#7c3aed",
    regimes: ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"],
  },
  {
    id: "bilstm",
    label: "BiLSTM",
    color: "#b91c1c",
    regimes: ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"],
  },
  {
    id: "ets",
    label: "ETS",
    color: "#4b5563",
    regimes: ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"],
  },
  {
    id: "seasonal_naive",
    label: "SeasonalNaive52",
    color: "#9ca3af",
    dashed: true,
    regimes: ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"],
  },
];

export function BenchmarkTab({ scorecard }: BenchmarkTabProps) {
  const [sortKey, setSortKey] = useState<SortKey>("wis_h1_4");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [showNaiveOnDelay, setShowNaiveOnDelay] = useState<boolean>(false);

  const sortedRows = useMemo(() => {
    const copy = [...scorecard.primary_delay0_leaderboard];
    copy.sort((a, b) => {
      const diff = a[sortKey] - b[sortKey];
      return sortAsc ? diff : -diff;
    });
    return copy;
  }, [scorecard.primary_delay0_leaderboard, sortKey, sortAsc]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(key === "wis_h1_4" || key === "wis_h5_8" || key === "mase_h1_4" || key === "epi_fa_per_yr_std");
    }
  };

  const delaySeries: DelaySeries[] = useMemo(() => {
    const out: DelaySeries[] = [];
    for (const cfg of MODEL_SERIES_CONFIG) {
      if (cfg.id === "seasonal_naive" && !showNaiveOnDelay) continue;
      const modelRes = scorecard.results[cfg.id];
      if (!modelRes) continue;
      const v0 = modelRes[cfg.regimes[0]]?.h1_4.wis;
      const v1 = modelRes[cfg.regimes[1]]?.h1_4.wis;
      const v2 = modelRes[cfg.regimes[2]]?.h1_4.wis;
      if (v0 === undefined || v1 === undefined || v2 === undefined) continue;
      out.push({
        id: cfg.id,
        label: cfg.label,
        color: cfg.color,
        dashed: cfg.dashed,
        values: [v0, v1, v2],
      });
    }
    return out;
  }, [scorecard.results, showNaiveOnDelay]);

  const winnerSel = scorecard.winner_selection;
  const lgbPair = scorecard.pairwise_comparisons_kulambo_tl_d0["lightgbm@retrospective_zero"];
  const bilstmPair = scorecard.pairwise_comparisons_kulambo_tl_d0["bilstm@holdout_delay_0"];
  const naivePair = scorecard.pairwise_comparisons_kulambo_tl_d0["seasonal_naive@holdout_delay_0"];

  const lgbLagCost =
    scorecard.results.lightgbm.conservative_lgu.h1_4.wis - scorecard.results.lightgbm.retrospective_zero.h1_4.wis;
  const ridgeD1 = scorecard.results.ridge.min_realistic.h1_4.wis;
  const ridgeD2 = scorecard.results.ridge.conservative_lgu.h1_4.wis;
  const lgbD1 = scorecard.results.lightgbm.min_realistic.h1_4.wis;
  const lgbD2 = scorecard.results.lightgbm.conservative_lgu.h1_4.wis;

  return (
    <section aria-labelledby="benchmark-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge teal">SINGLE-SHOT 2024-2025 HOLDOUT</span>
          <h1 id="benchmark-heading" className="page-title">
            Frozen holdout benchmark &amp; reporting-delay sensitivity
          </h1>
          <p className="page-subtitle">
            Evaluated once with zero hyperparameter tuning across{" "}
            <span className="tabular">{scorecard.splits.holdout_start}</span> to{" "}
            <span className="tabular">{scorecard.splits.holdout_end}</span> (protocol commit{" "}
            <span className="inline-code">{scorecard.protocol_commit}</span>).
          </p>
        </div>
      </div>

      <div className="two-col-grid" style={{ marginBottom: 16 }}>
        <div className="callout teal">
          <strong>Binding Empirical Winner Gate outcome:</strong>{" "}
          <strong>LightGBM@retrospective_zero</strong> (WIS{" "}
          <span className="tabular">{winnerSel.best_deployable_local_baseline.wis_h1_4.toFixed(2)}</span>) is deployed
          because <span className="inline-code">kulambo_tl@holdout_delay_0</span> (WIS{" "}
          <span className="tabular">{winnerSel.candidate.wis_h1_4.toFixed(2)}</span>) failed all 5 pre-registered gate
          criteria:
          <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
            {winnerSel.deployment_winner.failed_kulambo_tl_criteria.map((c) => (
              <li key={c} className="tabular">
                <span className="inline-code">{c}</span>
              </li>
            ))}
          </ul>
          <div style={{ marginTop: 6 }}>
            Paired circular block bootstrap (<span className="tabular">L=8, B=10,000</span>) vs LightGBM:{" "}
            <strong className="tabular">
              dWIS {lgbPair.circular_block_bootstrap_h1_4.mean_diff >= 0 ? "+" : ""}
              {lgbPair.circular_block_bootstrap_h1_4.mean_diff.toFixed(2)} [
              {lgbPair.circular_block_bootstrap_h1_4.ci95_low.toFixed(2)},{" "}
              {lgbPair.circular_block_bootstrap_h1_4.ci95_high.toFixed(2)}]
            </strong>
            . Still, Kulambo-TL reliably beat BiLSTM (
            <span className="tabular">
              {bilstmPair.circular_block_bootstrap_h1_4.mean_diff.toFixed(2)} [
              {bilstmPair.circular_block_bootstrap_h1_4.ci95_low.toFixed(2)},{" "}
              {bilstmPair.circular_block_bootstrap_h1_4.ci95_high.toFixed(2)}]
            </span>
            ) and SeasonalNaive52 (
            <span className="tabular">
              {naivePair.circular_block_bootstrap_h1_4.mean_diff.toFixed(2)} [
              {naivePair.circular_block_bootstrap_h1_4.ci95_low.toFixed(2)},{" "}
              {naivePair.circular_block_bootstrap_h1_4.ci95_high.toFixed(2)}]
            </span>
            ).
          </div>
        </div>

        <div className="callout amber">
          <strong>Chronos-2 contamination audit disclosure:</strong> {scorecard.chronos2_contamination_audit}
        </div>
      </div>

      <div className="card">
        <h2 className="card-title">Primary d = 0 holdout leaderboard (8 models, 11 entries)</h2>
        <p className="card-caption">
          Click any numeric column header to sort. All metrics computed on matched{" "}
          <span className="tabular">h = 1-4</span> (<span className="tabular">n = 416</span>) and{" "}
          <span className="tabular">h = 5-8</span> (<span className="tabular">n = 416</span>) target pairs.
        </p>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Entry (model@regime)</th>
                <th>Browser deployable</th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("wis_h1_4")}>
                    WIS(1-4) {sortKey === "wis_h1_4" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("wis_h5_8")}>
                    WIS(5-8) {sortKey === "wis_h5_8" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("cov80_h1_4")}>
                    Cov80 {sortKey === "cov80_h1_4" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("cov90_h1_4")}>
                    Cov90 {sortKey === "cov90_h1_4" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("mase_h1_4")}>
                    MASE {sortKey === "mase_h1_4" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
                <th className="num">PR-AUC (Std)</th>
                <th className="num">
                  <button type="button" className="sort-btn" onClick={() => handleSort("epi_fa_per_yr_std")}>
                    Epi FA/yr {sortKey === "epi_fa_per_yr_std" ? (sortAsc ? "▲" : "▼") : ""}
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => {
                const isWinner = row.entry_key === "lightgbm@retrospective_zero";
                const isChronos = row.model === "chronos2";
                const prAuc =
                  scorecard.results[row.model]?.[row.regime]?.outbreak_standard_5yr?.epidemic_h1_4_mean?.pr_auc;
                return (
                  <tr key={row.entry_key} className={isWinner ? "highlight-row" : undefined}>
                    <td>
                      <strong>{row.entry_key}</strong>
                      {isWinner && (
                        <span className="status-badge teal" style={{ marginLeft: 8, marginBottom: 0 }}>
                          Winner
                        </span>
                      )}
                      {isChronos && (
                        <span className="status-badge amber" style={{ marginLeft: 8, marginBottom: 0 }}>
                          Audit*
                        </span>
                      )}
                    </td>
                    <td>
                      {row.is_browser_deployable ? (
                        <span className="status-badge teal" style={{ marginBottom: 0 }}>
                          Yes
                        </span>
                      ) : (
                        <span className="status-badge" style={{ marginBottom: 0 }}>
                          No ({isChronos ? "server-side" : "heavy"})
                        </span>
                      )}
                    </td>
                    <td className="num">
                      <strong>{row.wis_h1_4.toFixed(2)}</strong>
                    </td>
                    <td className="num">{row.wis_h5_8.toFixed(2)}</td>
                    <td className="num">{(row.cov80_h1_4 * 100).toFixed(1)}%</td>
                    <td className="num">{(row.cov90_h1_4 * 100).toFixed(1)}%</td>
                    <td className="num">{row.mase_h1_4.toFixed(3)}</td>
                    <td className="num">{prAuc !== undefined ? prAuc.toFixed(3) : "-"}</td>
                    <td className="num">{row.epi_fa_per_yr_std.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card stack-gap">
        <div className="controls-bar" style={{ justifyContent: "space-between", marginBottom: 6 }}>
          <div>
            <h2 className="card-title">Reporting-delay sensitivity (d = 0, 1, 2 weeks)</h2>
            <p className="card-caption" style={{ marginBottom: 0 }}>
              Cutting LGU reporting lag from 2 weeks to 0 weeks saves{" "}
              <strong className="tabular">{lgbLagCost.toFixed(2)} WIS</strong> for LightGBM, exceeding any swap between
              local model families. Under 1-2 week lag, <strong>Ridge</strong> overtakes LightGBM (
              <span className="tabular">
                {ridgeD1.toFixed(2)} / {ridgeD2.toFixed(2)}
              </span>{" "}
              vs{" "}
              <span className="tabular">
                {lgbD1.toFixed(2)} / {lgbD2.toFixed(2)}
              </span>
              ).
            </p>
          </div>
          <label className="control-group" style={{ cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={showNaiveOnDelay}
              onChange={(e) => setShowNaiveOnDelay(e.target.checked)}
            />
            Include SeasonalNaive52 (63.7-64.4)
          </label>
        </div>

        <DelayChart series={delaySeries} />
      </div>
    </section>
  );
}
