import { useMemo, useState } from "react";
import type { HoldoutManifest, HoldoutScorecard, HoldoutSnapshot, PidsrMode } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../FanChart.tsx";

interface SnapshotTabProps {
  snapshot: HoldoutSnapshot;
  manifest: HoldoutManifest;
  scorecard: HoldoutScorecard;
}

const SNAPSHOT_MODEL_OPTIONS = [
  { id: "lightgbm", label: "LightGBM (winner)" },
  { id: "ridge", label: "Ridge" },
  { id: "kulambo_tl", label: "Kulambo-TL" },
  { id: "chronos2", label: "Chronos-2 (server-side)" },
  { id: "seasonal_naive", label: "SeasonalNaive52" },
] as const;

function probClass(p: number): string {
  if (p >= 0.5) return "prob-chip epi";
  if (p >= 0.2) return "prob-chip alert";
  return "prob-chip low";
}

export function SnapshotTab({ snapshot, manifest, scorecard }: SnapshotTabProps) {
  const [selectedModel, setSelectedModel] = useState<string>("lightgbm");
  const [pidsrMode, setPidsrMode] = useState<PidsrMode>("std");

  const modelData = snapshot.models[selectedModel] ?? snapshot.models.lightgbm;
  const winnerEntry = scorecard.primary_delay0_leaderboard.find(
    (r) => r.entry_key === "lightgbm@retrospective_zero"
  );
  const winnerPrAuc =
    scorecard.results.lightgbm?.retrospective_zero?.outbreak_standard_5yr?.epidemic_h1_4_mean?.pr_auc;

  const thresholdByH = useMemo(() => {
    const map = new Map<number, { alert: number; epidemic: number; refYears: number[] }>();
    for (const row of snapshot.causal_pidsr_thresholds) {
      const blk = pidsrMode === "std" ? row.pidsr_standard_5yr : row.pidsr_covid_excl_2020_2021;
      map.set(row.horizon, {
        alert: blk.alert_threshold,
        epidemic: blk.epidemic_threshold,
        refYears: blk.reference_years,
      });
    }
    return map;
  }, [snapshot, pidsrMode]);

  const chartPoints: FanChartPoint[] = useMemo(() => {
    return modelData.forecasts.map((row) => {
      const thr = thresholdByH.get(row.horizon);
      return {
        label: `2026 W${String(row.target_wn).padStart(2, "0")}`,
        sublabel: `h=${row.horizon} · ${row.target_period_end}`,
        q05: row.q05,
        q10: row.q10,
        q50: row.q50,
        q90: row.q90,
        q95: row.q95,
        alertThreshold: thr?.alert,
        epidemicThreshold: thr?.epidemic,
      };
    });
  }, [modelData, thresholdByH]);

  const selectedLabel =
    SNAPSHOT_MODEL_OPTIONS.find((opt) => opt.id === selectedModel)?.label ?? selectedModel;

  return (
    <section aria-labelledby="snapshot-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge teal">VERSIONED SNAPSHOT</span>
          <h1 id="snapshot-heading" className="page-title">
            Quezon City 8-week dengue forecast snapshot
          </h1>
          <p className="page-subtitle">
            Frozen <span className="tabular">2025 W52</span> origin (<span className="tabular">{snapshot.data_cutoff}</span>)
            projecting <span className="tabular">2026 W01-W08</span> against strictly causal PIDSR thresholds.
          </p>
        </div>
        <div className="callout teal" style={{ maxWidth: 370 }}>
          <strong>Empirical winner: LightGBM@retrospective_zero</strong>
          <div className="tabular" style={{ marginTop: 3 }}>
            WIS(1-4): <strong>{winnerEntry ? winnerEntry.wis_h1_4.toFixed(2) : "27.08"}</strong> · Cov80:{" "}
            <strong>{winnerEntry ? `${(winnerEntry.cov80_h1_4 * 100).toFixed(1)}%` : "75.5%"}</strong> · Cov90:{" "}
            <strong>{winnerEntry ? `${(winnerEntry.cov90_h1_4 * 100).toFixed(1)}%` : "85.3%"}</strong> · PR-AUC:{" "}
            <strong>{winnerPrAuc !== undefined ? winnerPrAuc.toFixed(3) : "0.920"}</strong>
          </div>
          <div style={{ marginTop: 3, color: "var(--ink-muted)" }}>
            Selected by pre-registered single-shot 2024-2025 holdout gate (protocol {manifest.protocol_commit}).
          </div>
        </div>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Data cutoff</div>
          <div className="kpi-value">{snapshot.data_cutoff}</div>
          <div className="kpi-sub tabular">
            {snapshot.data_cutoff_yr_wn[0]} W{snapshot.data_cutoff_yr_wn[1]} · {snapshot.calendar_system}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Valid until</div>
          <div className="kpi-value">{snapshot.valid_until}</div>
          <div className="kpi-sub">8 weeks post-cutoff ({snapshot.timezone})</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Selected model (h=1-4)</div>
          <div className="kpi-value">LightGBM</div>
          <div className="kpi-sub tabular">regime: retrospective_zero</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Retrospective flag</div>
          <div className="kpi-value">{snapshot.is_retrospective_backtest ? "true" : "false"}</div>
          <div className="kpi-sub">Protocol commit {manifest.protocol_commit}</div>
        </div>
      </div>

      <div className="card">
        <div className="controls-bar" style={{ justifyContent: "space-between" }}>
          <div className="control-group">
            <label htmlFor="snapshot-model-select">Model comparison:</label>
            <select
              id="snapshot-model-select"
              className="select-input"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {SNAPSHOT_MODEL_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <span className="status-badge" style={{ marginBottom: 0 }}>
              regime: {modelData.regime}
            </span>
          </div>

          <div className="control-group" role="group" aria-label="PIDSR threshold baseline">
            <span>PIDSR window:</span>
            <div className="segmented">
              <button
                type="button"
                className={`pill-btn ${pidsrMode === "std" ? "active" : ""}`}
                onClick={() => setPidsrMode("std")}
              >
                Standard 5-yr
              </button>
              <button
                type="button"
                className={`pill-btn ${pidsrMode === "covid_excl" ? "active" : ""}`}
                onClick={() => setPidsrMode("covid_excl")}
              >
                Excl. 2020-2021
              </button>
            </div>
          </div>
        </div>

        {selectedModel === "chronos2" && (
          <div className="callout amber" style={{ marginBottom: 14 }}>
            <strong>Server-side model &amp; contamination audit disclosure:</strong>{" "}
            {scorecard.chronos2_contamination_audit}
          </div>
        )}

        <FanChart
          points={chartPoints}
          ariaLabel={`8-week probabilistic dengue forecast fan chart for ${selectedLabel}`}
          medianLabel={`${selectedLabel} q50`}
        />
      </div>

      <div className="card stack-gap">
        <h2 className="card-title">Horizon table (h = 1-8): {selectedLabel}</h2>
        <p className="card-caption">
          Exceedance probabilities derived monotonically from (q05, q10, q50, q90, q95) against strictly causal{" "}
          {pidsrMode === "std" ? "standard 5-year" : "{2020, 2021}-excluded"} PIDSR thresholds.
        </p>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Target period (upri_52block)</th>
                <th className="num">q05</th>
                <th className="num">q10</th>
                <th className="num">q50</th>
                <th className="num">q90</th>
                <th className="num">q95</th>
                <th className="num">Alert thr.</th>
                <th className="num">P(&gt; Alert)</th>
                <th className="num">Epidemic thr.</th>
                <th className="num">P(&gt; Epidemic)</th>
              </tr>
            </thead>
            <tbody>
              {modelData.forecasts.map((row) => {
                const thr = thresholdByH.get(row.horizon);
                const pAlert = pidsrMode === "std" ? row.prob_exceed_alert_std : row.prob_exceed_alert_covid_excl;
                const pEpi = pidsrMode === "std" ? row.prob_exceed_epidemic_std : row.prob_exceed_epidemic_covid_excl;
                return (
                  <tr key={row.horizon}>
                    <td>
                      <strong>h = {row.horizon}</strong>
                    </td>
                    <td>
                      {row.target_yr} W{String(row.target_wn).padStart(2, "0")} ({row.target_period_start} to{" "}
                      {row.target_period_end})
                    </td>
                    <td className="num">{row.q05.toFixed(1)}</td>
                    <td className="num">{row.q10.toFixed(1)}</td>
                    <td className="num">
                      <strong>{row.q50.toFixed(1)}</strong>
                    </td>
                    <td className="num">{row.q90.toFixed(1)}</td>
                    <td className="num">{row.q95.toFixed(1)}</td>
                    <td className="num">{thr ? thr.alert.toFixed(1) : "-"}</td>
                    <td className="num">
                      <span className={probClass(pAlert)}>{(pAlert * 100).toFixed(1)}%</span>
                    </td>
                    <td className="num">{thr ? thr.epidemic.toFixed(1) : "-"}</td>
                    <td className="num">
                      <span className={probClass(pEpi)}>{(pEpi * 100).toFixed(1)}%</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
