import { useMemo, useState } from "react";
import type { Feb2025ReplayTrace, PidsrMode } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../FanChart.tsx";

interface ReplayTabProps {
  replay: Feb2025ReplayTrace;
}

const REPLAY_MODEL_LABELS: Record<string, string> = {
  lightgbm: "LightGBM (no_weather)",
  kulambo_tl: "Kulambo-TL (holdout_delay_0)",
  chronos2: "Chronos-2 (server-side)*",
  seasonal_naive: "SeasonalNaive52",
};

export function ReplayTab({ replay }: ReplayTabProps) {
  const [selectedModel, setSelectedModel] = useState<string>("kulambo_tl");
  const [horizon, setHorizon] = useState<number>(2);
  const [pidsrMode, setPidsrMode] = useState<PidsrMode>("std");

  // Default scrubber to 2025 W10 (post-peak overshoot showcase) if present.
  const defaultIdx = useMemo(() => {
    const idx = replay.weeks.findIndex((w) => w.target_yr === 2025 && w.target_wn === 10);
    return idx >= 0 ? idx : Math.floor(replay.weeks.length / 2);
  }, [replay.weeks]);
  const [scrubIdx, setScrubIdx] = useState<number>(defaultIdx);

  const eventMarkerIdx = useMemo(() => {
    const idx = replay.weeks.findIndex(
      (w) => w.target_period_start <= replay.reference_event_date && replay.reference_event_date <= w.target_period_end
    );
    return idx >= 0 ? idx : null;
  }, [replay]);

  const w10Summary = useMemo(() => {
    const w10 = replay.weeks.find((w) => w.target_yr === 2025 && w.target_wn === 10);
    if (!w10) return null;
    return {
      actual: w10.actual_dc_qc,
      lgbH2: w10.forecasts.lightgbm?.h2?.quantiles.q50,
      ktlH2: w10.forecasts.kulambo_tl?.h2?.quantiles.q50,
    };
  }, [replay.weeks]);

  const hKey = `h${horizon}`;
  const chartPoints: FanChartPoint[] = useMemo(() => {
    return replay.weeks.map((w) => {
      const cell = w.forecasts[selectedModel]?.[hKey];
      const pidsr = pidsrMode === "std" ? w.pidsr_standard_5yr : w.pidsr_covid_excl_2020_2021;
      return {
        label: `${String(w.target_yr).slice(2)} W${String(w.target_wn).padStart(2, "0")}`,
        sublabel: `${w.target_period_start} to ${w.target_period_end}`,
        q05: cell?.quantiles.q05 ?? 0,
        q10: cell?.quantiles.q10 ?? 0,
        q50: cell?.quantiles.q50 ?? 0,
        q90: cell?.quantiles.q90 ?? 0,
        q95: cell?.quantiles.q95 ?? 0,
        actual: w.actual_dc_qc,
        alertThreshold: pidsr.alert_threshold,
        epidemicThreshold: pidsr.epidemic_threshold,
      };
    });
  }, [replay.weeks, selectedModel, hKey, pidsrMode]);

  const activeWeek = replay.weeks[scrubIdx] ?? replay.weeks[0];
  const activePidsr = pidsrMode === "std" ? activeWeek.pidsr_standard_5yr : activeWeek.pidsr_covid_excl_2020_2021;

  return (
    <section aria-labelledby="replay-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge amber">HISTORICAL REPLAY</span>
          <h1 id="replay-heading" className="page-title">
            February 2025 outbreak replay (2024 W44 to 2025 W20)
          </h1>
          <p className="page-subtitle">
            29-week retrospective trace covering the peak of <span className="tabular">622</span> weekly cases in{" "}
            <span className="tabular">2025 W08</span>. Reference marker{" "}
            <span className="tabular">{replay.reference_event_date}</span> is display-only context (
            <span className="inline-code">uses_policy_or_event_features: {String(replay.uses_policy_or_event_features)}</span>
            ).
          </p>
        </div>
      </div>

      {w10Summary && (
        <div className="callout amber" style={{ marginBottom: 16 }}>
          <strong>Post-peak log-RevIN overshoot (why dev flipped on holdout):</strong> At{" "}
          <span className="tabular">2025 W10</span> (two weeks after the <span className="tabular">2025 W08</span>{" "}
          <span className="tabular">622</span>-case spike), actual <span className="inline-code">DC_QC</span> dropped to{" "}
          <strong className="tabular">{w10Summary.actual.toFixed(0)}</strong>.{" "}
          <strong>LightGBM h=2</strong> predicted{" "}
          <strong className="tabular">{w10Summary.lgbH2?.toFixed(1) ?? "348.4"}</strong>, whereas{" "}
          <strong>Kulambo-TL h=2</strong> overshot to{" "}
          <strong className="tabular">{w10Summary.ktlH2?.toFixed(1) ?? "616.3"}</strong> as log-RevIN scaled post-peak
          offsets multiplicatively.
        </div>
      )}

      <div className="card">
        <div className="controls-bar" style={{ justifyContent: "space-between" }}>
          <div className="control-group">
            <label htmlFor="replay-model-select">Overlay model:</label>
            <select
              id="replay-model-select"
              className="select-input"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {replay.models_included.map((m) => (
                <option key={m} value={m}>
                  {REPLAY_MODEL_LABELS[m] ?? m}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" role="group" aria-label="Forecast horizon">
            <span>Horizon:</span>
            <div className="segmented">
              {replay.horizons.map((h) => (
                <button
                  key={h}
                  type="button"
                  className={`pill-btn tabular ${horizon === h ? "active" : ""}`}
                  onClick={() => setHorizon(h)}
                >
                  h={h}
                </button>
              ))}
            </div>
          </div>

          <div className="control-group" role="group" aria-label="PIDSR threshold window">
            <span>PIDSR:</span>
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

        <FanChart
          points={chartPoints}
          ariaLabel={`February 2025 outbreak replay fan chart for ${selectedModel} at horizon h=${horizon}`}
          medianLabel={`${REPLAY_MODEL_LABELS[selectedModel] ?? selectedModel} h=${horizon} q50`}
          showActual
          highlightIndex={scrubIdx}
          eventMarkerIndex={eventMarkerIdx}
          eventMarkerLabel="2025-02-15 (context only)"
          onSelectIndex={(idx) => setScrubIdx(idx)}
        />

        <div className="slider-field" style={{ marginTop: 14, marginBottom: 4 }}>
          <div className="slider-header">
            <label htmlFor="week-scrubber" className="slider-label">
              Week scrubber: {activeWeek.target_yr} W{String(activeWeek.target_wn).padStart(2, "0")} (
              {activeWeek.target_period_start} to {activeWeek.target_period_end})
            </label>
            <span className="slider-val">Actual: {activeWeek.actual_dc_qc.toFixed(0)} cases</span>
          </div>
          <input
            id="week-scrubber"
            type="range"
            className="range-input"
            min={0}
            max={replay.weeks.length - 1}
            value={scrubIdx}
            onChange={(e) => setScrubIdx(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="card stack-gap">
        <h2 className="card-title">
          Cross-model comparison at {activeWeek.target_yr} W{String(activeWeek.target_wn).padStart(2, "0")} (h ={" "}
          {horizon})
        </h2>
        <p className="card-caption">
          Actual <span className="inline-code">DC_QC</span>:{" "}
          <strong className="tabular">{activeWeek.actual_dc_qc.toFixed(0)}</strong> · Alert threshold:{" "}
          <span className="tabular">{activePidsr.alert_threshold.toFixed(1)}</span> · Epidemic threshold:{" "}
          <span className="tabular">{activePidsr.epidemic_threshold.toFixed(1)}</span>. Note: replay JSON logs LightGBM
          under <span className="inline-code">no_weather</span>; the holdout leaderboard winner is{" "}
          <span className="inline-code">lightgbm@retrospective_zero</span>.
        </p>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Replay regime</th>
                <th>Origin week</th>
                <th className="num">q05</th>
                <th className="num">q50</th>
                <th className="num">q95</th>
                <th className="num">Error (q50 - act)</th>
                <th className="num">P(&gt; Epidemic)</th>
              </tr>
            </thead>
            <tbody>
              {replay.models_included.map((m) => {
                const cell = activeWeek.forecasts[m]?.[hKey];
                if (!cell) return null;
                const err = cell.quantiles.q50 - activeWeek.actual_dc_qc;
                const pEpi =
                  pidsrMode === "std" ? cell.prob_exceed_epidemic_std : cell.prob_exceed_epidemic_covid_excl;
                return (
                  <tr key={m} className={m === selectedModel ? "highlight-row" : undefined}>
                    <td>
                      <strong>{REPLAY_MODEL_LABELS[m] ?? m}</strong>
                    </td>
                    <td>{replay.model_regimes[m]}</td>
                    <td>
                      {cell.origin_yr} W{String(cell.origin_wn).padStart(2, "0")}
                    </td>
                    <td className="num">{cell.quantiles.q05.toFixed(1)}</td>
                    <td className="num">
                      <strong>{cell.quantiles.q50.toFixed(1)}</strong>
                    </td>
                    <td className="num">{cell.quantiles.q95.toFixed(1)}</td>
                    <td className="num">
                      {err >= 0 ? "+" : ""}
                      {err.toFixed(1)}
                    </td>
                    <td className="num">{(pEpi * 100).toFixed(1)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p style={{ margin: "10px 0 0", fontSize: "var(--text-sm)", color: "var(--ink-muted)" }}>
          *Chronos-2 is a ~120M server-side foundation model; unverified pre-training exposure relative to 2024-2025
          surveillance data must be disclosed alongside every comparison.
        </p>
      </div>
    </section>
  );
}
