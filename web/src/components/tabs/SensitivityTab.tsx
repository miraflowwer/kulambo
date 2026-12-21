import { useMemo, useState } from "react";
import {
  buildCausalFeaturesFromTail,
  exceedanceProbFromQuantiles,
  predictBundleQuantiles,
  runGoldenParityCheck,
} from "../../engine/lightgbmEngine.ts";
import type { LightGbmWinnerBundle, PidsrMode } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../FanChart.tsx";

interface SensitivityTabProps {
  bundle: LightGbmWinnerBundle | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

interface LabState {
  casePct: number; // -40 to +80
  rainPct: number; // -50 to +100
  tempDeltaC: number; // -2.0 to +3.0
  rhDeltaPct: number; // -15 to +15
}

const DEFAULT_LAB: LabState = {
  casePct: 0,
  rainPct: 0,
  tempDeltaC: 0,
  rhDeltaPct: 0,
};

export function SensitivityTab({ bundle, loading, error, onRetry }: SensitivityTabProps) {
  const [lab, setLab] = useState<LabState>(DEFAULT_LAB);
  const [pidsrMode, setPidsrMode] = useState<PidsrMode>("std");

  const parityReport = useMemo(() => {
    if (!bundle) return null;
    return runGoldenParityCheck(bundle, 1e-4);
  }, [bundle]);

  const baselineRun = useMemo(() => {
    if (!bundle) return null;
    const feats = buildCausalFeaturesFromTail(
      bundle.baseline_seed_tail,
      {},
      {
        caseLags: bundle.case_lags,
        weatherLags: bundle.weather_lags,
        weatherColumns: bundle.weather_columns,
      }
    );
    return predictBundleQuantiles(bundle, feats);
  }, [bundle]);

  const perturbedRun = useMemo(() => {
    if (!bundle) return null;
    const feats = buildCausalFeaturesFromTail(
      bundle.baseline_seed_tail,
      {
        caseMultiplier: 1 + lab.casePct / 100,
        rainMultiplier: 1 + lab.rainPct / 100,
        tempDeltaC: lab.tempDeltaC,
        rhDeltaPct: lab.rhDeltaPct,
      },
      {
        caseLags: bundle.case_lags,
        weatherLags: bundle.weather_lags,
        weatherColumns: bundle.weather_columns,
      }
    );
    return predictBundleQuantiles(bundle, feats);
  }, [bundle, lab]);

  if (loading) {
    return (
      <section aria-labelledby="lab-heading">
        <span className="status-badge amber">OBSERVATIONAL SENSITIVITY LAB · NOT CAUSAL</span>
        <h1 id="lab-heading" className="page-title">
          In-browser LightGBM sensitivity lab
        </h1>
        <div className="card">
          <p style={{ margin: 0, color: "var(--ink-muted)" }}>
            Lazy-loading pure-JSON LightGBM winner bundle (4,000 trees, ~0.72 MB gzipped)...
          </p>
        </div>
      </section>
    );
  }

  if (error || !bundle || !baselineRun || !perturbedRun || !parityReport) {
    return (
      <section aria-labelledby="lab-heading">
        <span className="status-badge crimson">OBSERVATIONAL SENSITIVITY LAB · NOT CAUSAL</span>
        <h1 id="lab-heading" className="page-title">
          In-browser LightGBM sensitivity lab
        </h1>
        <div className="callout crimson">
          <strong>Unable to load model bundle:</strong> {error ?? "Unknown error."}
          <div style={{ marginTop: 10 }}>
            <button type="button" className="action-btn" onClick={onRetry}>
              Retry load
            </button>
          </div>
        </div>
      </section>
    );
  }

  const thresholdMap = new Map(
    bundle.causal_pidsr_thresholds.map((t) => [
      t.horizon,
      pidsrMode === "std" ? t.pidsr_standard_5yr : t.pidsr_covid_excl_2020_2021,
    ])
  );

  const chartPoints: FanChartPoint[] = bundle.horizons.map((h) => {
    const hKey = String(h);
    const pq = perturbedRun.predictionsByHorizon[hKey];
    const bq = baselineRun.predictionsByHorizon[hKey];
    const thrMeta = bundle.causal_pidsr_thresholds.find((t) => t.horizon === h);
    const thr = thresholdMap.get(h);
    return {
      label: thrMeta ? `2026 W${String(thrMeta.target_wn).padStart(2, "0")}` : `h=${h}`,
      sublabel: `h=${h}`,
      q05: pq[0],
      q10: pq[1],
      q50: pq[2],
      q90: pq[3],
      q95: pq[4],
      baselineQ50: bq[2],
      alertThreshold: thr?.alert_threshold,
      epidemicThreshold: thr?.epidemic_threshold,
    };
  });

  return (
    <section aria-labelledby="lab-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge amber">OBSERVATIONAL SENSITIVITY LAB · NOT CAUSAL</span>
          <h1 id="lab-heading" className="page-title">
            In-browser LightGBM covariate sensitivity lab
          </h1>
          <p className="page-subtitle">
            Runs the exact pure-TypeScript <span className="inline-code">LightGBM@retrospective_zero</span> tree engine
            locally in your browser on the <span className="tabular">2025 W45-W52</span> seed tail (no backend, no API
            calls).
          </p>
        </div>
      </div>

      <div className="callout crimson" style={{ marginBottom: 16 }}>
        <strong>Observational sensitivity only (NOT causal effects):</strong> Perturbing recent case counts, rainfall,
        temperature, or humidity measures how a non-causal regression tree ensemble responds to shifted input
        covariates. Do <strong>not</strong> interpret these deltas as fogging, cleanup, vaccination, or policy
        intervention effects.
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Golden parity self-check</div>
          <div className="kpi-value" style={{ color: parityReport.passed ? "var(--teal)" : "var(--epi-ink)" }}>
            {parityReport.passed ? "PASS" : "FAIL"}
          </div>
          <div className="kpi-sub tabular">
            max_abs_diff: {parityReport.maxAbsDiff.toExponential(2)} (&lt; 1e-4, {parityReport.totalChecks} checks)
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Client inference latency</div>
          <div className="kpi-value tabular">{perturbedRun.latencyMs.toFixed(2)} ms</div>
          <div className="kpi-sub tabular">All 8 horizons x 5 quantiles in browser</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Model trees evaluated</div>
          <div className="kpi-value tabular">4,000</div>
          <div className="kpi-sub tabular">{bundle.feature_columns.length} features (Pressure/SH imputed)</div>
        </div>
      </div>

      <div className="lab-grid">
        <div className="card lab-controls">
          <h2 className="card-title">Perturb 2025 W45-W52 seed tail</h2>
          <p className="card-caption">
            <span className="inline-code">Pressure_ERA5-Land</span> and{" "}
            <span className="inline-code">SH_ERA5-Land</span> are null in WN 40-52 and remain imputed from training fold
            medians per horizon.
          </p>

          <div className="slider-field">
            <div className="slider-header">
              <label htmlFor="slider-cases" className="slider-label">
                Recent case trajectory
              </label>
              <span className="slider-val">
                {lab.casePct >= 0 ? "+" : ""}
                {lab.casePct}%
              </span>
            </div>
            <input
              id="slider-cases"
              type="range"
              className="range-input"
              min={-40}
              max={80}
              step={5}
              value={lab.casePct}
              onChange={(e) => setLab((prev) => ({ ...prev, casePct: Number(e.target.value) }))}
            />
          </div>

          <div className="slider-field">
            <div className="slider-header">
              <label htmlFor="slider-rain" className="slider-label">
                Rainfall (RF_NASA)
              </label>
              <span className="slider-val">
                {lab.rainPct >= 0 ? "+" : ""}
                {lab.rainPct}%
              </span>
            </div>
            <input
              id="slider-rain"
              type="range"
              className="range-input"
              min={-50}
              max={100}
              step={5}
              value={lab.rainPct}
              onChange={(e) => setLab((prev) => ({ ...prev, rainPct: Number(e.target.value) }))}
            />
          </div>

          <div className="slider-field">
            <div className="slider-header">
              <label htmlFor="slider-temp" className="slider-label">
                Temperature (Temp / Max / Min)
              </label>
              <span className="slider-val">
                {lab.tempDeltaC >= 0 ? "+" : ""}
                {lab.tempDeltaC.toFixed(1)} °C
              </span>
            </div>
            <input
              id="slider-temp"
              type="range"
              className="range-input"
              min={-2}
              max={3}
              step={0.5}
              value={lab.tempDeltaC}
              onChange={(e) => setLab((prev) => ({ ...prev, tempDeltaC: Number(e.target.value) }))}
            />
          </div>

          <div className="slider-field">
            <div className="slider-header">
              <label htmlFor="slider-rh" className="slider-label">
                Relative humidity (RH)
              </label>
              <span className="slider-val">
                {lab.rhDeltaPct >= 0 ? "+" : ""}
                {lab.rhDeltaPct}%
              </span>
            </div>
            <input
              id="slider-rh"
              type="range"
              className="range-input"
              min={-15}
              max={15}
              step={1}
              value={lab.rhDeltaPct}
              onChange={(e) => setLab((prev) => ({ ...prev, rhDeltaPct: Number(e.target.value) }))}
            />
          </div>

          <div style={{ fontSize: "var(--text-sm)", fontWeight: 600, marginTop: 14 }}>Presets</div>
          <div className="preset-row">
            <button type="button" className="action-btn" onClick={() => setLab(DEFAULT_LAB)}>
              Baseline 2025 W52
            </button>
            <button
              type="button"
              className="action-btn"
              onClick={() => setLab({ casePct: 30, rainPct: 0, tempDeltaC: 0, rhDeltaPct: 0 })}
            >
              +30% Surge
            </button>
            <button
              type="button"
              className="action-btn"
              onClick={() => setLab({ casePct: 0, rainPct: 50, tempDeltaC: 0, rhDeltaPct: 0 })}
            >
              Heavy Monsoon +50% Rain
            </button>
            <button
              type="button"
              className="action-btn"
              onClick={() => setLab({ casePct: 0, rainPct: 0, tempDeltaC: 1.5, rhDeltaPct: 0 })}
            >
              Warm Spell +1.5°C
            </button>
            <button type="button" className="action-btn" onClick={() => setLab(DEFAULT_LAB)}>
              Reset
            </button>
          </div>
        </div>

        <div className="lab-main">
          <div className="card">
            <div className="controls-bar" style={{ justifyContent: "space-between" }}>
              <div>
                <h2 className="card-title" style={{ marginBottom: 0 }}>
                  Baseline vs. perturbed 8-week fan
                </h2>
              </div>
              <div className="segmented" role="group" aria-label="PIDSR threshold window">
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

            <FanChart
              points={chartPoints}
              ariaLabel="Baseline versus perturbed LightGBM 8-week dengue forecast fan chart"
              showBaselineQ50
              baselineLabel="Baseline q50"
              medianLabel="Perturbed q50"
            />
          </div>

          <div className="card stack-gap">
            <h2 className="card-title">Delta table (h = 1-8)</h2>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Horizon</th>
                    <th className="num">Baseline q50</th>
                    <th className="num">Perturbed q50</th>
                    <th className="num">Delta q50</th>
                    <th className="num">Perturbed 90% PI</th>
                    <th className="num">P(&gt; Alert)</th>
                    <th className="num">P(&gt; Epidemic)</th>
                  </tr>
                </thead>
                <tbody>
                  {bundle.horizons.map((h) => {
                    const hKey = String(h);
                    const bq = baselineRun.predictionsByHorizon[hKey];
                    const pq = perturbedRun.predictionsByHorizon[hKey];
                    const delta = pq[2] - bq[2];
                    const thr = thresholdMap.get(h);
                    const pAlert = thr ? exceedanceProbFromQuantiles(pq, thr.alert_threshold) : 0;
                    const pEpi = thr ? exceedanceProbFromQuantiles(pq, thr.epidemic_threshold) : 0;
                    return (
                      <tr key={h}>
                        <td>
                          <strong>h = {h}</strong>
                        </td>
                        <td className="num">{bq[2].toFixed(1)}</td>
                        <td className="num">
                          <strong>{pq[2].toFixed(1)}</strong>
                        </td>
                        <td className="num" style={{ color: Math.abs(delta) < 0.05 ? "var(--ink-muted)" : delta > 0 ? "var(--alert-ink)" : "var(--teal)" }}>
                          {delta >= 0 ? "+" : ""}
                          {delta.toFixed(1)}
                        </td>
                        <td className="num">
                          {pq[0].toFixed(1)}-{pq[4].toFixed(1)}
                        </td>
                        <td className="num">{(pAlert * 100).toFixed(1)}%</td>
                        <td className="num">{(pEpi * 100).toFixed(1)}%</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
