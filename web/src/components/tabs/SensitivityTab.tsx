import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { detectDeviceCapability } from "../../engine/deviceCapability.ts";
import {
  type KulamboOnnxHandle,
  loadKulamboOnnxSession,
  runKulamboGoldenParityCheck,
  runKulamboOnnxInference,
} from "../../engine/kulamboOnnxEngine.ts";
import {
  buildCausalFeaturesFromTail,
  exceedanceProbFromQuantiles,
  type GoldenParityReport,
  predictBundleQuantiles,
  runGoldenParityCheck,
} from "../../engine/lightgbmEngine.ts";
import { predictRidgeBundle, runRidgeGoldenParityCheck } from "../../engine/ridgeEngine.ts";
import type {
  ForecasterTier,
  KulamboOnnxMeta,
  LightGbmWinnerBundle,
  PidsrMode,
  Quantile5,
  RidgeLiteBundle,
  SnapshotPidsrHorizon,
} from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../FanChart.tsx";

interface SensitivityTabProps {
  lgbmBundle: LightGbmWinnerBundle | null;
  lgbmLoading: boolean;
  lgbmError: string | null;
  onLoadLgbm: () => void;
}

interface LabState {
  casePct: number;
  rainPct: number;
  tempDeltaC: number;
  rhDeltaPct: number;
}

const DEFAULT_LAB: LabState = { casePct: 0, rainPct: 0, tempDeltaC: 0, rhDeltaPct: 0 };

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return (await res.json()) as T;
}

export function SensitivityTab({ lgbmBundle, lgbmLoading, lgbmError, onLoadLgbm }: SensitivityTabProps) {
  const capability = useMemo(() => detectDeviceCapability(), []);
  const [tier, setTier] = useState<ForecasterTier>(() =>
    capability.recommendedTier === "ridge" ? "ridge" : "lightgbm"
  );
  const [lab, setLab] = useState<LabState>(DEFAULT_LAB);
  const [pidsrMode, setPidsrMode] = useState<PidsrMode>("std");

  // Lazy-loaded Ridge Lite state
  const [ridgeBundle, setRidgeBundle] = useState<RidgeLiteBundle | null>(null);
  const [ridgeLoading, setRidgeLoading] = useState(false);
  const [ridgeError, setRidgeError] = useState<string | null>(null);
  const ridgeTriedRef = useRef(false);

  // Strictly opt-in lazy-loaded Kulambo-TL ONNX WASM state
  const [onnxHandle, setOnnxHandle] = useState<KulamboOnnxHandle | null>(null);
  const [onnxLoading, setOnnxLoading] = useState(false);
  const [onnxError, setOnnxError] = useState<string | null>(null);
  const [onnxParity, setOnnxParity] = useState<GoldenParityReport | null>(null);
  const [onnxBaseline, setOnnxBaseline] = useState<{ predictionsByHorizon: Record<string, Quantile5>; latencyMs: number } | null>(null);
  const [onnxPerturbed, setOnnxPerturbed] = useState<{ predictionsByHorizon: Record<string, Quantile5>; latencyMs: number } | null>(null);
  const onnxTriedRef = useRef(false);

  const loadRidge = useCallback(() => {
    setRidgeLoading(true);
    setRidgeError(null);
    fetchJson<RidgeLiteBundle>(`${import.meta.env.BASE_URL}data/ridge_lite_bundle.json`)
      .then((loaded) => setRidgeBundle(loaded))
      .catch((err) => setRidgeError(err instanceof Error ? err.message : String(err)))
      .finally(() => setRidgeLoading(false));
  }, []);

  const loadOnnx = useCallback(async () => {
    setOnnxLoading(true);
    setOnnxError(null);
    try {
      const meta = await fetchJson<KulamboOnnxMeta>(`${import.meta.env.BASE_URL}data/kulambo_tl_onnx_meta.json`);
      const handle = await loadKulamboOnnxSession(meta, import.meta.env.BASE_URL);
      const parity = await runKulamboGoldenParityCheck(handle, 1e-2);
      const baseRes = await runKulamboOnnxInference(handle, 1.0);
      setOnnxHandle(handle);
      setOnnxParity(parity);
      setOnnxBaseline(baseRes);
      setOnnxPerturbed(baseRes);
    } catch (err) {
      setOnnxError(err instanceof Error ? err.message : String(err));
    } finally {
      setOnnxLoading(false);
    }
  }, []);

  useEffect(() => {
    if (tier === "lightgbm" && !lgbmBundle && !lgbmLoading && !lgbmError) {
      onLoadLgbm();
    }
    if (tier === "ridge" && !ridgeTriedRef.current) {
      ridgeTriedRef.current = true;
      loadRidge();
    }
    if (tier === "kulambo_tl" && !onnxTriedRef.current) {
      onnxTriedRef.current = true;
      void loadOnnx();
    }
  }, [tier, lgbmBundle, lgbmLoading, lgbmError, onLoadLgbm, loadRidge, loadOnnx]);

  // Run ONNX inference asynchronously when casePct changes.
  useEffect(() => {
    if (tier !== "kulambo_tl" || !onnxHandle) return;
    let cancelled = false;
    runKulamboOnnxInference(onnxHandle, 1 + lab.casePct / 100)
      .then((res) => {
        if (!cancelled) setOnnxPerturbed(res);
      })
      .catch((err) => {
        if (!cancelled) setOnnxError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [tier, onnxHandle, lab.casePct]);

  // Compute LightGBM outputs synchronously when active.
  const lgbmParity = useMemo(() => (lgbmBundle ? runGoldenParityCheck(lgbmBundle, 1e-4) : null), [lgbmBundle]);
  const lgbmBase = useMemo(() => {
    if (!lgbmBundle) return null;
    const feats = buildCausalFeaturesFromTail(lgbmBundle.baseline_seed_tail, {}, {
      caseLags: lgbmBundle.case_lags,
      weatherLags: lgbmBundle.weather_lags,
      weatherColumns: lgbmBundle.weather_columns,
    });
    return predictBundleQuantiles(lgbmBundle, feats);
  }, [lgbmBundle]);
  const lgbmPert = useMemo(() => {
    if (!lgbmBundle) return null;
    const feats = buildCausalFeaturesFromTail(
      lgbmBundle.baseline_seed_tail,
      {
        caseMultiplier: 1 + lab.casePct / 100,
        rainMultiplier: 1 + lab.rainPct / 100,
        tempDeltaC: lab.tempDeltaC,
        rhDeltaPct: lab.rhDeltaPct,
      },
      {
        caseLags: lgbmBundle.case_lags,
        weatherLags: lgbmBundle.weather_lags,
        weatherColumns: lgbmBundle.weather_columns,
      }
    );
    return predictBundleQuantiles(lgbmBundle, feats);
  }, [lgbmBundle, lab]);

  // Compute Ridge outputs synchronously when active.
  const ridgeParity = useMemo(() => (ridgeBundle ? runRidgeGoldenParityCheck(ridgeBundle, 1e-4) : null), [ridgeBundle]);
  const ridgeBase = useMemo(() => {
    if (!ridgeBundle) return null;
    const feats = buildCausalFeaturesFromTail(ridgeBundle.baseline_seed_tail, {}, {
      caseLags: ridgeBundle.case_lags,
      weatherLags: ridgeBundle.weather_lags,
      weatherColumns: ridgeBundle.weather_columns,
    });
    return predictRidgeBundle(ridgeBundle, feats);
  }, [ridgeBundle]);
  const ridgePert = useMemo(() => {
    if (!ridgeBundle) return null;
    const feats = buildCausalFeaturesFromTail(
      ridgeBundle.baseline_seed_tail,
      {
        caseMultiplier: 1 + lab.casePct / 100,
        rainMultiplier: 1 + lab.rainPct / 100,
        tempDeltaC: lab.tempDeltaC,
        rhDeltaPct: lab.rhDeltaPct,
      },
      {
        caseLags: ridgeBundle.case_lags,
        weatherLags: ridgeBundle.weather_lags,
        weatherColumns: ridgeBundle.weather_columns,
      }
    );
    return predictRidgeBundle(ridgeBundle, feats);
  }, [ridgeBundle, lab]);

  // Unified active view model
  let activeLoading = false;
  let activeError: string | null = null;
  let activeParity: GoldenParityReport | null = null;
  let activeBase: { predictionsByHorizon: Record<string, Quantile5>; latencyMs: number } | null = null;
  let activePert: { predictionsByHorizon: Record<string, Quantile5>; latencyMs: number } | null = null;
  let activeHorizons: number[] = [];
  let activeThresholds: SnapshotPidsrHorizon[] = [];
  let activeEngineMeta = "";
  let retryFn: () => void = onLoadLgbm;

  if (tier === "lightgbm") {
    activeLoading = lgbmLoading;
    activeError = lgbmError;
    activeParity = lgbmParity;
    activeBase = lgbmBase;
    activePert = lgbmPert;
    activeHorizons = lgbmBundle?.horizons ?? [];
    activeThresholds = lgbmBundle?.causal_pidsr_thresholds ?? [];
    activeEngineMeta = "4,000 trees, 64 features (Pressure/SH imputed)";
    retryFn = onLoadLgbm;
  } else if (tier === "ridge") {
    activeLoading = ridgeLoading;
    activeError = ridgeError;
    activeParity = ridgeParity;
    activeBase = ridgeBase;
    activePert = ridgePert;
    activeHorizons = ridgeBundle?.horizons ?? [];
    activeThresholds = ridgeBundle?.causal_pidsr_thresholds ?? [];
    activeEngineMeta = "20 features, linear L2 alpha=10.0 (32.5 KB)";
    retryFn = loadRidge;
  } else {
    activeLoading = onnxLoading;
    activeError = onnxError;
    activeParity = onnxParity;
    activeBase = onnxBaseline;
    activePert = onnxPerturbed;
    activeHorizons = onnxHandle?.meta.horizons ?? [];
    activeThresholds = onnxHandle?.meta.causal_pidsr_thresholds ?? [];
    activeEngineMeta = "seed42 ONNX opset-17, 4-ch dynamics-only (WASM)";
    retryFn = () => {
      void loadOnnx();
    };
  }

  const weatherDisabled = tier === "kulambo_tl";

  const thresholdMap = new Map(
    activeThresholds.map((t) => [
      t.horizon,
      pidsrMode === "std" ? t.pidsr_standard_5yr : t.pidsr_covid_excl_2020_2021,
    ])
  );

  const chartPoints: FanChartPoint[] = activeBase && activePert
    ? activeHorizons.map((h) => {
        const hKey = String(h);
        const pq = activePert!.predictionsByHorizon[hKey];
        const bq = activeBase!.predictionsByHorizon[hKey];
        const thrMeta = activeThresholds.find((t) => t.horizon === h);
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
      })
    : [];

  return (
    <section aria-labelledby="lab-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge amber">OBSERVATIONAL SENSITIVITY LAB · NOT CAUSAL</span>
          <h1 id="lab-heading" className="page-title">
            In-browser multi-tier covariate sensitivity lab
          </h1>
          <p className="page-subtitle">
            Runs all three local forecasters directly inside your browser (no backend, no API calls), gated by your
            device capability profile.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
          <div>
            <h2 className="card-title" style={{ marginBottom: 2 }}>
              Device capability &amp; local forecaster tier
            </h2>
            <div style={{ fontSize: "var(--text-sm)", color: "var(--ink-muted)" }}>{capability.summary}</div>
          </div>
          <span className="status-badge teal" style={{ marginBottom: 0 }}>
            Recommended: {capability.recommendedTier === "ridge" ? "Lite (Ridge)" : "Standard (LightGBM)"}
          </span>
        </div>

        <div className="tier-grid" role="group" aria-label="Local forecaster tier">
          <button
            type="button"
            className={`tier-btn ${tier === "ridge" ? "active" : ""}`}
            onClick={() => setTier("ridge")}
          >
            <div className="tier-title">Lite: Ridge@retrospective_zero</div>
            <div className="tier-meta tabular">32.5 KB JSON · lag-resilient linear fallback</div>
          </button>
          <button
            type="button"
            className={`tier-btn ${tier === "lightgbm" ? "active" : ""}`}
            onClick={() => setTier("lightgbm")}
          >
            <div className="tier-title">Standard Winner: LightGBM</div>
            <div className="tier-meta tabular">0.72 MB gz · default binding holdout winner</div>
          </button>
          <button
            type="button"
            className={`tier-btn ${tier === "kulambo_tl" ? "active" : ""}`}
            disabled={!capability.canRunOnnx}
            onClick={() => setTier("kulambo_tl")}
          >
            <div className="tier-title">Research Neural: Kulambo-TL ONNX</div>
            <div className="tier-meta tabular">
              {capability.canRunOnnx
                ? "0.71 MB + WASM runtime · opt-in 4-ch seed42"
                : "Unavailable (WebAssembly missing)"}
            </div>
          </button>
        </div>

        {capability.probe.saveData && tier === "kulambo_tl" && (
          <div className="callout amber" style={{ marginTop: 10 }}>
            <strong>Save-Data warning:</strong> Your browser reports Save-Data enabled. Loading the ONNX WASM runtime
            transfers extra bytes; Lite (`Ridge`, 32.5 KB) is recommended on constrained connections.
          </div>
        )}

        <p style={{ margin: "10px 0 0", fontSize: "var(--text-sm)", color: "var(--ink-muted)" }}>
          {capability.offlineModelsNote}
        </p>
      </div>

      <div className="callout crimson" style={{ marginBottom: 16 }}>
        <strong>Observational sensitivity only (NOT causal effects):</strong> Perturbing recent case counts, rainfall,
        temperature, or humidity measures how a non-causal forecaster responds to shifted input covariates. Do{" "}
        <strong>not</strong> interpret these deltas as fogging, cleanup, vaccination, or policy intervention effects.
      </div>

      {activeLoading && (
        <div className="card">
          <p style={{ margin: 0, color: "var(--ink-muted)" }}>
            Lazy-loading {tier === "ridge" ? "Ridge Lite bundle (32.5 KB)" : tier === "lightgbm" ? "LightGBM winner bundle (~0.72 MB gz)" : "Kulambo-TL ONNX model & WASM runtime"}...
          </p>
        </div>
      )}

      {!activeLoading && (activeError || !activeBase || !activePert || !activeParity) && (
        <div className="callout crimson">
          <strong>Unable to load {tier} engine:</strong> {activeError ?? "Not initialized."}
          <div style={{ marginTop: 10 }}>
            <button type="button" className="action-btn" onClick={retryFn}>
              Retry load
            </button>
          </div>
        </div>
      )}

      {!activeLoading && activeBase && activePert && activeParity && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Golden parity self-check</div>
              <div className="kpi-value" style={{ color: activeParity.passed ? "var(--teal)" : "var(--epi-ink)" }}>
                {activeParity.passed ? "PASS" : "FAIL"}
              </div>
              <div className="kpi-sub tabular">
                max_abs_diff: {activeParity.maxAbsDiff.toExponential(2)} (&lt; {activeParity.atol}, {activeParity.totalChecks} checks)
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Client inference latency</div>
              <div className="kpi-value tabular">{activePert.latencyMs.toFixed(2)} ms</div>
              <div className="kpi-sub tabular">All 8 horizons x 5 quantiles in browser</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Active engine</div>
              <div className="kpi-value">{tier === "kulambo_tl" ? "Kulambo-TL" : tier === "ridge" ? "Ridge Lite" : "LightGBM"}</div>
              <div className="kpi-sub tabular">{activeEngineMeta}</div>
            </div>
          </div>

          <div className="lab-grid">
            <div className="card lab-controls">
              <h2 className="card-title">
                {weatherDisabled ? "Perturb 26-week case sequence" : "Perturb 2025 W45-W52 seed tail"}
              </h2>
              <p className="card-caption">
                {weatherDisabled
                  ? "Kulambo-TL is a dynamics-only 4-channel model (log1p_cases, sin_wn, cos_wn, period_dur_norm); weather sliders apply to LightGBM and Ridge tiers."
                  : "Pressure/SH remain imputed from training fold medians per horizon when null in WN 40-52."}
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

              <div className="slider-field" style={{ opacity: weatherDisabled ? 0.5 : 1 }}>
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
                  disabled={weatherDisabled}
                  min={-50}
                  max={100}
                  step={5}
                  value={lab.rainPct}
                  onChange={(e) => setLab((prev) => ({ ...prev, rainPct: Number(e.target.value) }))}
                />
              </div>

              <div className="slider-field" style={{ opacity: weatherDisabled ? 0.5 : 1 }}>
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
                  disabled={weatherDisabled}
                  min={-2}
                  max={3}
                  step={0.5}
                  value={lab.tempDeltaC}
                  onChange={(e) => setLab((prev) => ({ ...prev, tempDeltaC: Number(e.target.value) }))}
                />
              </div>

              <div className="slider-field" style={{ opacity: weatherDisabled ? 0.5 : 1 }}>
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
                  disabled={weatherDisabled}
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
                  disabled={weatherDisabled}
                  onClick={() => setLab({ casePct: 0, rainPct: 50, tempDeltaC: 0, rhDeltaPct: 0 })}
                >
                  Heavy Monsoon +50% Rain
                </button>
                <button
                  type="button"
                  className="action-btn"
                  disabled={weatherDisabled}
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
                  ariaLabel={`Baseline versus perturbed ${tier} 8-week dengue forecast fan chart`}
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
                      {activeHorizons.map((h) => {
                        const hKey = String(h);
                        const bq = activeBase!.predictionsByHorizon[hKey];
                        const pq = activePert!.predictionsByHorizon[hKey];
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
                            <td
                              className="num"
                              style={{
                                color:
                                  Math.abs(delta) < 0.05
                                    ? "var(--ink-muted)"
                                    : delta > 0
                                      ? "var(--alert-ink)"
                                      : "var(--teal)",
                              }}
                            >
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
        </>
      )}
    </section>
  );
}
