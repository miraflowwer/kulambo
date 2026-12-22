import { RotateCcw } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { detectDeviceCapability } from "../../engine/deviceCapability.ts";
import type { KulamboOnnxHandle } from "../../engine/kulamboOnnxEngine.ts";
import {
  buildCausalFeaturesFromTail,
  exceedanceProbFromQuantiles,
  type GoldenParityReport,
  predictBundleQuantiles,
  runGoldenParityCheck,
} from "../../engine/lightgbmEngine.ts";
import { predictRidgeBundle, runRidgeGoldenParityCheck } from "../../engine/ridgeEngine.ts";
import type { LazyResource } from "../../hooks/useLazyResource.ts";
import { type Prediction, useScenarioRunner } from "../../hooks/useScenarioRunner.ts";
import {
  formatCases,
  formatPercent,
  formatSigned,
  formatWeek,
  formatWeekStart,
  formatWhole,
  weeksAhead,
} from "../../lib/format.ts";
import { modelLabel, seriesClass, THRESHOLD_WINDOWS } from "../../lib/models.ts";
import { BASELINE_SCENARIO, type Scenario, type SelectionProps } from "../../state.ts";
import type {
  ForecasterTier,
  LightGbmWinnerBundle,
  RidgeLiteBundle,
  SnapshotPidsrHorizon,
} from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../charts/FanChart.tsx";
import { Disclosure } from "../ui/Disclosure.tsx";
import { NextStep } from "../ui/NextStep.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { TableScroll } from "../ui/Table.tsx";
import { ViewHeader } from "../ui/ViewHeader.tsx";

interface SensitivityTabProps extends SelectionProps {
  lightgbm: LazyResource<LightGbmWinnerBundle>;
  ridge: LazyResource<RidgeLiteBundle>;
  onnx: LazyResource<{ handle: KulamboOnnxHandle; parity: GoldenParityReport }>;
}

const PARITY_TOLERANCE = 1e-4;

const TIER_DETAILS: Record<ForecasterTier, { size: string; note: string }> = {
  lightgbm: { size: "0.72 MB compressed", note: "The selected browser model, using cases and weather." },
  ridge: { size: "32.5 KB", note: "The smallest model, using cases and weather." },
  kulambo_tl: { size: "0.71 MB plus a 3.8 MB runtime", note: "The research neural model. It uses cases only." },
};

interface SliderSpec {
  key: keyof Scenario;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
  spokenUnit: string;
  isWeather: boolean;
}

const SLIDERS: SliderSpec[] = [
  { key: "casePct", label: "Recent cases", min: -40, max: 80, step: 5, unit: "%", spokenUnit: "percent", isWeather: false },
  { key: "rainPct", label: "Rainfall", min: -50, max: 100, step: 5, unit: "%", spokenUnit: "percent", isWeather: true },
  { key: "tempDeltaC", label: "Temperature", min: -2, max: 3, step: 0.5, unit: " °C", spokenUnit: "degrees Celsius", isWeather: true },
  { key: "rhDeltaPct", label: "Relative humidity", min: -15, max: 15, step: 1, unit: " points", spokenUnit: "points", isWeather: true },
];

const PRESETS: Array<{ label: string; scenario: Scenario; isWeather: boolean }> = [
  { label: "30% more cases", scenario: { ...BASELINE_SCENARIO, casePct: 30 }, isWeather: false },
  { label: "50% more rain", scenario: { ...BASELINE_SCENARIO, rainPct: 50 }, isWeather: true },
  { label: "1.5 °C warmer", scenario: { ...BASELINE_SCENARIO, tempDeltaC: 1.5 }, isWeather: true },
];

function sliderText(spec: SliderSpec, value: number): string {
  return value === 0 ? "No change" : `${formatSigned(value, spec.step < 1 ? 1 : 0)}${spec.unit}`;
}

function isSameScenario(a: Scenario, b: Scenario): boolean {
  return SLIDERS.every(({ key }) => a[key] === b[key]);
}

type TabularBundle = LightGbmWinnerBundle | RidgeLiteBundle;

function featuresFor(bundle: TabularBundle, scenario: Scenario) {
  return buildCausalFeaturesFromTail(
    bundle.baseline_seed_tail,
    {
      caseMultiplier: 1 + scenario.casePct / 100,
      rainMultiplier: 1 + scenario.rainPct / 100,
      tempDeltaC: scenario.tempDeltaC,
      rhDeltaPct: scenario.rhDeltaPct,
    },
    { caseLags: bundle.case_lags, weatherLags: bundle.weather_lags, weatherColumns: bundle.weather_columns }
  );
}

interface EngineView {
  resource: LazyResource<unknown>;
  parity: GoldenParityReport | null;
  baseline: Prediction | null;
  scenario: Prediction | null;
  horizons: number[];
  thresholds: SnapshotPidsrHorizon[];
  runError: string | null;
}

export function SensitivityTab({ lightgbm, ridge, onnx, selection, onChange }: SensitivityTabProps) {
  const capability = useMemo(() => detectDeviceCapability(), []);
  const tier = selection.labTier ?? capability.recommendedTier;
  const { scenario, pidsrMode } = selection;
  const [horizon, setHorizon] = useState(1);

  const active = { lightgbm, ridge, kulambo_tl: onnx }[tier];
  const { status, load } = active;
  useEffect(() => {
    if (status === "idle") load();
  }, [status, load]);

  const lgbmBundle = tier === "lightgbm" ? lightgbm.data : null;
  const lgbmParity = useMemo(() => lgbmBundle && runGoldenParityCheck(lgbmBundle, PARITY_TOLERANCE), [lgbmBundle]);
  const lgbmBaseline = useMemo(
    () => lgbmBundle && predictBundleQuantiles(lgbmBundle, featuresFor(lgbmBundle, BASELINE_SCENARIO)),
    [lgbmBundle]
  );
  const lgbmScenario = useMemo(
    () => lgbmBundle && predictBundleQuantiles(lgbmBundle, featuresFor(lgbmBundle, scenario)),
    [lgbmBundle, scenario]
  );
  const ridgeBundle = tier === "ridge" ? ridge.data : null;
  const ridgeParity = useMemo(() => ridgeBundle && runRidgeGoldenParityCheck(ridgeBundle, PARITY_TOLERANCE), [ridgeBundle]);
  const ridgeBaseline = useMemo(
    () => ridgeBundle && predictRidgeBundle(ridgeBundle, featuresFor(ridgeBundle, BASELINE_SCENARIO)),
    [ridgeBundle]
  );
  const ridgeScenario = useMemo(
    () => ridgeBundle && predictRidgeBundle(ridgeBundle, featuresFor(ridgeBundle, scenario)),
    [ridgeBundle, scenario]
  );
  const onnxHandle = tier === "kulambo_tl" ? (onnx.data?.handle ?? null) : null;
  const onnxRun = useScenarioRunner(onnxHandle, 1 + scenario.casePct / 100);

  const engines: Record<ForecasterTier, EngineView> = {
    lightgbm: {
      resource: lightgbm,
      parity: lgbmParity,
      baseline: lgbmBaseline,
      scenario: lgbmScenario,
      horizons: lgbmBundle?.horizons ?? [],
      thresholds: lgbmBundle?.causal_pidsr_thresholds ?? [],
      runError: null,
    },
    ridge: {
      resource: ridge,
      parity: ridgeParity,
      baseline: ridgeBaseline,
      scenario: ridgeScenario,
      horizons: ridgeBundle?.horizons ?? [],
      thresholds: ridgeBundle?.causal_pidsr_thresholds ?? [],
      runError: null,
    },
    kulambo_tl: {
      resource: onnx,
      parity: onnx.data?.parity ?? null,
      baseline: onnxRun.baseline,
      scenario: onnxRun.scenario,
      horizons: onnxHandle?.meta.horizons ?? [],
      thresholds: onnxHandle?.meta.causal_pidsr_thresholds ?? [],
      runError: onnxRun.error,
    },
  };
  const engine = engines[tier];
  const loadError = engine.resource.error ?? engine.runError;
  const usesWeather = tier !== "kulambo_tl";
  const isBaseline = isSameScenario(scenario, BASELINE_SCENARIO);
  const label = modelLabel(tier);

  const rows =
    engine.baseline && engine.scenario
      ? engine.horizons.map((h) => {
          const meta = engine.thresholds.find((t) => t.horizon === h);
          const window = pidsrMode === "std" ? meta?.pidsr_standard_5yr : meta?.pidsr_covid_excl_2020_2021;
          return {
            horizon: h,
            week: meta?.target_wn ?? h,
            year: meta?.target_yr ?? 2026,
            baseline: engine.baseline!.predictionsByHorizon[String(h)],
            scenario: engine.scenario!.predictionsByHorizon[String(h)],
            alert: window?.alert_threshold,
            epidemic: window?.epidemic_threshold,
          };
        })
      : [];
  const selected = rows.find((row) => row.horizon === horizon) ?? rows[0];

  const points: FanChartPoint[] = rows.map((row) => ({
    id: String(row.horizon),
    label: formatWeekStart(row.year, row.week),
    year: row.year,
    forecast: row.scenario,
    baseline: row.baseline[2],
    alert: row.alert,
  }));

  const change = selected ? Math.round(selected.scenario[2]) - Math.round(selected.baseline[2]) : 0;

  return (
    <section aria-labelledby="view-heading">
      <ViewHeader title="What if the last weeks" accent="had been different?">
        Pick a change to the last weeks of data and watch the forecast move. These are pretend numbers, not history.
      </ViewHeader>

      <div className="stage">
        <div className="toolbar panel">
          <fieldset className="field">
            <legend className="field-label">Pretend there had been</legend>
            <div className="button-row" data-tour-target="sensitivity">
              {PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className="button"
                  disabled={preset.isWeather && !usesWeather}
                  aria-pressed={isSameScenario(scenario, preset.scenario)}
                  onClick={() => onChange({ scenario: preset.scenario })}
                >
                  {preset.label}
                </button>
              ))}
              <button
                type="button"
                className="button button-quiet"
                disabled={isBaseline}
                onClick={() => onChange({ scenario: BASELINE_SCENARIO })}
              >
                <RotateCcw size={16} aria-hidden="true" />
                Undo
              </button>
            </div>
          </fieldset>
        </div>

        <div className="summary receipt panel">
          <h2>
            {isBaseline ? "Original forecast" : "With your change"}
            <span className="summary-sub">{weeksAhead(selected?.horizon ?? horizon)}</span>
          </h2>
          <div className="lab-result" role="status">
            {selected && !loadError && (
              <>
                <p className="figure-value">
                  {formatWhole(selected.scenario[2])} <small>cases</small>
                </p>
                <p>
                  {isBaseline
                    ? "Nothing has been changed yet."
                    : change === 0
                      ? "The same as the original forecast."
                      : `${Math.abs(change)} ${change > 0 ? "more" : "fewer"} than the original ${formatWhole(selected.baseline[2])}.`}
                </p>
              </>
            )}
          </div>
          <p className="receipt-foot hint">
            This shows how the model reacts, not what causes dengue. A lower number does not mean that fogging or
            cleanup would lower real cases.
          </p>
        </div>

        <div className="stage-main panel">
          {loadError ? (
            <Notice tone="bad" title={`${label} could not be loaded`} role="alert">
              <p>{loadError}</p>
              <div className="button-row">
                {engine.resource.error && (
                  <button type="button" className="button" onClick={load}>
                    Try again
                  </button>
                )}
                {tier !== "ridge" && (
                  <button type="button" className="button" onClick={() => onChange({ labTier: "ridge" })}>
                    Use Ridge instead
                  </button>
                )}
              </div>
            </Notice>
          ) : !selected || !engine.parity ? (
            <p className="empty chart-placeholder" role="status">
              Loading the model ({TIER_DETAILS[tier].size})
            </p>
          ) : (
            <>
              {!engine.parity.passed && (
                <Notice tone="bad" title="This model failed its self-check" role="alert">
                  <p>Its results in this browser do not match the reference results, so do not rely on them.</p>
                </Notice>
              )}
              <FanChart
                points={points}
                ariaLabel={`${label} forecast with your change compared with the original, eight weeks. Exact values are under Options and exact numbers.`}
                seriesClassName={seriesClass(tier)}
                medianLabel="With your change"
                baselineLabel="Original forecast"
                selectedIndex={rows.indexOf(selected)}
                onSelect={(index) => setHorizon(rows[index].horizon)}
              />
            </>
          )}
        </div>
      </div>

      <NextStep to="briefing" title="Ready to share the forecast?">
        Get a written summary with every number already checked.
      </NextStep>

      <Disclosure label="Set your own change" hint="Move cases, rain, temperature, and humidity yourself.">
        {selected && !loadError && (
          <p>
            <strong>{formatWhole(selected.scenario[2])} cases</strong> {weeksAhead(selected.horizon)}, originally{" "}
            {formatWhole(selected.baseline[2])}
          </p>
        )}
        <div className="sliders">
          {SLIDERS.map((spec) => {
            const disabled = spec.isWeather && !usesWeather;
            const value = scenario[spec.key];
            return (
              <div key={spec.key} className="slider" data-disabled={disabled ? "" : undefined}>
                <div className="scrubber-head">
                  <label htmlFor={`lab-${spec.key}`}>{spec.label}</label>
                  <output htmlFor={`lab-${spec.key}`}>{disabled ? "Not used" : sliderText(spec, value)}</output>
                </div>
                <input
                  id={`lab-${spec.key}`}
                  type="range"
                  min={spec.min}
                  max={spec.max}
                  step={spec.step}
                  value={value}
                  disabled={disabled}
                  aria-valuetext={value === 0 ? "No change" : `${value > 0 ? "plus" : "minus"} ${Math.abs(value)} ${spec.spokenUnit}`}
                  onChange={(event) => onChange({ scenario: { ...scenario, [spec.key]: Number(event.target.value) } })}
                />
              </div>
            );
          })}
        </div>
      </Disclosure>

      <Disclosure label="Options and exact numbers" hint="Change the model, the week, or the alert level.">
        <div className="split">
          <fieldset className="tier-list">
            <legend>Model</legend>
            {(["lightgbm", "ridge", "kulambo_tl"] as const).map((key) => {
              const unavailable = key === "kulambo_tl" && !capability.canRunOnnx;
              return (
                <label key={key} className="tier">
                  <input
                    type="radio"
                    name="lab-model"
                    checked={tier === key}
                    disabled={unavailable}
                    onChange={() => onChange({ labTier: key })}
                  />
                  <span>
                    <strong>{modelLabel(key)}</strong> {TIER_DETAILS[key].size}
                    <span className="tier-note">
                      {unavailable ? "Unavailable: this browser has no WebAssembly." : TIER_DETAILS[key].note}
                    </span>
                  </span>
                </label>
              );
            })}
          </fieldset>
          <div className="stack">
            {selected && (
              <SegmentedControl
                label="Weeks ahead"
                options={rows.map((row) => ({
                  value: row.horizon,
                  label: String(row.horizon),
                  ariaLabel: weeksAhead(row.horizon),
                }))}
                value={selected.horizon}
                onChange={setHorizon}
              />
            )}
            <SegmentedControl
              label="Alert level based on"
              options={THRESHOLD_WINDOWS}
              value={pidsrMode}
              onChange={(value) => onChange({ pidsrMode: value })}
            />
            <p className="hint">{capability.summary}</p>
          </div>
        </div>
        <Reveal show={capability.probe.saveData && tier === "kulambo_tl"}>
          <Notice tone="warn" title="Data saver is on">
            <p>Kulambo-TL downloads about 4.5 MB. Ridge needs 32.5 KB.</p>
          </Notice>
        </Reveal>
        {rows.length > 0 && !loadError && (
          <>
            <TableScroll label="Scenario comparison table">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Week</th>
                    <th scope="col" className="num">Unchanged median</th>
                    <th scope="col" className="num">Scenario median</th>
                    <th scope="col" className="num">Difference</th>
                    <th scope="col" className="num">Scenario 90% range</th>
                    <th scope="col" className="num">Chance above alert level</th>
                    <th scope="col" className="num">Chance above epidemic level</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.horizon} data-selected={row === selected ? "" : undefined}>
                      <th scope="row">
                        {row.year} {formatWeek(row.week)}
                      </th>
                      <td className="num">{formatCases(row.baseline[2])}</td>
                      <td className="num strong">{formatCases(row.scenario[2])}</td>
                      <td className="num">{formatSigned(row.scenario[2] - row.baseline[2])}</td>
                      <td className="num">
                        {formatCases(row.scenario[0])} to {formatCases(row.scenario[4])}
                      </td>
                      <td className="num">
                        {row.alert === undefined ? "n/a" : formatPercent(exceedanceProbFromQuantiles(row.scenario, row.alert))}
                      </td>
                      <td className="num">
                        {row.epidemic === undefined
                          ? "n/a"
                          : formatPercent(exceedanceProbFromQuantiles(row.scenario, row.epidemic))}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableScroll>
            <p className="block-note">
              {usesWeather
                ? "The change applies to the last eight weeks of input, 2025 W45 to W52. Missing pressure and humidity readings are filled with training medians."
                : "Kulambo-TL reads 26 weeks of cases and no weather, so the weather controls do not apply."}{" "}
              {capability.offlineModelsNote}
            </p>
            {engine.parity && engine.scenario && (
              <p className="block-note">
                Self-check {engine.parity.passed ? "passed" : "failed"}: {engine.parity.totalChecks} reference values,
                largest difference {engine.parity.maxAbsDiff.toExponential(2)}. Last run took{" "}
                {engine.scenario.latencyMs.toFixed(2)} ms on this device.
              </p>
            )}
          </>
        )}
      </Disclosure>
    </section>
  );
}
