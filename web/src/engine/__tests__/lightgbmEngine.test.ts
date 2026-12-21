import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { LightGbmWinnerBundle } from "../../types/data.ts";
import {
  buildCausalFeaturesFromTail,
  exceedanceProbFromQuantiles,
  predictBundleQuantiles,
  runGoldenParityCheck,
} from "../lightgbmEngine.ts";

const BUNDLE_PATH = path.resolve(
  __dirname,
  "..",
  "..",
  "..",
  "..",
  "artifacts",
  "phase3_web",
  "lightgbm_winner_bundle.json"
);

function loadBundle(): LightGbmWinnerBundle {
  const raw = fs.readFileSync(BUNDLE_PATH, "utf-8");
  return JSON.parse(raw) as LightGbmWinnerBundle;
}

describe("lightgbmEngine (real frozen bundle parity)", () => {
  const bundle = loadBundle();

  it("matches Python LightGBMQuantile on all 5 golden parity cases x 8 horizons x 5 quantiles (< 1e-4)", () => {
    const report = runGoldenParityCheck(bundle, 1e-4);
    expect(report.totalChecks).toBe(5 * 8 * 5);
    expect(report.passed).toBe(true);
    expect(report.maxAbsDiff).toBeLessThan(1e-4);

    // Measure single-origin baseline client inference latency.
    const singleRun = predictBundleQuantiles(bundle, bundle.golden_parity_cases[0].features);
    expect(singleRun.latencyMs).toBeGreaterThanOrEqual(0);
    console.info(
      `[parity] maxAbsDiff=${report.maxAbsDiff.toExponential(6)} (< 1e-4), checks=${report.totalChecks}, singleInference=${singleRun.latencyMs.toFixed(3)}ms, all5=${report.latencyMs.toFixed(3)}ms`
    );
  });

  it("rebuilds exact 64 causal features from baseline_seed_tail matching golden_parity_cases[0]", () => {
    const rebuilt = buildCausalFeaturesFromTail(
      bundle.baseline_seed_tail,
      {},
      {
        caseLags: bundle.case_lags,
        weatherLags: bundle.weather_lags,
        weatherColumns: bundle.weather_columns,
      }
    );
    const expected = bundle.golden_parity_cases[0].features;

    expect(Object.keys(rebuilt).length).toBe(64);
    expect(bundle.feature_columns.length).toBe(64);

    for (const col of bundle.feature_columns) {
      const gotVal = rebuilt[col];
      const expVal = expected[col];
      if (expVal === null) {
        expect(gotVal, `Expected null for ${col}`).toBeNull();
      } else {
        expect(gotVal, `Expected numeric value for ${col}`).not.toBeNull();
        expect(Math.abs((gotVal as number) - expVal), `Mismatch on ${col}`).toBeLessThan(1e-6);
      }
    }
  });

  it("computes monotonic exceedance probabilities matching Python interpolation rules", () => {
    const q = [60, 80, 100, 140, 180];
    expect(exceedanceProbFromQuantiles(q, 50)).toBe(1);
    expect(exceedanceProbFromQuantiles(q, 100)).toBeCloseTo(0.5, 6);
    expect(exceedanceProbFromQuantiles(q, 160)).toBeCloseTo(0.075, 6);
    expect(exceedanceProbFromQuantiles(q, 180)).toBeCloseTo(0.05, 6);
    expect(exceedanceProbFromQuantiles(q, 200)).toBe(0);
    // Exact tie at q95 uses upper CDF conservatively
    expect(exceedanceProbFromQuantiles([100, 100, 100, 100, 100], 100)).toBeCloseTo(0.05, 6);
  });
});
