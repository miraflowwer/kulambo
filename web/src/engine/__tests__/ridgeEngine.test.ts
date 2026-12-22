import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { RidgeLiteBundle } from "../../types/data.ts";
import { buildCausalFeaturesFromTail } from "../lightgbmEngine.ts";
import { predictRidgeBundle, runRidgeGoldenParityCheck } from "../ridgeEngine.ts";

const BUNDLE_PATH = path.resolve(
  __dirname,
  "..",
  "..",
  "..",
  "..",
  "artifacts",
  "phase3_web",
  "ridge_lite_bundle.json"
);

describe("ridgeEngine (real Lite bundle parity)", () => {
  const bundle = JSON.parse(fs.readFileSync(BUNDLE_PATH, "utf-8")) as RidgeLiteBundle;

  it("matches Python RidgeQuantile on all 5 golden parity cases x 8 horizons x 5 quantiles (< 1e-4)", () => {
    const report = runRidgeGoldenParityCheck(bundle, 1e-4);
    expect(report.totalChecks).toBe(5 * 8 * 5);
    expect(report.passed).toBe(true);
    expect(report.maxAbsDiff).toBeLessThan(1e-4);

    const single = predictRidgeBundle(bundle, bundle.golden_parity_cases[0].features);
    console.info(
      `[ridge-parity] maxAbsDiff=${report.maxAbsDiff.toExponential(6)} (< 1e-4), checks=${report.totalChecks}, singleInference=${single.latencyMs.toFixed(3)}ms`
    );
  });

  it("rebuilds exact 20 Ridge features from baseline_seed_tail matching golden_parity_cases[0]", () => {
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
    expect(Object.keys(rebuilt).length).toBe(20);
    for (const col of bundle.feature_columns) {
      const got = rebuilt[col];
      const exp = expected[col];
      if (exp === null) {
        expect(got, `Expected null for ${col}`).toBeNull();
      } else {
        expect(got, `Expected number for ${col}`).not.toBeNull();
        expect(Math.abs((got as number) - exp)).toBeLessThan(1e-6);
      }
    }
  });
});
