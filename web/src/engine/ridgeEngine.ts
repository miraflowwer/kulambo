import type { Quantile5, RidgeHorizonBundle, RidgeLiteBundle } from "../types/data.ts";
import { clipAndSortQuantiles, type GoldenParityReport } from "./lightgbmEngine.ts";

function nowMs(): number {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

export function predictRidgeHorizon(
  horizonModel: RidgeHorizonBundle,
  rawFeatures: Record<string, number | null | undefined>,
  featureColumns: readonly string[]
): Quantile5 {
  let yHat = Number(horizonModel.intercept);
  for (let i = 0; i < featureColumns.length; i += 1) {
    const col = featureColumns[i];
    const raw = rawFeatures[col];
    const xVal =
      raw === null || raw === undefined || Number.isNaN(raw)
        ? Number(horizonModel.fold_medians[col])
        : Number(raw);
    const mean = Number(horizonModel.scaler_means[col]);
    const std = Number(horizonModel.scaler_stds[col]);
    const z = (xVal - mean) / std;
    yHat += Number(horizonModel.weights[i]) * z;
  }
  return clipAndSortQuantiles(horizonModel.residual_quantiles.map((rq) => yHat + Number(rq)));
}

export function predictRidgeBundle(
  bundle: RidgeLiteBundle,
  rawFeatures: Record<string, number | null | undefined>
): { predictionsByHorizon: Record<string, Quantile5>; latencyMs: number } {
  const t0 = nowMs();
  const predictionsByHorizon: Record<string, Quantile5> = {};
  for (const h of bundle.horizons) {
    const hKey = String(h);
    const hModel = bundle.horizons_models[hKey];
    if (!hModel) {
      throw new Error(`Missing Ridge horizon model "${hKey}"`);
    }
    predictionsByHorizon[hKey] = predictRidgeHorizon(hModel, rawFeatures, bundle.feature_columns);
  }
  return {
    predictionsByHorizon,
    latencyMs: nowMs() - t0,
  };
}

export function runRidgeGoldenParityCheck(bundle: RidgeLiteBundle, atol = 1e-4): GoldenParityReport {
  const t0 = nowMs();
  let maxAbsDiff = 0;
  let totalChecks = 0;
  const perCaseMaxDiff: Record<string, number> = {};

  for (const parityCase of bundle.golden_parity_cases) {
    const { predictionsByHorizon } = predictRidgeBundle(bundle, parityCase.features);
    let caseMax = 0;
    for (const h of bundle.horizons) {
      const hKey = String(h);
      const got = predictionsByHorizon[hKey];
      const expected = parityCase.expected_quantiles_by_horizon[hKey];
      for (let qi = 0; qi < 5; qi += 1) {
        const diff = Math.abs(got[qi] - expected[qi]);
        totalChecks += 1;
        if (diff > caseMax) caseMax = diff;
        if (diff > maxAbsDiff) maxAbsDiff = diff;
      }
    }
    perCaseMaxDiff[parityCase.case_id] = caseMax;
  }

  return {
    passed: maxAbsDiff < atol,
    atol,
    maxAbsDiff,
    totalChecks,
    latencyMs: nowMs() - t0,
    perCaseMaxDiff,
  };
}
