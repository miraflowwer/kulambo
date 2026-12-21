import type {
  FlatLightGbmTree,
  HorizonModelBundle,
  LightGbmWinnerBundle,
  Quantile5,
  SeedTailRow,
} from "../types/data.ts";

export const QUANTILE_LEVELS: readonly number[] = [0.05, 0.1, 0.5, 0.9, 0.95];
export const DEFAULT_CASE_LAGS: readonly number[] = [1, 2, 3, 4, 8];
export const DEFAULT_WEATHER_LAGS: readonly number[] = [1, 2, 3, 4, 5, 6, 7, 8];
export const DEFAULT_WEATHER_COLUMNS: readonly string[] = [
  "RF_NASA",
  "Temp_ERA5-Land",
  "TempMax_ERA5-Land",
  "TempMin_ERA5-Land",
  "RH_ERA5-Land",
  "Pressure_ERA5-Land",
  "SH_ERA5-Land",
];

const TEMP_COLUMNS = new Set([
  "Temp_ERA5-Land",
  "TempMax_ERA5-Land",
  "TempMin_ERA5-Land",
]);

export interface FeaturePerturbations {
  /** Multiplier applied to observed weekly case counts (1.0 = baseline). */
  caseMultiplier?: number;
  /** Multiplier applied to observed RF_NASA rainfall (1.0 = baseline). */
  rainMultiplier?: number;
  /** Additive Celsius shift applied to Temp / TempMax / TempMin ERA5-Land. */
  tempDeltaC?: number;
  /** Additive percentage-point shift applied to RH_ERA5-Land (clamped 0..100). */
  rhDeltaPct?: number;
}

export interface BundlePredictionResult {
  predictionsByHorizon: Record<string, Quantile5>;
  latencyMs: number;
}

export interface GoldenParityReport {
  passed: boolean;
  atol: number;
  maxAbsDiff: number;
  totalChecks: number;
  latencyMs: number;
  perCaseMaxDiff: Record<string, number>;
}

function nowMs(): number {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

function compareSplit(val: number, thr: number, dtype: string): boolean {
  if (dtype === "<=") return val <= thr;
  if (dtype === "<") return val < thr;
  if (dtype === ">=") return val >= thr;
  if (dtype === ">") return val > thr;
  throw new Error(`Unsupported split decision_type: ${dtype}`);
}

/**
 * Project raw predicted quantiles onto the non-negative, non-crossing cone.
 * Matches `clip_and_sort_quantiles` in `src/kulambo/models/evaluation.py`.
 */
export function clipAndSortQuantiles(qRow: number[]): Quantile5 {
  if (qRow.length !== 5) {
    throw new Error(`Expected 5 quantiles, got ${qRow.length}`);
  }
  const clipped = qRow.map((v) => Math.max(0, Number(v))).sort((a, b) => a - b);
  return [clipped[0], clipped[1], clipped[2], clipped[3], clipped[4]];
}

/**
 * Pure TypeScript iterative LightGBM flat-tree evaluator.
 * Matches `evaluate_flat_tree` in `scripts/export_phase3_winner_bundle.py`:
 * - Uses Math.fround() float32 coercion before float64 split comparison.
 * - Handles NaN / Zero / None missing_type semantics and default_left routing.
 * - Does NOT multiply leaf_value by shrinkage (already baked into dump_model()).
 */
export function evaluateFlatTree(tree: FlatLightGbmTree, xRow: readonly number[]): number {
  const splitFeature = tree.split_feature;
  const threshold = tree.threshold;
  const decisionType = tree.decision_type;
  const defaultLeft = tree.default_left;
  const missingType = tree.missing_type;
  const leftChild = tree.left_child;
  const rightChild = tree.right_child;
  const leafValue = tree.leaf_value;

  const maxSteps = splitFeature.length;
  let idx = 0;

  for (let step = 0; step < maxSteps; step += 1) {
    const featIdx = splitFeature[idx];
    if (featIdx === -1) {
      return Number(leafValue[idx]);
    }

    let val = Math.fround(Number(xRow[featIdx]));
    const mt = missingType ? missingType[idx] : "NaN";
    const thr = Number(threshold[idx]);
    const dtype = decisionType[idx];

    let goLeft: boolean;
    if (Number.isNaN(val)) {
      if (mt === "NaN" || mt === "Zero") {
        goLeft = Boolean(defaultLeft[idx]);
      } else {
        val = 0.0;
        goLeft = compareSplit(val, thr, dtype);
      }
    } else if (mt === "Zero" && Math.abs(val) <= 1e-35) {
      goLeft = Boolean(defaultLeft[idx]);
    } else {
      goLeft = compareSplit(val, thr, dtype);
    }

    idx = goLeft ? leftChild[idx] : rightChild[idx];
    if (idx < 0 || idx >= maxSteps) {
      throw new Error(`Tree traversal out of bounds: idx=${idx}, n=${maxSteps}`);
    }
  }

  throw new Error("Tree traversal exceeded node count (possible cycle).");
}

/**
 * Apply FoldMedianImputer semantics matching `FoldMedianImputer` in Python.
 */
export function imputeFeatureVector(
  rawFeatures: Record<string, number | null | undefined>,
  featureColumns: readonly string[],
  foldMedians: Record<string, number>
): number[] {
  const vec: number[] = new Array(featureColumns.length);
  for (let i = 0; i < featureColumns.length; i += 1) {
    const col = featureColumns[i];
    const raw = rawFeatures[col];
    const val = raw === null || raw === undefined || Number.isNaN(raw) ? Number(foldMedians[col]) : Number(raw);
    if (!Number.isFinite(val)) {
      throw new Error(`Non-finite feature value after imputation for "${col}": ${val}`);
    }
    vec[i] = val;
  }
  return vec;
}

export function predictHorizonQuantiles(
  horizonModel: HorizonModelBundle,
  rawFeatures: Record<string, number | null | undefined>,
  featureColumns: readonly string[],
  quantiles: readonly number[] = QUANTILE_LEVELS
): Quantile5 {
  const xRow = imputeFeatureVector(rawFeatures, featureColumns, horizonModel.fold_medians);
  const rawPreds: number[] = new Array(quantiles.length);

  for (let qi = 0; qi < quantiles.length; qi += 1) {
    const qKey = quantiles[qi].toFixed(2);
    const trees = horizonModel.quantiles[qKey];
    if (!trees) {
      throw new Error(`Missing trees for quantile key "${qKey}"`);
    }
    let acc = 0.0;
    for (let ti = 0; ti < trees.length; ti += 1) {
      acc += evaluateFlatTree(trees[ti], xRow);
    }
    rawPreds[qi] = acc;
  }

  return clipAndSortQuantiles(rawPreds);
}

export function predictBundleQuantiles(
  bundle: LightGbmWinnerBundle,
  rawFeatures: Record<string, number | null | undefined>
): BundlePredictionResult {
  const t0 = nowMs();
  const predictionsByHorizon: Record<string, Quantile5> = {};

  for (let hi = 0; hi < bundle.horizons.length; hi += 1) {
    const hKey = String(bundle.horizons[hi]);
    const hModel = bundle.horizons_models[hKey];
    if (!hModel) {
      throw new Error(`Missing horizon model "${hKey}"`);
    }
    predictionsByHorizon[hKey] = predictHorizonQuantiles(
      hModel,
      rawFeatures,
      bundle.feature_columns,
      bundle.quantiles
    );
  }

  return {
    predictionsByHorizon,
    latencyMs: nowMs() - t0,
  };
}

/**
 * Recompute strictly causal lag features from `baseline_seed_tail` (2025 WN 45..52),
 * matching `build_causal_features_for_origin` in Python. Preserves null values
 * where `Pressure_ERA5-Land` and `SH_ERA5-Land` are missing.
 */
export function buildCausalFeaturesFromTail(
  tail: readonly SeedTailRow[],
  perturbations: FeaturePerturbations = {},
  contract: {
    caseLags?: readonly number[];
    weatherLags?: readonly number[];
    weatherColumns?: readonly string[];
  } = {}
): Record<string, number | null> {
  if (tail.length === 0) {
    throw new Error("Seed tail must contain at least one weekly row.");
  }
  const caseLags = contract.caseLags ?? DEFAULT_CASE_LAGS;
  const weatherLags = contract.weatherLags ?? DEFAULT_WEATHER_LAGS;
  const weatherCols = contract.weatherColumns ?? DEFAULT_WEATHER_COLUMNS;

  const caseMult = perturbations.caseMultiplier ?? 1.0;
  const rainMult = perturbations.rainMultiplier ?? 1.0;
  const tempDelta = perturbations.tempDeltaC ?? 0.0;
  const rhDelta = perturbations.rhDeltaPct ?? 0.0;

  const originIdx = tail.length - 1;
  const originRow = tail[originIdx];
  const wn = Number(originRow.WN);
  const angle = (2.0 * Math.PI * (wn - 1)) / 52.0;

  const feats: Record<string, number | null> = {
    sin_wn: Math.sin(angle),
    cos_wn: Math.cos(angle),
    period_duration_days: Number(originRow.period_duration_days),
  };

  for (let i = 0; i < caseLags.length; i += 1) {
    const lag = caseLags[i];
    const srcIdx = originIdx - (lag - 1);
    if (srcIdx >= 0) {
      const raw = tail[srcIdx].case_count;
      feats[`case_lag_${lag}`] = raw === null || raw === undefined ? null : Math.max(0, Number(raw) * caseMult);
    } else {
      feats[`case_lag_${lag}`] = null;
    }
  }

  for (let ci = 0; ci < weatherCols.length; ci += 1) {
    const col = weatherCols[ci];
    for (let li = 0; li < weatherLags.length; li += 1) {
      const lag = weatherLags[li];
      const srcIdx = originIdx - (lag - 1);
      if (srcIdx >= 0) {
        const raw = tail[srcIdx][col];
        if (raw === null || raw === undefined) {
          feats[`${col}_lag_${lag}`] = null;
        } else {
          let value = Number(raw);
          if (col === "RF_NASA") {
            value = Math.max(0, value * rainMult);
          } else if (TEMP_COLUMNS.has(col)) {
            value = value + tempDelta;
          } else if (col === "RH_ERA5-Land") {
            value = Math.max(0, Math.min(100, value + rhDelta));
          }
          feats[`${col}_lag_${lag}`] = value;
        }
      } else {
        feats[`${col}_lag_${lag}`] = null;
      }
    }
  }

  return feats;
}

/**
 * Derive P(Y > threshold) monotonically from predicted 5 quantiles.
 * Exact port of `exceedance_prob_from_quantiles` in `src/kulambo/experiments/run_phase1_baselines.py`.
 */
export function exceedanceProbFromQuantiles(qRow: readonly number[], threshold: number): number {
  const qs = clipAndSortQuantiles([...qRow]);
  if (threshold < qs[0]) return 1.0;
  if (threshold > qs[4]) return 0.0;

  for (let j = 0; j < qs.length - 1; j += 1) {
    const lo = qs[j];
    const hi = qs[j + 1];
    if (lo <= threshold && threshold <= hi) {
      if (hi <= lo) {
        continue;
      }
      const frac = (threshold - lo) / (hi - lo);
      const cdf = QUANTILE_LEVELS[j] + (QUANTILE_LEVELS[j + 1] - QUANTILE_LEVELS[j]) * frac;
      return Math.max(0, Math.min(1, 1 - cdf));
    }
  }

  let maxMatchingCdf = -1;
  for (let i = 0; i < qs.length; i += 1) {
    if (qs[i] === threshold && QUANTILE_LEVELS[i] > maxMatchingCdf) {
      maxMatchingCdf = QUANTILE_LEVELS[i];
    }
  }
  if (maxMatchingCdf >= 0) {
    return Math.max(0, Math.min(1, 1 - maxMatchingCdf));
  }
  return 0.0;
}

export function runGoldenParityCheck(bundle: LightGbmWinnerBundle, atol = 1e-4): GoldenParityReport {
  const t0 = nowMs();
  let maxAbsDiff = 0;
  let totalChecks = 0;
  const perCaseMaxDiff: Record<string, number> = {};

  for (const parityCase of bundle.golden_parity_cases) {
    const { predictionsByHorizon } = predictBundleQuantiles(bundle, parityCase.features);
    let caseMax = 0;
    for (const h of bundle.horizons) {
      const hKey = String(h);
      const got = predictionsByHorizon[hKey];
      const expected = parityCase.expected_quantiles_by_horizon[hKey];
      for (let qIdx = 0; qIdx < 5; qIdx += 1) {
        const diff = Math.abs(got[qIdx] - expected[qIdx]);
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
