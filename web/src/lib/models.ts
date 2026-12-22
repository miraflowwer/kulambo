import type { PidsrMode } from "../types/data.ts";

export type ForecastModelKey = "lightgbm" | "ridge" | "kulambo_tl" | "chronos2" | "seasonal_naive";
export type BriefModelKey = Extract<ForecastModelKey, "lightgbm" | "ridge" | "kulambo_tl">;

export const SELECTED_ENTRY_KEY = "lightgbm@retrospective_zero";

export const MODEL_LABELS: Record<string, string> = {
  lightgbm: "LightGBM",
  ridge: "Ridge",
  kulambo_tl: "Kulambo-TL",
  chronos2: "Chronos-2",
  seasonal_naive: "SeasonalNaive52",
  xgboost: "XGBoost",
  bilstm: "BiLSTM",
  ets: "ETS",
};

export const FORECAST_MODELS: ReadonlyArray<{ value: ForecastModelKey; label: string }> = [
  { value: "lightgbm", label: "LightGBM" },
  { value: "ridge", label: "Ridge" },
  { value: "kulambo_tl", label: "Kulambo-TL" },
  { value: "chronos2", label: "Chronos-2 (server only)" },
  { value: "seasonal_naive", label: "SeasonalNaive52" },
];

export const BRIEF_MODELS: ReadonlyArray<{ value: BriefModelKey; label: string }> = [
  { value: "lightgbm", label: "LightGBM" },
  { value: "ridge", label: "Ridge" },
  { value: "kulambo_tl", label: "Kulambo-TL" },
];

export const CHRONOS_NOTE =
  "Chronos-2 is a large model trained by its publisher. Nobody outside can confirm whether its training data included Quezon City cases from 2024 or 2025, so its score may look better than it should.";

export const THRESHOLD_WINDOWS: ReadonlyArray<{ value: PidsrMode; label: string }> = [
  { value: "std", label: "Last 5 years" },
  { value: "covid_excl", label: "Without 2020-2021" },
];

const REGIME_LABELS: Record<string, string> = {
  retrospective_zero: "weather, no delay",
  min_realistic: "weather, 1 week delay",
  conservative_lgu: "weather, 2 week delay",
  no_weather: "no weather",
  holdout_delay_0: "cases only, no delay",
};

export function modelLabel(key: string): string {
  return MODEL_LABELS[key] ?? key;
}

export function regimeLabel(regime: string): string {
  return REGIME_LABELS[regime] ?? regime;
}

export function isBriefModel(key: string): key is BriefModelKey {
  return BRIEF_MODELS.some((model) => model.value === key);
}

/** CSS class that carries a model's chart color and dash pattern. */
export function seriesClass(key: string): string {
  return ["lightgbm", "ridge", "kulambo_tl", "chronos2"].includes(key) ? `series-${key}` : "series-other";
}
