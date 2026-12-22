export type Quantile5 = [number, number, number, number, number];

export interface PidsrThresholdPair {
  alert_threshold: number;
  epidemic_threshold: number;
  reference_years: number[];
}

export interface SnapshotPidsrHorizon {
  horizon: number;
  target_yr: number;
  target_wn: number;
  target_period_start: string;
  target_period_end: string;
  pidsr_standard_5yr: PidsrThresholdPair;
  pidsr_covid_excl_2020_2021: PidsrThresholdPair;
}

export interface SnapshotForecastRow {
  horizon: number;
  target_yr: number;
  target_wn: number;
  target_period_start: string;
  target_period_end: string;
  q05: number;
  q10: number;
  q50: number;
  q90: number;
  q95: number;
  prob_exceed_alert_std: number;
  prob_exceed_epidemic_std: number;
  prob_exceed_alert_covid_excl: number;
  prob_exceed_epidemic_covid_excl: number;
}

export interface DeploymentWinner {
  entry_key: string;
  model: string;
  regime: string;
  selected_by_protocol: string;
  failed_kulambo_tl_criteria: string[];
  rationale: string;
}

export interface HoldoutSnapshot {
  schema_version: string;
  snapshot_id: string;
  entity_id: string;
  entity_name: string;
  psgc_code: string;
  calendar_system: string;
  timezone: string;
  data_cutoff: string;
  data_cutoff_yr_wn: [number, number];
  forecast_issued_at: string;
  valid_until: string;
  is_retrospective_backtest: boolean;
  deployment_winner: DeploymentWinner;
  horizons: number[];
  quantiles: number[];
  causal_pidsr_thresholds: SnapshotPidsrHorizon[];
  models: Record<string, { regime: string; forecasts: SnapshotForecastRow[] }>;
  licensing_note: string;
}

export interface HoldoutManifest {
  schema_version: string;
  run_id: string;
  created_at_utc: string;
  protocol_commit: string;
  split_manifest_sha256: string;
  scope: string;
  selected_model: string;
  deployment_winner: DeploymentWinner;
  best_deployable_local_baseline: {
    entry_key: string;
    model: string;
    regime: string;
    is_browser_deployable: boolean;
    wis_h1_4: number;
    cov80_h1_4: number;
    cov90_h1_4: number;
    false_alarms_per_year_std: number;
    false_alarms_per_year_covid_excl: number;
  };
  best_overall_baseline: {
    entry_key: string;
    model: string;
    regime: string;
    is_browser_deployable: boolean;
    wis_h1_4: number;
    cov80_h1_4: number;
    cov90_h1_4: number;
    false_alarms_per_year_std: number;
    false_alarms_per_year_covid_excl: number;
    audit_note?: string;
  };
  is_retrospective_backtest: boolean;
  metrics_summary: {
    wis_h1_4: number;
    wis_h5_8: number;
    cov80_h1_4: number;
    cov90_h1_4: number;
    mase_h1_4: number;
    wape_h1_4: number;
  };
  kulambo_tl_metrics_summary: {
    wis_h1_4: number;
    wis_h5_8: number;
    cov80_h1_4: number;
    cov90_h1_4: number;
    mase_h1_4: number;
    wape_h1_4: number;
  };
}

export interface ReplayForecastCell {
  forecast_origin: string;
  origin_yr: number;
  origin_wn: number;
  quantiles: {
    q05: number;
    q10: number;
    q50: number;
    q90: number;
    q95: number;
  };
  prob_exceed_alert_std: number;
  prob_exceed_epidemic_std: number;
  prob_exceed_alert_covid_excl: number;
  prob_exceed_epidemic_covid_excl: number;
}

export interface ReplayPidsrBlock {
  mean: number;
  sd: number;
  alert_threshold: number;
  epidemic_threshold: number;
  reference_years: number[];
  observed_exceeds_alert: boolean;
  observed_exceeds_epidemic: boolean;
}

export interface ReplayWeek {
  target_yr: number;
  target_wn: number;
  target_period_start: string;
  target_period_end: string;
  actual_dc_qc: number;
  pidsr_standard_5yr: ReplayPidsrBlock;
  pidsr_covid_excl_2020_2021: ReplayPidsrBlock;
  forecasts: Record<string, Record<string, ReplayForecastCell>>;
}

export interface Feb2025ReplayTrace {
  schema_version: string;
  entity_id: string;
  calendar_system: string;
  timezone: string;
  window: {
    start_yr_wn: [number, number];
    end_yr_wn: [number, number];
    n_weeks: number;
  };
  reference_event_date: string;
  uses_policy_or_event_features: boolean;
  case_study_note: string;
  models_included: string[];
  model_regimes: Record<string, string>;
  horizons: number[];
  quantiles: number[];
  weeks: ReplayWeek[];
}

export interface LeaderboardRow {
  entry_key: string;
  model: string;
  regime: string;
  is_browser_deployable: boolean;
  wis_h1_4: number;
  wis_h5_8: number;
  cov80_h1_4: number;
  cov90_h1_4: number;
  mase_h1_4: number;
  wape_h1_4: number;
  epi_recall_std: number;
  epi_fa_per_yr_std: number;
  epi_recall_covid_excl: number;
  epi_fa_per_yr_covid_excl: number;
}

/** One entry as recorded in the selection gate, which carries fewer fields than a leaderboard row. */
export interface SelectionEntry {
  entry_key: string;
  model: string;
  regime: string;
  is_browser_deployable: boolean;
  wis_h1_4: number;
  cov80_h1_4: number;
  cov90_h1_4: number;
  false_alarms_per_year_std: number;
  false_alarms_per_year_covid_excl: number;
}

export interface OutbreakMeanSummary {
  episode_recall: number;
  useful_lead_recall_ge_min: number;
  false_alarms_per_year: number;
  pr_auc: number;
  median_lead_weeks: number | null;
}

export interface ScorecardResultEntry {
  surveillance_delay_weeks: number;
  era5_delay_weeks?: number;
  disable_weather: boolean;
  h1_4: {
    n: number;
    wis: number;
    cov80: number;
    cov90: number;
    /** 80% coverage over the quarter of forecasts with the highest observed counts. */
    cov80_top_quartile: number;
    mae: number;
    rmse: number;
    wape: number;
    mase: number;
    mean_width80: number;
    mean_width90: number;
  };
  h5_8: {
    n: number;
    wis: number;
    cov80: number;
    cov90: number;
    mae: number;
    rmse: number;
    wape: number;
    mase: number;
  };
  outbreak_standard_5yr: {
    epidemic_h1_4_mean: OutbreakMeanSummary;
    alert_h1_4_mean: OutbreakMeanSummary;
  };
  outbreak_covid_excl_2020_2021: {
    epidemic_h1_4_mean: OutbreakMeanSummary;
    alert_h1_4_mean: OutbreakMeanSummary;
  };
}

export interface PairwiseComparison {
  n_matched_pairs: number;
  n_matched_origins: number;
  circular_block_bootstrap_h1_4: {
    mean_diff: number;
    ci95_low: number;
    ci95_high: number;
    ci95_excludes_zero: boolean;
    block_length: number;
    n_resamples: number;
  };
  hln_modified_dm_h1_4: {
    h1_4_origin_mse: {
      dm_stat: number;
      hln_stat: number;
      p_value_approx: number;
      mean_loss_diff: number;
    };
  };
}

export interface HoldoutScorecard {
  schema_version: string;
  created_at_utc: string;
  protocol_commit: string;
  split_manifest_sha256: string;
  device: string;
  wall_minutes: number;
  splits: {
    pre_holdout_end: string;
    holdout_start: string;
    holdout_end: string;
  };
  chronos2_contamination_audit: string;
  primary_delay0_leaderboard: LeaderboardRow[];
  results: Record<string, Record<string, ScorecardResultEntry>>;
  pairwise_comparisons_kulambo_tl_d0: Record<string, PairwiseComparison>;
  winner_selection: {
    deployment_winner: DeploymentWinner;
    candidate: SelectionEntry;
    best_deployable_local_baseline: SelectionEntry;
    best_overall_baseline: SelectionEntry & { audit_note?: string };
    gate_vs_best_deployable_local: {
      wis_reduction_pct: number;
      ci95_excludes_zero: boolean;
      cov80_within_6pp: boolean;
      cov90_within_6pp: boolean;
      false_alarms_not_worse: boolean;
      passed: boolean;
    };
  };
}

export interface FlatLightGbmTree {
  shrinkage?: number;
  split_feature: number[];
  threshold: number[];
  decision_type: string[];
  default_left: boolean[];
  missing_type?: string[];
  left_child: number[];
  right_child: number[];
  leaf_value: number[];
}

export interface HorizonModelBundle {
  n_train_rows: number;
  fold_medians: Record<string, number>;
  quantiles: Record<string, FlatLightGbmTree[]>;
}

export interface SeedTailRow {
  period_start: string;
  period_end: string;
  YR: number;
  WN: number;
  period_duration_days: number;
  case_count: number | null;
  RF_NASA: number | null;
  "Temp_ERA5-Land": number | null;
  "TempMax_ERA5-Land": number | null;
  "TempMin_ERA5-Land": number | null;
  "RH_ERA5-Land": number | null;
  "Pressure_ERA5-Land": number | null;
  "SH_ERA5-Land": number | null;
  [key: string]: string | number | null;
}

export interface GoldenParityCase {
  case_id: string;
  description: string;
  features: Record<string, number | null>;
  expected_quantiles_by_horizon: Record<string, Quantile5>;
}

export interface LightGbmWinnerBundle {
  schema_version: string;
  model_id: string;
  selected_by: string;
  regime: string;
  generated_at_utc: string;
  data_cutoff: string;
  valid_until: string;
  is_retrospective_backtest: boolean;
  protocol_commit: string;
  split_manifest_sha256: string;
  feature_columns: string[];
  case_lags: number[];
  weather_lags: number[];
  weather_columns: string[];
  quantiles: number[];
  horizons: number[];
  parity_check: {
    evaluator: string;
    atol: number;
    max_abs_diff_vs_lightgbm: number;
    max_abs_diff_vs_snapshot_2025w52: number;
    passed: boolean;
  };
  baseline_seed_tail: SeedTailRow[];
  causal_pidsr_thresholds: SnapshotPidsrHorizon[];
  horizons_models: Record<string, HorizonModelBundle>;
  golden_parity_cases: GoldenParityCase[];
  licensing_note: string;
}

export interface LocalBarangayRecord {
  year: number;
  ADM4_PCODE: string;
  psgc_10: string;
  barangay: string;
  district: number;
  case_count: number | null;
  population_2024: number;
  incidence_per_100k: number | null;
  data_role: string;
}

export interface LocalDistrictRecord {
  district: number;
  year: number;
  n_barangays: number;
  n_reporting: number;
  case_count: number;
  population_2024: number;
  incidence_per_100k: number | null;
  data_role: string;
}

export interface LocalAnnualCityTotal {
  year: number;
  brgy_case_sum: number;
  n_reporting: number;
  n_missing: number;
  population_2024: number;
  incidence_per_100k: number;
}

export interface LocalBarangayOverlay {
  schema_version: string;
  generated_at_utc: string;
  data_role: string;
  never_interpolated_to_weekly: boolean;
  license: string;
  redistribution_rule: string;
  attribution: {
    dengue_counts: string;
    population_denominators: string;
    district_boundaries: string;
  };
  n_barangays: number;
  n_districts: number;
  qc_population_2024_total: number;
  years: number[];
  annual_city_totals_brgy_sum: LocalAnnualCityTotal[];
  by_year: Record<
    string,
    {
      barangays: LocalBarangayRecord[];
      districts: LocalDistrictRecord[];
    }
  >;
}

export interface RidgeHorizonBundle {
  n_train_rows: number;
  embargo: number;
  fold_medians: Record<string, number>;
  scaler_means: Record<string, number>;
  scaler_stds: Record<string, number>;
  intercept: number;
  weights: number[];
  residual_quantiles: Quantile5;
}

export interface RidgeLiteBundle {
  schema_version: string;
  model_id: string;
  tier: string;
  regime: string;
  alpha: number;
  generated_at_utc: string;
  data_cutoff: string;
  valid_until: string;
  is_retrospective_backtest: boolean;
  protocol_commit: string;
  split_manifest_sha256: string;
  feature_columns: string[];
  case_lags: number[];
  weather_lags: number[];
  weather_columns: string[];
  quantiles: number[];
  horizons: number[];
  parity_check: {
    evaluator: string;
    atol: number;
    max_abs_diff_vs_ridge: number;
    passed: boolean;
  };
  snapshot_cross_check?: {
    snapshot_ridge_regime: string;
    max_abs_diff_vs_snapshot_ridge: number;
    note: string;
  };
  baseline_seed_tail: SeedTailRow[];
  causal_pidsr_thresholds: SnapshotPidsrHorizon[];
  horizons_models: Record<string, RidgeHorizonBundle>;
  golden_parity_cases: GoldenParityCase[];
  licensing_note: string;
}

export interface KulamboTailRow {
  YR: number;
  WN: number;
  period_end: string;
  period_duration_days: number;
  case_count: number;
}

export interface KulamboOnnxMeta {
  schema_version: string;
  model_id: string;
  tier: string;
  model_url_path: string;
  onnx_size_bytes: number;
  opset: number;
  generated_at_utc: string;
  data_cutoff: string;
  valid_until: string;
  is_retrospective_backtest: boolean;
  context_length: number;
  in_channels: number;
  channels: string[];
  entity_idx: number;
  entity_note: string;
  quantiles: number[];
  horizons: number[];
  baseline_seed_tail_26w: KulamboTailRow[];
  causal_pidsr_thresholds: SnapshotPidsrHorizon[];
  golden_parity_cases: Array<{
    case_id: string;
    description: string;
    case_multiplier: number;
    expected_quantiles_by_horizon: Record<string, Quantile5>;
  }>;
  licensing_note: string;
}

export interface ColabExtractionEntry {
  n_documents: number;
  field_f1: number;
  numeric_exact_match: number;
  null_abstention_precision: number;
  period_conflict_detection_rate: number;
  avg_latency_ms: number;
  total_mismatch_entries?: number;
  docs_with_mismatches?: number;
}

export interface ColabBriefingEntry {
  n_cases: number;
  overall_pass_rate: number;
  numeric_fidelity_rate: number;
  date_cutoff_fidelity_rate: number;
  causal_guard_pass_rate: number;
  medical_safety_pass_rate: number;
  language_check_pass_rate: number;
  avg_latency_ms: number;
}

export interface ColabLlmScorecard {
  schema_version: string;
  created_at_utc: string;
  scope: string;
  hardware: {
    device: string;
    gpu_name: string;
    vram_gb: number;
  };
  total_wall_minutes: number;
  hard_max_minutes: number;
  cu_used_estimate: string;
  q_lora_decision: string;
  run_log: Array<{
    key: string;
    repo_id: string;
    file: string;
    status: string;
    wall_seconds?: number;
    error?: string;
  }>;
  extraction_leaderboard: Record<string, ColabExtractionEntry>;
  briefing_leaderboard: Record<string, ColabBriefingEntry>;
  briefing_by_language: Record<string, Record<"en" | "tl", Omit<ColabBriefingEntry, "avg_latency_ms">>>;
}

export type ForecasterTier = "ridge" | "lightgbm" | "kulambo_tl";
export type TabId = "snapshot" | "replay" | "sensitivity" | "benchmark" | "barangay" | "briefing";
export type PidsrMode = "std" | "covid_excl";
