import { ArrowRight } from "lucide-react";
import { useMemo } from "react";
import { formatCases, formatDateRange, formatPercent, formatWeek, weeksAhead } from "../../lib/format.ts";
import {
  CHRONOS_NOTE,
  FORECAST_MODELS,
  modelLabel,
  regimeLabel,
  SELECTED_ENTRY_KEY,
  seriesClass,
  THRESHOLD_WINDOWS,
} from "../../lib/models.ts";
import type { SelectionProps } from "../../state.ts";
import type { HoldoutScorecard, HoldoutSnapshot, SeedTailRow } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../charts/FanChart.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { SelectField } from "../ui/SelectField.tsx";
import { StatusPill } from "../ui/StatusPill.tsx";
import { TableScroll } from "../ui/Table.tsx";

interface SnapshotTabProps extends SelectionProps {
  snapshot: HoldoutSnapshot;
  scorecard: HoldoutScorecard;
  observedTail: SeedTailRow[] | null;
  onPrepareBrief: () => void;
  onCompareModels: () => void;
}

export function SnapshotTab({
  snapshot,
  scorecard,
  observedTail,
  onPrepareBrief,
  onCompareModels,
  selection,
  onChange,
}: SnapshotTabProps) {
  const { modelKey, horizon, pidsrMode } = selection;
  const model = snapshot.models[modelKey];
  const label = modelLabel(modelKey);

  const rows = useMemo(
    () =>
      model.forecasts.map((row) => {
        const thresholds = snapshot.causal_pidsr_thresholds.find((t) => t.horizon === row.horizon);
        const window = pidsrMode === "std" ? thresholds?.pidsr_standard_5yr : thresholds?.pidsr_covid_excl_2020_2021;
        return {
          ...row,
          alert: window?.alert_threshold,
          epidemic: window?.epidemic_threshold,
          pAlert: pidsrMode === "std" ? row.prob_exceed_alert_std : row.prob_exceed_alert_covid_excl,
          pEpidemic: pidsrMode === "std" ? row.prob_exceed_epidemic_std : row.prob_exceed_epidemic_covid_excl,
        };
      }),
    [model, snapshot, pidsrMode]
  );

  const observedPoints: FanChartPoint[] = useMemo(
    () =>
      (observedTail ?? []).flatMap((row) =>
        row.case_count === null
          ? []
          : [
              {
                id: `observed-${row.YR}-${row.WN}`,
                label: formatWeek(row.WN),
                year: row.YR,
                description: `${row.YR} ${formatWeek(row.WN)}, ending ${row.period_end}`,
                observed: row.case_count,
              },
            ]
      ),
    [observedTail]
  );

  const points: FanChartPoint[] = [
    ...observedPoints,
    ...rows.map((row) => ({
      id: `forecast-${row.horizon}`,
      label: formatWeek(row.target_wn),
      year: row.target_yr,
      description: `${row.target_yr} ${formatWeek(row.target_wn)}, ${weeksAhead(row.horizon)}`,
      forecast: [row.q05, row.q10, row.q50, row.q90, row.q95] as [number, number, number, number, number],
      alert: row.alert,
      epidemic: row.epidemic,
    })),
  ];

  const selected = rows.find((row) => row.horizon === horizon) ?? rows[0];
  const lastObserved = observedPoints[observedPoints.length - 1];
  const peakCoverage = scorecard.results.lightgbm.retrospective_zero.h1_4.cov80_top_quartile;
  const selectedScore = scorecard.primary_delay0_leaderboard.find((row) => row.entry_key === SELECTED_ENTRY_KEY);

  return (
    <section aria-labelledby="snapshot-heading">
      <div className="view-header">
        <h1 id="snapshot-heading">
          Eight-week dengue forecast <span className="serif">for early 2026</span>
        </h1>
        <p>
          Forecast made from data through 2025 W52. Each week shows a median and the range the model considered likely.
        </p>
      </div>

      <div className="stage">
      <div className="toolbar panel">
        <SelectField
          label="Model"
          options={FORECAST_MODELS}
          value={modelKey}
          onChange={(value) => onChange({ modelKey: value })}
        />
        <SegmentedControl
          label="Alert levels based on"
          options={THRESHOLD_WINDOWS}
          value={pidsrMode}
          onChange={(value) => onChange({ pidsrMode: value })}
        />
      </div>

        <aside className="summary" aria-label="Selected week">
          <div className="receipt panel">
            <div className="receipt-head">
              <h2>
                {weeksAhead(selected.horizon)}
                <span className="summary-sub">
                  {selected.target_yr} {formatWeek(selected.target_wn)},{" "}
                  {formatDateRange(selected.target_period_start, selected.target_period_end)}
                </span>
              </h2>
              <StatusPill>Archived</StatusPill>
            </div>
            <dl className="facts">
              <div>
                <dt>80% range</dt>
                <dd>
                  {formatCases(selected.q10)} to {formatCases(selected.q90)}
                </dd>
              </div>
              <div>
                <dt>90% range</dt>
                <dd>
                  {formatCases(selected.q05)} to {formatCases(selected.q95)}
                </dd>
              </div>
              <div>
                <dt>Chance above alert level{selected.alert !== undefined && ` (${formatCases(selected.alert)})`}</dt>
                <dd>{formatPercent(selected.pAlert)}</dd>
              </div>
              <div>
                <dt>
                  Chance above epidemic level{selected.epidemic !== undefined && ` (${formatCases(selected.epidemic)})`}
                </dt>
                <dd>{formatPercent(selected.pEpidemic)}</dd>
              </div>
            </dl>
            <div className="receipt-foot">
              <p className="total">
                Median forecast, {label}
                <span className="figure-value">
                  {formatCases(selected.q50)} <small>cases</small>
                </span>
              </p>
              <button type="button" className="button button-primary" onClick={onPrepareBrief}>
                Prepare brief
                <ArrowRight size={18} aria-hidden="true" />
              </button>
            </div>
          </div>
          {lastObserved && (
            <p className="receipt-note">
              Last observed week, 2025 {lastObserved.label}: <strong>{lastObserved.observed?.toFixed(0)} cases</strong>
            </p>
          )}
        </aside>

        <div className="stage-main panel">
      <Reveal show={modelKey === "chronos2"}>
        <Notice tone="warn" title="Chronos-2 cannot run in a browser, so these results were computed offline">
          <p>{CHRONOS_NOTE}</p>
        </Notice>
      </Reveal>
          <SegmentedControl
            label="Weeks ahead"
            options={rows.map((row) => ({
              value: row.horizon,
              label: String(row.horizon),
              ariaLabel: weeksAhead(row.horizon),
            }))}
            value={selected.horizon}
            onChange={(value) => onChange({ horizon: value })}
          />
          <FanChart
            points={points}
            ariaLabel={`Observed weekly dengue cases for late 2025, then the ${label} forecast for eight weeks of 2026. Exact values are in the table below.`}
            seriesClassName={seriesClass(modelKey)}
            medianLabel={`${label} median`}
            selectedIndex={observedPoints.length + rows.indexOf(selected)}
            onSelect={(index) => {
              const row = rows[index - observedPoints.length];
              if (row) onChange({ horizon: row.horizon });
            }}
          />
        </div>
      </div>

      <section className="block panel" aria-labelledby="horizon-table-heading">
        <h2 id="horizon-table-heading">All eight weeks</h2>
        <p className="block-intro">
          {label} ({regimeLabel(model.regime)}). Chances compare the forecast with the alert and epidemic levels computed
          from past years.
        </p>
        <TableScroll label="Eight-week forecast table">
          <table>
            <thead>
              <tr>
                <th scope="col">Week</th>
                <th scope="col">Dates</th>
                <th scope="col" className="num">Median</th>
                <th scope="col" className="num">80% range</th>
                <th scope="col" className="num">90% range</th>
                <th scope="col" className="num">Alert level</th>
                <th scope="col" className="num">
                  Chance above<span className="sr-only"> alert level</span>
                </th>
                <th scope="col" className="num">Epidemic level</th>
                <th scope="col" className="num">
                  Chance above<span className="sr-only"> epidemic level</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.horizon} data-selected={row.horizon === selected.horizon ? "" : undefined}>
                  <th scope="row">
                    {row.target_yr} {formatWeek(row.target_wn)}
                  </th>
                  <td className="dates">{formatDateRange(row.target_period_start, row.target_period_end)}</td>
                  <td className="num strong">{formatCases(row.q50)}</td>
                  <td className="num">
                    {formatCases(row.q10)} to {formatCases(row.q90)}
                  </td>
                  <td className="num">
                    {formatCases(row.q05)} to {formatCases(row.q95)}
                  </td>
                  <td className="num">{row.alert === undefined ? "n/a" : formatCases(row.alert)}</td>
                  <td className="num">{formatPercent(row.pAlert)}</td>
                  <td className="num">{row.epidemic === undefined ? "n/a" : formatCases(row.epidemic)}</td>
                  <td className="num">{formatPercent(row.pEpidemic)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
        {selectedScore && (
          <p className="block-note">
            LightGBM is the selected browser model. On 2024-2025 data it had the best score of the models that can run
            here: WIS {selectedScore.wis_h1_4.toFixed(2)}, where lower is better. Its 80% range held the observed count{" "}
            {formatPercent(selectedScore.cov80_h1_4)} of the time, but only {formatPercent(peakCoverage)} in the busiest
            quarter of weeks, so treat the range as too narrow when cases are high.{" "}
            <button type="button" className="text-button" onClick={onCompareModels}>
              Compare all models
            </button>
          </p>
        )}
      </section>
    </section>
  );
}
