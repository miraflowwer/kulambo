import { useMemo } from "react";
import {
  formatCases,
  formatChance,
  formatDate,
  formatDateRange,
  formatPercent,
  formatWeek,
  formatWeekStart,
  formatWhole,
  weeksAhead,
} from "../../lib/format.ts";
import {
  CHRONOS_NOTE,
  FORECAST_MODELS,
  modelLabel,
  regimeLabel,
  SELECTED_ENTRY_KEY,
  seriesClass,
  THRESHOLD_WINDOWS,
} from "../../lib/models.ts";
import { viewHref } from "../../lib/views.ts";
import type { SelectionProps } from "../../state.ts";
import type { HoldoutScorecard, HoldoutSnapshot, SeedTailRow } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../charts/FanChart.tsx";
import { Disclosure } from "../ui/Disclosure.tsx";
import { NextStep } from "../ui/NextStep.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { SelectField } from "../ui/SelectField.tsx";
import { TableScroll } from "../ui/Table.tsx";
import { ViewHeader } from "../ui/ViewHeader.tsx";

interface SnapshotTabProps extends SelectionProps {
  snapshot: HoldoutSnapshot;
  scorecard: HoldoutScorecard;
  observedTail: SeedTailRow[] | null;
}

export function SnapshotTab({ snapshot, scorecard, observedTail, selection, onChange }: SnapshotTabProps) {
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
                label: formatWeekStart(row.YR, row.WN),
                year: row.YR,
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
      label: formatWeekStart(row.target_yr, row.target_wn),
      year: row.target_yr,
      forecast: [row.q05, row.q10, row.q50, row.q90, row.q95] as [number, number, number, number, number],
      alert: row.alert,
    })),
  ];

  const selected = rows.find((row) => row.horizon === horizon) ?? rows[0];
  const peakCoverage = scorecard.results.lightgbm.retrospective_zero.h1_4.cov80_top_quartile;
  const selectedScore = scorecard.primary_delay0_leaderboard.find((row) => row.entry_key === SELECTED_ENTRY_KEY);

  return (
    <section aria-labelledby="view-heading">
      <ViewHeader title="How many cases" accent="were coming?">
        On {formatDate(snapshot.data_cutoff)}, the model looked eight weeks ahead. Pick a week to see its best estimate
        and how sure it was.
      </ViewHeader>

      <div className="stage">
        <div className="toolbar panel" data-tour-target="snapshot">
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
        </div>

        <div className="summary receipt panel">
          <h2>
            Best estimate
            <span className="summary-sub">
              {formatDateRange(selected.target_period_start, selected.target_period_end)}
            </span>
          </h2>
          <p className="figure-value">
            {formatWhole(selected.q50)} <small>cases</small>
          </p>
          <dl className="facts">
            <div>
              <dt>Likely range</dt>
              <dd>
                {formatWhole(selected.q10)} to {formatWhole(selected.q90)}
              </dd>
            </div>
            {selected.alert !== undefined && (
              <div>
                <dt>Alert level</dt>
                <dd>{formatWhole(selected.alert)}</dd>
              </div>
            )}
            <div>
              <dt>Chance of passing it</dt>
              <dd>{formatChance(selected.pAlert)}</dd>
            </div>
          </dl>
          <p className="receipt-foot hint">
            The model gave the likely range an 80% chance of being right. Passing the alert level means more cases than
            usual for that week, judged by past years.
          </p>
        </div>

        <div className="stage-main panel">
          <FanChart
            points={points}
            ariaLabel={`Reported weekly dengue cases for late 2025, then the ${label} forecast for eight weeks of 2026. Exact values are under Options and exact numbers.`}
            seriesClassName={seriesClass(modelKey)}
            medianLabel="Best estimate"
            selectedIndex={observedPoints.length + rows.indexOf(selected)}
            onSelect={(index) => {
              const row = rows[index - observedPoints.length];
              if (row) onChange({ horizon: row.horizon });
            }}
          />
        </div>
      </div>

      <NextStep to="replay" title="Could you have trusted it?">
        See how forecasts did when cases jumped in early 2025.
      </NextStep>

      <Disclosure label="Options and exact numbers" hint="Change the model or the alert level, and see all eight weeks.">
        <div className="toolbar">
          <SelectField
            label="Model"
            options={FORECAST_MODELS}
            value={modelKey}
            onChange={(value) => onChange({ modelKey: value })}
          />
          <SegmentedControl
            label="Alert level based on"
            options={THRESHOLD_WINDOWS}
            value={pidsrMode}
            onChange={(value) => onChange({ pidsrMode: value })}
          />
        </div>
        <Reveal show={modelKey === "chronos2"}>
          <Notice tone="warn" title="Chronos-2 cannot run in a browser, so these results were computed offline">
            <p>{CHRONOS_NOTE}</p>
          </Notice>
        </Reveal>
        <TableScroll label="Eight-week forecast table">
          <table>
            <caption>
              {label} ({regimeLabel(model.regime)})
            </caption>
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
            LightGBM is shown first because it scored best among the models that can run in a browser. In 2024 and 2025
            its 80% range held the real count {formatPercent(selectedScore.cov80_h1_4)} of the time, but only{" "}
            {formatPercent(peakCoverage)} in the busiest quarter of weeks, so treat the range as too narrow when cases
            are high. <a href={viewHref("benchmark")}>See how every model scored</a>
          </p>
        )}
      </Disclosure>
    </section>
  );
}
