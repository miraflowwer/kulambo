import { formatCases, formatDate, formatDateRange, formatPercent, formatSigned, formatWeek, weeksAhead } from "../../lib/format.ts";
import { modelLabel, regimeLabel, seriesClass, THRESHOLD_WINDOWS } from "../../lib/models.ts";
import type { SelectionProps } from "../../state.ts";
import type { Feb2025ReplayTrace } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../charts/FanChart.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { SelectField } from "../ui/SelectField.tsx";
import { TableScroll } from "../ui/Table.tsx";

interface ReplayTabProps extends SelectionProps {
  replay: Feb2025ReplayTrace;
}

const REPLAY_YEAR = 2025;
const PEAK_WEEK = 8;
const COMPARISON_WEEK = 10;

function replayModelLabel(key: string): string {
  if (key === "lightgbm") return "LightGBM (no weather)";
  if (key === "chronos2") return "Chronos-2 (server only)";
  return modelLabel(key);
}

export function ReplayTab({ replay, selection, onChange }: ReplayTabProps) {
  const { replayModel, replayHorizon, pidsrMode } = selection;
  const { weeks } = replay;
  const indexOfWeek = (week: number) => weeks.findIndex((w) => w.target_yr === REPLAY_YEAR && w.target_wn === week);
  const peakIndex = indexOfWeek(PEAK_WEEK);
  const comparisonIndex = indexOfWeek(COMPARISON_WEEK);
  const weekIndex = selection.replayWeekIndex ?? Math.max(0, comparisonIndex);
  const week = weeks[weekIndex];
  const horizonKey = `h${replayHorizon}`;
  const cell = week.forecasts[replayModel]?.[horizonKey];
  const comparison = weeks[comparisonIndex];
  const eventIndex = weeks.findIndex(
    (w) => w.target_period_start <= replay.reference_event_date && replay.reference_event_date <= w.target_period_end
  );
  const thresholdsFor = (w: (typeof weeks)[number]) =>
    pidsrMode === "std" ? w.pidsr_standard_5yr : w.pidsr_covid_excl_2020_2021;
  const label = replayModelLabel(replayModel);
  const weekName = `${week.target_yr} ${formatWeek(week.target_wn)}`;

  const points: FanChartPoint[] = weeks.map((w) => {
    const q = w.forecasts[replayModel]?.[horizonKey]?.quantiles;
    return {
      id: `${w.target_yr}-${w.target_wn}`,
      label: formatWeek(w.target_wn),
      year: w.target_yr,
      description: `${w.target_yr} ${formatWeek(w.target_wn)}, ${formatDateRange(w.target_period_start, w.target_period_end)}`,
      forecast: q ? [q.q05, q.q10, q.q50, q.q90, q.q95] : undefined,
      observed: w.actual_dc_qc,
      alert: thresholdsFor(w).alert_threshold,
      epidemic: thresholdsFor(w).epidemic_threshold,
    };
  });

  const selectWeek = (index: number) => onChange({ replayWeekIndex: index });

  return (
    <section aria-labelledby="replay-heading">
      <div className="view-header">
        <h1 id="replay-heading">
          How the models handled <span className="serif">the early 2025 outbreak</span>
        </h1>
        <p>
          Cases peaked at 622 in 2025 W08. Move through the weeks to see what each model had forecast one to four weeks
          earlier.
        </p>
      </div>

      <div className="stage">
      <div className="toolbar panel">
        <SelectField
          label="Model"
          options={replay.models_included.map((key) => ({ value: key, label: replayModelLabel(key) }))}
          value={replayModel}
          onChange={(value) => onChange({ replayModel: value })}
        />
        <SegmentedControl
          label="Forecast made"
          options={replay.horizons.map((h) => ({ value: h, label: `${h} wk`, ariaLabel: `${weeksAhead(h)}` }))}
          value={replayHorizon}
          onChange={(value) => onChange({ replayHorizon: value })}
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
            <h2>
              {weekName}
              <span className="summary-sub">{formatDateRange(week.target_period_start, week.target_period_end)}</span>
            </h2>
            {cell && (
              <dl className="facts">
                <div>
                  <dt>{label}</dt>
                  <dd>{formatCases(cell.quantiles.q50)}</dd>
                </div>
                <div>
                  <dt>80% range</dt>
                  <dd>
                    {formatCases(cell.quantiles.q10)} to {formatCases(cell.quantiles.q90)}
                  </dd>
                </div>
                <div>
                  <dt>Difference from observed</dt>
                  <dd>{formatSigned(cell.quantiles.q50 - week.actual_dc_qc)}</dd>
                </div>
              </dl>
            )}
            <div className="receipt-foot">
              <p className="total">
                Observed
                <span className="figure-value">
                  {week.actual_dc_qc.toFixed(0)} <small>cases</small>
                </span>
              </p>
            </div>
          </div>
          {cell && (
            <p className="receipt-note">
              Forecast {weeksAhead(replayHorizon)}, from data through{" "}
              <strong>
                {cell.origin_yr} {formatWeek(cell.origin_wn)}
              </strong>
            </p>
          )}
        </aside>

        <div className="stage-main panel">
          <FanChart
            points={points}
            ariaLabel={`Observed weekly cases and ${label} forecasts made ${weeksAhead(replayHorizon)}, 2024 W44 to 2025 W20. Use the week slider below to read each value.`}
            seriesClassName={seriesClass(replayModel)}
            medianLabel={`${label} median`}
            selectedIndex={weekIndex}
            onSelect={selectWeek}
            eventIndex={eventIndex < 0 ? null : eventIndex}
            eventLabel="Feb 15 (context)"
          />
          <div className="scrubber">
            <div className="scrubber-head">
              <label htmlFor="week-scrubber">Week</label>
              <output htmlFor="week-scrubber">{weekName}</output>
            </div>
            <input
              id="week-scrubber"
              type="range"
              min={0}
              max={weeks.length - 1}
              value={weekIndex}
              aria-valuetext={`${weekName}, ${week.actual_dc_qc.toFixed(0)} cases observed${cell ? `, ${formatCases(cell.quantiles.q50)} forecast` : ""}`}
              onChange={(event) => selectWeek(Number(event.target.value))}
            />
            <div className="button-row">
              <button
                type="button"
                className="button"
                aria-pressed={weekIndex === peakIndex}
                onClick={() => selectWeek(peakIndex)}
              >
                W08, the peak
              </button>
              <button
                type="button"
                className="button"
                aria-pressed={weekIndex === comparisonIndex}
                onClick={() => selectWeek(comparisonIndex)}
              >
                W10, after the peak
              </button>
            </div>
          </div>
        </div>
      </div>

      <section className="block panel" aria-labelledby="replay-table-heading">
        <h2 id="replay-table-heading">
          Every model at {weekName}, {weeksAhead(replayHorizon)}
        </h2>
        <p className="block-intro">
          Observed: {week.actual_dc_qc.toFixed(0)} cases. Alert level {formatCases(thresholdsFor(week).alert_threshold)},
          epidemic level {formatCases(thresholdsFor(week).epidemic_threshold)}.
        </p>
        <TableScroll label="Model comparison for the selected week">
          <table>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Inputs</th>
                <th scope="col" className="num">Median</th>
                <th scope="col" className="num">Difference</th>
                <th scope="col" className="num">80% range</th>
                <th scope="col" className="num">90% range</th>
                <th scope="col" className="num">Chance above epidemic level</th>
              </tr>
            </thead>
            <tbody>
              {replay.models_included.map((key) => {
                const row = week.forecasts[key]?.[horizonKey];
                if (!row) return null;
                const { q05, q10, q50, q90, q95 } = row.quantiles;
                return (
                  <tr key={key} data-selected={key === replayModel ? "" : undefined}>
                    <th scope="row">{modelLabel(key)}</th>
                    <td>{regimeLabel(replay.model_regimes[key])}</td>
                    <td className="num strong">{formatCases(q50)}</td>
                    <td className="num">{formatSigned(q50 - week.actual_dc_qc)}</td>
                    <td className="num">
                      {formatCases(q10)} to {formatCases(q90)}
                    </td>
                    <td className="num">
                      {formatCases(q05)} to {formatCases(q95)}
                    </td>
                    <td className="num">
                      {formatPercent(pidsrMode === "std" ? row.prob_exceed_epidemic_std : row.prob_exceed_epidemic_covid_excl)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </TableScroll>
      </section>

      <section className="block panel prose-columns" aria-labelledby="replay-notes-heading">
        <h2 id="replay-notes-heading">What this replay shows</h2>
        <div>
          {comparison && (
            <p>
              Two weeks after the peak, cases fell to {comparison.actual_dc_qc.toFixed(0)} in W10. The LightGBM replay
              had forecast {comparison.forecasts.lightgbm?.h2.quantiles.q50.toFixed(2)}. Kulambo-TL had forecast{" "}
              {comparison.forecasts.kulambo_tl?.h2.quantiles.q50.toFixed(2)}, because its scaling carried the size of the
              spike forward and multiplied it.
            </p>
          )}
          <p>
            The LightGBM series here ran without weather. It is a different configuration from the selected browser model
            on the snapshot, which used weather inputs.
          </p>
          <p>
            The city declared an outbreak on {formatDate(replay.reference_event_date)}. The marker is context for readers.
            No model saw it, and the replay says nothing about what any response achieved.
          </p>
          <p>
            Chronos-2 was trained by its publisher on data that may overlap this period, so read its results with that in
            mind.
          </p>
        </div>
      </section>
    </section>
  );
}
