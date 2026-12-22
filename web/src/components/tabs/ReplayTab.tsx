import {
  formatCases,
  formatDate,
  formatDateRange,
  formatPercent,
  formatSigned,
  formatWeek,
  formatWeekStart,
  formatWhole,
  weeksAhead,
} from "../../lib/format.ts";
import { modelLabel, regimeLabel, seriesClass, THRESHOLD_WINDOWS } from "../../lib/models.ts";
import { isReplayWeek, REPLAY_AFTER_PEAK_WEEK, REPLAY_PEAK_WEEK } from "../../lib/replayWeeks.ts";
import type { SelectionProps } from "../../state.ts";
import type { Feb2025ReplayTrace } from "../../types/data.ts";
import { FanChart, type FanChartPoint } from "../charts/FanChart.tsx";
import { Disclosure } from "../ui/Disclosure.tsx";
import { NextStep } from "../ui/NextStep.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { SelectField } from "../ui/SelectField.tsx";
import { TableScroll } from "../ui/Table.tsx";
import { ViewHeader } from "../ui/ViewHeader.tsx";

interface ReplayTabProps extends SelectionProps {
  replay: Feb2025ReplayTrace;
}

function replayModelLabel(key: string): string {
  if (key === "lightgbm") return "LightGBM (no weather)";
  if (key === "chronos2") return "Chronos-2 (server only)";
  return modelLabel(key);
}

export function ReplayTab({ replay, selection, onChange }: ReplayTabProps) {
  const { replayModel, replayHorizon, pidsrMode } = selection;
  const { weeks } = replay;
  const peakIndex = weeks.findIndex((w) => isReplayWeek(w, REPLAY_PEAK_WEEK));
  const afterPeakIndex = weeks.findIndex((w) => isReplayWeek(w, REPLAY_AFTER_PEAK_WEEK));
  const weekIndex = selection.replayWeekIndex ?? Math.max(0, peakIndex);
  const week = weeks[weekIndex];
  const horizonKey = `h${replayHorizon}`;
  const cell = week.forecasts[replayModel]?.[horizonKey];
  const afterPeak = weeks[afterPeakIndex];
  const eventIndex = weeks.findIndex(
    (w) => w.target_period_start <= replay.reference_event_date && replay.reference_event_date <= w.target_period_end
  );
  const thresholdsFor = (w: (typeof weeks)[number]) =>
    pidsrMode === "std" ? w.pidsr_standard_5yr : w.pidsr_covid_excl_2020_2021;
  const label = replayModelLabel(replayModel);
  const dates = formatDateRange(week.target_period_start, week.target_period_end);
  const weekName = `${week.target_yr} ${formatWeek(week.target_wn)}`;
  const lead = `${replayHorizon} ${replayHorizon === 1 ? "week" : "weeks"} earlier`;

  const points: FanChartPoint[] = weeks.map((w) => {
    const q = w.forecasts[replayModel]?.[horizonKey]?.quantiles;
    return {
      id: `${w.target_yr}-${w.target_wn}`,
      label: formatWeekStart(w.target_yr, w.target_wn),
      year: w.target_yr,
      forecast: q ? [q.q05, q.q10, q.q50, q.q90, q.q95] : undefined,
      observed: w.actual_dc_qc,
    };
  });

  const selectWeek = (index: number) => onChange({ replayWeekIndex: index });
  const miss = cell ? Math.round(cell.quantiles.q50) - Math.round(week.actual_dc_qc) : 0;
  const isInRange = cell
    ? cell.quantiles.q10 <= week.actual_dc_qc && week.actual_dc_qc <= cell.quantiles.q90
    : false;

  return (
    <section aria-labelledby="view-heading">
      <ViewHeader title="Did the forecast" accent="see the outbreak?">
        Cases jumped to 622 a week in February 2025. Compare what happened each week with the forecast made {lead}.
      </ViewHeader>

      <div className="stage">
        <div className="toolbar panel">
          <fieldset className="field">
            <legend className="field-label">Jump to</legend>
            <div className="button-row" data-tour-target="replay">
              <button
                type="button"
                className="button"
                aria-pressed={weekIndex === peakIndex}
                onClick={() => selectWeek(peakIndex)}
              >
                The peak
              </button>
              <button
                type="button"
                className="button"
                aria-pressed={weekIndex === afterPeakIndex}
                onClick={() => selectWeek(afterPeakIndex)}
              >
                After the peak
              </button>
            </div>
          </fieldset>
          <div className="field scrubber">
            <label className="field-label" htmlFor="week-scrubber">
              Or slide to any week
            </label>
            <input
              id="week-scrubber"
              type="range"
              min={0}
              max={weeks.length - 1}
              value={weekIndex}
              aria-valuetext={`${dates}, ${week.actual_dc_qc.toFixed(0)} cases reported${cell ? `, ${formatWhole(cell.quantiles.q50)} forecast` : ""}`}
              onChange={(event) => selectWeek(Number(event.target.value))}
            />
          </div>
        </div>

        <div className="summary receipt panel">
          <h2>
            What happened
            <span className="summary-sub">{dates}</span>
          </h2>
          <p className="figure-value">
            {week.actual_dc_qc.toFixed(0)} <small>cases</small>
          </p>
          {cell && (
            <>
              <dl className="facts">
                <div>
                  <dt>Forecast {lead}</dt>
                  <dd>{formatWhole(cell.quantiles.q50)}</dd>
                </div>
                <div>
                  <dt>Likely range</dt>
                  <dd>
                    {formatWhole(cell.quantiles.q10)} to {formatWhole(cell.quantiles.q90)}
                  </dd>
                </div>
              </dl>
              <p className="receipt-foot">
                <strong>
                  {miss === 0
                    ? "The forecast matched."
                    : `The forecast was ${Math.abs(miss)} ${Math.abs(miss) === 1 ? "case" : "cases"} too ${miss < 0 ? "low" : "high"}.`}
                </strong>{" "}
                The real count was {isInRange ? "inside" : "outside"} its likely range.
              </p>
            </>
          )}
        </div>

        <div className="stage-main panel">
          <FanChart
            points={points}
            ariaLabel={`Reported weekly cases and ${label} forecasts made ${lead}, October 2024 to May 2025. Use the week slider to read each value.`}
            seriesClassName={seriesClass(replayModel)}
            medianLabel={`Forecast made ${lead}`}
            selectedIndex={weekIndex}
            onSelect={selectWeek}
            eventIndex={eventIndex < 0 ? null : eventIndex}
            eventLabel="Outbreak declared"
          />
        </div>
      </div>

      <NextStep to="sensitivity" title="What makes the forecast move?">
        Change recent cases or the weather and see what the model does.
      </NextStep>

      <Disclosure
        label="Options and exact numbers"
        hint="Compare models, choose how early the forecast was made, and read the notes."
      >
        <div className="toolbar">
          <SelectField
            label="Model"
            options={replay.models_included.map((key) => ({ value: key, label: replayModelLabel(key) }))}
            value={replayModel}
            onChange={(value) => onChange({ replayModel: value })}
          />
          <SegmentedControl
            label="Weeks before"
            options={replay.horizons.map((h) => ({ value: h, label: String(h), ariaLabel: weeksAhead(h) }))}
            value={replayHorizon}
            onChange={(value) => onChange({ replayHorizon: value })}
          />
          <SegmentedControl
            label="Alert level based on"
            options={THRESHOLD_WINDOWS}
            value={pidsrMode}
            onChange={(value) => onChange({ pidsrMode: value })}
          />
        </div>
        <TableScroll label="Model comparison for the selected week">
          <table>
            <caption>
              {weekName}, forecast {weeksAhead(replayHorizon)}. Observed {week.actual_dc_qc.toFixed(0)}, alert level{" "}
              {formatCases(thresholdsFor(week).alert_threshold)}, epidemic level{" "}
              {formatCases(thresholdsFor(week).epidemic_threshold)}.
            </caption>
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
        <h3>Notes</h3>
        <ul className="notes">
          {afterPeak && (
            <li>
              Two weeks after the peak, cases fell to {afterPeak.actual_dc_qc.toFixed(0)}. Kulambo-TL had forecast{" "}
              {afterPeak.forecasts.kulambo_tl?.h2.quantiles.q50.toFixed(2)}, because its scaling carried the size of the
              spike forward and multiplied it.
            </li>
          )}
          <li>
            LightGBM ran here without weather. That is a different setup from the one behind the forecast in step 1.
          </li>
          <li>
            The city declared an outbreak on {formatDate(replay.reference_event_date)}. No model saw that, and this
            replay says nothing about what any response achieved.
          </li>
          <li>Chronos-2 was trained by its publisher on data that may overlap this period.</li>
        </ul>
      </Disclosure>
    </section>
  );
}
