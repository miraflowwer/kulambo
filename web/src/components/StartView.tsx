import { ArrowRight } from "lucide-react";
import { formatPercent, formatWhole } from "../lib/format.ts";
import { SELECTED_ENTRY_KEY } from "../lib/models.ts";
import { isReplayWeek, REPLAY_AFTER_PEAK_WEEK, REPLAY_PEAK_WEEK } from "../lib/replayWeeks.ts";
import { type ViewId, viewHref } from "../lib/views.ts";
import type { Feb2025ReplayTrace, HoldoutScorecard } from "../types/data.ts";
import { DemoVideo } from "./DemoVideo.tsx";
import { ViewHeader } from "./ui/ViewHeader.tsx";

interface StartViewProps {
  replay: Feb2025ReplayTrace;
  scorecard: HoldoutScorecard;
}

interface Finding {
  title: string;
  detail: string;
  to: ViewId;
  link: string;
}

function peakWeek(replay: Feb2025ReplayTrace) {
  const peak = replay.weeks.find((week) => isReplayWeek(week, REPLAY_PEAK_WEEK));
  return { peak, peakForecast: peak?.forecasts.lightgbm?.h2.quantiles.q50 };
}

export function StartView({ replay, scorecard }: StartViewProps) {
  const { peak, peakForecast } = peakWeek(replay);
  return (
    <section aria-labelledby="view-heading" className="start">
      <div className="start-intro">
        <ViewHeader title="Could the city have" accent="seen it coming?">
          {peak && peakForecast !== undefined ? (
            <>
              Two weeks before the worst week of early 2025, the forecast pointed to{" "}
              <strong>{formatWhole(peakForecast)}</strong> dengue cases. Quezon City got{" "}
              <strong>{formatWhole(peak.actual_dc_qc)}</strong>. A forecast can help, but only if you know where it fails.
            </>
          ) : (
            "A dengue forecast can help, but only if you know where it fails."
          )}
        </ViewHeader>
        <a className="button button-primary button-large button-disc" href={viewHref("snapshot")}>
          Open the forecast
          <ArrowRight size={20} aria-hidden="true" />
        </a>
      </div>

      <DemoVideo />

      <h2 className="start-heading">What the test showed</h2>
      <ul role="list" className="findings">
        {findings(replay, scorecard).map((finding) => (
          <li key={finding.title}>
            <h3>{finding.title}</h3>
            <p>{finding.detail}</p>
            <a href={viewHref(finding.to)}>{finding.link}</a>
          </li>
        ))}
      </ul>
      <p className="block-note">
        The outbreak forecasts ran without weather data. The range results come from the setup on the Forecast page.
      </p>
    </section>
  );
}

function findings(replay: Feb2025ReplayTrace, scorecard: HoldoutScorecard): Finding[] {
  const { peak, peakForecast } = peakWeek(replay);
  const after = replay.weeks.find((week) => isReplayWeek(week, REPLAY_AFTER_PEAK_WEEK));
  const afterForecast = after?.forecasts.lightgbm?.h2.quantiles.q50;
  const coverage = scorecard.primary_delay0_leaderboard.find((row) => row.entry_key === SELECTED_ENTRY_KEY)?.cov80_h1_4;
  const busyCoverage = scorecard.results.lightgbm.retrospective_zero.h1_4.cov80_top_quartile;

  const list: Finding[] = [];
  if (peak && peakForecast !== undefined) {
    list.push({
      title: "It missed the peak",
      detail: `Cases reached ${formatWhole(peak.actual_dc_qc)} in the worst week. The forecast made two weeks earlier said ${formatWhole(peakForecast)}.`,
      to: "replay",
      link: "Replay the outbreak",
    });
  }
  if (after && afterForecast !== undefined) {
    list.push({
      title: "It came close after the peak",
      detail: `Two weeks later, cases fell to ${formatWhole(after.actual_dc_qc)}. The forecast for that week was ${formatWhole(afterForecast)}.`,
      to: "replay",
      link: "Compare week by week",
    });
  }
  if (coverage !== undefined) {
    list.push({
      title: "It was too sure when cases were high",
      detail: `Its likely range held the real count ${formatPercent(coverage)} of the time in 2024 and 2025, but only ${formatPercent(busyCoverage)} in the busiest quarter of weeks.`,
      to: "benchmark",
      link: "See every model's score",
    });
  }
  return list;
}
