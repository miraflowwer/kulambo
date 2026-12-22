import { useMemo, useState } from "react";
import { formatDate, formatPercent, formatSigned } from "../../lib/format.ts";
import { CHRONOS_NOTE, modelLabel, regimeLabel, SELECTED_ENTRY_KEY, seriesClass } from "../../lib/models.ts";
import type { HoldoutScorecard, LeaderboardRow } from "../../types/data.ts";
import { BarList } from "../charts/BarList.tsx";
import { DelayChart, type DelaySeries } from "../charts/DelayChart.tsx";
import { Notice } from "../ui/Notice.tsx";
import { SortHeader, TableScroll } from "../ui/Table.tsx";

type SortKey = "wis_h1_4" | "wis_h5_8" | "cov80_h1_4" | "cov90_h1_4" | "mase_h1_4" | "epi_fa_per_yr_std";

const HIGHER_FIRST: ReadonlySet<SortKey> = new Set(["cov80_h1_4", "cov90_h1_4"]);
const WEATHER_REGIMES = ["retrospective_zero", "min_realistic", "conservative_lgu"] as const;
const CASES_ONLY_REGIMES = ["holdout_delay_0", "holdout_delay_1", "holdout_delay_2"] as const;
const DELAY_MODELS = [
  { id: "seasonal_naive", regimes: CASES_ONLY_REGIMES },
  { id: "kulambo_tl", regimes: CASES_ONLY_REGIMES },
  { id: "lightgbm", regimes: WEATHER_REGIMES },
  { id: "ridge", regimes: WEATHER_REGIMES },
  { id: "chronos2", regimes: CASES_ONLY_REGIMES },
];

function entryName(row: LeaderboardRow): string {
  return modelLabel(row.model);
}

function barClass(row: LeaderboardRow): string {
  return row.entry_key === SELECTED_ENTRY_KEY || row.model === "kulambo_tl" ? seriesClass(row.model) : "series-other";
}

export function BenchmarkTab({ scorecard }: { scorecard: HoldoutScorecard }) {
  const [sortKey, setSortKey] = useState<SortKey>("wis_h1_4");
  const [ascending, setAscending] = useState(true);
  const entries = scorecard.primary_delay0_leaderboard;

  const sortedRows = useMemo(
    () => [...entries].sort((a, b) => (a[sortKey] - b[sortKey]) * (ascending ? 1 : -1)),
    [entries, sortKey, ascending]
  );
  const handleSort = (key: SortKey) => {
    setAscending(key === sortKey ? !ascending : !HIGHER_FIRST.has(key));
    setSortKey(key);
  };

  const maxWis = Math.max(...entries.map((row) => row.wis_h1_4));
  const barsFor = (deployable: boolean) =>
    entries
      .filter((row) => row.is_browser_deployable === deployable)
      .sort((a, b) => a.wis_h1_4 - b.wis_h1_4)
      .map((row) => ({
        id: row.entry_key,
        label: entryName(row),
        note:
          row.entry_key === SELECTED_ENTRY_KEY
            ? `${regimeLabel(row.regime)}. Selected browser model`
            : regimeLabel(row.regime),
        value: row.wis_h1_4,
        display: row.wis_h1_4.toFixed(2),
        className: barClass(row),
      }));

  const delaySeries: DelaySeries[] = DELAY_MODELS.map(({ id, regimes }) => ({
    id,
    label: modelLabel(id),
    className: seriesClass(id),
    values: regimes.map((regime) => scorecard.results[id][regime].h1_4.wis) as [number, number, number],
  }));
  const delayOf = (id: string) => delaySeries.find((s) => s.id === id)!.values;
  const [lgb0, lgb1, lgb2] = delayOf("lightgbm");
  const [, ridge1, ridge2] = delayOf("ridge");

  const { candidate, best_deployable_local_baseline: baseline } = scorecard.winner_selection;
  const gate = scorecard.winner_selection.gate_vs_best_deployable_local;
  const bootstrap = scorecard.pairwise_comparisons_kulambo_tl_d0[SELECTED_ENTRY_KEY].circular_block_bootstrap_h1_4;
  const chronos = entries.find((row) => row.model === "chronos2");
  const gateRows = [
    {
      rule: "At least 5% lower WIS than the best simpler model",
      result: `${formatSigned(gate.wis_reduction_pct, 2)}% (${candidate.wis_h1_4.toFixed(2)} against ${baseline.wis_h1_4.toFixed(2)})`,
      passed: gate.wis_reduction_pct >= 5,
    },
    {
      rule: "Improvement clear of chance (95% interval entirely below zero)",
      result: `${formatSigned(bootstrap.mean_diff, 2)} [${bootstrap.ci95_low.toFixed(2)}, ${bootstrap.ci95_high.toFixed(2)}]`,
      passed: gate.ci95_excludes_zero && bootstrap.mean_diff < 0,
    },
    { rule: "80% range holds 74% to 86% of weeks", result: formatPercent(candidate.cov80_h1_4), passed: gate.cov80_within_6pp },
    { rule: "90% range holds 84% to 96% of weeks", result: formatPercent(candidate.cov90_h1_4), passed: gate.cov90_within_6pp },
    {
      rule: "No more false epidemic alarms than the simpler model",
      result: `${candidate.false_alarms_per_year_std.toFixed(3)} a year against ${baseline.false_alarms_per_year_std.toFixed(3)}`,
      passed: gate.false_alarms_not_worse,
    },
  ];

  return (
    <section aria-labelledby="benchmark-heading">
      <div className="view-header">
        <h1 id="benchmark-heading">
          Which model forecast best <span className="serif">in 2024 and 2025</span>
        </h1>
        <p>
          All models forecast {formatDate(scorecard.splits.holdout_start)} to {formatDate(scorecard.splits.holdout_end)}{" "}
          once, under rules fixed beforehand.
        </p>
      </div>

      <div className="stage">
        <aside className="summary panel" aria-label="How to read the score">
          <h2>Reading the score</h2>
          <p>
            <strong>WIS</strong> (weighted interval score) rewards a range that is narrow and still contains the observed
            count. It is measured in cases, and lower is better.
          </p>
          <p>
            <strong>Score and eligibility are separate.</strong> {chronos && `Chronos-2 scored best at ${chronos.wis_h1_4.toFixed(2)},`}{" "}
            but it is too large for a browser. LightGBM scored best among the models that can run here, at{" "}
            {baseline.wis_h1_4.toFixed(2)}.
          </p>
          <p>
            <strong>Kulambo-TL</strong>, the model built for this project, scored {candidate.wis_h1_4.toFixed(2)} and was
            not selected.
          </p>
        </aside>
        <div className="stage-main panel">
          <h2 className="chart-heading">WIS, 1 to 4 weeks ahead, no reporting delay</h2>
          <h3 id="bars-browser">Can run in the browser</h3>
          <BarList items={barsFor(true)} max={maxWis} />
          <h3 id="bars-server">Server only</h3>
          <BarList items={barsFor(false)} max={maxWis} />
        </div>
      </div>

      <Notice tone="warn" title="Chronos-2 may have seen this period during training">
        <p>{CHRONOS_NOTE}</p>
      </Notice>

      <section className="block panel" aria-labelledby="gate-heading">
        <h2 id="gate-heading">Why Kulambo-TL was not selected</h2>
        <p className="block-intro">
          It needed to pass every check below, all set before the test. It passed none. The interval for the difference includes
          zero, so the exact size of the gap to LightGBM is uncertain.
        </p>
        <TableScroll label="Selection checks">
          <table>
            <thead>
              <tr>
                <th scope="col">Check</th>
                <th scope="col">Kulambo-TL result</th>
                <th scope="col">Passed</th>
              </tr>
            </thead>
            <tbody>
              {gateRows.map((row) => (
                <tr key={row.rule}>
                  <th scope="row">{row.rule}</th>
                  <td>{row.result}</td>
                  <td>{row.passed ? "Yes" : "No"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </section>

      <section className="block panel" aria-labelledby="delay-heading">
        <h2 id="delay-heading">Late reports make every forecast worse</h2>
        <p className="block-intro">
          Case reports often arrive a week or two late. A two-week delay raises LightGBM&apos;s score by{" "}
          {(lgb2 - lgb0).toFixed(2)}. With one or two weeks of delay, Ridge does better ({ridge1.toFixed(2)} and{" "}
          {ridge2.toFixed(2)}) than LightGBM ({lgb1.toFixed(2)} and {lgb2.toFixed(2)}).
        </p>
        <DelayChart series={delaySeries} />
        <TableScroll label="WIS by reporting delay">
          <table>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" className="num">No delay</th>
                <th scope="col" className="num">1 week</th>
                <th scope="col" className="num">2 weeks</th>
                <th scope="col" className="num">Cost of 2 weeks</th>
              </tr>
            </thead>
            <tbody>
              {delaySeries.map((s) => (
                <tr key={s.id}>
                  <th scope="row">{s.label}</th>
                  {s.values.map((value, i) => (
                    <td key={i} className="num">
                      {value.toFixed(2)}
                    </td>
                  ))}
                  <td className="num">{formatSigned(s.values[2] - s.values[0], 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </section>

      <section className="block panel" aria-labelledby="results-heading">
        <h2 id="results-heading">Full results with no reporting delay</h2>
        <p className="block-intro">
          Select a column heading to sort. Coverage is the share of weeks that fell inside the range, so 80% and 90% are
          the targets. MASE compares the median with last year&apos;s count, and lower is better.
        </p>
        <TableScroll label="Full holdout results">
          <table>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Runs in browser</th>
                <SortHeader label="WIS, 1-4 weeks" sortKey="wis_h1_4" active={sortKey} ascending={ascending} onSort={handleSort} />
                <SortHeader label="WIS, 5-8 weeks" sortKey="wis_h5_8" active={sortKey} ascending={ascending} onSort={handleSort} />
                <SortHeader label="80% coverage" sortKey="cov80_h1_4" active={sortKey} ascending={ascending} onSort={handleSort} />
                <SortHeader label="90% coverage" sortKey="cov90_h1_4" active={sortKey} ascending={ascending} onSort={handleSort} />
                <SortHeader label="MASE" sortKey="mase_h1_4" active={sortKey} ascending={ascending} onSort={handleSort} />
                <SortHeader label="False alarms a year" sortKey="epi_fa_per_yr_std" active={sortKey} ascending={ascending} onSort={handleSort} />
              </tr>
            </thead>
            <tbody>
              {sortedRows.map((row) => (
                <tr key={row.entry_key} data-selected={row.entry_key === SELECTED_ENTRY_KEY ? "" : undefined}>
                  <th scope="row">
                    {entryName(row)}
                    <span className="cell-note">
                      {regimeLabel(row.regime)}
                      {row.entry_key === SELECTED_ENTRY_KEY && ". Selected browser model"}
                    </span>
                  </th>
                  <td>{row.is_browser_deployable ? "Yes" : "No"}</td>
                  <td className="num strong">{row.wis_h1_4.toFixed(2)}</td>
                  <td className="num">{row.wis_h5_8.toFixed(2)}</td>
                  <td className="num">{formatPercent(row.cov80_h1_4)}</td>
                  <td className="num">{formatPercent(row.cov90_h1_4)}</td>
                  <td className="num">{row.mase_h1_4.toFixed(3)}</td>
                  <td className="num">{row.epi_fa_per_yr_std.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
        <p className="block-note">
          Two years held only two epidemic periods, so the alarm figures move in large steps. Coverage also weakens for
          weeks further ahead, and in the busiest quarter of weeks LightGBM&apos;s 80% range held only{" "}
          {formatPercent(scorecard.results.lightgbm.retrospective_zero.h1_4.cov80_top_quartile)}. Protocol commit {scorecard.protocol_commit}.
        </p>
      </section>
    </section>
  );
}
