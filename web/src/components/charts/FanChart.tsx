import { type PointerEvent, useRef, useState } from "react";
import { useElementWidth } from "../../hooks/useElementWidth.ts";
import { formatCases } from "../../lib/format.ts";
import type { Quantile5 } from "../../types/data.ts";
import { linePath, niceMax, spreadLabels } from "./scale.ts";

export interface FanChartPoint {
  id: string;
  /** Short axis label such as W01. */
  label: string;
  year: number;
  /** Full description for the readout below the plot. */
  description: string;
  /** q05, q10, q50, q90, q95. Omitted for weeks that only have an observation. */
  forecast?: Quantile5;
  observed?: number;
  baseline?: number;
  alert?: number;
  epidemic?: number;
}

interface FanChartProps {
  points: FanChartPoint[];
  ariaLabel: string;
  seriesClassName: string;
  medianLabel: string;
  selectedIndex: number;
  onSelect: (index: number) => void;
  baselineLabel?: string;
  eventIndex?: number | null;
  eventLabel?: string;
}

const NARROW_WIDTH = 560;
const MIN_TICK_GAP = 44;
const THRESHOLD_LABEL_GAP = 17;
/** Below this spacing, a dot on every week would hide the line, so only the selected week gets one. */
const MIN_DOT_GAP = 16;
const Y_TICKS = 4;

export function FanChart({
  points,
  ariaLabel,
  seriesClassName,
  medianLabel,
  selectedIndex,
  onSelect,
  baselineLabel,
  eventIndex = null,
  eventLabel,
}: FanChartProps) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const width = useElementWidth(frameRef);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);

  const isNarrow = width < NARROW_WIDTH;
  const height = isNarrow ? 300 : 380;
  const pad = { top: 48, right: 16, bottom: 48, left: 44 };
  const plotWidth = Math.max(80, width - pad.left - pad.right);
  const plotHeight = height - pad.top - pad.bottom;
  const plotBottom = pad.top + plotHeight;

  const yMax = niceMax(
    Math.max(
      ...points.flatMap((p) => [p.forecast?.[4] ?? 0, p.observed ?? 0, p.baseline ?? 0, p.alert ?? 0, p.epidemic ?? 0])
    )
  );
  const step = plotWidth / Math.max(1, points.length);
  const xFor = (index: number) => pad.left + step * (index + 0.5);
  const yFor = (value: number) => plotBottom - (Math.max(0, value) / yMax) * plotHeight;

  const series = (pick: (p: FanChartPoint) => number | undefined) =>
    linePath(
      points.map((p, i) => {
        const value = pick(p);
        return value === undefined ? null : ([xFor(i), yFor(value)] as const);
      })
    );
  const band = (low: 0 | 1, high: 3 | 4) => {
    const rows = points.flatMap((p, i) => (p.forecast ? [{ x: xFor(i), q: p.forecast }] : []));
    if (rows.length === 0) return "";
    const upper = rows.map((r) => `${r.x.toFixed(1)} ${yFor(r.q[high]).toFixed(1)}`);
    const lower = rows.map((r) => `${r.x.toFixed(1)} ${yFor(r.q[low]).toFixed(1)}`).reverse();
    return `M${[...upper, ...lower].join("L")}Z`;
  };

  const indexAt = (event: PointerEvent<SVGSVGElement>) => {
    const x = event.clientX - event.currentTarget.getBoundingClientRect().left - pad.left;
    return Math.min(points.length - 1, Math.max(0, Math.floor(x / step)));
  };
  const handleMove = (event: PointerEvent<SVGSVGElement>) => {
    const index = indexAt(event);
    if (event.pointerType === "mouse" && event.buttons === 0) setHoverIndex(index);
    else if (index !== selectedIndex) onSelect(index);
  };

  const shown = points[hoverIndex ?? selectedIndex] ?? points[0];
  const hasObserved = points.some((p) => p.observed !== undefined);
  const hasBaseline = points.some((p) => p.baseline !== undefined);
  const thresholds = (["epidemic", "alert"] as const).flatMap((key) => {
    const last = [...points].reverse().find((p) => p[key] !== undefined);
    const value = last?.[key];
    return value === undefined ? [] : [{ key, value }];
  });
  // Labels sit at the right edge, so leave them to the legend and readout when observed data is there.
  const endsWithObserved = points[points.length - 1]?.observed !== undefined;
  const thresholdLabelY = spreadLabels(
    thresholds.map(({ value }) => yFor(value) - 7),
    THRESHOLD_LABEL_GAP,
    pad.top + 10,
    plotBottom - 5
  );
  const tickEvery = Math.max(1, Math.ceil(MIN_TICK_GAP / step));
  const eventX = eventIndex === null ? null : xFor(eventIndex);

  return (
    <figure className={`chart ${seriesClassName}`}>
      <div ref={frameRef} className="chart-frame">
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={ariaLabel}
          onPointerDown={(event) => {
            setHoverIndex(null);
            onSelect(indexAt(event));
          }}
          onPointerMove={handleMove}
          onPointerLeave={() => setHoverIndex(null)}
        >
          <text className="chart-axis-title" x={0} y={14}>
            Weekly dengue cases
          </text>
          {Array.from({ length: Y_TICKS + 1 }, (_, i) => (yMax / Y_TICKS) * i).map((tick) => (
            <g key={tick}>
              <line className="chart-grid" x1={pad.left} x2={width - pad.right} y1={yFor(tick)} y2={yFor(tick)} />
              <text className="chart-tick" x={pad.left - 8} y={yFor(tick) + 4} textAnchor="end">
                {Math.round(tick)}
              </text>
            </g>
          ))}

          <rect
            className="chart-selected"
            x={xFor(selectedIndex) - step / 2}
            y={pad.top}
            width={step}
            height={plotHeight}
          />
          {hoverIndex !== null && (
            <line className="chart-crosshair" x1={xFor(hoverIndex)} x2={xFor(hoverIndex)} y1={pad.top} y2={plotBottom} />
          )}
          {eventX !== null && (
            <g>
              <line className="chart-event" x1={eventX} x2={eventX} y1={pad.top - 8} y2={plotBottom} />
              <text
                className="chart-event-label"
                x={eventX}
                y={pad.top - 14}
                textAnchor={eventX > width - 90 ? "end" : eventX < 90 ? "start" : "middle"}
              >
                {eventLabel}
              </text>
            </g>
          )}

          <g key={`${seriesClassName}-${medianLabel}`} className="chart-series">
            <path className="fan-90" d={band(0, 4)} />
            <path className="fan-80" d={band(1, 3)} />
            <path className="line-threshold" data-level="alert" d={series((p) => p.alert)} />
            <path className="line-threshold" data-level="epidemic" d={series((p) => p.epidemic)} />
            <path className="line-baseline" d={series((p) => p.baseline)} />
            <path className="line-observed" d={series((p) => p.observed)} />
            <path className="line-median" d={series((p) => p.forecast?.[2])} />
            {points.map((p, i) => (
              <g key={p.id}>
                {p.observed !== undefined && (step >= MIN_DOT_GAP || i === selectedIndex) && (
                  <circle className="dot-observed" cx={xFor(i)} cy={yFor(p.observed)} r={i === selectedIndex ? 5 : 3} />
                )}
                {p.forecast && (step >= MIN_DOT_GAP || i === selectedIndex) && (
                  <circle className="dot-median" cx={xFor(i)} cy={yFor(p.forecast[2])} r={i === selectedIndex ? 5.5 : 3} />
                )}
              </g>
            ))}
          </g>

          {!endsWithObserved && thresholds.map(({ key, value }, i) => (
            <text
              key={key}
              className="chart-threshold-label"
              x={width - pad.right - 4}
              y={thresholdLabelY[i]}
              textAnchor="end"
            >
              {key === "alert" ? "Alert" : "Epidemic"} level {value.toFixed(0)}
            </text>
          ))}

          <line className="chart-baseline" x1={pad.left} x2={width - pad.right} y1={plotBottom} y2={plotBottom} />
          {points.map((p, i) => {
            const isYearStart = i === 0 || points[i - 1].year !== p.year;
            return (
              <g key={p.id}>
                {i % tickEvery === 0 && (
                  <text className="chart-tick" x={xFor(i)} y={plotBottom + 20} textAnchor="middle">
                    {p.label}
                  </text>
                )}
                {isYearStart && (
                  <text className="chart-year" x={xFor(i) - Math.min(step / 2, 14)} y={plotBottom + 40}>
                    {p.year}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <figcaption className="chart-caption">
        <dl className="readout">
          <div className="readout-lead">
            <dt className="sr-only">Week</dt>
            <dd>{shown.description}</dd>
          </div>
          {shown.observed !== undefined && (
            <div>
              <dt>Observed</dt>
              <dd>{shown.observed.toFixed(0)}</dd>
            </div>
          )}
          {shown.forecast && (
            <>
              <div>
                <dt>Median</dt>
                <dd>{formatCases(shown.forecast[2])}</dd>
              </div>
              {shown.baseline !== undefined && (
                <div>
                  <dt>{baselineLabel}</dt>
                  <dd>{formatCases(shown.baseline)}</dd>
                </div>
              )}
              <div>
                <dt>80% range</dt>
                <dd>
                  {formatCases(shown.forecast[1])} to {formatCases(shown.forecast[3])}
                </dd>
              </div>
              <div>
                <dt>90% range</dt>
                <dd>
                  {formatCases(shown.forecast[0])} to {formatCases(shown.forecast[4])}
                </dd>
              </div>
            </>
          )}
          {shown.alert !== undefined && (
            <div>
              <dt>Alert level</dt>
              <dd>{formatCases(shown.alert)}</dd>
            </div>
          )}
          {shown.epidemic !== undefined && (
            <div>
              <dt>Epidemic level</dt>
              <dd>{formatCases(shown.epidemic)}</dd>
            </div>
          )}
        </dl>
        <ul className="legend">
          {hasObserved && <LegendItem className="line-observed" label="Observed" />}
          <LegendItem className="line-median" label={medianLabel} />
          {hasBaseline && baselineLabel && <LegendItem className="line-baseline" label={baselineLabel} />}
          <LegendItem className="fan-80" label="80% range" area />
          <LegendItem className="fan-90" label="90% range" area />
          {thresholds.length > 0 && <LegendItem className="line-threshold" label="Alert and epidemic levels" />}
        </ul>
      </figcaption>
    </figure>
  );
}

function LegendItem({ className, label, area = false }: { className: string; label: string; area?: boolean }) {
  return (
    <li>
      <svg width={26} height={12} aria-hidden="true">
        {area ? (
          <rect className={className} width={26} height={12} rx={2} />
        ) : (
          <path className={className} d="M0 6H26" />
        )}
      </svg>
      {label}
    </li>
  );
}
