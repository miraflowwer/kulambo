import { useRef } from "react";
import { useElementWidth } from "../../hooks/useElementWidth.ts";
import { linePath, spreadLabels } from "./scale.ts";

export interface DelaySeries {
  id: string;
  label: string;
  className: string;
  /** WIS for horizons 1-4 with 0, 1, and 2 weeks of reporting delay. */
  values: [number, number, number];
}

const NARROW_WIDTH = 560;
const LABEL_GAP = 18;
const DELAY_LABELS = ["No delay", "1 week", "2 weeks"];

export function DelayChart({ series }: { series: DelaySeries[] }) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const width = useElementWidth(frameRef);
  const isNarrow = width < NARROW_WIDTH;
  const height = isNarrow ? 340 : 380;
  const pad = { top: 36, right: isNarrow ? 128 : 190, bottom: 40, left: 36 };
  const plotBottom = height - pad.bottom;

  const values = series.flatMap((s) => s.values);
  const min = Math.floor((Math.min(...values) - 2) / 10) * 10;
  const max = Math.ceil((Math.max(...values) + 1) / 10) * 10;
  const xFor = (index: number) => pad.left + 12 + (index / 2) * (width - pad.left - pad.right - 12);
  const yFor = (value: number) => plotBottom - ((value - min) / (max - min)) * (plotBottom - pad.top);
  const ticks = Array.from({ length: (max - min) / 10 + 1 }, (_, i) => min + i * 10);
  const labelY = spreadLabels(series.map((s) => yFor(s.values[2])), LABEL_GAP, pad.top, plotBottom);

  return (
    <figure className="chart">
      <div ref={frameRef} className="chart-frame">
        <svg
          width={width}
          height={height}
          role="img"
          aria-label="WIS with no reporting delay, one week, and two weeks for each model. Every model scores worse as delay grows. Exact values are in the table below."
        >
          <text className="chart-axis-title" x={0} y={14}>
            WIS, 1 to 4 weeks ahead (lower is better)
          </text>
          {ticks.map((tick) => (
            <g key={tick}>
              <line className="chart-grid" x1={pad.left} x2={xFor(2)} y1={yFor(tick)} y2={yFor(tick)} />
              <text className="chart-tick" x={pad.left - 8} y={yFor(tick) + 4} textAnchor="end">
                {tick}
              </text>
            </g>
          ))}
          {DELAY_LABELS.map((label, i) => (
            <text key={label} className="chart-tick" x={xFor(i)} y={plotBottom + 24} textAnchor="middle">
              {label}
            </text>
          ))}
          {series.map((s, index) => (
            <g key={s.id} className={s.className}>
              <path className="line-median" d={linePath(s.values.map((v, i) => [xFor(i), yFor(v)] as const))} />
              {s.values.map((v, i) => (
                <circle key={DELAY_LABELS[i]} className="dot-median" cx={xFor(i)} cy={yFor(v)} r={4} />
              ))}
              <path className="chart-leader" d={`M${xFor(2) + 7} ${yFor(s.values[2])}L${xFor(2) + 18} ${labelY[index]}`} />
              <text className="chart-end-label" x={xFor(2) + 22} y={labelY[index] + 4.5}>
                {s.label} {s.values[2].toFixed(isNarrow ? 1 : 2)}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </figure>
  );
}
