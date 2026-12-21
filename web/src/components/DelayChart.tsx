import { useState } from "react";

export interface DelaySeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  values: [number, number, number]; // d=0, d=1, d=2 WIS(1-4)
}

interface DelayChartProps {
  series: DelaySeries[];
}

const SVG_W = 760;
const SVG_H = 310;
const PAD = { top: 26, right: 175, bottom: 42, left: 52 };
const MIN_LABEL_GAP = 14;

interface EndLabelItem {
  id: string;
  label: string;
  rawY: number;
  y: number;
  color: string;
}

function resolveLabelCollisions(items: EndLabelItem[], minY: number, maxY: number): EndLabelItem[] {
  const sorted = [...items].sort((a, b) => a.rawY - b.rawY);
  // Iterative forward/backward push-apart clamped strictly inside plot bounds.
  for (let pass = 0; pass < 4; pass += 1) {
    for (let i = 1; i < sorted.length; i += 1) {
      if (sorted[i].y - sorted[i - 1].y < MIN_LABEL_GAP) {
        const overlap = MIN_LABEL_GAP - (sorted[i].y - sorted[i - 1].y);
        sorted[i - 1].y -= overlap / 2;
        sorted[i].y += overlap / 2;
      }
    }
    if (sorted.length > 0 && sorted[0].y < minY) {
      sorted[0].y = minY;
    }
    for (let i = 1; i < sorted.length; i += 1) {
      if (sorted[i].y - sorted[i - 1].y < MIN_LABEL_GAP) {
        sorted[i].y = sorted[i - 1].y + MIN_LABEL_GAP;
      }
    }
    if (sorted.length > 0 && sorted[sorted.length - 1].y > maxY) {
      sorted[sorted.length - 1].y = maxY;
      for (let i = sorted.length - 2; i >= 0; i -= 1) {
        if (sorted[i + 1].y - sorted[i].y < MIN_LABEL_GAP) {
          sorted[i].y = sorted[i + 1].y - MIN_LABEL_GAP;
        }
      }
    }
    if (sorted.length > 0 && sorted[0].y < minY) {
      sorted[0].y = minY;
    }
  }
  return sorted;
}

export function DelayChart({ series }: DelayChartProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  if (series.length === 0) return null;

  const allVals = series.flatMap((s) => s.values);
  const minVal = Math.max(0, Math.floor((Math.min(...allVals) - 4) / 5) * 5);
  const maxVal = Math.ceil((Math.max(...allVals) + 4) / 5) * 5;
  const range = Math.max(10, maxVal - minVal);

  const plotW = SVG_W - PAD.left - PAD.right;
  const plotH = SVG_H - PAD.top - PAD.bottom;

  const xFor = (dIdx: number): number => PAD.left + (dIdx / 2) * plotW;
  const yFor = (v: number): number => PAD.top + plotH - ((v - minVal) / range) * plotH;

  const yTicks = 5;
  const tickValues = Array.from({ length: yTicks }, (_, i) => minVal + (i / (yTicks - 1)) * range);

  const endLabels = resolveLabelCollisions(
    series.map((s) => {
      const ry = yFor(s.values[2]);
      return {
        id: s.id,
        label: `${s.label} (${s.values[2].toFixed(1)})`,
        rawY: ry,
        y: ry,
        color: s.color,
      };
    }),
    PAD.top + 6,
    PAD.top + plotH + 2
  );

  const xEnd = xFor(2);

  return (
    <div className="chart-wrapper">
      <svg
        className="chart-svg"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label="Reporting delay sensitivity line chart comparing WIS(1-4) across 0, 1, and 2 week surveillance lag"
        onMouseLeave={() => setHoveredId(null)}
      >
        {tickValues.map((tv) => (
          <g key={tv}>
            <line
              x1={PAD.left}
              y1={yFor(tv)}
              x2={SVG_W - PAD.right}
              y2={yFor(tv)}
              stroke="#e4e0d8"
              strokeWidth={1}
            />
            <text
              x={PAD.left - 8}
              y={yFor(tv) + 4}
              textAnchor="end"
              fontSize={11}
              fill="#57606a"
              style={{ fontVariantNumeric: "tabular-nums" }}
            >
              {tv.toFixed(0)}
            </text>
          </g>
        ))}

        <text x={PAD.left} y={14} fontSize={11} fill="#57606a">
          WIS (h = 1-4, lower is better)
        </text>

        {["d = 0 wks", "d = 1 wk", "d = 2 wks"].map((label, idx) => (
          <g key={label}>
            <line
              x1={xFor(idx)}
              y1={PAD.top}
              x2={xFor(idx)}
              y2={PAD.top + plotH}
              stroke="#ece8df"
              strokeWidth={1}
            />
            <text x={xFor(idx)} y={PAD.top + plotH + 20} textAnchor="middle" fontSize={11.5} fill="#171a1c" fontWeight={500}>
              {label}
            </text>
          </g>
        ))}

        {series.map((s) => {
          const d = `M ${xFor(0).toFixed(1)} ${yFor(s.values[0]).toFixed(1)} L ${xFor(1).toFixed(1)} ${yFor(s.values[1]).toFixed(1)} L ${xFor(2).toFixed(1)} ${yFor(s.values[2]).toFixed(1)}`;
          const isActive = hoveredId === null || hoveredId === s.id;
          return (
            <g
              key={s.id}
              opacity={isActive ? 1 : 0.25}
              onMouseEnter={() => setHoveredId(s.id)}
              style={{ cursor: "pointer" }}
            >
              <path
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={hoveredId === s.id || s.id === "lightgbm" || s.id === "ridge" ? 2.6 : 1.8}
                strokeDasharray={s.dashed ? "5 4" : undefined}
              />
              {s.values.map((v, i) => (
                <circle key={i} cx={xFor(i)} cy={yFor(v)} r={3.6} fill={s.color} stroke="#ffffff" strokeWidth={1.2}>
                  <title>
                    {s.label} (d={i}w): WIS {v.toFixed(2)}
                  </title>
                </circle>
              ))}
            </g>
          );
        })}

        {endLabels.map((lbl) => {
          const isOffset = Math.abs(lbl.y - lbl.rawY) > 1.5;
          const isDimmed = hoveredId !== null && hoveredId !== lbl.id;
          return (
            <g
              key={lbl.id}
              opacity={isDimmed ? 0.3 : 1}
              style={{ cursor: "pointer" }}
              onMouseEnter={() => setHoveredId(lbl.id)}
            >
              {isOffset && (
                <line
                  x1={xEnd + 5}
                  y1={lbl.rawY}
                  x2={xEnd + 13}
                  y2={lbl.y}
                  stroke={lbl.color}
                  strokeWidth={1}
                  strokeOpacity={0.6}
                />
              )}
              <text
                x={xEnd + (isOffset ? 16 : 10)}
                y={lbl.y + 3.5}
                fontSize={10.5}
                fontWeight={hoveredId === lbl.id || lbl.id === "lightgbm" || lbl.id === "ridge" ? 600 : 400}
                fill={lbl.color}
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {lbl.label}
              </text>
            </g>
          );
        })}

        <line
          x1={PAD.left}
          y1={PAD.top + plotH}
          x2={SVG_W - PAD.right}
          y2={PAD.top + plotH}
          stroke="#cec7b8"
          strokeWidth={1}
        />
      </svg>
    </div>
  );
}
