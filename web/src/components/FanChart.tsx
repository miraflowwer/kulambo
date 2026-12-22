import { useState } from "react";

export interface FanChartPoint {
  label: string;
  sublabel?: string;
  q05: number;
  q10: number;
  q50: number;
  q90: number;
  q95: number;
  actual?: number;
  baselineQ50?: number;
  alertThreshold?: number;
  epidemicThreshold?: number;
}

interface FanChartProps {
  points: FanChartPoint[];
  ariaLabel: string;
  yAxisLabel?: string;
  highlightIndex?: number | null;
  eventMarkerIndex?: number | null;
  eventMarkerLabel?: string;
  showBaselineQ50?: boolean;
  baselineLabel?: string;
  medianLabel?: string;
  showActual?: boolean;
  onSelectIndex?: (index: number) => void;
}

const SVG_W = 760;
const SVG_H = 324;
const PAD = { top: 34, right: 36, bottom: 44, left: 52 };

function niceMax(value: number): number {
  if (value <= 0) return 100;
  const rough = value * 1.1;
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const norm = rough / mag;
  if (norm <= 1.2) return 1.2 * mag;
  if (norm <= 1.5) return 1.5 * mag;
  if (norm <= 2) return 2 * mag;
  if (norm <= 2.5) return 2.5 * mag;
  if (norm <= 3) return 3 * mag;
  if (norm <= 4) return 4 * mag;
  if (norm <= 5) return 5 * mag;
  if (norm <= 6) return 6 * mag;
  if (norm <= 8) return 8 * mag;
  return 10 * mag;
}

function buildPolygonPath(
  points: FanChartPoint[],
  xFor: (i: number) => number,
  yFor: (v: number) => number,
  upperKey: "q95" | "q90",
  lowerKey: "q05" | "q10"
): string {
  if (points.length === 0) return "";
  const upper = points.map((p, i) => `${i === 0 ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(p[upperKey]).toFixed(1)}`);
  const lower = [...points]
    .reverse()
    .map((p, revIdx) => {
      const i = points.length - 1 - revIdx;
      return `L ${xFor(i).toFixed(1)} ${yFor(p[lowerKey]).toFixed(1)}`;
    });
  return `${upper.join(" ")} ${lower.join(" ")} Z`;
}

function buildLinePath(
  points: FanChartPoint[],
  xFor: (i: number) => number,
  yFor: (v: number) => number,
  accessor: (p: FanChartPoint) => number | undefined
): string {
  let d = "";
  for (let i = 0; i < points.length; i += 1) {
    const val = accessor(points[i]);
    if (val === undefined || Number.isNaN(val)) continue;
    d += `${d === "" ? "M" : "L"} ${xFor(i).toFixed(1)} ${yFor(val).toFixed(1)} `;
  }
  return d.trim();
}

export function FanChart({
  points,
  ariaLabel,
  yAxisLabel = "Weekly cases",
  highlightIndex = null,
  eventMarkerIndex = null,
  eventMarkerLabel,
  showBaselineQ50 = false,
  baselineLabel = "Baseline q50",
  medianLabel = "Forecast q50",
  showActual = false,
  onSelectIndex,
}: FanChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (points.length === 0) {
    return null;
  }

  let rawMax = 50;
  for (const p of points) {
    rawMax = Math.max(
      rawMax,
      p.q95,
      p.actual ?? 0,
      showBaselineQ50 ? (p.baselineQ50 ?? 0) : 0,
      p.alertThreshold ?? 0,
      p.epidemicThreshold ?? 0
    );
  }
  const yMax = niceMax(rawMax);
  const plotW = SVG_W - PAD.left - PAD.right;
  const plotH = SVG_H - PAD.top - PAD.bottom;

  const xFor = (i: number): number =>
    points.length === 1 ? PAD.left + plotW / 2 : PAD.left + (i / (points.length - 1)) * plotW;
  const yFor = (v: number): number => PAD.top + plotH - (Math.max(0, v) / yMax) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * yMax));
  const fallbackIdx =
    highlightIndex !== null && highlightIndex >= 0 && highlightIndex < points.length ? highlightIndex : null;
  const activeIdx = hoverIdx ?? fallbackIdx;
  const activePt = activeIdx !== null ? points[activeIdx] : null;
  const tickStep = points.length > 14 ? Math.ceil(points.length / 8) : 1;

  // Keep event marker label strictly inside the clean top band above plot data.
  const markerX =
    eventMarkerIndex !== null && eventMarkerIndex >= 0 && eventMarkerIndex < points.length
      ? xFor(eventMarkerIndex)
      : null;
  const markerLabelX =
    markerX !== null ? Math.max(PAD.left + 125, Math.min(SVG_W - PAD.right - 82, markerX)) : 0;

  return (
    <div className="chart-wrapper">
      <svg
        className="chart-svg"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label={ariaLabel}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal gridlines */}
        {yTicks.map((tick) => {
          const y = yFor(tick);
          return (
            <g key={tick}>
              <line x1={PAD.left} y1={y} x2={SVG_W - PAD.right} y2={y} stroke="#e4e0d8" strokeWidth={1} />
              <text
                x={PAD.left - 8}
                y={y + 4}
                textAnchor="end"
                fontSize={11}
                fill="#57606a"
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {tick}
              </text>
            </g>
          );
        })}

        {/* Y-axis label in header band */}
        <text x={PAD.left} y={18} fontSize={11} fill="#57606a">
          {yAxisLabel}
        </text>

        {/* Event marker (display-only vertical line + non-overlapping header label) */}
        {markerX !== null && (
          <g>
            <line
              x1={markerX}
              y1={PAD.top - 6}
              x2={markerX}
              y2={PAD.top + plotH}
              stroke="#57606a"
              strokeWidth={1.25}
              strokeDasharray="4 4"
            />
            {eventMarkerLabel && (
              <g>
                <rect
                  x={markerLabelX - 80}
                  y={6}
                  width={160}
                  height={19}
                  rx={3}
                  fill="#f7f5f0"
                  stroke="#cec7b8"
                  strokeWidth={0.75}
                />
                <text
                  x={markerLabelX}
                  y={19}
                  textAnchor="middle"
                  fontSize={10.5}
                  fill="#171a1c"
                  fontWeight={600}
                >
                  {eventMarkerLabel}
                </text>
              </g>
            )}
          </g>
        )}

        {/* 90% and 80% uncertainty fans */}
        <path d={buildPolygonPath(points, xFor, yFor, "q95", "q05")} fill="rgba(15, 92, 92, 0.14)" />
        <path d={buildPolygonPath(points, xFor, yFor, "q90", "q10")} fill="rgba(15, 92, 92, 0.28)" />

        {/* Causal PIDSR threshold lines */}
        {points.some((p) => p.alertThreshold !== undefined) && (
          <path
            d={buildLinePath(points, xFor, yFor, (p) => p.alertThreshold)}
            fill="none"
            stroke="#b45309"
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
        )}
        {points.some((p) => p.epidemicThreshold !== undefined) && (
          <path
            d={buildLinePath(points, xFor, yFor, (p) => p.epidemicThreshold)}
            fill="none"
            stroke="#b91c1c"
            strokeWidth={1.5}
            strokeDasharray="3 3"
          />
        )}

        {/* Optional baseline q50 comparison line */}
        {showBaselineQ50 && (
          <path
            d={buildLinePath(points, xFor, yFor, (p) => p.baselineQ50)}
            fill="none"
            stroke="#57606a"
            strokeWidth={1.8}
            strokeDasharray="5 4"
          />
        )}

        {/* Median forecast q50 */}
        <path d={buildLinePath(points, xFor, yFor, (p) => p.q50)} fill="none" stroke="#0f5c5c" strokeWidth={2.4} />

        {/* Optional actual observed line */}
        {showActual && (
          <path d={buildLinePath(points, xFor, yFor, (p) => p.actual)} fill="none" stroke="#171a1c" strokeWidth={2} />
        )}

        {/* Highlight vertical crosshair */}
        {activeIdx !== null && (
          <line
            x1={xFor(activeIdx)}
            y1={PAD.top}
            x2={xFor(activeIdx)}
            y2={PAD.top + plotH}
            stroke="#0f5c5c"
            strokeWidth={1.25}
            strokeOpacity={0.45}
          />
        )}

        {/* Data dots */}
        {points.map((p, i) => {
          const isSelected = activeIdx === i;
          return (
            <g key={`${p.label}-${i}`}>
              {points.length <= 12 || isSelected ? (
                <circle
                  cx={xFor(i)}
                  cy={yFor(p.q50)}
                  r={isSelected ? 5 : 3.2}
                  fill="#0f5c5c"
                  stroke="#ffffff"
                  strokeWidth={1.4}
                />
              ) : null}
              {showActual && p.actual !== undefined && (points.length <= 12 || isSelected) && (
                <circle
                  cx={xFor(i)}
                  cy={yFor(p.actual)}
                  r={isSelected ? 4.8 : 2.8}
                  fill="#171a1c"
                  stroke="#ffffff"
                  strokeWidth={1.2}
                />
              )}
            </g>
          );
        })}

        {/* X-axis baseline & labels */}
        <line
          x1={PAD.left}
          y1={PAD.top + plotH}
          x2={SVG_W - PAD.right}
          y2={PAD.top + plotH}
          stroke="#cec7b8"
          strokeWidth={1}
        />
        {points.map((p, i) => {
          if (i % tickStep !== 0 && i !== points.length - 1) return null;
          return (
            <text
              key={`x-${p.label}-${i}`}
              x={xFor(i)}
              y={PAD.top + plotH + 18}
              textAnchor="middle"
              fontSize={11}
              fill={activeIdx === i ? "#0f5c5c" : "#57606a"}
              fontWeight={activeIdx === i ? 600 : 400}
              style={{ fontVariantNumeric: "tabular-nums" }}
            >
              {p.label}
            </text>
          );
        })}

        {/* Interactive invisible hit strips */}
        {points.map((p, i) => {
          const prevX = i === 0 ? PAD.left : (xFor(i - 1) + xFor(i)) / 2;
          const nextX = i === points.length - 1 ? SVG_W - PAD.right : (xFor(i) + xFor(i + 1)) / 2;
          return (
            <rect
              key={`hit-${p.label}-${i}`}
              x={prevX}
              y={PAD.top}
              width={Math.max(8, nextX - prevX)}
              height={plotH}
              fill="transparent"
              style={{ cursor: onSelectIndex ? "pointer" : "crosshair" }}
              onMouseEnter={() => setHoverIdx(i)}
              onClick={() => onSelectIndex?.(i)}
            />
          );
        })}
      </svg>

      {/* Dedicated non-overlapping inspector strip directly below the SVG */}
      <div className="chart-inspector tabular" aria-live="polite">
        {activePt ? (
          <>
            <span className="inspector-title">
              {activePt.label}
              {activePt.sublabel ? ` (${activePt.sublabel})` : ""}
            </span>
            {showActual && activePt.actual !== undefined && (
              <span className="inspector-stat">
                Actual: <strong>{activePt.actual.toFixed(0)}</strong>
              </span>
            )}
            <span className="inspector-stat">
              {medianLabel}: <strong>{activePt.q50.toFixed(1)}</strong>
            </span>
            {showBaselineQ50 && activePt.baselineQ50 !== undefined && (
              <span className="inspector-stat">
                {baselineLabel}: <strong>{activePt.baselineQ50.toFixed(1)}</strong>
              </span>
            )}
            <span className="inspector-stat">
              80% PI:{" "}
              <strong>
                {activePt.q10.toFixed(1)}-{activePt.q90.toFixed(1)}
              </strong>
            </span>
            <span className="inspector-stat">
              90% PI:{" "}
              <strong>
                {activePt.q05.toFixed(1)}-{activePt.q95.toFixed(1)}
              </strong>
            </span>
            {activePt.alertThreshold !== undefined && (
              <span className="inspector-stat">
                Alert: <strong>{activePt.alertThreshold.toFixed(1)}</strong>
              </span>
            )}
            {activePt.epidemicThreshold !== undefined && (
              <span className="inspector-stat">
                Epidemic: <strong>{activePt.epidemicThreshold.toFixed(1)}</strong>
              </span>
            )}
          </>
        ) : (
          <span className="inspector-placeholder">
            Hover or click any point on the chart to inspect exact quantiles and thresholds.
          </span>
        )}
      </div>

      <div className="chart-legend">
        {showActual && (
          <span className="legend-item">
            <span className="legend-line" style={{ background: "#171a1c" }} /> Actual weekly DC_QC
          </span>
        )}
        <span className="legend-item">
          <span className="legend-line" style={{ background: "#0f5c5c" }} /> {medianLabel}
        </span>
        {showBaselineQ50 && (
          <span className="legend-item">
            <span className="legend-line" style={{ borderTop: "2px dashed #57606a", background: "transparent" }} />{" "}
            {baselineLabel}
          </span>
        )}
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "rgba(15, 92, 92, 0.28)" }} /> 80% PI (q10-q90)
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "rgba(15, 92, 92, 0.14)" }} /> 90% PI (q05-q95)
        </span>
        {points.some((p) => p.alertThreshold !== undefined) && (
          <span className="legend-item">
            <span className="legend-line" style={{ borderTop: "2px dashed #b45309", background: "transparent" }} /> PIDSR
            Alert
          </span>
        )}
        {points.some((p) => p.epidemicThreshold !== undefined) && (
          <span className="legend-item">
            <span className="legend-line" style={{ borderTop: "2px dotted #b91c1c", background: "transparent" }} />{" "}
            PIDSR Epidemic
          </span>
        )}
      </div>
    </div>
  );
}
