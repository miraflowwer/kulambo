import type { LocalDistrictRecord } from "../types/data.ts";

interface DistrictBarChartProps {
  districts: LocalDistrictRecord[];
  metric: "cases" | "per100k";
  selectedDistrict: number | "all";
  onSelectDistrict: (district: number | "all") => void;
}

const SVG_W = 680;
const SVG_H = 230;
const PAD = { top: 20, right: 20, bottom: 38, left: 60 };

export function DistrictBarChart({
  districts,
  metric,
  selectedDistrict,
  onSelectDistrict,
}: DistrictBarChartProps) {
  const values = districts.map((d) => (metric === "cases" ? d.case_count : (d.incidence_per_100k ?? 0)));
  const maxVal = Math.max(10, Math.max(...values) * 1.15);
  const plotW = SVG_W - PAD.left - PAD.right;
  const plotH = SVG_H - PAD.top - PAD.bottom;
  const step = plotW / Math.max(1, districts.length);
  const barW = Math.min(68, step * 0.62);

  const yFor = (v: number): number => PAD.top + plotH - (v / maxVal) * plotH;
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * maxVal);

  return (
    <div className="chart-wrapper">
      <svg
        className="chart-svg"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label={
          metric === "cases"
            ? "Quezon City District 1 to 6 annual raw dengue cases"
            : "Quezon City District 1 to 6 annual dengue incidence per 100,000 population"
        }
      >
        {yTicks.map((tv) => (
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
              {Math.round(tv).toLocaleString()}
            </text>
          </g>
        ))}

        <text x={PAD.left} y={12} fontSize={11} fill="#57606a">
          {metric === "cases" ? "Raw annual cases" : "Cases per 100,000 (PSA 2024 POPCEN)"}
        </text>

        {districts.map((d, idx) => {
          const val = metric === "cases" ? d.case_count : (d.incidence_per_100k ?? 0);
          const cx = PAD.left + step * (idx + 0.5);
          const topY = yFor(val);
          const barH = Math.max(0, PAD.top + plotH - topY);
          const isSelected = selectedDistrict === d.district;
          const isDimmed = selectedDistrict !== "all" && !isSelected;

          return (
            <g
              key={d.district}
              style={{ cursor: "pointer" }}
              onClick={() => onSelectDistrict(isSelected ? "all" : d.district)}
            >
              <rect
                x={cx - barW / 2}
                y={topY}
                width={barW}
                height={barH}
                rx={3}
                fill={isSelected ? "#0a4242" : "#0f5c5c"}
                opacity={isDimmed ? 0.35 : 1}
              >
                <title>
                  District {d.district}: {val.toLocaleString()} ({d.n_reporting}/{d.n_barangays} barangays reporting)
                </title>
              </rect>
              <text
                x={cx}
                y={Math.max(PAD.top + 10, topY - 5)}
                textAnchor="middle"
                fontSize={11}
                fontWeight={600}
                fill="#171a1c"
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {metric === "cases" ? Math.round(val).toLocaleString() : val.toFixed(1)}
              </text>
              <text
                x={cx}
                y={PAD.top + plotH + 17}
                textAnchor="middle"
                fontSize={11.5}
                fontWeight={isSelected ? 700 : 500}
                fill={isSelected ? "#0f5c5c" : "#171a1c"}
              >
                District {d.district}
              </text>
              <text
                x={cx}
                y={PAD.top + plotH + 31}
                textAnchor="middle"
                fontSize={10}
                fill="#57606a"
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {d.n_barangays} bgy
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
