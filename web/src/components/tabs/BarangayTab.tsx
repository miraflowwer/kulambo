import { FileUp } from "lucide-react";
import { type DragEvent, useEffect, useMemo, useRef, useState } from "react";
import { MAX_OVERLAY_BYTES, parseBarangayOverlay } from "../../engine/overlayValidation.ts";
import type { SelectionProps } from "../../state.ts";
import type { LocalBarangayOverlay } from "../../types/data.ts";
import { BarList } from "../charts/BarList.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { SelectField } from "../ui/SelectField.tsx";
import { SortHeader, TableScroll } from "../ui/Table.tsx";

type SortKey = "barangay" | "district" | "case_count" | "population_2024" | "incidence_per_100k";
type Metric = "per100k" | "cases";

const METRICS = [
  { value: "per100k", label: "Per 100,000 people" },
  { value: "cases", label: "Total cases" },
] as const;

/** Repairs UTF-8 text that was decoded as Latin-1, which turns "ñ" into "Ã±". */
function repairText(value: string): string {
  if (!/[ÃÂ]/.test(value)) return value;
  try {
    const bytes = Uint8Array.from(value, (ch) => ch.charCodeAt(0) & 0xff);
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return value;
  }
}

const wholeNumber = (value: number) => Math.round(value).toLocaleString("en-US");

export function BarangayTab({ selection, onChange }: SelectionProps) {
  const { overlay } = selection;
  const [error, setError] = useState<string | null>(null);
  const [isReading, setIsReading] = useState(false);
  const readRequest = useRef(0);

  useEffect(
    () => () => {
      readRequest.current += 1;
    },
    []
  );

  const readFile = async (file: File) => {
    readRequest.current += 1;
    const request = readRequest.current;
    setError(null);
    if (file.size > MAX_OVERLAY_BYTES) {
      setError("This file is larger than 20 MB, so it is not the barangay export.");
      return;
    }
    setIsReading(true);
    let text: string | null = null;
    try {
      text = await file.text();
    } catch {
      text = null;
    }
    if (request !== readRequest.current) return;
    setIsReading(false);
    const result = text === null ? null : parseBarangayOverlay(text);
    if (!result) setError("Your browser could not read this file. Check that it still exists, then choose it again.");
    else if (!result.ok) setError(result.reason);
    else onChange({ overlay: result.overlay });
  };

  return (
    <section aria-labelledby="barangay-heading">
      <div className="view-header">
        <h1 id="barangay-heading">
          Compare past dengue cases <span className="serif">by district</span>
        </h1>
        <p>Yearly totals for Quezon City&apos;s 6 districts and 142 barangays. These are records, not forecasts.</p>
      </div>
      {overlay ? (
        <OverlayExplorer overlay={overlay} onRemove={() => onChange({ overlay: null })} />
      ) : (
        <ImportPanel error={error} isReading={isReading} onFile={(file) => void readFile(file)} />
      )}
    </section>
  );
}

interface ImportPanelProps {
  error: string | null;
  isReading: boolean;
  onFile: (file: File) => void;
}

function ImportPanel({ error, isReading, onFile }: ImportPanelProps) {
  const [isDragging, setIsDragging] = useState(false);
  const handleDrop = (event: DragEvent) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) onFile(file);
  };

  return (
    <div className="split split-panels">
      <div className="panel">
        <h2>You need a local file for this view</h2>
        <p>
          The license on the barangay counts does not allow this site to publish the tables, so you create the file from
          the original dataset on your own computer.
        </p>
        <ol className="steps">
          <li>Set up the project and download the source data, following the repository guide.</li>
          <li>
            Run <code>python scripts/export_local_barangay_overlay.py</code>
          </li>
          <li>
            Choose <code>data/processed/qc_barangay_descriptive_local.json</code>
          </li>
        </ol>
        <p>
          The file is read in this browser&apos;s memory. It is never uploaded or saved, and it is gone when you remove it
          or reload the page.
        </p>
      </div>
      <div className="panel import-panel">
        <div
          className="dropzone"
          data-dragging={isDragging ? "" : undefined}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <FileUp size={28} aria-hidden="true" />
          <p>Drop the JSON file here, or choose it.</p>
          <label className="button button-primary file-button">
            <input
              type="file"
              accept=".json,application/json"
              disabled={isReading}
              onChange={(event) => {
                const file = event.target.files?.[0];
                // Clearing the value lets the same corrected file be chosen again.
                event.target.value = "";
                if (file) onFile(file);
              }}
            />
            {isReading ? "Reading file" : "Choose file"}
          </label>
        </div>
        <div role="alert">
          <Reveal show={error !== null}>
            <Notice tone="bad" title="That file could not be used">
              <p>{error} Run the export again, or choose a different file.</p>
            </Notice>
          </Reveal>
        </div>
      </div>
    </div>
  );
}

function OverlayExplorer({ overlay, onRemove }: { overlay: LocalBarangayOverlay; onRemove: () => void }) {
  const years = useMemo(() => [...overlay.years].sort((a, b) => b - a), [overlay]);
  const [year, setYear] = useState(years[0]);
  const [metric, setMetric] = useState<Metric>("per100k");
  const [district, setDistrict] = useState("all");
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("incidence_per_100k");
  const [ascending, setAscending] = useState(false);

  const { districts, barangays } = overlay.by_year[String(year)];
  const cityTotal = overlay.annual_city_totals_brgy_sum.find((row) => row.year === year);
  const districtValue = (row: (typeof districts)[number]) =>
    metric === "cases" ? row.case_count : (row.incidence_per_100k ?? 0);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return barangays
      .map((row) => ({ ...row, barangay: repairText(row.barangay) }))
      .filter(
        (row) =>
          (district === "all" || String(row.district) === district) &&
          (needle === "" || row.barangay.toLowerCase().includes(needle) || row.psgc_10.includes(needle))
      )
      .sort((a, b) => {
        const order =
          sortKey === "barangay" ? a.barangay.localeCompare(b.barangay) : (a[sortKey] ?? -1) - (b[sortKey] ?? -1);
        return ascending ? order : -order;
      });
  }, [barangays, district, query, sortKey, ascending]);

  const handleSort = (key: SortKey) => {
    setAscending(key === sortKey ? !ascending : key === "barangay" || key === "district");
    setSortKey(key);
  };
  const sortProps = { active: sortKey, ascending, onSort: handleSort };

  return (
    <>
      <div className="stage">
      <div className="toolbar panel">
        <SelectField
          label="Year"
          options={years.map((value) => ({ value: String(value), label: String(value) }))}
          value={String(year)}
          onChange={(value) => setYear(Number(value))}
        />
        <SegmentedControl label="Show" options={METRICS} value={metric} onChange={setMetric} />
        <button type="button" className="button toolbar-end" onClick={onRemove}>
          Remove file
        </button>
      </div>

        <aside className="summary receipt panel" aria-label={`City total for ${year}`}>
          <h2>
            Quezon City, {year}
            <span className="summary-sub">Sum of barangay yearly counts</span>
          </h2>
          {cityTotal ? (
            <>
              <dl className="facts">
                <div>
                  <dt>Per 100,000 people</dt>
                  <dd>{cityTotal.incidence_per_100k.toFixed(1)}</dd>
                </div>
                <div>
                  <dt>Barangays with a count</dt>
                  <dd>
                    {cityTotal.n_reporting} of {overlay.n_barangays}
                  </dd>
                </div>
                <div>
                  <dt>Barangays missing</dt>
                  <dd>{cityTotal.n_missing}</dd>
                </div>
              </dl>
              <div className="receipt-foot">
                <p className="total">
                  Recorded
                  <span className="figure-value">
                    {wholeNumber(cityTotal.brgy_case_sum)} <small>cases</small>
                  </span>
                </p>
              </div>
            </>
          ) : (
            <p>This file has no city total for {year}.</p>
          )}
        </aside>
        <div className="stage-main panel">
          <h2 className="chart-heading">
            {metric === "cases" ? "Cases" : "Cases per 100,000 people"} by district, {year}
          </h2>
          <p className="hint">Select a district to filter the table below. Select it again to show all.</p>
          <BarList
            max={Math.max(1, ...districts.map(districtValue))}
            selectedId={district === "all" ? null : district}
            onSelect={(id) => setDistrict(id === district ? "all" : id)}
            items={districts.map((row) => ({
              id: String(row.district),
              label: `District ${row.district}`,
              note: `${row.n_reporting} of ${row.n_barangays} barangays`,
              value: districtValue(row),
              display: metric === "cases" ? wholeNumber(row.case_count) : (row.incidence_per_100k?.toFixed(1) ?? "n/a"),
              className: "series-place",
            }))}
          />
        </div>
      </div>

      <section className="block panel" aria-labelledby="barangay-table-heading">
        <h2 id="barangay-table-heading">Barangays</h2>
        <div className="toolbar">
          <div className="field">
            <label className="field-label" htmlFor="barangay-search">
              Find by name or PSGC code
            </label>
            <input
              id="barangay-search"
              type="search"
              className="input"
              autoComplete="off"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </div>
          <SelectField
            label="District"
            options={[
              { value: "all", label: "All districts" },
              ...districts.map((row) => ({ value: String(row.district), label: `District ${row.district}` })),
            ]}
            value={district}
            onChange={setDistrict}
          />
          <p className="hint toolbar-end" role="status">
            {visible.length} of {barangays.length} shown
          </p>
        </div>
        {visible.length === 0 ? (
          <div className="empty">
            <p>No barangay matches this search.</p>
            <button
              type="button"
              className="button"
              onClick={() => {
                setQuery("");
                setDistrict("all");
              }}
            >
              Show all barangays
            </button>
          </div>
        ) : (
          <TableScroll label="Barangay table" tall>
            <table>
              <thead>
                <tr>
                  <SortHeader label="Barangay" sortKey="barangay" numeric={false} {...sortProps} />
                  <SortHeader label="District" sortKey="district" {...sortProps} />
                  <th scope="col">PSGC code</th>
                  <SortHeader label={`Cases, ${year}`} sortKey="case_count" {...sortProps} />
                  <SortHeader label="Population, 2024" sortKey="population_2024" {...sortProps} />
                  <SortHeader label="Per 100,000" sortKey="incidence_per_100k" {...sortProps} />
                </tr>
              </thead>
              <tbody>
                {visible.map((row) => (
                  <tr key={row.psgc_10}>
                    <th scope="row">{row.barangay}</th>
                    <td className="num">{row.district}</td>
                    <td>{row.psgc_10}</td>
                    <td className="num">{row.case_count === null ? "Missing" : wholeNumber(row.case_count)}</td>
                    <td className="num">{wholeNumber(row.population_2024)}</td>
                    <td className="num">{row.incidence_per_100k?.toFixed(1) ?? "n/a"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableScroll>
        )}
      </section>
    </>
  );
}
