import { CircleCheck, CircleX, Copy } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { briefToText, buildBrief, extractLguBulletin, verifyBriefClaims } from "../../engine/briefingEngine.ts";
import { BRIEF_MODELS, isBriefModel, modelLabel, THRESHOLD_WINDOWS } from "../../lib/models.ts";
import { viewHref } from "../../lib/views.ts";
import type { SelectionProps } from "../../state.ts";
import type { HoldoutSnapshot } from "../../types/data.ts";
import { Disclosure } from "../ui/Disclosure.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { TableScroll } from "../ui/Table.tsx";
import { ViewHeader } from "../ui/ViewHeader.tsx";

interface BriefingTabProps extends SelectionProps {
  snapshot: HoldoutSnapshot;
}

const COPY_FEEDBACK_MS = 2400;

const LANGUAGES = [
  { value: "en", label: "English" },
  { value: "tl", label: "Tagalog" },
] as const;

// Invented bulletins for trying the screen. None describes a real person or document.
const SAMPLES = [
  {
    id: "clean",
    label: "Plain bulletin",
    text:
      "Source: QCESD\nPublished: 2025-02-18\nQuezon City Weekly Dengue Surveillance Bulletin\n" +
      "Reporting Period: Jan 1, 2025 to Feb 15, 2025\nCumulative Dengue Cases: 1,924\n" +
      "Weekly Dengue Cases: 437\nDeaths: 10\nTop Barangays: Commonwealth, Batasan Hills, Payatas\n" +
      "Status: Outbreak Declared",
  },
  {
    id: "taglish",
    label: "Taglish memo",
    text:
      "  QCESD   Memo  -  QC   Dengue   Update\nPetsa:  Feb 22, 2025\n" +
      "Panahon:  Feb 12, 2025  to  Feb 18, 2025\n" +
      "Kabuuang   kaso  ay  umabot  sa  2,360\nLingguhang kaso:  437\n" +
      "Mga barangay:  Commonwealth,  Batasan Hills\nStatus:  Babala",
  },
  {
    id: "conflict",
    label: "Conflicting dates",
    text:
      "Source: QCESD\nPublished: 2025-11-20\nQuezon City Dengue Reconciliation Memo\n" +
      "Earlier draft covering Jan 1, 2025 to Oct 7, 2025 listed cumulative dengue cases: 9,012.\n" +
      "Updated extract covering Jan 1, 2025 to Nov 19, 2025 listed cumulative dengue cases: 10,743.\n" +
      "Status: Alert",
  },
];

const TERMS = [
  ["Best estimate", "The middle forecast. The real count is as likely to be above it as below it."],
  ["Likely range", "The model gave it an 80% chance of holding the real count."],
  ["Alert level", "A count above what is usual for that week, based on past years."],
  ["Epidemic level", "A higher count than the alert level, based on the same years."],
  ["DOH and QCESD", "The Department of Health, and the Quezon City Epidemiology and Surveillance Division."],
] as const;

const PII_LABELS = {
  ph_mobile_number: "a mobile number",
  personal_email: "an email address",
  linelist_header: "a patient list heading",
  small_cell_barangay: "a barangay count below 5",
} as const;

type CopyState = "idle" | "copied" | "blocked";

export function BriefingTab({ snapshot, selection, onChange }: BriefingTabProps) {
  const { modelKey, pidsrMode, briefLanguage } = selection;
  const supportedModel = isBriefModel(modelKey) ? modelKey : null;

  return (
    <section aria-labelledby="view-heading">
      <ViewHeader title="A summary you can share," accent="already checked">
        Choose a language, read the brief, then copy it. Every number and date comes from the forecast.
      </ViewHeader>

      <Reveal show={supportedModel === null}>
        <Notice tone="warn" title={`Briefs are not available for ${modelLabel(modelKey)}`} role="status">
          <p>You chose {modelLabel(modelKey)} on the Forecast page. A brief from LightGBM will have different numbers.</p>
          <button type="button" className="button" onClick={() => onChange({ modelKey: "lightgbm" })}>
            Use LightGBM
          </button>
        </Notice>
      </Reveal>
      <Reveal show={supportedModel !== null}>
        {supportedModel && (
          <Brief
            snapshot={snapshot}
            modelKey={supportedModel}
            pidsrMode={pidsrMode}
            language={briefLanguage}
            onLanguageChange={(value) => onChange({ briefLanguage: value })}
          />
        )}
      </Reveal>

      <Disclosure label="What the terms mean" hint="The brief is written for health staff, so some words are technical.">
        <dl className="glossary">
          {TERMS.map(([term, meaning]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd>{meaning}</dd>
            </div>
          ))}
        </dl>
      </Disclosure>
      <Disclosure label="Check someone else’s bulletin" hint="Pull the dates and counts out of any bulletin text.">
        <BulletinScreen />
      </Disclosure>
      <Disclosure label="Options" hint="Change the model or the alert level used in the brief.">
        <div className="toolbar">
          <SegmentedControl
            label="Model"
            options={BRIEF_MODELS}
            value={supportedModel}
            onChange={(value) => onChange({ modelKey: value })}
          />
          <SegmentedControl
            label="Alert level based on"
            options={THRESHOLD_WINDOWS}
            value={pidsrMode}
            onChange={(value) => onChange({ pidsrMode: value })}
          />
        </div>
        <p className="block-note">
          The brief fills a fixed template. No language model writes it.{" "}
          <a href={viewHref("benchmark")}>See how templates compared with language models</a>
        </p>
      </Disclosure>

      <p className="path-end">
        Want to know how far to trust it? <a href={viewHref("benchmark")}>See how the models scored</a>.
      </p>
    </section>
  );
}

interface BriefProps {
  snapshot: HoldoutSnapshot;
  modelKey: string;
  pidsrMode: "std" | "covid_excl";
  language: "en" | "tl";
  onLanguageChange: (language: "en" | "tl") => void;
}

function Brief({ snapshot, modelKey, pidsrMode, language, onLanguageChange }: BriefProps) {
  const [copyState, setCopyState] = useState<CopyState>("idle");
  const textRef = useRef<HTMLDivElement | null>(null);
  const copyRequest = useRef(0);

  const { brief, text, audit } = useMemo(() => {
    const built = buildBrief(snapshot, { lang: language, modelKey, pidsrMode });
    const written = briefToText(built);
    return { brief: built, text: written, audit: verifyBriefClaims(written, snapshot, language) };
  }, [snapshot, language, modelKey, pidsrMode]);

  // A changed brief is a new document, so feedback about the previous copy no longer applies.
  useEffect(() => {
    copyRequest.current += 1;
    setCopyState("idle");
  }, [text]);

  useEffect(() => {
    if (copyState !== "copied") return;
    const timer = window.setTimeout(() => setCopyState("idle"), COPY_FEEDBACK_MS);
    return () => window.clearTimeout(timer);
  }, [copyState]);

  const handleCopy = async () => {
    copyRequest.current += 1;
    const request = copyRequest.current;
    try {
      await navigator.clipboard.writeText(text);
      if (request !== copyRequest.current) return;
      setCopyState("copied");
    } catch {
      if (request !== copyRequest.current || !textRef.current) return;
      window.getSelection()?.selectAllChildren(textRef.current);
      setCopyState("blocked");
    }
  };

  const checks = [
    {
      label: "Numbers match the forecast",
      detail: `${audit.numericFidelity.supportedCount} of ${audit.numericFidelity.checkedCount} supported`,
      passed: audit.numericFidelity.passed,
    },
    { label: "Data date and expiry are stated", passed: audit.dateCutoffFidelity.passed },
    { label: "No claims about what caused a change", passed: audit.causalGuardPassed },
    { label: "Safe health wording, with referral", passed: audit.medicalSafetyPassed },
    { label: `Written in ${language === "en" ? "English" : "Tagalog"}`, passed: audit.languageCheckPassed },
  ];
  const allPassed = checks.every((check) => check.passed);

  return (
    <div className="stage">
      <div className="toolbar panel">
        <SegmentedControl label="Language" options={LANGUAGES} value={language} onChange={onLanguageChange} />
      </div>
      <div className="summary receipt panel">
        <h2>
          {allPassed ? "All checks passed" : "Do not use this brief yet"}
          <span className="summary-sub">
            {allPassed ? "Review the wording before you share it." : "At least one claim could not be supported."}
          </span>
        </h2>
        <ul className="checks">
          {checks.map((check) => {
            const Icon = check.passed ? CircleCheck : CircleX;
            return (
              <li key={check.label} data-passed={check.passed ? "" : undefined}>
                <Icon size={20} aria-hidden="true" />
                <span>
                  <span className="sr-only">{check.passed ? "Passed: " : "Failed: "}</span>
                  {check.label}
                  {check.detail && <span className="check-detail">{check.detail}</span>}
                </span>
              </li>
            );
          })}
        </ul>
        <div className="receipt-foot">
          <button type="button" className="button button-primary" onClick={() => void handleCopy()}>
            <Copy size={18} aria-hidden="true" />
            Copy brief
          </button>
        </div>
        <div role="status">
          <Reveal show={copyState !== "idle"}>
            <p className="copy-feedback" data-tone={copyState === "blocked" ? "warn" : "good"}>
              {copyState === "blocked"
                ? "Your browser blocked copying. The brief is selected, so press Ctrl+C or Cmd+C, or use your device's copy menu."
                : "Copied, including the archive notice."}
            </p>
          </Reveal>
        </div>
      </div>
      <div className="stage-main panel">
        <div ref={textRef} className="brief" lang={language}>
          <h2>{brief.title}</h2>
          <p className="brief-status">{brief.status}</p>
          <h3>{brief.forecastTitle}</h3>
          <TableScroll label={brief.forecastTitle}>
            <table>
              <thead>
                <tr>
                  <th scope="col">{brief.columns.week}</th>
                  <th scope="col" className="num">{brief.columns.estimate}</th>
                  <th scope="col" className="num">{brief.columns.range}</th>
                  <th scope="col" className="num">{brief.columns.alert}</th>
                  <th scope="col" className="num">{brief.columns.chance}</th>
                </tr>
              </thead>
              <tbody>
                {brief.rows.map((row) => (
                  <tr key={row.id}>
                    <td className="dates">{row.week}</td>
                    <td className="num strong">{row.estimate}</td>
                    <td className="num">{row.range}</td>
                    <td className="num">{row.alert}</td>
                    <td className="num">{row.chance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableScroll>
          <p>{brief.epidemicNote}</p>
          {brief.sections.map(({ title, items }) => (
            <section key={title}>
              <h3>{title}</h3>
              {items.length > 1 ? (
                <ul>
                  {items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              ) : (
                <p>{items[0]}</p>
              )}
            </section>
          ))}
          <footer>
            {brief.footer.map((line) => (
              <p key={line}>{line}</p>
            ))}
          </footer>
        </div>
      </div>
    </div>
  );
}

function BulletinScreen() {
  const [text, setText] = useState("");
  const id = useId();
  const isEmpty = text.trim() === "";
  const extraction = useMemo(() => (isEmpty ? null : extractLguBulletin(text)), [text, isEmpty]);
  const record = extraction?.record;
  const found = extraction?.blockedByPii
    ? [...new Set(extraction.pii.findings.map((finding) => PII_LABELS[finding.category]))]
    : [];

  const fields: Array<[string, string | number | null]> = record
    ? [
        ["Source", record.source_org],
        ["Published", record.published_date],
        ["Period start", record.reporting_period_start],
        ["Period end", record.reporting_period_end],
        ["Place", record.geography],
        ["Cumulative cases", record.cumulative_cases],
        ["Weekly cases", record.weekly_cases],
        ["Deaths", record.deaths],
        ["Barangays named", record.top_barangays.join(", ") || null],
        ["Status", record.warning_status?.replace("_", " ") ?? null],
      ]
    : [];

  return (
    <>
      <p className="block-intro">
        Paste the text, or try a made-up example. Text with personal details or barangay counts below 5 is
        refused. It stays on this device and is cleared when you close this panel.
      </p>
      <div className="split">
        <div>
          <div className="button-row">
            {SAMPLES.map((sample) => (
              <button key={sample.id} type="button" className="button" onClick={() => setText(sample.text)}>
                {sample.label}
              </button>
            ))}
            <button type="button" className="button" disabled={text === ""} onClick={() => setText("")}>
              Clear
            </button>
          </div>
          <label className="field-label" htmlFor={`${id}-text`}>
            Bulletin text
          </label>
          <textarea
            id={`${id}-text`}
            className="input"
            rows={11}
            value={text}
            spellCheck={false}
            autoComplete="off"
            onChange={(event) => setText(event.target.value)}
          />
        </div>
        <div aria-live="polite">
          {isEmpty && <p className="empty">Paste a bulletin or pick a made-up example to see what is extracted.</p>}
          {extraction?.blockedByPii && (
            <Notice tone="bad" title="This text was refused">
              <p>It appears to contain {found.join(", ")}. Remove it and the bulletin will be read again.</p>
            </Notice>
          )}
          {record && (
            <>
              <dl className="facts">
                {fields.map(([name, value]) => (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd data-missing={value === null ? "" : undefined}>
                      {value === null ? "Not stated" : typeof value === "number" ? value.toLocaleString("en-US") : value}
                    </dd>
                  </div>
                ))}
              </dl>
              {record.parse_warnings.length > 0 && (
                <Notice tone="warn" title="Check these before using the values">
                  <ul>
                    {record.parse_warnings.map((warning) => (
                      <li key={warning}>{warning.replaceAll("_", " ")}</li>
                    ))}
                  </ul>
                </Notice>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}
