import { CircleCheck, CircleX, Copy } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { extractLguBulletin, generateDeterministicBrief, verifyBriefClaims } from "../../engine/briefingEngine.ts";
import { BRIEF_MODELS, isBriefModel, modelLabel, THRESHOLD_WINDOWS } from "../../lib/models.ts";
import type { SelectionProps } from "../../state.ts";
import type { ColabLlmScorecard, HoldoutSnapshot } from "../../types/data.ts";
import { Disclosure } from "../ui/Disclosure.tsx";
import { Notice } from "../ui/Notice.tsx";
import { Reveal } from "../ui/Reveal.tsx";
import { SegmentedControl } from "../ui/SegmentedControl.tsx";
import { TableScroll } from "../ui/Table.tsx";

interface BriefingTabProps extends SelectionProps {
  snapshot: HoldoutSnapshot;
  llmScorecard: ColabLlmScorecard;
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

const PII_LABELS = {
  ph_mobile_number: "a mobile number",
  personal_email: "an email address",
  linelist_header: "a patient list heading",
  small_cell_barangay: "a barangay count below 5",
} as const;

type CopyState = "idle" | "copied" | "blocked";

export function BriefingTab({ snapshot, llmScorecard, selection, onChange }: BriefingTabProps) {
  const { modelKey, pidsrMode, briefLanguage } = selection;
  const supportedModel = isBriefModel(modelKey) ? modelKey : null;

  return (
    <section aria-labelledby="briefing-heading">
      <div className="view-header">
        <h1 id="briefing-heading">
          Prepare a checked <span className="serif">situation brief</span>
        </h1>
        <p>
          The brief is filled from the archived snapshot, then every number, date, and claim in it is checked against
          the same data.
        </p>
      </div>

      <div className="toolbar panel">
        <SegmentedControl
          label="Model"
          options={BRIEF_MODELS}
          value={supportedModel}
          onChange={(value) => onChange({ modelKey: value })}
        />
        <SegmentedControl
          label="Alert levels based on"
          options={THRESHOLD_WINDOWS}
          value={pidsrMode}
          onChange={(value) => onChange({ pidsrMode: value })}
        />
        <SegmentedControl
          label="Language"
          options={LANGUAGES}
          value={briefLanguage}
          onChange={(value) => onChange({ briefLanguage: value })}
        />
      </div>

      <Reveal show={supportedModel === null}>
        <Notice tone="warn" title={`Briefs are not available for ${modelLabel(modelKey)}`} role="status">
          <p>
            You were viewing {modelLabel(modelKey)} on the snapshot. Choose LightGBM, Ridge, or Kulambo-TL above to
            generate a brief. Its numbers will differ from the ones you were looking at.
          </p>
        </Notice>
      </Reveal>
      <Reveal show={supportedModel !== null}>
        {supportedModel && (
          <Brief
            snapshot={snapshot}
            modelKey={supportedModel}
            pidsrMode={pidsrMode}
            language={briefLanguage}
          />
        )}
      </Reveal>

      <BulletinScreen />
      <LanguageModelResults scorecard={llmScorecard} />
    </section>
  );
}

interface BriefProps {
  snapshot: HoldoutSnapshot;
  modelKey: string;
  pidsrMode: "std" | "covid_excl";
  language: "en" | "tl";
}

function Brief({ snapshot, modelKey, pidsrMode, language }: BriefProps) {
  const [copyState, setCopyState] = useState<CopyState>("idle");
  const textRef = useRef<HTMLPreElement | null>(null);
  const copyRequest = useRef(0);

  const { text, audit } = useMemo(() => {
    const generated = generateDeterministicBrief(snapshot, { lang: language, modelKey, pidsrMode });
    return { text: generated, audit: verifyBriefClaims(generated, snapshot, language) };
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
      if (request === copyRequest.current) setCopyState("copied");
    } catch {
      if (request !== copyRequest.current || !textRef.current) return;
      window.getSelection()?.selectAllChildren(textRef.current);
      setCopyState("blocked");
    }
  };

  const checks = [
    {
      label: "Numbers match the snapshot",
      detail: `${audit.numericFidelity.supportedCount} of ${audit.numericFidelity.checkedCount} supported`,
      passed: audit.numericFidelity.passed,
    },
    { label: "Data cutoff and expiry are stated", passed: audit.dateCutoffFidelity.passed },
    { label: "No claims about what caused a change", passed: audit.causalGuardPassed },
    { label: "Safe health wording, with referral", passed: audit.medicalSafetyPassed },
    { label: `Written in ${language === "en" ? "English" : "Tagalog"}`, passed: audit.languageCheckPassed },
  ];
  const allPassed = checks.every((check) => check.passed);

  return (
    <div className="stage">
      <aside className="summary receipt panel" aria-label="Claim checks">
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
      </aside>
      <div className="stage-main panel">
        <pre ref={textRef} className="brief" lang={language} tabIndex={0} aria-label="Situation brief text">
          {text}
        </pre>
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
    <section className="block panel" aria-labelledby={`${id}-heading`}>
      <h2 id={`${id}-heading`}>Screen a bulletin</h2>
      <p className="block-intro">
        Paste bulletin text to pull out its dates and counts. Text with personal details or barangay counts below 5 is
        refused. It stays on this device and is cleared when you leave this view.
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
    </section>
  );
}

function LanguageModelResults({ scorecard }: { scorecard: ColabLlmScorecard }) {
  return (
    <section className="block panel" aria-labelledby="llm-heading">
      <h2 id="llm-heading">Why this view uses templates</h2>
      <p className="block-intro">
        I compared fixed templates with open language models on 24 made-up bulletins and six briefs. The templates passed
        every English and Tagalog check, took under a millisecond, and need no server.
      </p>
      <Disclosure label="Show the comparison">
        <h3>Reading bulletins</h3>
        <TableScroll label="Bulletin reading results">
          <table>
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col" className="num">Field F1</th>
                <th scope="col" className="num">Exact numbers</th>
                <th scope="col" className="num">Correctly left blank</th>
                <th scope="col" className="num">Time per bulletin</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(scorecard.extraction_leaderboard).map(([name, m]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td className="num">{m.field_f1.toFixed(4)}</td>
                  <td className="num">{m.numeric_exact_match.toFixed(4)}</td>
                  <td className="num">{m.null_abstention_precision.toFixed(4)}</td>
                  <td className="num">{m.avg_latency_ms.toFixed(2)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
        <h3>Writing briefs</h3>
        <TableScroll label="Brief writing results">
          <table>
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col" className="num">English pass rate</th>
                <th scope="col" className="num">Tagalog pass rate</th>
                <th scope="col" className="num">Time per brief</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(scorecard.briefing_leaderboard).map(([name, m]) => {
                const byLanguage = scorecard.briefing_by_language[name];
                return (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td className="num">{byLanguage?.en.overall_pass_rate.toFixed(3) ?? "n/a"}</td>
                    <td className="num">{byLanguage?.tl.overall_pass_rate.toFixed(3) ?? "n/a"}</td>
                    <td className="num">{m.avg_latency_ms.toFixed(2)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </TableScroll>
        <p className="block-note">
          The 30B model failed the health wording check because it repeated the word &quot;dosage&quot; inside a
          disclaimer. That is partly a limit of the check, which looks for blocked words and does not understand
          negation. A third language model returned a server
          error and was not scored.
        </p>
      </Disclosure>
    </section>
  );
}
