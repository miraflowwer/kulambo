import { useMemo, useState } from "react";
import {
  extractLguBulletin,
  generateDeterministicBrief,
  verifyBriefClaims,
} from "../../engine/briefingEngine.ts";
import type { ColabLlmScorecard, HoldoutSnapshot, PidsrMode } from "../../types/data.ts";

interface BriefingTabProps {
  snapshot: HoldoutSnapshot;
  llmScorecard: ColabLlmScorecard;
}

const SYNTHETIC_SAMPLES: Array<{ id: string; label: string; text: string }> = [
  {
    id: "clean",
    label: "Clean QCESD table",
    text:
      "Source: QCESD\nPublished: 2025-02-18\nQuezon City Weekly Dengue Surveillance Bulletin\n" +
      "Reporting Period: Jan 1, 2025 to Feb 15, 2025\nCumulative Dengue Cases: 1,924\n" +
      "Weekly Dengue Cases: 437\nDeaths: 10\nTop Barangays: Commonwealth, Batasan Hills, Payatas\n" +
      "Status: Outbreak Declared",
  },
  {
    id: "taglish",
    label: "Noisy Taglish memo",
    text:
      "  QCESD   Memo  -  QC   Dengue   Update\nPetsa:  Feb 22, 2025\n" +
      "Panahon:  Feb 12, 2025  to  Feb 18, 2025\n" +
      "Kabuuang   kaso  ay  umabot  sa  2,360\nLingguhang kaso:  437\n" +
      "Mga barangay:  Commonwealth,  Batasan Hills\nStatus:  Babala",
  },
  {
    id: "conflict",
    label: "Conflicting-period trap",
    text:
      "Source: QCESD\nPublished: 2025-11-20\nQuezon City Dengue Reconciliation Memo\n" +
      "Earlier draft covering Jan 1, 2025 to Oct 7, 2025 listed cumulative dengue cases: 9,012.\n" +
      "Updated extract covering Jan 1, 2025 to Nov 19, 2025 listed cumulative dengue cases: 10,743.\n" +
      "Status: Alert",
  },
];

export function BriefingTab({ snapshot, llmScorecard }: BriefingTabProps) {
  const [lang, setLang] = useState<"en" | "tl">("en");
  const [modelKey, setModelKey] = useState<string>("lightgbm");
  const [pidsrMode, setPidsrMode] = useState<PidsrMode>("std");
  const [copied, setCopied] = useState(false);

  const [rawDoc, setRawDoc] = useState<string>(SYNTHETIC_SAMPLES[0].text);

  const briefResult = useMemo(() => {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const text = generateDeterministicBrief(snapshot, { lang, modelKey, pidsrMode });
    const ms = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    const audit = verifyBriefClaims(text, snapshot, lang);
    return { text, audit, ms };
  }, [snapshot, lang, modelKey, pidsrMode]);

  const extraction = useMemo(() => extractLguBulletin(rawDoc), [rawDoc]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(briefResult.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const extEntries = Object.entries(llmScorecard.extraction_leaderboard);
  const brEntries = Object.entries(llmScorecard.briefing_leaderboard);

  return (
    <section aria-labelledby="briefing-heading">
      <div className="section-header">
        <div className="section-title-group">
          <span className="status-badge teal">DETERMINISTIC BRIEFING · RA 10173 SAFE</span>
          <h1 id="briefing-heading" className="page-title">
            Bilingual LGU brief, claim verifier &amp; bulletin extractor
          </h1>
          <p className="page-subtitle">
            Runs entirely in browser memory with zero LLM API calls. Compares deterministic templates against verified
            Colab A100 Phase 4B open-weights benchmarks.
          </p>
        </div>
      </div>

      {/* Section A: Bilingual Situation Brief + 5-gate claim verifier */}
      <div className="card">
        <div className="controls-bar" style={{ justifyContent: "space-between" }}>
          <div className="control-group" role="group" aria-label="Brief language">
            <span>Language:</span>
            <div className="segmented">
              <button
                type="button"
                className={`pill-btn ${lang === "en" ? "active" : ""}`}
                onClick={() => setLang("en")}
              >
                English
              </button>
              <button
                type="button"
                className={`pill-btn ${lang === "tl" ? "active" : ""}`}
                onClick={() => setLang("tl")}
              >
                Tagalog
              </button>
            </div>
          </div>

          <div className="control-group">
            <label htmlFor="brief-model">Model:</label>
            <select
              id="brief-model"
              className="select-input"
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
            >
              <option value="lightgbm">LightGBM (winner)</option>
              <option value="ridge">Ridge</option>
              <option value="kulambo_tl">Kulambo-TL</option>
            </select>
          </div>

          <div className="control-group" role="group" aria-label="PIDSR baseline window">
            <div className="segmented">
              <button
                type="button"
                className={`pill-btn ${pidsrMode === "std" ? "active" : ""}`}
                onClick={() => setPidsrMode("std")}
              >
                Standard 5-yr
              </button>
              <button
                type="button"
                className={`pill-btn ${pidsrMode === "covid_excl" ? "active" : ""}`}
                onClick={() => setPidsrMode("covid_excl")}
              >
                Excl. 2020-2021
              </button>
            </div>
            <button type="button" className="action-btn primary" onClick={() => void handleCopy()}>
              {copied ? "Copied" : "Copy brief"}
            </button>
          </div>
        </div>

        <div className="pill-row tabular" style={{ marginBottom: 12 }}>
          <span className={`status-badge ${briefResult.audit.numericFidelity.passed ? "teal" : "crimson"}`}>
            Numeric fidelity: {briefResult.audit.numericFidelity.passed ? "PASS" : "FAIL"} (
            {briefResult.audit.numericFidelity.supportedCount}/{briefResult.audit.numericFidelity.checkedCount})
          </span>
          <span className={`status-badge ${briefResult.audit.dateCutoffFidelity.passed ? "teal" : "crimson"}`}>
            Date cutoff: {briefResult.audit.dateCutoffFidelity.passed ? "PASS" : "FAIL"}
          </span>
          <span className={`status-badge ${briefResult.audit.causalGuardPassed ? "teal" : "crimson"}`}>
            Causal guard: {briefResult.audit.causalGuardPassed ? "PASS" : "FAIL"}
          </span>
          <span className={`status-badge ${briefResult.audit.medicalSafetyPassed ? "teal" : "crimson"}`}>
            Medical safety: {briefResult.audit.medicalSafetyPassed ? "PASS" : "FAIL"}
          </span>
          <span className={`status-badge ${briefResult.audit.languageCheckPassed ? "teal" : "crimson"}`}>
            Language ({lang.toUpperCase()}): {briefResult.audit.languageCheckPassed ? "PASS" : "FAIL"}
          </span>
          <span className="status-badge">
            Latency: {briefResult.ms.toFixed(2)} ms
          </span>
        </div>

        <pre className="brief-output">{briefResult.text}</pre>
      </div>

      {/* Section B: Client-Side Bulletin Extractor + RA 10173 PII Blocker */}
      <div className="card stack-gap">
        <h2 className="card-title">Client-side bulletin extractor &amp; RA 10173 PII blocker</h2>
        <p className="card-caption">
          Paste any surveillance bulletin text or load a synthetic PII-free sample below. Parsed purely in browser
          memory with strict <span className="inline-code">null</span> non-fabrication and immediate blocking of PH
          mobile numbers, emails, patient-linelist headers, or small-cell (<span className="tabular">&lt; 5</span>)
          barangay disclosures.
        </p>

        <div className="sample-row">
          {SYNTHETIC_SAMPLES.map((s) => (
            <button key={s.id} type="button" className="action-btn" onClick={() => setRawDoc(s.text)}>
              {s.label}
            </button>
          ))}
          <button type="button" className="action-btn" onClick={() => setRawDoc("")}>
            Clear
          </button>
        </div>

        <div className="two-col-grid" style={{ marginTop: 12 }}>
          <div>
            <label htmlFor="bulletin-textarea" className="sr-only">
              LGU bulletin text
            </label>
            <textarea
              id="bulletin-textarea"
              className="doc-textarea"
              rows={9}
              value={rawDoc}
              onChange={(e) => setRawDoc(e.target.value)}
              placeholder="Paste LGU dengue bulletin text here (local only, never uploaded)..."
            />
          </div>

          <div>
            {extraction.blockedByPii ? (
              <div className="callout crimson" role="alert">
                <strong>Blocked by RA 10173 / Tier 2 PII guard:</strong> Detected{" "}
                {extraction.pii.findings.length} potential sensitive pattern(s) (
                {Array.from(new Set(extraction.pii.findings.map((f) => f.category))).join(", ")}). Remove personal or
                small-cell data before extracting.
              </div>
            ) : extraction.record ? (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Field</th>
                      <th>Extracted value</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr><td>source_org</td><td>{extraction.record.source_org ?? "null"}</td></tr>
                    <tr><td>published_date</td><td>{extraction.record.published_date ?? "null"}</td></tr>
                    <tr><td>reporting_period_start</td><td>{extraction.record.reporting_period_start ?? "null"}</td></tr>
                    <tr><td>reporting_period_end</td><td>{extraction.record.reporting_period_end ?? "null"}</td></tr>
                    <tr><td>geography</td><td>{extraction.record.geography ?? "null"}</td></tr>
                    <tr><td>cumulative_cases</td><td className="num">{extraction.record.cumulative_cases ?? "null"}</td></tr>
                    <tr><td>weekly_cases</td><td className="num">{extraction.record.weekly_cases ?? "null"}</td></tr>
                    <tr><td>deaths</td><td className="num">{extraction.record.deaths ?? "null"}</td></tr>
                    <tr><td>top_barangays</td><td>{extraction.record.top_barangays.length ? extraction.record.top_barangays.join(", ") : "[]"}</td></tr>
                    <tr><td>warning_status</td><td>{extraction.record.warning_status ?? "null"}</td></tr>
                    <tr>
                      <td>parse_warnings</td>
                      <td>
                        {extraction.record.parse_warnings.length
                          ? extraction.record.parse_warnings.map((w) => (
                              <span key={w} className="status-badge amber" style={{ marginRight: 4, marginBottom: 2 }}>
                                {w}
                              </span>
                            ))
                          : "[]"}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {/* Section C: Phase 4 Open-Weights LLM Benchmark Card */}
      <div className="card stack-gap">
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2 className="card-title">Phase 4 open-weights LLM benchmark ({llmScorecard.hardware.gpu_name})</h2>
            <p className="card-caption" style={{ marginBottom: 10 }}>
              Colab A100 run (
              <span className="tabular">{llmScorecard.total_wall_minutes.toFixed(2)} min</span>,{" "}
              {llmScorecard.cu_used_estimate.replace(" (", ", ").replace(/\)$/, "")}) comparing zero-shot GGUF models
              against local deterministic baselines.
              <strong> Decision: QLoRA skipped.</strong> Deterministic templates deliver 100% EN/TL verification pass at
              0.03 ms and PHP 0 hosting cost.
            </p>
          </div>
          <span className="status-badge teal" style={{ marginBottom: 0, alignSelf: "flex-start" }}>
            QLoRA: SKIPPED
          </span>
        </div>

        <div className="two-col-grid">
          <div>
            <h3 style={{ fontSize: "var(--text-body)", margin: "0 0 8px" }}>Extraction leaderboard (24 synthetic docs)</h3>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">F1</th>
                    <th className="num">Num exact</th>
                    <th className="num">Null prec.</th>
                    <th className="num">Avg ms</th>
                  </tr>
                </thead>
                <tbody>
                  {extEntries.map(([name, m]) => (
                    <tr key={name} className={name === "deterministic_regex_v1" ? "highlight-row" : undefined}>
                      <td><strong>{name}</strong></td>
                      <td className="num">{m.field_f1.toFixed(4)}</td>
                      <td className="num">{m.numeric_exact_match.toFixed(4)}</td>
                      <td className="num">{m.null_abstention_precision.toFixed(4)}</td>
                      <td className="num">{m.avg_latency_ms.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h3 style={{ fontSize: "var(--text-body)", margin: "0 0 8px" }}>Bilingual briefing leaderboard (EN / TL)</h3>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">EN pass</th>
                    <th className="num">TL pass</th>
                    <th className="num">Lang EN/TL</th>
                    <th className="num">Avg ms</th>
                  </tr>
                </thead>
                <tbody>
                  {brEntries.map(([name, m]) => {
                    const byLang = llmScorecard.briefing_by_language[name];
                    return (
                      <tr key={name} className={name === "deterministic_template_v1" ? "highlight-row" : undefined}>
                        <td><strong>{name}</strong></td>
                        <td className="num">{byLang?.en ? byLang.en.overall_pass_rate.toFixed(3) : "-"}</td>
                        <td className="num">{byLang?.tl ? byLang.tl.overall_pass_rate.toFixed(3) : "-"}</td>
                        <td className="num">
                          {byLang?.en && byLang?.tl
                            ? `${byLang.en.language_check_pass_rate.toFixed(2)} / ${byLang.tl.language_check_pass_rate.toFixed(2)}`
                            : m.language_check_pass_rate.toFixed(2)}
                        </td>
                        <td className="num">{m.avg_latency_ms.toFixed(2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div className="callout amber" style={{ marginTop: 12 }}>
          <strong>Key benchmark notes:</strong> <code>Muse-Glimmer-1.5-30B</code> reached 100% numeric exact match on
          Taglish <code>noisy_06</code> but suffered schema drift (F1 0.9596, 3.64 s/doc) and echoed the negated
          prompt word <code>&quot;dosage&quot;</code>, failing the strict substring medical-safety check on 3/3 EN and
          2/3 TL briefs. <code>Nanbeige4.3-3B</code> degraded on Tagalog as expected (0.333 language pass, 20.4 s).
          <code>Qwen4-35B-A3B</code> returned an isolated HTTP 500 under <code>llama.cpp b13584</code> without crashing
          the notebook.
        </div>
      </div>
    </section>
  );
}
