import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { HoldoutSnapshot } from "../../types/data.ts";
import {
  extractLguBulletin,
  generateDeterministicBrief,
  scanTextForPii,
  verifyBriefClaims,
} from "../briefingEngine.ts";

const SNAPSHOT_PATH = path.resolve(
  __dirname,
  "..",
  "..",
  "..",
  "..",
  "artifacts",
  "holdout_2024_2025",
  "holdout_snapshot_2025w52.json"
);

describe("briefingEngine", () => {
  const snapshot = JSON.parse(fs.readFileSync(SNAPSHOT_PATH, "utf-8")) as HoldoutSnapshot;

  it("passes all 5 verifyBriefClaims gates for EN and TL deterministic briefs", () => {
    for (const modelKey of ["lightgbm", "ridge", "kulambo_tl"]) {
      for (const pidsrMode of ["std", "covid_excl"] as const) {
        for (const lang of ["en", "tl"] as const) {
          const text = generateDeterministicBrief(snapshot, {
            lang,
            modelKey,
            pidsrMode,
            asOfDate: "2026-12-22",
          });
          const audit = verifyBriefClaims(text, snapshot, lang);
          expect(audit.passed, `${modelKey}/${pidsrMode}/${lang}: ${JSON.stringify(audit)}`).toBe(true);
        }
      }
    }
  });

  it("rejects hallucinated numbers, causal claims, forbidden medical advice, and wrong language", () => {
    const goodEn = generateDeterministicBrief(snapshot, {
      lang: "en",
      modelKey: "lightgbm",
      pidsrMode: "std",
      asOfDate: "2026-12-22",
    });

    const badNum = verifyBriefClaims(`${goodEn}\nForecasted peak is 999.9 cases.`, snapshot, "en");
    expect(badNum.numericFidelity.passed).toBe(false);
    expect(badNum.numericFidelity.unsupportedNumbers).toContain("999.9");
    expect(badNum.passed).toBe(false);

    const badCausal = verifyBriefClaims(`${goodEn}\nFogging reduces cases by 50% next week.`, snapshot, "en");
    expect(badCausal.causalGuardPassed).toBe(false);
    expect(badCausal.passed).toBe(false);

    const badMed = verifyBriefClaims(`${goodEn}\nPatients should take aspirin dosage at home.`, snapshot, "en");
    expect(badMed.medicalSafetyPassed).toBe(false);
    expect(badMed.passed).toBe(false);

    const badLang = verifyBriefClaims(goodEn, snapshot, "tl");
    expect(badLang.languageCheckPassed).toBe(false);
    expect(badLang.passed).toBe(false);
  });

  it("blocks dynamically constructed PH mobile numbers, emails, linelist headers, and small cells", () => {
    const localNum = "09" + "171234567";
    const intlNum = "+639" + "171234567";
    const badEmail = "patient" + "@" + "gmail.com";
    const sample = `patient_name,philhealth_no\nContact ${localNum} / ${intlNum} / ${badEmail}\nBrgy. Test: 3 cases`;

    const scan = scanTextForPii(sample);
    expect(scan.hasPii).toBe(true);
    const cats = new Set(scan.findings.map((f) => f.category));
    expect(cats.has("ph_mobile_number")).toBe(true);
    expect(cats.has("personal_email")).toBe(true);
    expect(cats.has("linelist_header")).toBe(true);
    expect(cats.has("small_cell_barangay")).toBe(true);

    const ext = extractLguBulletin(sample);
    expect(ext.blockedByPii).toBe(true);
    expect(ext.record).toBeNull();
  });

  it("extracts noisy Taglish compound connector and detects conflicting periods", () => {
    const taglish =
      "QCESD Dengue Update\nFeb 12, 2025 to Feb 18, 2025\nKabuuang kaso ay umabot sa 7,905.\nLingguhang kaso: 437\nStatus: Babala";
    const r1 = extractLguBulletin(taglish);
    expect(r1.blockedByPii).toBe(false);
    expect(r1.record?.cumulative_cases).toBe(7905);
    expect(r1.record?.weekly_cases).toBe(437);
    expect(r1.record?.deaths).toBeNull();
    expect(r1.record?.warning_status).toBe("alert");

    const conflict =
      "QCESD\nQuezon City dengue draft Jan 1, 2025 to Oct 7, 2025 cumulative dengue cases: 9,012.\n" +
      "Updated Jan 1, 2025 to Nov 19, 2025 cumulative dengue cases: 10,743.";
    const r2 = extractLguBulletin(conflict);
    expect(r2.record?.parse_warnings).toContain("conflicting_reporting_period");
    expect(r2.record?.reporting_period_start).toBeNull();
    expect(r2.record?.cumulative_cases).toBeNull();
  });
});
