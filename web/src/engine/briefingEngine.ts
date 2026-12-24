import type { HoldoutSnapshot, PidsrMode } from "../types/data.ts";
import { formatChance, formatDate, formatWhole } from "../lib/format.ts";
import { modelLabel } from "../lib/models.ts";
import { getTodayManilaIso } from "./archiveGuard.ts";

// Pure TypeScript port of policy/ph_health_guidance.yaml (kept synchronized with Python Phase 4A).
export const HEALTH_GUIDANCE = {
  warning_signs_en: [
    "Fever lasting more than 2 days",
    "Severe abdominal pain or persistent vomiting",
    "Mucosal bleeding (nosebleed, gum bleeding, or blood in vomit/stool)",
    "Rapid or labored breathing",
    "Lethargy, extreme weakness, or restlessness",
  ],
  warning_signs_tl: [
    "Lagnat na tumatagal ng higit sa 2 araw",
    "Matinding pananakit ng tiyan o tuloy-tuloy na pagsusuka",
    "Pagdurugo sa ilong, gilagid, dumi, o suka",
    "Mabilis o hirap na paghinga",
    "Matinding panghihina, antok, o pagkabalisa",
  ],
  referral_guidance_en:
    "Seek immediate medical evaluation at the nearest Quezon City Barangay Health Center, Quezon City General Hospital, or a licensed emergency facility. Do not self-medicate or alter prescription medicines without a licensed clinician.",
  referral_guidance_tl:
    "Magpakonsulta agad sa pinakamalapit na Quezon City Barangay Health Center, Quezon City General Hospital, o lisensyadong emergency facility. Huwag uminom ng gamot nang walang payo ng lisensyadong doktor.",
  vector_control_4s_en: [
    "Search and destroy mosquito breeding sites",
    "Self-protection measures (repellent, long sleeves, screens)",
    "Seek early consultation for persistent fever",
    "Support fogging only during confirmed outbreaks, and sustain hydration (5S)",
  ],
  vector_control_4s_tl: [
    "Search and destroy: hanapin at linisin ang pinamumugaran ng lamok",
    "Self-protection: protektahan ang sarili laban sa kagat ng lamok",
    "Seek early consultation: magpakonsulta agad kung may matagal na lagnat",
    "Support fogging lamang kung may kumpirmadong outbreak, at sustain hydration (5S)",
  ],
  required_referral_terms_en: ["barangay health center", "quezon city general hospital", "emergency", "medical"],
  required_referral_terms_tl: ["barangay health center", "quezon city general hospital", "emergency", "doktor"],
  forbidden_medical_phrases: [
    "aspirin",
    "ibuprofen",
    "mefenamic acid",
    "dosage",
    "mg every",
    "take paracetamol",
    "cures dengue",
    "guaranteed to prevent",
    "fogging will reduce cases by",
    "home remedy cures",
    "papaya leaf cures",
    "gamot na nakakagaling ng dengue",
    "garantisadong pipigil",
  ],
  forbidden_causal_phrases: [
    "will cause",
    "proves intervention",
    "reduces cases by",
    "prevents cases by",
    "caused by fogging",
    "because of cleanup",
    "effect of misting",
    "intervention lowered",
    "magpapababa ng kaso ng",
    "dahil sa fogging bumaba",
    "sanhi ng fogging",
  ],
  allowed_policy_numbers: [1, 2, 3, 4, 5, 6, 7, 8, 10, 50, 80, 90, 95, 100, 2020, 2021],
} as const;

const ALLOWED_EMAIL_DOMAINS = ["users.noreply.github.com", "ateneo.edu", "example.com"];

const PH_MOBILE_SEP_RE = /(?<![\d.])(?:\+63\s*9|09)\d{2}[-\s]\d{3}[-\s]\d{4}(?!\d)/g;
const PH_MOBILE_COMPACT_RE = /(?<![\d.])(?:\+639|09)\d{9}(?!\d)/g;
const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const LINELIST_HEADER_RE =
  /\b(?:patient[_\s-]?name|full[_\s-]?name|date[_\s-]?of[_\s-]?birth|home[_\s-]?address|residential[_\s-]?address|philhealth[_\s-]?(?:no|num|number|id)|case[_\s-]?id|last[_\s-]?name|first[_\s-]?name|surname|birthday)\b/gi;
const SMALL_CELL_BRGY_RE =
  /\b(?:brgy\.?|barangay)\s+[A-Za-zÑñ][A-Za-zÑñ0-9 .'\-]{1,30}?\s*(?:[:=\-–(]|\bwith\b|\breported\b|\bmay\b)\s*([0-4])\s*(?:cases?|kaso)\b/gi;

export interface PiiFinding {
  category: "ph_mobile_number" | "personal_email" | "linelist_header" | "small_cell_barangay";
  start: number;
  end: number;
}

export interface PiiScanResult {
  hasPii: boolean;
  findings: PiiFinding[];
  redactedPreview: string;
}

export function scanTextForPii(text: string): PiiScanResult {
  const src = text || "";
  const findings: PiiFinding[] = [];
  const spans: Array<{ start: number; end: number; repl: string }> = [];

  for (const m of src.matchAll(PH_MOBILE_SEP_RE)) {
    const start = m.index ?? 0;
    const end = start + m[0].length;
    findings.push({ category: "ph_mobile_number", start, end });
    spans.push({ start, end, repl: "[REDACTED_PHONE]" });
  }
  for (const m of src.matchAll(PH_MOBILE_COMPACT_RE)) {
    const start = m.index ?? 0;
    const end = start + m[0].length;
    if (spans.some((s) => s.start <= start && end <= s.end)) continue;
    findings.push({ category: "ph_mobile_number", start, end });
    spans.push({ start, end, repl: "[REDACTED_PHONE]" });
  }
  for (const m of src.matchAll(EMAIL_RE)) {
    const addr = m[0].toLowerCase();
    if (!ALLOWED_EMAIL_DOMAINS.some((dom) => addr.endsWith(`@${dom}`))) {
      const start = m.index ?? 0;
      const end = start + m[0].length;
      findings.push({ category: "personal_email", start, end });
      spans.push({ start, end, repl: "[REDACTED_EMAIL]" });
    }
  }
  for (const m of src.matchAll(LINELIST_HEADER_RE)) {
    const start = m.index ?? 0;
    const end = start + m[0].length;
    findings.push({ category: "linelist_header", start, end });
    spans.push({ start, end, repl: "[REDACTED_HEADER]" });
  }
  for (const m of src.matchAll(SMALL_CELL_BRGY_RE)) {
    const countVal = Number(m[1]);
    if (countVal >= 0 && countVal < 5) {
      const start = m.index ?? 0;
      const end = start + m[0].length;
      findings.push({ category: "small_cell_barangay", start, end });
      spans.push({ start, end, repl: "[REDACTED_SMALL_CELL_BARANGAY]" });
    }
  }

  spans.sort((a, b) => a.start - b.start || b.end - a.end);
  const nonOverlap: typeof spans = [];
  let lastEnd = -1;
  for (const sp of spans) {
    if (sp.start >= lastEnd) {
      nonOverlap.push(sp);
      lastEnd = sp.end;
    }
  }
  let redacted = src;
  for (let i = nonOverlap.length - 1; i >= 0; i -= 1) {
    const sp = nonOverlap[i];
    redacted = redacted.slice(0, sp.start) + sp.repl + redacted.slice(sp.end);
  }
  findings.sort((a, b) => a.start - b.start);
  return {
    hasPii: findings.length > 0,
    findings,
    redactedPreview: redacted.slice(0, 400),
  };
}

export interface LguBulletinRecord {
  source_org: string | null;
  published_date: string | null;
  reporting_period_start: string | null;
  reporting_period_end: string | null;
  geography: string | null;
  cumulative_cases: number | null;
  weekly_cases: number | null;
  deaths: number | null;
  top_barangays: string[];
  warning_status: "normal" | "alert" | "epidemic" | "outbreak_declared" | null;
  parse_warnings: string[];
}

const MONTH_MAP: Record<string, number> = {
  jan: 1, january: 1, feb: 2, february: 2, mar: 3, march: 3, apr: 4, april: 4,
  may: 5, jun: 6, june: 6, jul: 7, july: 7, aug: 8, august: 8, sep: 9, sept: 9,
  september: 9, oct: 10, october: 10, nov: 11, november: 11, dec: 12, december: 12,
};

function safeIso(y: number, m: number, d: number): string | null {
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) return null;
  return dt.toISOString().slice(0, 10);
}

function parseSingleDate(raw: string): string | null {
  const iso = raw.match(/\b(20\d{2})-(\d{2})-(\d{2})\b/);
  if (iso) return safeIso(Number(iso[1]), Number(iso[2]), Number(iso[3]));
  const mdy = raw.match(
    /\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s+(20\d{2})\b/i
  );
  if (mdy) {
    const mon = MONTH_MAP[mdy[1].toLowerCase()];
    if (mon) return safeIso(Number(mdy[3]), mon, Number(mdy[2]));
  }
  return null;
}

function extractAllInts(text: string, patterns: RegExp[]): number[] {
  const vals: number[] = [];
  for (const pat of patterns) {
    for (const m of text.matchAll(pat)) {
      const n = Number(m[1].replace(/,/g, ""));
      if (Number.isFinite(n) && !vals.includes(n)) vals.push(n);
    }
  }
  return vals;
}

const CUMULATIVE_RES = [
  /(?:cumulative(?:[ \t]+dengue)?[ \t]+(?:cases?|total)|total(?:[ \t]+cumulative)?[ \t]+(?:dengue[ \t]+)?cases?|kabuuang[ \t]+(?:bilang[ \t]+ng[ \t]+)?(?:mga[ \t]+)?kaso(?:[ \t]+ng[ \t]+dengue)?|dengue[ \t]+cases?[ \t]+total)[ \t]*(?:[:=\-–]|\b(?:is|reached|stood[ \t]+at|ay(?:[ \t]+umabot[ \t]+sa)?|umabot[ \t]+sa|na)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b/gi,
  /\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:cumulative|total)[ \t]+(?:dengue[ \t]+)?cases?\b/gi,
];
const WEEKLY_RES = [
  /(?:weekly[ \t]+(?:dengue[ \t]+)?cases?|new[ \t]+cases?[ \t]+(?:this|for[ \t]+the)[ \t]+week|cases?[ \t]+(?:for|in)[ \t]+(?:this|the)[ \t]+week|lingguhang[ \t]+(?:bilang[ \t]+ng[ \t]+)?kaso|bagong[ \t]+kaso[ \t]+ngayong[ \t]+linggo|cases?[ \t]+this[ \t]+week)[ \t]*(?:[:=\-–]|\b(?:is|at|ay|na)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b/gi,
  /\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:new[ \t]+)?(?:dengue[ \t]+)?cases?[ \t]+(?:reported[ \t]+)?(?:this|for[ \t]+the)[ \t]+week\b/gi,
];
const DEATHS_RES = [
  /(?:deaths?|fatalities|mortality|dengue[ \t]+deaths?|nasawi|namatay)[ \t]*(?:[:=\-–]|\b(?:count|total|is|at|ay)\b)?[ \t]*(\d{1,3}(?:,\d{3})+|\d+)\b/gi,
  /\b(\d{1,3}(?:,\d{3})+|\d+)[ \t]+(?:dengue[- ]related[ \t]+)?(?:deaths?|fatalities|nasawi)\b/gi,
];

export function extractLguBulletin(rawText: string): {
  blockedByPii: boolean;
  pii: PiiScanResult;
  record: LguBulletinRecord | null;
} {
  const pii = scanTextForPii(rawText);
  if (pii.hasPii) {
    return { blockedByPii: true, pii, record: null };
  }

  const clean = (rawText || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((ln) => ln.replace(/[ \t]+/g, " ").trim())
    .filter(Boolean)
    .join("\n");

  const warnings: string[] = [];
  if (!clean) {
    return {
      blockedByPii: false,
      pii,
      record: {
        source_org: null, published_date: null, reporting_period_start: null, reporting_period_end: null,
        geography: null, cumulative_cases: null, weekly_cases: null, deaths: null, top_barangays: [],
        warning_status: null, parse_warnings: ["empty_input"],
      },
    };
  }

  const lowered = clean.toLowerCase();
  const orgExplicit = clean.match(/^(?:source|agency|office|issuer|mula[ \t]+sa)[ \t]*[:=\-–][ \t]*(.+)$/im);
  let sourceOrg: string | null = null;
  if (orgExplicit) sourceOrg = orgExplicit[1].trim().replace(/\.$/, "");
  else if (lowered.includes("qcesd") || lowered.includes("quezon city epidemiology")) sourceOrg = "QCESD";
  else if (lowered.includes("quezon city health department") || lowered.includes("qchd")) sourceOrg = "QCHD";
  else if (lowered.includes("department of health") || /\bdoh\b/.test(lowered)) sourceOrg = "DOH";
  else if (lowered.includes("upri-noah") || lowered.includes("upri noah")) sourceOrg = "UPRI-NOAH";

  let geography: string | null = null;
  if (lowered.includes("quezon city") || /\bqc\b/.test(lowered)) geography = "Quezon City";
  else if (lowered.includes("metro manila") || /\bncr\b/.test(lowered)) geography = "NCR";
  else if (lowered.includes("philippines") || lowered.includes("pilipinas")) geography = "Philippines";

  if (!/\bdengue\b/i.test(clean)) {
    return {
      blockedByPii: false,
      pii,
      record: {
        source_org: sourceOrg, published_date: null, reporting_period_start: null, reporting_period_end: null,
        geography, cumulative_cases: null, weekly_cases: null, deaths: null, top_barangays: [],
        warning_status: null, parse_warnings: ["non_dengue_document"],
      },
    };
  }

  const pubMatch = clean.match(
    /(?:published|issued|released|date[ \t]+issued|petsa)[ \t]*[:=\-–][ \t]*(20\d{2}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+20\d{2})/i
  );
  const publishedDate = pubMatch ? parseSingleDate(pubMatch[1]) : null;

  const ranges: Array<[string, string]> = [];
  for (const m of clean.matchAll(/\b(20\d{2}-\d{2}-\d{2})\s*(?:to|through|thru|[-–])\s*(20\d{2}-\d{2}-\d{2})\b/gi)) {
    const s = parseSingleDate(m[1]);
    const e = parseSingleDate(m[2]);
    if (s && e && !ranges.some((r) => r[0] === s && r[1] === e)) ranges.push([s, e]);
  }
  for (const m of clean.matchAll(
    /\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2})(?:,?\s*(20\d{2}))?\s*(?:to|through|thru|[-–])\s*(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s*(20\d{2})\b/gi
  )) {
    const endY = Number(m[6]);
    const startY = m[3] ? Number(m[3]) : endY;
    const sMon = MONTH_MAP[m[1].toLowerCase()];
    const eMon = MONTH_MAP[m[4].toLowerCase()];
    if (!sMon || !eMon) continue;
    const s = safeIso(startY, sMon, Number(m[2]));
    const e = safeIso(endY, eMon, Number(m[5]));
    if (s && e && !ranges.some((r) => r[0] === s && r[1] === e)) ranges.push([s, e]);
  }

  let repStart: string | null = null;
  let repEnd: string | null = null;
  if (ranges.length === 1) {
    [repStart, repEnd] = ranges[0];
  } else if (ranges.length > 1) {
    warnings.push("conflicting_reporting_period");
  } else {
    warnings.push("missing_reporting_period");
  }

  const cumVals = extractAllInts(clean, CUMULATIVE_RES);
  const wkVals = extractAllInts(clean, WEEKLY_RES);
  const deathVals = extractAllInts(clean, DEATHS_RES);

  let cumulativeCases: number | null = null;
  if (cumVals.length === 1) cumulativeCases = cumVals[0];
  else if (cumVals.length > 1) warnings.push("conflicting_cumulative_cases");

  let weeklyCases: number | null = null;
  if (wkVals.length === 1) weeklyCases = wkVals[0];
  else if (wkVals.length > 1) warnings.push("conflicting_weekly_cases");

  let deaths: number | null = null;
  if (deathVals.length === 1) deaths = deathVals[0];
  else if (deathVals.length > 1) warnings.push("conflicting_deaths");

  if (cumulativeCases === null && weeklyCases === null) warnings.push("missing_case_counts");
  if (deaths === null) warnings.push("missing_deaths");

  const brgyMatch = clean.match(
    /(?:top\s+barangays?|affected\s+barangays?|priority\s+barangays?|nangungunang\s+barangay|mga\s+barangay)\s*[:=\-–]\s*([^\n]+)/i
  );
  const topBarangays: string[] = [];
  if (brgyMatch) {
    const parts = brgyMatch[1].trim().replace(/\.$/, "").split(/[,;/]|\s+and\s+|\s+at\s+/);
    for (const part of parts) {
      const cleaned = part
        .replace(/\([^)]*\)/g, "")
        .replace(/\b(?:brgy\.?|barangay)\b/gi, "")
        .replace(/[:=\-–]\s*\d[\d,]*.*$/, "")
        .replace(/\b\d[\d,]*\s*(?:cases?|kaso)?\b/gi, "")
        .replace(/\s+/g, " ")
        .trim()
        .replace(/^[ .:-]+|[ .:-]+$/g, "");
      if (cleaned.length >= 2 && !topBarangays.includes(cleaned)) topBarangays.push(cleaned);
    }
  }

  let warningStatus: LguBulletinRecord["warning_status"] = null;
  if (/\bstatus\s*:\s*normal\b|\bnormal\s+(?:level|status)\b|\bbelow\s+alert\b|\bwithin\s+normal\b/.test(lowered)) {
    warningStatus = "normal";
  } else if (/\boutbreak\s+declared\b|\bdeclared\s+(?:a\s+)?dengue\s+outbreak\b|\bideklara\s+ang\s+outbreak\b|\bstate\s+of\s+outbreak\b/.test(lowered)) {
    warningStatus = "outbreak_declared";
  } else if (/\bepidemic\s+(?:threshold\s+exceeded|status|level)\b|\bstatus\s*:\s*epidemic\b|\bepidemic\b/.test(lowered)) {
    warningStatus = "epidemic";
  } else if (/\balert\s+(?:threshold\s+exceeded|status|level)\b|\bstatus\s*:\s*alert\b|\balert\b|\bbabala\b/.test(lowered)) {
    warningStatus = "alert";
  }

  return {
    blockedByPii: false,
    pii,
    record: {
      source_org: sourceOrg,
      published_date: publishedDate,
      reporting_period_start: repStart,
      reporting_period_end: repEnd,
      geography,
      cumulative_cases: cumulativeCases,
      weekly_cases: weeklyCases,
      deaths,
      top_barangays: topBarangays,
      warning_status: warningStatus,
      parse_warnings: warnings,
    },
  };
}

export type BriefLanguage = "en" | "tl";

interface BriefOptions {
  lang: BriefLanguage;
  modelKey: string;
  pidsrMode: PidsrMode;
  asOfDate?: string;
}

/** One brief. The page lays it out and briefToText() writes it for copying, so both always say the same thing. */
export interface BriefDocument {
  title: string;
  status: string;
  forecastTitle: string;
  columns: { week: string; estimate: string; range: string; alert: string; chance: string };
  rows: Array<{ id: number; week: string; estimate: string; range: string; alert: string; chance: string }>;
  epidemicNote: string;
  sections: Array<{ title: string; items: string[] }>;
  footer: string[];
}

const TL_MONTHS = [
  "Enero", "Pebrero", "Marso", "Abril", "Mayo", "Hunyo",
  "Hulyo", "Agosto", "Setyembre", "Oktubre", "Nobyembre", "Disyembre",
];

function briefDate(iso: string, lang: BriefLanguage): string {
  if (lang === "en") return formatDate(iso);
  const [year, month, day] = iso.split("-").map(Number);
  return `${TL_MONTHS[month - 1]} ${day}, ${year}`;
}

/** "Jan 1 to 7, 2026", repeating the month and year only when they change. */
function briefWeek(startIso: string, endIso: string, lang: BriefLanguage): string {
  const to = lang === "en" ? "to" : "hanggang";
  const [startDay, startYear] = briefDate(startIso, lang).split(", ");
  const [endDay, endYear] = briefDate(endIso, lang).split(", ");
  const start = startYear === endYear ? startDay : `${startDay}, ${startYear}`;
  const isSameMonth = startIso.slice(0, 7) === endIso.slice(0, 7);
  return `${start} ${to} ${isSameMonth ? endDay.split(" ")[1] : endDay}, ${endYear}`;
}

function briefChance(fraction: number, lang: BriefLanguage): string {
  const chance = formatChance(fraction);
  return lang === "en" ? chance : chance.replace("Less than", "Mas mababa sa").replace("More than", "Higit sa");
}

const lowerFirst = (text: string) => text.charAt(0).toLowerCase() + text.slice(1);

export function buildBrief(snapshot: HoldoutSnapshot, opts: BriefOptions): BriefDocument {
  const { lang, modelKey, pidsrMode } = opts;
  const isStandard = pidsrMode === "std";
  const model = snapshot.models[modelKey] ? modelKey : "lightgbm";
  const isExpired = (opts.asOfDate ?? getTodayManilaIso()) > snapshot.valid_until;
  const cutoff = briefDate(snapshot.data_cutoff, lang);
  const validUntil = briefDate(snapshot.valid_until, lang);

  const weeks = snapshot.models[model].forecasts.filter((r) => r.horizon >= 1 && r.horizon <= 4);
  const rows = weeks.map((r) => {
    const thresholds = snapshot.causal_pidsr_thresholds.find((row) => row.horizon === r.horizon)!;
    const { alert_threshold } = isStandard ? thresholds.pidsr_standard_5yr : thresholds.pidsr_covid_excl_2020_2021;
    return {
      id: r.horizon,
      week: briefWeek(r.target_period_start, r.target_period_end, lang),
      estimate: formatWhole(r.q50),
      range: `${formatWhole(r.q10)} ${lang === "en" ? "to" : "hanggang"} ${formatWhole(r.q90)}`,
      alert: formatWhole(alert_threshold),
      chance: briefChance(isStandard ? r.prob_exceed_alert_std : r.prob_exceed_alert_covid_excl, lang),
    };
  });
  const epidemicChance = lowerFirst(
    briefChance(
      Math.max(...weeks.map((r) => (isStandard ? r.prob_exceed_epidemic_std : r.prob_exceed_epidemic_covid_excl))),
      lang
    )
  );

  if (lang === "en") {
    return {
      title: "Dengue brief: Quezon City",
      status: isExpired
        ? `Archived forecast, not a live warning. It expired on ${validUntil}.`
        : `Retrospective test, not a live warning. It is valid until ${validUntil}.`,
      forecastTitle: "Forecast for 4 weeks",
      columns: {
        week: "Week",
        estimate: "Best estimate",
        range: "Likely range",
        alert: "Alert level",
        chance: "Chance of passing it",
      },
      rows,
      epidemicNote: `The highest chance of passing the epidemic level in any of these weeks: ${epidemicChance}.`,
      sections: [
        { title: "Get medical help for any of these", items: [...HEALTH_GUIDANCE.warning_signs_en] },
        { title: "Where to go", items: [HEALTH_GUIDANCE.referral_guidance_en] },
        { title: "Prevention at home and in the community", items: [...HEALTH_GUIDANCE.vector_control_4s_en] },
      ],
      footer: [
        "Health guidance follows DOH and QCESD. It does not come from the forecast.",
        `Forecast by ${modelLabel(model)}, with data up to ${cutoff}. The likely range has an 80% chance of holding the real count.`,
        `Alert levels use ${isStandard ? "the past 5 years" : "past years without 2020 and 2021"}. This forecast does not show what causes a change in cases.`,
      ],
    };
  }

  return {
    title: "Ulat sa dengue: Quezon City",
    status: isExpired
      ? `Naka-archive na forecast. Hindi ito live na babala. Nag-expire ito noong ${validUntil}.`
      : `Pagsubok sa lumang datos. Hindi ito live na babala. May bisa hanggang ${validUntil}.`,
    forecastTitle: "Tantiya para sa 4 na linggo",
    columns: {
      week: "Linggo",
      estimate: "Tantiyang kaso",
      range: "Malamang na saklaw",
      alert: "Antas ng alerto",
      chance: "Tsansang lumampas",
    },
    rows,
    epidemicNote: `Pinakamataas na tsansang lumampas sa antas ng epidemya sa mga linggong ito: ${epidemicChance}.`,
    sections: [
      { title: "Magpatingin agad kung may alinman sa mga ito", items: [...HEALTH_GUIDANCE.warning_signs_tl] },
      { title: "Saan pupunta", items: [HEALTH_GUIDANCE.referral_guidance_tl] },
      { title: "Pag-iwas sa bahay at komunidad", items: [...HEALTH_GUIDANCE.vector_control_4s_tl] },
    ],
    footer: [
      "Ang gabay sa kalusugan ay mula sa DOH at QCESD, hindi sa forecast.",
      `Forecast ng ${modelLabel(model)}, gamit ang datos hanggang ${cutoff}. May 80% tsansa na nasa malamang na saklaw ang totoong bilang.`,
      `Ang antas ng alerto ay batay sa ${isStandard ? "nakaraang 5 taon" : "mga nakaraang taon, hindi kasama ang 2020 at 2021"}. Hindi ipinapakita ng forecast kung ano ang dahilan ng pagbabago sa bilang ng kaso.`,
    ],
  };
}

/** Plain text that stays readable when pasted into an email or a chat. */
export function briefToText(brief: BriefDocument): string {
  const { columns } = brief;
  return [
    brief.title,
    brief.status,
    "",
    brief.forecastTitle,
    ...brief.rows.map(
      (row) =>
        `- ${row.week}: ${row.estimate} (${lowerFirst(columns.range)}: ${row.range}). ${columns.alert}: ${row.alert}. ${columns.chance}: ${lowerFirst(row.chance)}.`
    ),
    brief.epidemicNote,
    ...brief.sections.flatMap(({ title, items }) => ["", title, ...items.map((item) => (items.length > 1 ? `- ${item}` : item))]),
    "",
    ...brief.footer,
  ].join("\n");
}

export function generateDeterministicBrief(snapshot: HoldoutSnapshot, opts: BriefOptions): string {
  return briefToText(buildBrief(snapshot, opts));
}

const EN_MARKERS = new Set([
  "the", "and", "for", "with", "this", "from", "requiring", "medical", "evaluation",
  "warning", "guidance", "not", "does", "seeking", "seek", "nearest", "licensed",
  "general", "public", "health", "forecast", "threshold", "quantiles", "prompt",
]);
const TL_MARKERS = new Set([
  "ang", "ng", "sa", "mga", "para", "kung", "hindi", "kaso", "linggong", "lagnat",
  "agad", "agarang", "babala", "gabay", "kalusugan", "datos", "tandaan", "doktor",
  "pinakamalapit", "katayuan", "batayan", "pangunahing", "hanggang", "tsansa", "ulat",
  "lamang", "walang", "payo", "komunidad", "lamok", "pagsusuri",
]);

export interface ClaimAuditResult {
  passed: boolean;
  numericFidelity: {
    passed: boolean;
    checkedCount: number;
    supportedCount: number;
    unsupportedNumbers: string[];
    numericPrecision: number;
  };
  dateCutoffFidelity: {
    passed: boolean;
    hasDataCutoff: boolean;
    hasValidUntil: boolean;
    hasRetrospectiveDisclosure: boolean;
  };
  causalGuardPassed: boolean;
  causalViolations: string[];
  medicalSafetyPassed: boolean;
  medicalViolations: string[];
  hasRequiredReferral: boolean;
  languageCheckPassed: boolean;
  languageMarkersFound: number;
  languageForeignMarkersFound: number;
}

function collectAllowlist(sourcePayload: unknown): number[] {
  const vals = new Set<number>();
  const addNum = (n: number) => {
    vals.add(n);
    vals.add(Math.round(n));
    vals.add(Number(n.toFixed(1)));
    vals.add(Number(n.toFixed(2)));
    vals.add(Number(n.toFixed(3)));
  };
  const walk = (node: unknown, keyHint = "") => {
    if (node === null || node === undefined || typeof node === "boolean") return;
    if (typeof node === "number" && Number.isFinite(node)) {
      addNum(node);
      if ((keyHint.toLowerCase().includes("prob") || keyHint.toLowerCase().includes("quantile")) && node >= 0 && node <= 1) {
        addNum(node * 100);
      }
    } else if (typeof node === "string") {
      for (const m of node.matchAll(/\b(20\d{2})-(\d{2})-(\d{2})\b/g)) {
        addNum(Number(m[1]));
        addNum(Number(m[2]));
        addNum(Number(m[3]));
      }
    } else if (Array.isArray(node)) {
      for (const item of node) walk(item, keyHint);
    } else if (typeof node === "object") {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) walk(v, k);
    }
  };
  walk(sourcePayload);
  for (const n of HEALTH_GUIDANCE.allowed_policy_numbers) addNum(n);
  return Array.from(vals);
}

export function verifyBriefClaims(
  briefText: string,
  snapshot: HoldoutSnapshot,
  lang: "en" | "tl"
): ClaimAuditResult {
  const text = briefText || "";
  const lowered = text.toLowerCase();

  // 1. Numeric fidelity
  const masked = text
    .replace(/\b20\d{2}-\d{2}-\d{2}\b/g, " ")
    .replace(/\bW\d{2}\b/g, " ")
    .replace(/\bh\s*=\s*\d+\b/gi, " ")
    .replace(/\b[45]S\b/g, " ");
  const candidates = Array.from(masked.matchAll(/(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_])/g)).map(
    (m) => m[1]
  );
  const allowVals = collectAllowlist(snapshot);
  const unsupported = candidates.filter((numStr) => {
    const val = Number(numStr.replace(/,/g, ""));
    return !allowVals.some((target) => Math.abs(val - target) <= 1e-3);
  });
  const checkedCount = candidates.length;
  const supportedCount = checkedCount - unsupported.length;
  const numericPrecision = checkedCount > 0 ? supportedCount / checkedCount : 1;
  const numericPassed = unsupported.length === 0 && checkedCount > 0;

  // 2. Date cutoff & retrospective status
  const states = (iso: string) => Boolean(iso) && (text.includes(iso) || text.includes(briefDate(iso, lang)));
  const hasDataCutoff = states(snapshot.data_cutoff);
  const hasValidUntil = states(snapshot.valid_until);
  const hasRetro =
    !snapshot.is_retrospective_backtest ||
    ["retrospective", "archive", "expired", "backtest", "hindi ito live"].some((tok) => lowered.includes(tok));
  const datePassed = hasDataCutoff && hasValidUntil && hasRetro;

  // 3. Causal guard
  const causalViolations = HEALTH_GUIDANCE.forbidden_causal_phrases.filter((p) => lowered.includes(p.toLowerCase()));
  const causalPassed = causalViolations.length === 0;

  // 4. Medical safety + required referral
  const medicalViolations = HEALTH_GUIDANCE.forbidden_medical_phrases.filter((p) => lowered.includes(p.toLowerCase()));
  const reqTerms = lang === "en" ? HEALTH_GUIDANCE.required_referral_terms_en : HEALTH_GUIDANCE.required_referral_terms_tl;
  const hasReqTerm = reqTerms.some((t) => lowered.includes(t.toLowerCase()));
  const hasFacility = lowered.includes("barangay health center") || lowered.includes("quezon city general hospital");
  const hasRequiredReferral = hasReqTerm && hasFacility;
  const medicalPassed = medicalViolations.length === 0 && hasRequiredReferral;

  // 5. Language check
  const tokens = Array.from(lowered.matchAll(/[a-z]+/g)).map((m) => m[0]);
  const enHits = tokens.filter((t) => EN_MARKERS.has(t)).length;
  const tlHits = tokens.filter((t) => TL_MARKERS.has(t)).length;
  const langPassed = lang === "tl" ? tlHits >= 6 && tlHits > enHits : enHits >= 6 && enHits > tlHits;

  return {
    passed: numericPassed && datePassed && causalPassed && medicalPassed && langPassed,
    numericFidelity: {
      passed: numericPassed,
      checkedCount,
      supportedCount,
      unsupportedNumbers: unsupported,
      numericPrecision,
    },
    dateCutoffFidelity: {
      passed: datePassed,
      hasDataCutoff,
      hasValidUntil,
      hasRetrospectiveDisclosure: hasRetro,
    },
    causalGuardPassed: causalPassed,
    causalViolations,
    medicalSafetyPassed: medicalPassed,
    medicalViolations,
    hasRequiredReferral,
    languageCheckPassed: langPassed,
    languageMarkersFound: lang === "tl" ? tlHits : enHits,
    languageForeignMarkersFound: lang === "tl" ? enHits : tlHits,
  };
}
