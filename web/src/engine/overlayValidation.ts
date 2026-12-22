import type { LocalBarangayOverlay } from "../types/data.ts";

export const MAX_OVERLAY_BYTES = 20 * 1024 * 1024;

export type OverlayResult = { ok: true; overlay: LocalBarangayOverlay } | { ok: false; reason: string };

type Shape = Record<string, "number" | "number|null" | "string">;

const DISTRICT_SHAPE: Shape = {
  district: "number",
  n_barangays: "number",
  n_reporting: "number",
  case_count: "number",
  incidence_per_100k: "number|null",
};
const BARANGAY_SHAPE: Shape = {
  barangay: "string",
  psgc_10: "string",
  district: "number",
  case_count: "number|null",
  population_2024: "number",
  incidence_per_100k: "number|null",
};
const CITY_TOTAL_SHAPE: Shape = {
  year: "number",
  brgy_case_sum: "number",
  n_reporting: "number",
  n_missing: "number",
  population_2024: "number",
  incidence_per_100k: "number",
};

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function matches(value: unknown, shape: Shape): boolean {
  if (!isObject(value)) return false;
  return Object.entries(shape).every(([key, type]) => {
    const field = value[key];
    if (type === "string") return typeof field === "string";
    if (type === "number|null" && field === null) return true;
    return typeof field === "number" && Number.isFinite(field);
  });
}

function rowsMatch(value: unknown, shape: Shape): value is unknown[] {
  return Array.isArray(value) && value.length > 0 && value.every((row) => matches(row, shape));
}

/** Checks every field the districts view reads, so a damaged file is refused instead of breaking the page. */
export function parseBarangayOverlay(text: string): OverlayResult {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return { ok: false, reason: "This file is not valid JSON. It may be incomplete or a different file type." };
  }
  if (!isObject(data) || !Array.isArray(data.years) || !isObject(data.by_year)) {
    return { ok: false, reason: "This JSON file does not have the yearly tables this view needs." };
  }
  const { years, by_year: byYear } = data;
  if (years.length === 0 || !years.every((year) => Number.isInteger(year))) {
    return { ok: false, reason: "The list of years is empty or contains something other than years." };
  }
  if (typeof data.n_barangays !== "number" || !rowsMatch(data.annual_city_totals_brgy_sum, CITY_TOTAL_SHAPE)) {
    return { ok: false, reason: "The city totals are missing or incomplete." };
  }
  for (const year of years) {
    const bucket = byYear[String(year)];
    if (!isObject(bucket)) return { ok: false, reason: `The table for ${String(year)} is missing.` };
    if (!rowsMatch(bucket.districts, DISTRICT_SHAPE) || !rowsMatch(bucket.barangays, BARANGAY_SHAPE)) {
      return { ok: false, reason: `The table for ${String(year)} has missing or invalid values.` };
    }
  }
  return { ok: true, overlay: data as unknown as LocalBarangayOverlay };
}
