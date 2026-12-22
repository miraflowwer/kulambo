import { describe, expect, it } from "vitest";
import { parseBarangayOverlay } from "../overlayValidation.ts";

// Invented numbers and names, shaped like the local export.
function syntheticOverlay() {
  return {
    n_barangays: 1,
    years: [2099],
    annual_city_totals_brgy_sum: [
      { year: 2099, brgy_case_sum: 12, n_reporting: 1, n_missing: 0, population_2024: 1000, incidence_per_100k: 1200 },
    ],
    by_year: {
      "2099": {
        districts: [{ district: 1, n_barangays: 1, n_reporting: 1, case_count: 12, incidence_per_100k: 1200 }],
        barangays: [
          {
            barangay: "Example Village",
            psgc_10: "0000000000",
            district: 1,
            case_count: null as number | null,
            population_2024: 1000,
            incidence_per_100k: null,
          },
        ],
      },
    },
  };
}

describe("parseBarangayOverlay", () => {
  it("accepts a complete file, including missing counts", () => {
    expect(parseBarangayOverlay(JSON.stringify(syntheticOverlay())).ok).toBe(true);
  });

  it.each([
    ["text that is not JSON", "{ half a file"],
    ["a JSON array", "[]"],
    ["an unrelated object", JSON.stringify({ years: [2099] })],
    ["an empty year list", JSON.stringify({ ...syntheticOverlay(), years: [] })],
    ["a listed year with no table", JSON.stringify({ ...syntheticOverlay(), years: [2098] })],
    ["missing city totals", JSON.stringify({ ...syntheticOverlay(), annual_city_totals_brgy_sum: [] })],
  ])("refuses %s with a reason", (_name, text) => {
    const result = parseBarangayOverlay(text);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason.length).toBeGreaterThan(10);
  });

  it("refuses nested values of the wrong type", () => {
    const overlay = syntheticOverlay();
    overlay.by_year["2099"].barangays[0].case_count = "twelve" as unknown as number;
    const result = parseBarangayOverlay(JSON.stringify(overlay));
    expect(result).toEqual({ ok: false, reason: "The table for 2099 has missing or invalid values." });
  });
});
