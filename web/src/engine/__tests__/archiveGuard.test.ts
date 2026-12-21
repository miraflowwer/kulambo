import { describe, expect, it } from "vitest";
import { evaluateArchiveGuard, getTodayManilaIso } from "../archiveGuard.ts";

describe("archiveGuard", () => {
  it("formats current date in Asia/Manila timezone across UTC midnight boundary", () => {
    // 2026-02-25T16:30:00Z is 2026-02-26T00:30:00+08:00 in Asia/Manila.
    const utcEvening = new Date("2026-02-25T16:30:00Z");
    expect(getTodayManilaIso(utcEvening)).toBe("2026-02-26");
  });

  it("reports active non-archive state only when within valid_until and not retrospective", () => {
    const activeDate = new Date("2026-02-20T04:00:00Z");
    const result = evaluateArchiveGuard("2026-02-25", false, activeDate);
    expect(result.isExpired).toBe(false);
    expect(result.isArchiveMode).toBe(false);
    expect(result.todayManila).toBe("2026-02-20");
  });

  it("forces archive mode when is_retrospective_backtest is true even before expiry", () => {
    const activeDate = new Date("2026-02-20T04:00:00Z");
    const result = evaluateArchiveGuard("2026-02-25", true, activeDate);
    expect(result.isExpired).toBe(false);
    expect(result.isArchiveMode).toBe(true);
    expect(result.reason).toContain("Not a live operational warning");
  });

  it("flags expired snapshots after valid_until in Asia/Manila", () => {
    const expiredDate = new Date("2026-02-25T16:05:00Z"); // 2026-02-26 in Manila
    const result = evaluateArchiveGuard("2026-02-25", false, expiredDate);
    expect(result.isExpired).toBe(true);
    expect(result.isArchiveMode).toBe(true);
    expect(result.todayManila).toBe("2026-02-26");
  });
});
