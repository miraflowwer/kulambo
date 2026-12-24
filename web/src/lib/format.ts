const DAY_MONTH = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const FULL_DATE = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  year: "numeric",
  timeZone: "UTC",
});

function parseIsoDay(iso: string): Date {
  return new Date(`${iso}T00:00:00Z`);
}

export function formatDate(iso: string): string {
  return FULL_DATE.format(parseIsoDay(iso));
}

export function formatDateRange(startIso: string, endIso: string): string {
  const sameYear = startIso.slice(0, 4) === endIso.slice(0, 4);
  const start = sameYear ? DAY_MONTH.format(parseIsoDay(startIso)) : formatDate(startIso);
  return `${start} to ${formatDate(endIso)}`;
}

const DAY_MS = 86_400_000;

/** First day of a surveillance week. Week 1 always starts on January 1. */
function weekStart(year: number, week: number): Date {
  return new Date(Date.UTC(year, 0, 1) + (week - 1) * 7 * DAY_MS);
}

/** Short axis label such as "Feb 19". */
export function formatWeekStart(year: number, week: number): string {
  return DAY_MONTH.format(weekStart(year, week));
}

export function formatWeek(week: number): string {
  return `W${String(week).padStart(2, "0")}`;
}

export function formatCases(value: number): string {
  return value.toFixed(1);
}

/** Whole cases, for the plain-language summaries. Tables and briefs keep the exact value. */
export function formatWhole(value: number): string {
  return String(Math.round(value));
}

/**
 * The stored quantiles stop at 5% and 95%, so a chance beyond either end is only known to be past it.
 * Tables and briefs keep the computed value.
 */
export function formatChance(fraction: number): string {
  if (fraction < 0.05) return "Less than 5%";
  if (fraction > 0.95) return "More than 95%";
  return `${Math.round(fraction * 100)}%`;
}

export function formatPercent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}

export function formatSigned(value: number, digits = 1): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

export function weeksAhead(horizon: number): string {
  return `${horizon} ${horizon === 1 ? "week" : "weeks"} ahead`;
}

export function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Video time such as "0:48". */
export function formatClock(seconds: number): string {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}
