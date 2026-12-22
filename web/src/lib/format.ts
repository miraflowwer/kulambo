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

export function formatWeek(week: number): string {
  return `W${String(week).padStart(2, "0")}`;
}

export function formatCases(value: number): string {
  return value.toFixed(1);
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
