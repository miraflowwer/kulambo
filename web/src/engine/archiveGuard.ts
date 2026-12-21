export interface ArchiveGuardResult {
  isArchiveMode: boolean;
  isExpired: boolean;
  todayManila: string;
  validUntil: string;
  reason: string;
}

const manilaDateFormatter = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Manila",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

export function getTodayManilaIso(now: Date = new Date()): string {
  return manilaDateFormatter.format(now);
}

/**
 * Enforce automatic Retrospective Archive / Stale Data mode based on Asia/Manila
 * calendar date vs `valid_until` and the immutable `is_retrospective_backtest` flag.
 */
export function evaluateArchiveGuard(
  validUntil: string,
  isRetrospectiveBacktest: boolean,
  now: Date = new Date()
): ArchiveGuardResult {
  const todayManila = getTodayManilaIso(now);
  const isExpired = todayManila > validUntil;
  const isArchiveMode = isExpired || isRetrospectiveBacktest;

  let reason: string;
  if (isExpired && isRetrospectiveBacktest) {
    reason = `Retrospective backtest snapshot expired on ${validUntil} (current Asia/Manila date: ${todayManila}). Not a live operational warning.`;
  } else if (isExpired) {
    reason = `Snapshot validity ended on ${validUntil} (current Asia/Manila date: ${todayManila}). Refresh data before operational use.`;
  } else if (isRetrospectiveBacktest) {
    reason = `Versioned retrospective backtest snapshot (valid through ${validUntil}, current Asia/Manila date: ${todayManila}). Not a live operational warning.`;
  } else {
    reason = `Active snapshot within validity window through ${validUntil} (Asia/Manila: ${todayManila}).`;
  }

  return {
    isArchiveMode,
    isExpired,
    todayManila,
    validUntil,
    reason,
  };
}
