import type { Feb2025ReplayTrace } from "../types/data.ts";

type ReplayWeek = Feb2025ReplayTrace["weeks"][number];

const REPLAY_YEAR = 2025;
export const REPLAY_PEAK_WEEK = 8;
export const REPLAY_AFTER_PEAK_WEEK = 10;

export function isReplayWeek(week: ReplayWeek | undefined, number: number): boolean {
  return week?.target_yr === REPLAY_YEAR && week.target_wn === number;
}
