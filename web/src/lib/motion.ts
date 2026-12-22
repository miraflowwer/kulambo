export type MotionToken = "--motion-press" | "--motion-exit" | "--motion-enter";

/**
 * Durations live in index.css. Reading them here keeps timers and CSS in step, and a
 * reduced-motion preference sets every token to 0 so state changes settle at once.
 */
export function readMotionMs(token: MotionToken): number {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(token).trim();
  const value = Number.parseFloat(raw);
  if (!Number.isFinite(value)) return 0;
  return raw.endsWith("ms") ? value : value * 1000;
}
