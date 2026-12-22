import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { readMotionMs } from "../../lib/motion.ts";

interface ViewTransitionProps<K extends string> {
  activeKey: K;
  render: (key: K) => ReactNode;
}

/**
 * Swaps views one at a time: the outgoing view closes fully, then the most recently
 * requested view opens and its heading takes focus. Every step runs on a timer, so nothing waits on an animation event.
 */
export function ViewTransition<K extends string>({ activeKey, render }: ViewTransitionProps<K>) {
  const [shownKey, setShownKey] = useState<K>(activeKey);
  const boundaryRef = useRef<HTMLDivElement | null>(null);
  const latestKey = useRef<K>(activeKey);
  const previousHeight = useRef<number | null>(null);
  latestKey.current = activeKey;
  const isClosing = activeKey !== shownKey;

  useEffect(() => {
    if (!isClosing) return;
    const timer = window.setTimeout(() => {
      previousHeight.current = boundaryRef.current?.offsetHeight ?? null;
      setShownKey(latestKey.current);
    }, readMotionMs("--motion-exit"));
    return () => window.clearTimeout(timer);
  }, [isClosing]);

  useLayoutEffect(() => {
    const boundary = boundaryRef.current;
    const from = previousHeight.current;
    previousHeight.current = null;
    if (!boundary || from === null) return;

    window.scrollTo({ top: 0, behavior: "instant" });
    boundary.querySelector<HTMLElement>("h1")?.focus({ preventScroll: true });

    const enterMs = readMotionMs("--motion-enter");
    if (enterMs === 0) return;
    const to = boundary.offsetHeight;
    boundary.style.height = `${from}px`;
    boundary.dataset.resizing = "";
    void boundary.offsetHeight;
    boundary.style.height = `${to}px`;
    const release = () => {
      boundary.style.height = "";
      delete boundary.dataset.resizing;
    };
    const timer = window.setTimeout(release, enterMs);
    // A rotation or resize mid-transition makes the target height stale, so let content decide.
    window.addEventListener("resize", release);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("resize", release);
      release();
    };
  }, [shownKey]);

  return (
    <div className="view-boundary" ref={boundaryRef}>
      <div
        key={shownKey}
        data-view={shownKey}
        className="view"
        data-closing={isClosing ? "" : undefined}
        inert={isClosing}
        aria-hidden={isClosing ? true : undefined}
      >
        {render(shownKey)}
      </div>
    </div>
  );
}
