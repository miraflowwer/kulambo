import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { readMotionMs } from "../../lib/motion.ts";

interface ViewTransitionProps<K extends string> {
  activeKey: K;
  render: (key: K) => ReactNode;
  /** Page scroll position at which a new view opens, if the reader had scrolled past it. */
  getStartScroll: () => number;
}

/**
 * Swaps tab panels one at a time: the outgoing panel closes fully, then the most recently
 * requested panel opens. Every step runs on a timer, so nothing waits on an animation event.
 */
export function ViewTransition<K extends string>({ activeKey, render, getStartScroll }: ViewTransitionProps<K>) {
  const [shownKey, setShownKey] = useState<K>(activeKey);
  const boundaryRef = useRef<HTMLDivElement | null>(null);
  const latestKey = useRef<K>(activeKey);
  const previousHeight = useRef<number | null>(null);
  const startScroll = useRef(getStartScroll);
  latestKey.current = activeKey;
  startScroll.current = getStartScroll;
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

    const start = startScroll.current();
    if (window.scrollY > start) window.scrollTo({ top: start, behavior: "instant" });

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
        id={`panel-${shownKey}`}
        className="view"
        role="tabpanel"
        aria-labelledby={`tab-${shownKey}`}
        data-closing={isClosing ? "" : undefined}
        inert={isClosing}
        aria-hidden={isClosing ? true : undefined}
      >
        {render(shownKey)}
      </div>
    </div>
  );
}
