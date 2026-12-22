import { type KeyboardEvent, useLayoutEffect, useRef, useState } from "react";
import { readMotionMs } from "../lib/motion.ts";
import type { TabId } from "../types/data.ts";

export const TABS: ReadonlyArray<{ id: TabId; label: string }> = [
  { id: "snapshot", label: "Forecast Snapshot" },
  { id: "briefing", label: "LGU Brief & Verifier" },
  { id: "replay", label: "Outbreak Replay" },
  { id: "sensitivity", label: "Sensitivity Lab" },
  { id: "benchmark", label: "Holdout Benchmark" },
  { id: "barangay", label: "QC Districts & Barangays" },
];

interface TabNavProps {
  activeTab: TabId;
  onSelect: (tab: TabId) => void;
}

/** Edges of the selected tab, in pixels from the start of the list. */
interface SelectedEdges {
  start: number;
  end: number;
}

export function TabNav({ activeTab, onSelect }: TabNavProps) {
  const listRef = useRef<HTMLDivElement | null>(null);
  const tabRefs = useRef(new Map<TabId, HTMLButtonElement>());
  const [selectedEdges, setSelectedEdges] = useState<SelectedEdges | null>(null);
  const [overflow, setOverflow] = useState({ start: false, end: false });

  useLayoutEffect(() => {
    const list = listRef.current;
    if (!list) return;

    const updateOverflow = () => {
      const start = list.scrollLeft > 2;
      const end = list.scrollLeft + list.clientWidth < list.scrollWidth - 2;
      setOverflow((prev) => (prev.start === start && prev.end === end ? prev : { start, end }));
    };
    const place = (behavior: ScrollBehavior) => {
      const tab = tabRefs.current.get(activeTab);
      if (!tab) return;
      setSelectedEdges({ start: tab.offsetLeft, end: tab.offsetLeft + tab.offsetWidth });
      // Always set a target: an earlier smooth scroll may still be heading for another tab.
      list.scrollTo({ left: tab.offsetLeft - (list.clientWidth - tab.offsetWidth) / 2, behavior });
      updateOverflow();
    };

    place(readMotionMs("--motion-enter") === 0 ? "instant" : "smooth");
    // Observing reports the current size once; reacting to it would cut the smooth scroll short.
    // Tab widths are included because the web font can change them after the first measurement.
    const measure = () =>
      [list, ...tabRefs.current.values()].map((el) => el.getBoundingClientRect().width).join("/");
    let knownWidths = measure();
    const observer = new ResizeObserver(() => {
      const widths = measure();
      if (widths === knownWidths) return;
      knownWidths = widths;
      place("instant");
    });
    observer.observe(list);
    for (const tab of tabRefs.current.values()) observer.observe(tab);
    list.addEventListener("scroll", updateOverflow, { passive: true });
    return () => {
      observer.disconnect();
      list.removeEventListener("scroll", updateOverflow);
    };
  }, [activeTab]);

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const targets: Record<string, number> = {
      ArrowRight: (index + 1) % TABS.length,
      ArrowLeft: (index - 1 + TABS.length) % TABS.length,
      Home: 0,
      End: TABS.length - 1,
    };
    const next = targets[event.key];
    if (next === undefined) return;
    event.preventDefault();
    onSelect(TABS[next].id);
    tabRefs.current.get(TABS[next].id)?.focus({ preventScroll: true });
  };

  return (
    <nav className="tab-nav" aria-label="Views">
      <div
        className="container tab-nav-frame"
        data-more-start={overflow.start ? "" : undefined}
        data-more-end={overflow.end ? "" : undefined}
      >
        <div className="tab-list" role="tablist" aria-label="Kulambo views" ref={listRef}>
          {TABS.map((tab, index) => {
            const selected = tab.id === activeTab;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  if (el) tabRefs.current.set(tab.id, el);
                  else tabRefs.current.delete(tab.id);
                }}
                id={`tab-${tab.id}`}
                type="button"
                role="tab"
                className="tab"
                aria-selected={selected}
                aria-controls={selected ? `panel-${tab.id}` : undefined}
                tabIndex={selected ? 0 : -1}
                onClick={() => onSelect(tab.id)}
                onKeyDown={(event) => handleKeyDown(event, index)}
              >
                {tab.label}
              </button>
            );
          })}
          {/* A dark copy of the list, clipped to the selected tab, so each letter inverts as the pill passes it. */}
          {selectedEdges && (
            <div
              className="tab-ink"
              aria-hidden="true"
              style={{
                clipPath: `inset(0 calc(100% - ${selectedEdges.end}px) 0 ${selectedEdges.start}px round 1.375rem)`,
              }}
            >
              {TABS.map((tab) => (
                <span key={tab.id} className="tab">
                  {tab.label}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </nav>
  );
}
