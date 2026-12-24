import { Activity, ChartLine, ChevronDown, FileText, SlidersHorizontal } from "lucide-react";
import { type CSSProperties, useEffect, useId, useRef, useState } from "react";
import { MAIN_VIEWS, MORE_VIEWS, type MainViewId, type ViewId, viewHref } from "../lib/views.ts";

const NAV_ICONS: Record<MainViewId, typeof Activity> = {
  snapshot: ChartLine,
  replay: Activity,
  sensitivity: SlidersHorizontal,
  briefing: FileText,
};

export function Masthead({ activeView }: { activeView: ViewId }) {
  const index = MAIN_VIEWS.findIndex((view) => view.id === activeView);
  return (
    <header className="masthead">
      <div className="container">
        <a className="wordmark" href={viewHref("start")}>
          Kulambo
          <span className="wordmark-more" aria-hidden="true">
            dengue forecasts
          </span>
          <span className="sr-only"> dengue forecasts, home page</span>
        </a>
        <nav className="main-nav" aria-label="Main">
          <ul role="list" className="nav-list" style={{ "--nav-index": Math.max(0, index) } as CSSProperties}>
            <li className="nav-thumb" data-hidden={index < 0 ? "" : undefined} aria-hidden="true" />
            {MAIN_VIEWS.map((view, i) => {
              const Icon = NAV_ICONS[view.id];
              return (
                <li key={view.id}>
                  <a className="nav-link" href={viewHref(view.id)} aria-current={i === index ? "page" : undefined}>
                    <Icon className="nav-icon" size={16} aria-hidden="true" />
                    {view.label}
                  </a>
                </li>
              );
            })}
          </ul>
        </nav>
        <MoreMenu activeView={activeView} />
      </div>
    </header>
  );
}

function MoreMenu({ activeView }: { activeView: ViewId }) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const id = useId();

  useEffect(() => setOpen(false), [activeView]);
  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: Event) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      triggerRef.current?.focus();
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("focusin", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("focusin", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  return (
    <div className="more" ref={rootRef}>
      <button
        type="button"
        className="button"
        ref={triggerRef}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen((prev) => !prev)}
      >
        More
        <ChevronDown size={18} aria-hidden="true" />
      </button>
      {open && (
        <ul className="more-list" id={id}>
          {MORE_VIEWS.map((view) => (
            <li key={view.id}>
              <a
                href={viewHref(view.id)}
                aria-current={view.id === activeView ? "page" : undefined}
                onClick={() => setOpen(false)}
              >
                <strong>{view.label}</strong>
                <span>{view.summary}</span>
              </a>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
