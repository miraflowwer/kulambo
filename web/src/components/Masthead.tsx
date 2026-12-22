import { ChevronDown } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { MORE_VIEWS, type ViewId, viewHref } from "../lib/views.ts";

interface MastheadProps {
  activeView: ViewId;
  tourOpen: boolean;
  onStartTour: () => void;
}

export function Masthead({ activeView, tourOpen, onStartTour }: MastheadProps) {
  return (
    <header className="masthead">
      <div className="container">
        <a className="wordmark" href={viewHref("start")}>
          Kulambo <span className="serif">dengue forecasts</span>
          <span className="sr-only">, start page</span>
        </a>
        <div className="masthead-actions">
          {!tourOpen && activeView !== "start" && (
            <button type="button" className="button" onClick={onStartTour}>
              Tour
            </button>
          )}
          <MoreMenu activeView={activeView} />
        </div>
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
