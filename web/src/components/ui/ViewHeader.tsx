import type { ReactNode } from "react";

interface ViewHeaderProps {
  title: string;
  /** The second half of the title, set in the serif italic. */
  accent: string;
  children: ReactNode;
}

/** The heading takes focus when a view opens, so screen readers announce the new page. */
export function ViewHeader({ title, accent, children }: ViewHeaderProps) {
  return (
    <div className="view-header">
      {/* Named in full because iOS Safari drops the space where the title wraps, and joins the two words. */}
      <h1 id="view-heading" tabIndex={-1} aria-label={`${title} ${accent}`}>
        {title} <span className="serif">{accent}</span>
      </h1>
      <p>{children}</p>
    </div>
  );
}
