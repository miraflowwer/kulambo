import { Clock } from "lucide-react";
import type { ReactNode } from "react";

/** Reserved for archive status, so the one orange mark on the page always means the same thing. */
export function StatusPill({ children }: { children: ReactNode }) {
  return (
    <span className="status-pill">
      <Clock size={15} strokeWidth={2.5} aria-hidden="true" />
      {children}
    </span>
  );
}
