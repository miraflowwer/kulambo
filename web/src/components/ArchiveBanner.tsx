import { Clock } from "lucide-react";
import type { ArchiveGuardResult } from "../engine/archiveGuard.ts";
import { formatDate } from "../lib/format.ts";

export function ArchiveBanner({ guard }: { guard: ArchiveGuardResult }) {
  if (!guard.isArchiveMode) return null;

  return (
    <aside className="archive-strip" aria-label="Archive status">
      <div className="container">
        <Clock className="archive-icon" size={18} aria-hidden="true" />
        <p>
          <strong>Not a live warning.</strong> Forecast {guard.isExpired ? "ended" : "ends"}{" "}
          <time dateTime={guard.validUntil}>{formatDate(guard.validUntil)}</time>.
        </p>
      </div>
    </aside>
  );
}
