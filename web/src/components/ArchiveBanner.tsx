import type { ArchiveGuardResult } from "../engine/archiveGuard.ts";
import { formatDate } from "../lib/format.ts";
import { StatusPill } from "./ui/StatusPill.tsx";

export function ArchiveBanner({ guard }: { guard: ArchiveGuardResult }) {
  if (!guard.isArchiveMode) return null;

  return (
    <aside className="archive-strip" aria-label="Archive status">
      <div className="container">
        <StatusPill>{guard.isExpired ? "Expired" : "Archived"}</StatusPill>
        <p>
          <strong>Not a live warning.</strong> This archived forecast {guard.isExpired ? "ended" : "ends"}{" "}
          <time dateTime={guard.validUntil}>{formatDate(guard.validUntil)}</time>.
        </p>
      </div>
    </aside>
  );
}
