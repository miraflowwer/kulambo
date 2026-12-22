import type { ArchiveGuardResult } from "../engine/archiveGuard.ts";
import { formatDate } from "../lib/format.ts";
import { StatusPill } from "./ui/StatusPill.tsx";

interface ArchiveBannerProps {
  guard: ArchiveGuardResult;
  dataCutoff: string;
}

export function ArchiveBanner({ guard, dataCutoff }: ArchiveBannerProps) {
  if (!guard.isArchiveMode) return null;

  return (
    <aside className="archive-strip" aria-label="Archive status">
      <div className="container">
        <StatusPill>{guard.isExpired ? "Expired" : "Archived"}</StatusPill>
        <p>
          <strong>{guard.isExpired ? "Archived forecast." : "Archived test forecast."}</strong> Data through{" "}
          <time dateTime={dataCutoff}>{formatDate(dataCutoff)}</time>.{" "}
          {guard.isExpired ? "Validity ended" : "Valid until"}{" "}
          <time dateTime={guard.validUntil}>{formatDate(guard.validUntil)}</time>.{" "}
          <strong>Not a live warning.</strong>
        </p>
      </div>
    </aside>
  );
}
