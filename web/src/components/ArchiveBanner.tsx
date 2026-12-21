import type { ArchiveGuardResult } from "../engine/archiveGuard.ts";

interface ArchiveBannerProps {
  guard: ArchiveGuardResult;
  dataCutoff: string;
  protocolCommit: string;
}

export function ArchiveBanner({ guard, dataCutoff, protocolCommit }: ArchiveBannerProps) {
  if (!guard.isArchiveMode) {
    return null;
  }

  return (
    <aside className="archive-banner" role="status" aria-live="polite" aria-label="Archive status notice">
      <div className="container archive-banner-inner">
        <div className="archive-banner-lead">
          <span className="archive-tag">
            {guard.isExpired ? "Retrospective archive (expired)" : "Retrospective backtest"}
          </span>
          <span>{guard.reason}</span>
        </div>
        <div className="tabular">
          Cutoff <strong>{dataCutoff}</strong> · Valid until <strong>{guard.validUntil}</strong> · Protocol{" "}
          <strong>{protocolCommit}</strong>
        </div>
      </div>
    </aside>
  );
}
