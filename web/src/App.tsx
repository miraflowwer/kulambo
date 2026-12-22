import { type KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArchiveBanner } from "./components/ArchiveBanner.tsx";
import { Footer } from "./components/Footer.tsx";
import { BarangayTab } from "./components/tabs/BarangayTab.tsx";
import { BenchmarkTab } from "./components/tabs/BenchmarkTab.tsx";
import { BriefingTab } from "./components/tabs/BriefingTab.tsx";
import { ReplayTab } from "./components/tabs/ReplayTab.tsx";
import { SensitivityTab } from "./components/tabs/SensitivityTab.tsx";
import { SnapshotTab } from "./components/tabs/SnapshotTab.tsx";
import { evaluateArchiveGuard } from "./engine/archiveGuard.ts";
import type {
  ColabLlmScorecard,
  Feb2025ReplayTrace,
  HoldoutManifest,
  HoldoutScorecard,
  HoldoutSnapshot,
  LightGbmWinnerBundle,
  TabId,
} from "./types/data.ts";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "snapshot", label: "Forecast Snapshot" },
  { id: "replay", label: "Feb 2025 Outbreak Replay" },
  { id: "sensitivity", label: "Sensitivity Lab" },
  { id: "benchmark", label: "Holdout Benchmark" },
  { id: "barangay", label: "QC Districts & Barangays" },
  { id: "briefing", label: "LGU Brief & Verifier" },
];

interface CoreData {
  snapshot: HoldoutSnapshot;
  manifest: HoldoutManifest;
  replay: Feb2025ReplayTrace;
  scorecard: HoldoutScorecard;
  llmScorecard: ColabLlmScorecard;
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  return (await res.json()) as T;
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("snapshot");
  const [coreData, setCoreData] = useState<CoreData | null>(null);
  const [coreError, setCoreError] = useState<string | null>(null);

  // Lazy-fetched ONLY when the user opens the Sensitivity Lab on the LightGBM tier.
  const [lgbmBundle, setLgbmBundle] = useState<LightGbmWinnerBundle | null>(null);
  const [lgbmLoading, setLgbmLoading] = useState<boolean>(false);
  const [lgbmError, setLgbmError] = useState<string | null>(null);

  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    let cancelled = false;
    const base = `${import.meta.env.BASE_URL}data/`;
    Promise.all([
      fetchJson<HoldoutSnapshot>(`${base}holdout_snapshot_2025w52.json`),
      fetchJson<HoldoutManifest>(`${base}holdout_run_manifest.json`),
      fetchJson<Feb2025ReplayTrace>(`${base}feb2025_replay_trace.json`),
      fetchJson<HoldoutScorecard>(`${base}holdout_scorecard.json`),
      fetchJson<ColabLlmScorecard>(`${base}colab_llm_scorecard.json`),
    ])
      .then(([snapshot, manifest, replay, scorecard, llmScorecard]) => {
        if (!cancelled) {
          setCoreData({ snapshot, manifest, replay, scorecard, llmScorecard });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setCoreError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const loadLgbm = useCallback(() => {
    setLgbmLoading(true);
    setLgbmError(null);
    fetchJson<LightGbmWinnerBundle>(`${import.meta.env.BASE_URL}data/lightgbm_winner_bundle.json`)
      .then((loaded) => setLgbmBundle(loaded))
      .catch((err) => setLgbmError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLgbmLoading(false));
  }, []);

  const archiveGuard = useMemo(() => {
    if (!coreData) return null;
    return evaluateArchiveGuard(coreData.snapshot.valid_until, coreData.snapshot.is_retrospective_backtest);
  }, [coreData]);

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx: number | null = null;
    if (event.key === "ArrowRight") nextIdx = (idx + 1) % TABS.length;
    else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") nextIdx = 0;
    else if (event.key === "End") nextIdx = TABS.length - 1;
    if (nextIdx !== null) {
      event.preventDefault();
      setActiveTab(TABS[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="container">
          <div className="masthead-row">
            <div className="brand-group">
              <span className="brand-wordmark">Kulambo</span>
              <span className="brand-subtitle">Quezon City Dengue Surveillance Forecast Prototype</span>
            </div>
            <span className="meta-pill tabular">PH_QC · upri_52block · Zero-backend</span>
          </div>

          <nav className="tab-bar" role="tablist" aria-label="Kulambo prototype sections">
            {TABS.map((tab, idx) => (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`tab-${tab.id}`}
                type="button"
                role="tab"
                className="tab-button"
                aria-selected={activeTab === tab.id}
                aria-controls={`panel-${tab.id}`}
                tabIndex={activeTab === tab.id ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {coreData && archiveGuard && (
        <ArchiveBanner
          guard={archiveGuard}
          dataCutoff={coreData.snapshot.data_cutoff}
          protocolCommit={coreData.manifest.protocol_commit}
        />
      )}

      <main className="main-content">
        <div className="container">
          {coreError && (
            <div className="callout crimson" role="alert">
              <strong>Failed to load core forecast artifacts:</strong> {coreError}
            </div>
          )}

          {!coreData && !coreError && (
            <div className="card">
              <p style={{ margin: 0, color: "var(--ink-muted)" }}>
                Loading verified Quezon City forecast artifacts...
              </p>
            </div>
          )}

          {coreData && (
            <div id={`panel-${activeTab}`} role="tabpanel" aria-labelledby={`tab-${activeTab}`}>
              {activeTab === "snapshot" && (
                <SnapshotTab
                  snapshot={coreData.snapshot}
                  manifest={coreData.manifest}
                  scorecard={coreData.scorecard}
                />
              )}
              {activeTab === "replay" && <ReplayTab replay={coreData.replay} />}
              {activeTab === "sensitivity" && (
                <SensitivityTab
                  lgbmBundle={lgbmBundle}
                  lgbmLoading={lgbmLoading}
                  lgbmError={lgbmError}
                  onLoadLgbm={loadLgbm}
                />
              )}
              {activeTab === "benchmark" && <BenchmarkTab scorecard={coreData.scorecard} />}
              {activeTab === "barangay" && <BarangayTab />}
              {activeTab === "briefing" && (
                <BriefingTab
                  snapshot={coreData.snapshot}
                  llmScorecard={coreData.llmScorecard}
                />
              )}
            </div>
          )}
        </div>
      </main>

      <Footer />
    </div>
  );
}

export default App;
