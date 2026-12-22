import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArchiveBanner } from "./components/ArchiveBanner.tsx";
import { Footer } from "./components/Footer.tsx";
import { TabNav } from "./components/TabNav.tsx";
import { BarangayTab } from "./components/tabs/BarangayTab.tsx";
import { BenchmarkTab } from "./components/tabs/BenchmarkTab.tsx";
import { BriefingTab } from "./components/tabs/BriefingTab.tsx";
import { ReplayTab } from "./components/tabs/ReplayTab.tsx";
import { SensitivityTab } from "./components/tabs/SensitivityTab.tsx";
import { SnapshotTab } from "./components/tabs/SnapshotTab.tsx";
import { Notice } from "./components/ui/Notice.tsx";
import { ViewErrorBoundary } from "./components/ui/ViewErrorBoundary.tsx";
import { ViewTransition } from "./components/ui/ViewTransition.tsx";
import { evaluateArchiveGuard } from "./engine/archiveGuard.ts";
import { loadKulamboOnnxSession, runKulamboGoldenParityCheck } from "./engine/kulamboOnnxEngine.ts";
import { useLazyResource } from "./hooks/useLazyResource.ts";
import { fetchJson } from "./lib/fetchJson.ts";
import { INITIAL_SELECTION, type ViewSelection } from "./state.ts";
import type {
  ColabLlmScorecard,
  Feb2025ReplayTrace,
  HoldoutScorecard,
  HoldoutSnapshot,
  KulamboOnnxMeta,
  LightGbmWinnerBundle,
  RidgeLiteBundle,
  TabId,
} from "./types/data.ts";

const BASE_URL = import.meta.env.BASE_URL;
const DATA_URL = `${BASE_URL}data/`;
const ONNX_PARITY_TOLERANCE = 1e-2;

async function loadCoreData() {
  const [snapshot, replay, scorecard, llmScorecard] = await Promise.all([
    fetchJson<HoldoutSnapshot>(`${DATA_URL}holdout_snapshot_2025w52.json`),
    fetchJson<Feb2025ReplayTrace>(`${DATA_URL}feb2025_replay_trace.json`),
    fetchJson<HoldoutScorecard>(`${DATA_URL}holdout_scorecard.json`),
    fetchJson<ColabLlmScorecard>(`${DATA_URL}colab_llm_scorecard.json`),
  ]);
  return { snapshot, replay, scorecard, llmScorecard };
}

async function loadOnnxModel() {
  const meta = await fetchJson<KulamboOnnxMeta>(`${DATA_URL}kulambo_tl_onnx_meta.json`);
  const handle = await loadKulamboOnnxSession(meta, BASE_URL);
  const parity = await runKulamboGoldenParityCheck(handle, ONNX_PARITY_TOLERANCE);
  return { handle, parity };
}

export function App() {
  const mastheadRef = useRef<HTMLElement | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("snapshot");
  const [selection, setSelection] = useState<ViewSelection>(INITIAL_SELECTION);
  const core = useLazyResource(loadCoreData);
  // The 33 KB Ridge bundle also holds the eight observed weeks before the cutoff.
  const ridge = useLazyResource(() => fetchJson<RidgeLiteBundle>(`${DATA_URL}ridge_lite_bundle.json`));
  const lightgbm = useLazyResource(() => fetchJson<LightGbmWinnerBundle>(`${DATA_URL}lightgbm_winner_bundle.json`));
  const onnx = useLazyResource(loadOnnxModel);

  const { load: loadCore } = core;
  const { load: loadRidge } = ridge;
  useEffect(() => {
    loadCore();
    loadRidge();
  }, [loadCore, loadRidge]);

  const updateSelection = useCallback((patch: Partial<ViewSelection>) => {
    setSelection((prev) => ({ ...prev, ...patch }));
  }, []);

  const guard = useMemo(
    () =>
      core.data
        ? evaluateArchiveGuard(core.data.snapshot.valid_until, core.data.snapshot.is_retrospective_backtest)
        : null,
    [core.data]
  );

  const goToTab = (tab: TabId) => {
    setActiveTab(tab);
    // The button that asked for the change is about to unmount, so hand focus to the new tab.
    document.getElementById(`tab-${tab}`)?.focus({ preventScroll: true });
  };

  const renderView = (tab: TabId) => {
    if (!core.data) return null;
    const shared = { selection, onChange: updateSelection };
    switch (tab) {
      case "snapshot":
        return (
          <SnapshotTab
            {...shared}
            snapshot={core.data.snapshot}
            scorecard={core.data.scorecard}
            observedTail={ridge.data?.baseline_seed_tail ?? null}
            onPrepareBrief={() => goToTab("briefing")}
            onCompareModels={() => goToTab("benchmark")}
          />
        );
      case "briefing":
        return <BriefingTab {...shared} snapshot={core.data.snapshot} llmScorecard={core.data.llmScorecard} />;
      case "replay":
        return <ReplayTab {...shared} replay={core.data.replay} />;
      case "sensitivity":
        return <SensitivityTab {...shared} lightgbm={lightgbm} ridge={ridge} onnx={onnx} />;
      case "benchmark":
        return <BenchmarkTab scorecard={core.data.scorecard} />;
      case "barangay":
        return <BarangayTab {...shared} />;
    }
  };

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="masthead" ref={mastheadRef}>
        <div className="container">
          <p className="wordmark">
            Kulambo <span className="serif">dengue forecasts</span>
          </p>
          <p className="tagline">
            <strong>For Quezon City.</strong> <em>Tested against what happened.</em>
          </p>
        </div>
      </header>
      <TabNav activeTab={activeTab} onSelect={setActiveTab} />
      {guard && core.data && <ArchiveBanner guard={guard} dataCutoff={core.data.snapshot.data_cutoff} />}

      <main id="main" className="container" tabIndex={-1}>
        {core.status === "error" ? (
          <div className="core-state">
            <Notice tone="bad" title="The archived forecast could not be loaded" role="alert">
              <p>Check your connection and try again. ({core.error})</p>
              <button type="button" className="button" onClick={loadCore}>
                Try again
              </button>
            </Notice>
          </div>
        ) : core.data ? (
          <ViewTransition
            activeKey={activeTab}
            render={(tab) => <ViewErrorBoundary>{renderView(tab)}</ViewErrorBoundary>}
            // Just below the masthead, so the navigation and archive warning are both in view.
            getStartScroll={() => mastheadRef.current?.offsetHeight ?? 0}
          />
        ) : (
          <p className="core-state" role="status">
            Loading the archived forecast
          </p>
        )}
      </main>
      <Footer />
    </>
  );
}
