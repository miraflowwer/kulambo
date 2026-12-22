import { type MouseEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArchiveBanner } from "./components/ArchiveBanner.tsx";
import { Footer } from "./components/Footer.tsx";
import { Masthead } from "./components/Masthead.tsx";
import { StartView } from "./components/StartView.tsx";
import { StepNav } from "./components/StepNav.tsx";
import { Tour } from "./components/Tour.tsx";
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
import { useHashView } from "./hooks/useHashView.ts";
import { useLazyResource } from "./hooks/useLazyResource.ts";
import { fetchJson } from "./lib/fetchJson.ts";
import { isReplayWeek, REPLAY_AFTER_PEAK_WEEK } from "./lib/replayWeeks.ts";
import { isStep, type StepId, type ViewId, viewHref, viewLabel } from "./lib/views.ts";
import { INITIAL_SELECTION, type ViewSelection } from "./state.ts";
import type {
  ColabLlmScorecard,
  Feb2025ReplayTrace,
  HoldoutScorecard,
  HoldoutSnapshot,
  KulamboOnnxMeta,
  LightGbmWinnerBundle,
  RidgeLiteBundle,
} from "./types/data.ts";

const BASE_URL = import.meta.env.BASE_URL;
const DATA_URL = `${BASE_URL}data/`;
const ONNX_PARITY_TOLERANCE = 1e-2;
const LAST_HORIZON = 8;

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

function focusViewHeading() {
  window.scrollTo({ top: 0, behavior: "instant" });
  document.getElementById("view-heading")?.focus({ preventScroll: true });
}

export function App() {
  const mainRef = useRef<HTMLElement | null>(null);
  const activeView = useHashView();
  const [selection, setSelection] = useState<ViewSelection>(INITIAL_SELECTION);
  /** Finished tour tasks, or null while the tour is closed. */
  const [tour, setTour] = useState<ReadonlySet<StepId> | null>(null);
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

  useEffect(() => {
    document.title =
      activeView === "start"
        ? "Kulambo: archived dengue forecasts for Quezon City"
        : `${viewLabel(activeView)} | Kulambo`;
  }, [activeView]);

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

  const finishTask = useCallback((step: StepId) => {
    setTour((done) => (done && !done.has(step) ? new Set([...done, step]) : done));
  }, []);

  const replayWeek =
    selection.replayWeekIndex === null ? undefined : core.data?.replay.weeks[selection.replayWeekIndex];
  const tourOpen = tour !== null;
  useEffect(() => {
    if (!tourOpen) return;
    if (activeView === "snapshot" && selection.horizon === LAST_HORIZON) finishTask("snapshot");
    if (activeView === "replay" && isReplayWeek(replayWeek, REPLAY_AFTER_PEAK_WEEK)) finishTask("replay");
    if (activeView === "sensitivity" && selection.scenario.casePct !== 0) finishTask("sensitivity");
  }, [tourOpen, activeView, selection.horizon, selection.scenario.casePct, replayWeek, finishTask]);

  const startTour = () => {
    // The instructions describe the default view, so begin from it. A loaded district file is kept.
    setSelection((prev) => ({ ...INITIAL_SELECTION, briefLanguage: prev.briefLanguage, overlay: prev.overlay }));
    setTour(new Set());
    if (activeView === "snapshot") focusViewHeading();
    else window.location.hash = viewHref("snapshot");
  };
  const endTour = () => {
    setTour(null);
    focusViewHeading();
  };

  const tourStep = tour && core.data && isStep(activeView) ? activeView : null;

  const renderView = (view: ViewId) => {
    if (view === "start") return <StartView onStartTour={startTour} />;
    if (!core.data) return null;
    const shared = { selection, onChange: updateSelection };
    switch (view) {
      case "snapshot":
        return (
          <SnapshotTab
            {...shared}
            snapshot={core.data.snapshot}
            scorecard={core.data.scorecard}
            observedTail={ridge.data?.baseline_seed_tail ?? null}
          />
        );
      case "replay":
        return <ReplayTab {...shared} replay={core.data.replay} />;
      case "sensitivity":
        return <SensitivityTab {...shared} lightgbm={lightgbm} ridge={ridge} onnx={onnx} />;
      case "briefing":
        return <BriefingTab {...shared} snapshot={core.data.snapshot} onCopied={() => finishTask("briefing")} />;
      case "benchmark":
        return <BenchmarkTab scorecard={core.data.scorecard} llmScorecard={core.data.llmScorecard} />;
      case "barangay":
        return <BarangayTab {...shared} />;
    }
  };

  const skipToContent = (event: MouseEvent) => {
    // The address names the open view, so move focus without replacing it.
    event.preventDefault();
    mainRef.current?.focus();
  };

  return (
    <div
      className="app"
      data-tour={tourStep ?? undefined}
      data-tour-done={tourStep && tour?.has(tourStep) ? "" : undefined}
    >
      <a className="skip-link" href="#main" onClick={skipToContent}>
        Skip to content
      </a>
      <Masthead activeView={activeView} tourOpen={tourStep !== null} onStartTour={startTour} />
      <StepNav activeView={activeView} />
      {guard && <ArchiveBanner guard={guard} />}
      {tourStep && tour && <Tour step={tourStep} isDone={tour.has(tourStep)} onEnd={endTour} />}

      <main id="main" ref={mainRef} className="container" tabIndex={-1}>
        {core.status === "error" ? (
          <div className="core-state">
            <Notice tone="bad" title="The forecast could not be loaded" role="alert">
              <p>Check your connection and try again. ({core.error})</p>
              <button type="button" className="button" onClick={loadCore}>
                Try again
              </button>
            </Notice>
          </div>
        ) : core.data ? (
          <ViewTransition
            activeKey={activeView}
            render={(view) => <ViewErrorBoundary>{renderView(view)}</ViewErrorBoundary>}
          />
        ) : (
          <p className="core-state" role="status">
            Loading the forecast
          </p>
        )}
      </main>
      <Footer />
    </div>
  );
}
