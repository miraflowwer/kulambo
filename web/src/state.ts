import type { ForecastModelKey } from "./lib/models.ts";
import type { ForecasterTier, LocalBarangayOverlay, PidsrMode } from "./types/data.ts";

export interface Scenario {
  casePct: number;
  rainPct: number;
  tempDeltaC: number;
  rhDeltaPct: number;
}

export const BASELINE_SCENARIO: Scenario = { casePct: 0, rainPct: 0, tempDeltaC: 0, rhDeltaPct: 0 };

/** Choices that survive a tab change. Held in memory only: never stored, logged, or put in the URL. */
export interface ViewSelection {
  modelKey: ForecastModelKey;
  horizon: number;
  pidsrMode: PidsrMode;
  briefLanguage: "en" | "tl";
  replayModel: string;
  replayHorizon: number;
  replayWeekIndex: number | null;
  labTier: ForecasterTier | null;
  scenario: Scenario;
  overlay: LocalBarangayOverlay | null;
}

export const INITIAL_SELECTION: ViewSelection = {
  modelKey: "lightgbm",
  horizon: 1,
  pidsrMode: "std",
  briefLanguage: "en",
  replayModel: "kulambo_tl",
  replayHorizon: 2,
  replayWeekIndex: null,
  labTier: null,
  scenario: BASELINE_SCENARIO,
  overlay: null,
};

export interface SelectionProps {
  selection: ViewSelection;
  onChange: (patch: Partial<ViewSelection>) => void;
}
