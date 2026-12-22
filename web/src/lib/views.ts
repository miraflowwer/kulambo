export type StepId = "snapshot" | "replay" | "sensitivity" | "briefing";
export type ViewId = "start" | StepId | "benchmark" | "barangay";

interface ViewLink<K extends ViewId> {
  id: K;
  slug: string;
  label: string;
  summary: string;
}

/** The guided path, in the order a first-time visitor should follow it. */
export const STEPS: ReadonlyArray<ViewLink<StepId>> = [
  { id: "snapshot", slug: "forecast", label: "Forecast", summary: "See how many cases were expected each week." },
  { id: "replay", slug: "outbreak", label: "Outbreak", summary: "Check forecasts against what happened in 2025." },
  { id: "sensitivity", slug: "what-if", label: "What if", summary: "Change recent cases or weather and watch it move." },
  { id: "briefing", slug: "brief", label: "Brief", summary: "Get a summary with every number checked." },
];

export const MORE_VIEWS: ReadonlyArray<ViewLink<ViewId>> = [
  { id: "benchmark", slug: "results", label: "Model results", summary: "How each model scored in 2024 and 2025" },
  { id: "barangay", slug: "districts", label: "District records", summary: "Past cases by area, from your own file" },
];

const ALL: ReadonlyArray<ViewLink<ViewId>> = [
  { id: "start", slug: "start", label: "Start", summary: "" },
  ...STEPS,
  ...MORE_VIEWS,
];

export function viewHref(id: ViewId): string {
  return `#${ALL.find((view) => view.id === id)!.slug}`;
}

export function viewLabel(id: ViewId): string {
  return ALL.find((view) => view.id === id)!.label;
}

/** Null for a hash that names no view, so an unrelated anchor never changes the page. */
export function viewFromHash(hash: string): ViewId | null {
  if (hash === "" || hash === "#") return "start";
  return ALL.find((view) => `#${view.slug}` === hash)?.id ?? null;
}

export function isStep(id: ViewId): id is StepId {
  return STEPS.some((step) => step.id === id);
}
