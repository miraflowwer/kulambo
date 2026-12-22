import type { ForecasterTier } from "../types/data.ts";

export interface DeviceProbeInput {
  deviceMemoryGb?: number | null;
  hardwareConcurrency?: number | null;
  hasWasm: boolean;
  hasWebGpu: boolean;
  saveData: boolean;
  effectiveType?: string | null;
}

export interface DeviceCapabilityReport {
  recommendedTier: ForecasterTier;
  canRunOnnx: boolean;
  probe: DeviceProbeInput;
  summary: string;
  offlineModelsNote: string;
}

const OFFLINE_NOTE =
  "Chronos-2 and the language models are too large to run in a browser. Their results were computed offline.";

/** Pure classifier so device tier selection is deterministic and unit-testable. */
export function classifyDeviceCapability(probe: DeviceProbeInput): DeviceCapabilityReport {
  const lowMemory =
    probe.deviceMemoryGb !== undefined &&
    probe.deviceMemoryGb !== null &&
    probe.deviceMemoryGb < 2;
  const slowNet = probe.effectiveType === "slow-2g" || probe.effectiveType === "2g";
  const canRunOnnx = probe.hasWasm;

  if (probe.saveData || lowMemory || slowNet) {
    const reasons: string[] = [];
    if (probe.saveData) reasons.push("Save-Data enabled");
    if (lowMemory) reasons.push(`low device memory (${probe.deviceMemoryGb} GB)`);
    if (slowNet) reasons.push(`slow network (${probe.effectiveType})`);
    return {
      recommendedTier: "ridge",
      canRunOnnx,
      probe,
      summary: `Recommended for this device: Ridge, the smallest model (32.5 KB). Reason: ${reasons.join(", ")}.`,
      offlineModelsNote: OFFLINE_NOTE,
    };
  }

  return {
    recommendedTier: "lightgbm",
    canRunOnnx,
    probe,
    summary: probe.hasWasm
      ? "Recommended for this device: LightGBM, the selected browser model (0.72 MB compressed)."
      : "Recommended for this device: LightGBM, the selected browser model (0.72 MB compressed). Kulambo-TL needs WebAssembly, which is unavailable here.",
    offlineModelsNote: OFFLINE_NOTE,
  };
}

interface NavigatorWithExtras {
  deviceMemory?: number;
  hardwareConcurrency?: number;
  gpu?: unknown;
  connection?: {
    saveData?: boolean;
    effectiveType?: string;
  };
}

export function detectDeviceCapability(): DeviceCapabilityReport {
  const nav: NavigatorWithExtras =
    typeof navigator !== "undefined" ? (navigator as unknown as NavigatorWithExtras) : {};
  const probe: DeviceProbeInput = {
    deviceMemoryGb: typeof nav.deviceMemory === "number" ? nav.deviceMemory : null,
    hardwareConcurrency: typeof nav.hardwareConcurrency === "number" ? nav.hardwareConcurrency : null,
    hasWasm: typeof WebAssembly === "object" && WebAssembly !== null,
    hasWebGpu: Boolean(nav.gpu),
    saveData: Boolean(nav.connection?.saveData),
    effectiveType: typeof nav.connection?.effectiveType === "string" ? nav.connection.effectiveType : null,
  };
  return classifyDeviceCapability(probe);
}
