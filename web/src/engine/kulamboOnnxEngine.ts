import type { KulamboOnnxMeta, KulamboTailRow, Quantile5 } from "../types/data.ts";
import { clipAndSortQuantiles, type GoldenParityReport } from "./lightgbmEngine.ts";

type OrtModule = typeof import("onnxruntime-web/wasm");
type OrtSession = import("onnxruntime-web/wasm").InferenceSession;

export interface KulamboOnnxHandle {
  ort: OrtModule;
  session: OrtSession;
  meta: KulamboOnnxMeta;
}

function nowMs(): number {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

export function encodeKulamboSequence(
  tailRows: readonly KulamboTailRow[],
  caseMultiplier = 1.0
): Float32Array {
  const seqLen = tailRows.length;
  const buf = new Float32Array(seqLen * 4);
  for (let i = 0; i < seqLen; i += 1) {
    const row = tailRows[i];
    const wn = Number(row.WN);
    const angle = (2.0 * Math.PI * (wn - 1)) / 52.0;
    const cases = Math.max(0, Number(row.case_count) * caseMultiplier);
    const offset = i * 4;
    buf[offset] = Math.log1p(cases);
    buf[offset + 1] = Math.sin(angle);
    buf[offset + 2] = Math.cos(angle);
    buf[offset + 3] = Number(row.period_duration_days) / 7.0;
  }
  return buf;
}

/**
 * Strictly lazy dynamic import of `onnxruntime-web/wasm` so initial page JS stays light
 * and the emitted WASM binary stays under Cloudflare Pages' 25 MiB per-file limit.
 */
export async function loadKulamboOnnxSession(meta: KulamboOnnxMeta, baseUrl: string): Promise<KulamboOnnxHandle> {
  const ort = await import("onnxruntime-web/wasm");
  const modelUrl = `${baseUrl}${meta.model_url_path}`;
  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
  });
  return { ort, session, meta };
}

export async function runKulamboOnnxInference(
  handle: KulamboOnnxHandle,
  caseMultiplier = 1.0
): Promise<{ predictionsByHorizon: Record<string, Quantile5>; latencyMs: number }> {
  const { ort, session, meta } = handle;
  const seqData = encodeKulamboSequence(meta.baseline_seed_tail_26w, caseMultiplier);
  const entityData = BigInt64Array.from([BigInt(meta.entity_idx)]);

  const xTensor = new ort.Tensor("float32", seqData, [1, meta.context_length, meta.in_channels]);
  const eTensor = new ort.Tensor("int64", entityData, [1]);

  const t0 = nowMs();
  const outputs = await session.run({ x_seq: xTensor, entity_idx: eTensor });
  const latencyMs = nowMs() - t0;

  const qTensor = outputs.quantiles ?? outputs[session.outputNames[0]];
  const flat = qTensor.data as Float32Array;
  const predictionsByHorizon: Record<string, Quantile5> = {};
  for (let hi = 0; hi < meta.horizons.length; hi += 1) {
    const hKey = String(meta.horizons[hi]);
    const base = hi * 5;
    predictionsByHorizon[hKey] = clipAndSortQuantiles([
      flat[base],
      flat[base + 1],
      flat[base + 2],
      flat[base + 3],
      flat[base + 4],
    ]);
  }
  return { predictionsByHorizon, latencyMs };
}

export async function runKulamboGoldenParityCheck(
  handle: KulamboOnnxHandle,
  atol = 1e-2
): Promise<GoldenParityReport> {
  const t0 = nowMs();
  let maxAbsDiff = 0;
  let totalChecks = 0;
  const perCaseMaxDiff: Record<string, number> = {};

  for (const gc of handle.meta.golden_parity_cases) {
    const { predictionsByHorizon } = await runKulamboOnnxInference(handle, gc.case_multiplier);
    let caseMax = 0;
    for (const h of handle.meta.horizons) {
      const hKey = String(h);
      const got = predictionsByHorizon[hKey];
      const expected = gc.expected_quantiles_by_horizon[hKey];
      for (let qi = 0; qi < 5; qi += 1) {
        const diff = Math.abs(got[qi] - expected[qi]);
        totalChecks += 1;
        if (diff > caseMax) caseMax = diff;
        if (diff > maxAbsDiff) maxAbsDiff = diff;
      }
    }
    perCaseMaxDiff[gc.case_id] = caseMax;
  }

  return {
    passed: maxAbsDiff < atol,
    atol,
    maxAbsDiff,
    totalChecks,
    latencyMs: nowMs() - t0,
    perCaseMaxDiff,
  };
}
