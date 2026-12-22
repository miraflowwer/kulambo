import { useEffect, useRef, useState } from "react";
import { type KulamboOnnxHandle, runKulamboOnnxInference } from "../engine/kulamboOnnxEngine.ts";
import { errorMessage } from "../lib/format.ts";
import type { Quantile5 } from "../types/data.ts";

export interface Prediction {
  predictionsByHorizon: Record<string, Quantile5>;
  latencyMs: number;
}

interface RunnerState {
  baseline: Prediction | null;
  scenario: Prediction | null;
  error: string | null;
}

/**
 * An ONNX session runs one inference at a time. Slider moves that arrive while it is busy
 * replace each other, so only the latest scenario runs next and older results are dropped.
 */
export function useScenarioRunner(handle: KulamboOnnxHandle | null, caseMultiplier: number): RunnerState {
  const [state, setState] = useState<RunnerState>({ baseline: null, scenario: null, error: null });
  const wanted = useRef(caseMultiplier);
  const busy = useRef(false);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  useEffect(() => {
    wanted.current = caseMultiplier;
    if (!handle || busy.current) return;
    busy.current = true;

    const run = async () => {
      try {
        const baseline = await runKulamboOnnxInference(handle, 1);
        let done: number | null = null;
        while (alive.current && done !== wanted.current) {
          const multiplier: number = wanted.current;
          const scenario = await runKulamboOnnxInference(handle, multiplier);
          done = multiplier;
          if (alive.current && multiplier === wanted.current) setState({ baseline, scenario, error: null });
        }
      } catch (err) {
        if (alive.current) setState((prev) => ({ ...prev, error: errorMessage(err) }));
      } finally {
        busy.current = false;
      }
    };
    void run();
  }, [handle, caseMultiplier]);

  return state;
}
