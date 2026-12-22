import { useCallback, useRef, useState } from "react";
import { errorMessage } from "../lib/format.ts";

type LazyState<T> =
  | { status: "idle" | "loading"; data: null; error: null }
  | { status: "ready"; data: T; error: null }
  | { status: "error"; data: null; error: string };

export type LazyResource<T> = LazyState<T> & { load: () => void };

/** Loads once on request, ignores repeat requests while busy or ready, and can retry after a failure. */
export function useLazyResource<T>(loader: () => Promise<T>): LazyResource<T> {
  const [state, setState] = useState<LazyState<T>>({ status: "idle", data: null, error: null });
  const settledRef = useRef(false);
  const loaderRef = useRef(loader);

  const load = useCallback(() => {
    if (settledRef.current) return;
    settledRef.current = true;
    setState({ status: "loading", data: null, error: null });
    loaderRef
      .current()
      .then((data) => setState({ status: "ready", data, error: null }))
      .catch((err: unknown) => {
        settledRef.current = false;
        setState({ status: "error", data: null, error: errorMessage(err) });
      });
  }, []);

  return { ...state, load };
}
