import { useEffect, useState } from "react";
import { type ViewId, viewFromHash } from "../lib/views.ts";

/** The address names the open view, so Back, bookmarks, and shared links all work. */
export function useHashView(): ViewId {
  const [view, setView] = useState<ViewId>(() => viewFromHash(window.location.hash) ?? "start");
  useEffect(() => {
    const update = () => {
      const next = viewFromHash(window.location.hash);
      if (next) setView(next);
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return view;
}
