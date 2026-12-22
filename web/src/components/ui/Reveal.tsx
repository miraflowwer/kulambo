import { type ReactNode, useEffect, useRef, useState } from "react";
import { readMotionMs } from "../../lib/motion.ts";

interface RevealProps {
  show: boolean;
  children: ReactNode;
  id?: string;
}

/** Opens and closes with matching motion. Closing content is inert, then unmounted. */
export function Reveal({ show, children, id }: RevealProps) {
  const [mounted, setMounted] = useState(show);
  const [wasInitiallyShown] = useState(show);
  const lastChildren = useRef<ReactNode>(children);
  const hasToggled = useRef(false);
  if (show) lastChildren.current = children;
  if (!show) hasToggled.current = true;

  useEffect(() => {
    if (show) {
      setMounted(true);
      return;
    }
    const timer = window.setTimeout(() => setMounted(false), readMotionMs("--motion-exit"));
    return () => window.clearTimeout(timer);
  }, [show]);

  if (!show && !mounted) return null;

  return (
    <div
      id={id}
      className="reveal"
      data-closing={show ? undefined : ""}
      data-static={wasInitiallyShown && !hasToggled.current ? "" : undefined}
      inert={!show}
      aria-hidden={show ? undefined : true}
    >
      <div className="reveal-inner">{show ? children : lastChildren.current}</div>
    </div>
  );
}
