import { ArrowRight, CircleCheck, X } from "lucide-react";
import { useEffect, useRef } from "react";
import { readMotionMs } from "../lib/motion.ts";
import { STEPS, type StepId, viewHref } from "../lib/views.ts";

/** The one control each task asks for. index.css outlines the same elements. */
const TARGETS: Record<StepId, string> = {
  snapshot: "[data-tour-target='snapshot'] .segment:last-child input",
  replay: "[data-tour-target='replay'] .button:last-child",
  sensitivity: "[data-tour-target='sensitivity'] .button:first-child",
  briefing: "[data-tour-target='briefing'] .button",
};

const TOUR_TEXT: Record<StepId, { task: string; done: string }> = {
  snapshot: {
    task: "Choose 8 to see the last week of the forecast.",
    done: "The big number is the best estimate. The likely range shows how sure the model was.",
  },
  replay: {
    task: "Cases reached 622 in the worst week. Choose “After the peak” to see two weeks later.",
    done: "The forecast missed the peak, but it came close two weeks later.",
  },
  sensitivity: {
    task: "Choose “30% more cases” to pretend the last weeks were worse.",
    done: "The forecast moved with it. This shows how the model reacts. It is not a prediction.",
  },
  briefing: {
    task: "Choose “Copy brief”. The archive notice is copied with it.",
    done: "That was the last step. Read the brief through before you share it.",
  },
};

interface TourProps {
  step: StepId;
  isDone: boolean;
  onEnd: () => void;
}

/** Guides the visitor through the real controls. It never blocks the page or requires a task to move on. */
export function Tour({ step, isDone, onEnd }: TourProps) {
  const index = STEPS.findIndex((s) => s.id === step);
  const next = STEPS[index + 1];
  const rootRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    // On a small screen the tour floats over the page, so bring the result it describes out from under it.
    const root = rootRef.current;
    if (!isDone || !root || getComputedStyle(root).position !== "fixed") return;
    // The copy button is its own result, and moving the page would pull a slider away from the finger.
    if (step === "briefing" || document.querySelector("input[type='range']:active")) return;
    document
      .querySelector(".view:not([data-closing]) .summary")
      ?.scrollIntoView({ block: "start", behavior: readMotionMs("--motion-enter") === 0 ? "instant" : "smooth" });
  }, [step, isDone]);

  const nextClass = isDone ? "button button-primary" : "button";

  const showTarget = () => {
    const control = document.querySelector<HTMLElement>(TARGETS[step]);
    control?.scrollIntoView({ block: "center" });
    control?.focus({ preventScroll: true });
  };

  return (
    <aside className="tour" aria-label="Tour" ref={rootRef}>
      <div className="tour-text" role="status">
        <p className="tour-step">
          Step {index + 1} of {STEPS.length}
        </p>
        <p key={`${step}-${isDone}`}>
          {isDone && <CircleCheck size={20} aria-hidden="true" />}
          {isDone ? TOUR_TEXT[step].done : TOUR_TEXT[step].task}
        </p>
      </div>
      <div className="tour-actions">
        {!isDone && (
          <button type="button" className="button" onClick={showTarget}>
            Show me
          </button>
        )}
        {next ? (
          <a className={nextClass} href={viewHref(next.id)}>
            {isDone ? "Next" : "Skip"}
            <span className="sr-only"> to {next.label}</span>
            <ArrowRight size={18} aria-hidden="true" />
          </a>
        ) : (
          <button type="button" className={nextClass} onClick={onEnd}>
            Finish
          </button>
        )}
      </div>
      <button type="button" className="tour-close" onClick={onEnd} aria-label="End the tour">
        <X size={20} aria-hidden="true" />
      </button>
    </aside>
  );
}
