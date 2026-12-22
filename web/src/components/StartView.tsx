import { ArrowRight } from "lucide-react";
import { STEPS, viewHref } from "../lib/views.ts";
import { ViewHeader } from "./ui/ViewHeader.tsx";

export function StartView({ onStartTour }: { onStartTour: () => void }) {
  return (
    <section aria-labelledby="view-heading" className="start">
      <ViewHeader title="Could the city have" accent="seen it coming?">
        In early 2025, weekly dengue cases in Quezon City more than doubled in two weeks. See what a forecast can tell
        you, where it fails, and how to share it responsibly.
      </ViewHeader>
      <div className="start-action">
        <button type="button" className="button button-primary button-large" onClick={onStartTour}>
          Start the tour
          <ArrowRight size={20} aria-hidden="true" />
        </button>
        <p>Four short steps. You don&apos;t need to know statistics.</p>
      </div>
      <h2 className="start-heading">Or go straight to a step</h2>
      <ol role="list" className="start-steps panel">
        {STEPS.map((step, index) => (
          <li key={step.id}>
            <a href={viewHref(step.id)}>
              <span className="start-number" aria-hidden="true">
                {index + 1}
              </span>
              <span className="start-label">{step.label}</span>
              <span className="start-summary">{step.summary}</span>
            </a>
          </li>
        ))}
      </ol>
    </section>
  );
}
