import type { CSSProperties } from "react";
import { STEPS, type ViewId, viewHref } from "../lib/views.ts";

export function StepNav({ activeView }: { activeView: ViewId }) {
  const index = STEPS.findIndex((step) => step.id === activeView);
  return (
    <nav className="step-nav" aria-label="Steps">
      <div className="container">
        <ol role="list" className="step-list" style={{ "--step-index": Math.max(0, index) } as CSSProperties}>
          <li className="step-thumb" data-hidden={index < 0 ? "" : undefined} aria-hidden="true" />
          {STEPS.map((step, i) => (
            <li key={step.id}>
              <a className="step" href={viewHref(step.id)} aria-current={i === index ? "page" : undefined}>
                <span className="step-number">
                  <span className="sr-only">Step </span>
                  {i + 1}
                </span>
                {step.label}
              </a>
            </li>
          ))}
        </ol>
      </div>
    </nav>
  );
}
