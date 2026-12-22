import { ArrowRight } from "lucide-react";
import { STEPS, type StepId, viewHref } from "../../lib/views.ts";

interface NextStepProps {
  to: StepId;
  title: string;
  children: string;
}

export function NextStep({ to, title, children }: NextStepProps) {
  const index = STEPS.findIndex((step) => step.id === to);
  return (
    <div className="next-step panel">
      <div>
        <h2>{title}</h2>
        <p>{children}</p>
      </div>
      <a className="button button-primary button-large" href={viewHref(to)}>
        Step {index + 1}: {STEPS[index].label}
        <ArrowRight size={20} aria-hidden="true" />
      </a>
    </div>
  );
}
