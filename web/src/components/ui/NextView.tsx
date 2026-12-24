import { ArrowRight } from "lucide-react";
import { type MainViewId, viewHref, viewLabel } from "../../lib/views.ts";

interface NextViewProps {
  to: MainViewId;
  title: string;
  children: string;
}

export function NextView({ to, title, children }: NextViewProps) {
  return (
    <div className="next-view panel">
      <div>
        <h2>{title}</h2>
        <p>{children}</p>
      </div>
      <a className="button button-large" href={viewHref(to)}>
        {viewLabel(to)}
        <ArrowRight size={20} aria-hidden="true" />
      </a>
    </div>
  );
}
