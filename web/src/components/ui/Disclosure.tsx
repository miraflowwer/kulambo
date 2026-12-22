import { ChevronDown } from "lucide-react";
import { type ReactNode, useId, useState } from "react";
import { Reveal } from "./Reveal.tsx";

interface DisclosureProps {
  label: string;
  /** Says what is inside, so nobody has to open it to find out. */
  hint?: string;
  children: ReactNode;
}

/** A closed panel for anything most visitors do not need. Its label is a heading, so it stays easy to find. */
export function Disclosure({ label, hint, children }: DisclosureProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <section className="disclosure panel">
      <h2>
        <button
          type="button"
          className="disclosure-trigger"
          aria-expanded={open}
          aria-controls={open ? id : undefined}
          aria-describedby={hint ? `${id}-hint` : undefined}
          onClick={() => setOpen((prev) => !prev)}
        >
          {label}
          <ChevronDown size={22} aria-hidden="true" />
        </button>
      </h2>
      {hint && (
        <p className="disclosure-hint" id={`${id}-hint`}>
          {hint}
        </p>
      )}
      <Reveal show={open} id={id}>
        <div className="disclosure-body">{children}</div>
      </Reveal>
    </section>
  );
}
