import { ChevronDown } from "lucide-react";
import { type ReactNode, useId, useState } from "react";
import { Reveal } from "./Reveal.tsx";

interface DisclosureProps {
  label: string;
  children: ReactNode;
}

export function Disclosure({ label, children }: DisclosureProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <div className="disclosure">
      <button
        type="button"
        className="disclosure-trigger"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen((prev) => !prev)}
        onKeyDown={(event) => {
          if (event.key === "Escape") setOpen(false);
        }}
      >
        <ChevronDown size={18} aria-hidden="true" />
        {label}
      </button>
      <Reveal show={open} id={id}>
        <div className="disclosure-body">{children}</div>
      </Reveal>
    </div>
  );
}
