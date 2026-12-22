import type { CSSProperties, ReactNode } from "react";

export interface BarItem {
  id: string;
  label: string;
  note?: ReactNode;
  value: number;
  display: string;
  className?: string;
}

interface BarListProps {
  items: BarItem[];
  max: number;
  /** When given, each row is a toggle button. */
  selectedId?: string | null;
  onSelect?: (id: string) => void;
}

/** Horizontal bars as real text rows, so names and values need no separate text equivalent. */
export function BarList({ items, max, selectedId, onSelect }: BarListProps) {
  return (
    <ul className="bar-list">
      {items.map((item) => {
        const content = (
          <>
            <span className="bar-label">
              {item.label}
              {item.note && <span className="bar-note">{item.note}</span>}
            </span>
            <span className="bar-track" aria-hidden="true">
              <span className="bar-fill" style={{ "--bar": item.value / max } as CSSProperties} />
            </span>
            <span className="bar-value">{item.display}</span>
          </>
        );
        return (
          <li key={item.id} className={item.className}>
            {onSelect ? (
              <button
                type="button"
                className="bar-row"
                aria-pressed={selectedId === item.id}
                data-dimmed={selectedId && selectedId !== item.id ? "" : undefined}
                onClick={() => onSelect(item.id)}
              >
                {content}
              </button>
            ) : (
              <div className="bar-row">{content}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}
