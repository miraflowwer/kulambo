import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import type { ReactNode } from "react";

/** Wide tables scroll inside their own focusable region so the page never scrolls sideways. */
export function TableScroll({ label, children, tall = false }: { label: string; children: ReactNode; tall?: boolean }) {
  return (
    <div className="table-scroll" data-tall={tall ? "" : undefined} role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}

interface SortHeaderProps<K extends string> {
  label: string;
  sortKey: K;
  active: K;
  ascending: boolean;
  onSort: (key: K) => void;
  numeric?: boolean;
}

export function SortHeader<K extends string>({
  label,
  sortKey,
  active,
  ascending,
  onSort,
  numeric = true,
}: SortHeaderProps<K>) {
  const isActive = active === sortKey;
  const Icon = !isActive ? ArrowUpDown : ascending ? ArrowUp : ArrowDown;
  return (
    <th
      scope="col"
      className={numeric ? "num" : undefined}
      aria-sort={isActive ? (ascending ? "ascending" : "descending") : "none"}
    >
      <button type="button" className="sort-button" onClick={() => onSort(sortKey)}>
        {label}
        <Icon size={14} aria-hidden="true" data-active={isActive ? "" : undefined} />
      </button>
    </th>
  );
}
