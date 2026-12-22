import { type CSSProperties, useId } from "react";

interface SegmentedControlProps<T extends string | number> {
  label: string;
  options: ReadonlyArray<{ value: T; label: string; ariaLabel?: string }>;
  /** Null leaves every option unselected, for a choice the person still has to make. */
  value: T | null;
  onChange: (value: T) => void;
  hideLabel?: boolean;
}

/** Native radios carry keyboard and screen-reader behavior; the moving thumb is decoration. */
export function SegmentedControl<T extends string | number>({
  label,
  options,
  value,
  onChange,
  hideLabel = false,
}: SegmentedControlProps<T>) {
  const name = useId();
  const index = options.findIndex((option) => option.value === value);

  return (
    <fieldset className="field segmented-field">
      <legend className={hideLabel ? "sr-only" : "field-label"}>{label}</legend>
      <div
        className="segmented"
        style={{ "--segments": options.length, "--segment-index": Math.max(0, index) } as CSSProperties}
      >
        <span className="segmented-thumb" data-hidden={index < 0 ? "" : undefined} aria-hidden="true" />
        {options.map((option) => (
          <label key={option.value} className="segment">
            <input
              type="radio"
              name={name}
              checked={option.value === value}
              aria-label={option.ariaLabel}
              onChange={() => onChange(option.value)}
            />
            <span>{option.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
