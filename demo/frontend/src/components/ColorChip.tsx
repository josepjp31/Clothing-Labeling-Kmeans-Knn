import { SWATCH } from "../lib/colors";

interface Props {
  color: string;
  detail?: string;
  state?: "match" | "miss" | "neutral";
  size?: "sm" | "md";
}

/** Colour name with its swatch; match / miss against ground truth is shown with an icon, never colour alone. */
export default function ColorChip({ color, detail, state = "neutral", size = "md" }: Props) {
  const ring = state === "match" ? "border-ok/50 bg-ok-50" : state === "miss" ? "border-line bg-white" : "border-line bg-white";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border ${ring} ${size === "sm" ? "px-1.5 py-0.5 text-[11px]" : "px-2 py-0.5 text-xs"} text-ink-2`}
      title={state === "match" ? `${color}: in the ground truth` : state === "miss" ? `${color}: not in the ground truth` : color}
    >
      <span className="h-2.5 w-2.5 shrink-0 rounded-full border border-black/15" style={{ background: SWATCH[color] ?? "#cbd5e1" }} aria-hidden="true" />
      {color}
      {detail && <span className="num text-ink-3">{detail}</span>}
      {state === "match" && (
        <svg viewBox="0 0 12 12" className="h-3 w-3 text-ok" aria-label="matches ground truth">
          <path d="M2.5 6.5l2.2 2.2L9.5 3.8" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      )}
      {state === "miss" && (
        <svg viewBox="0 0 12 12" className="h-3 w-3 text-ink-4" aria-label="not in ground truth">
          <path d="M3.5 3.5l5 5m0-5l-5 5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      )}
    </span>
  );
}
