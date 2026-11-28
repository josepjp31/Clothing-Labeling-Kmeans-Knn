import { pct, textOn } from "../lib/format";
import type { Cluster } from "../types";

/** Proportional bar of the K-Means centroids (largest first) with a legend: swatch, hex, share, colour name. */
export default function PaletteBar({ clusters }: { clusters: Cluster[] }) {
  return (
    <div>
      <div className="flex h-7 w-full gap-[2px] overflow-hidden rounded-md" role="img"
        aria-label={`Palette: ${clusters.map((c) => `${c.color_label} ${pct(c.percentage)}`).join(", ")}`}>
        {clusters.map((c, i) => (
          <div
            key={i}
            className="flex h-full min-w-[3px] items-center justify-center overflow-hidden text-[10px] font-medium first:rounded-l-md last:rounded-r-md"
            style={{ width: `${c.percentage * 100}%`, background: c.hex, color: textOn(c.hex), boxShadow: "inset 0 0 0 1px rgb(15 23 42 / 0.08)" }}
            title={`${c.color_label} · ${c.hex} · ${pct(c.percentage)}`}
          >
            {c.percentage >= 0.12 && <span className="num">{pct(c.percentage, 0)}</span>}
          </div>
        ))}
      </div>
      <ul className="mt-3 grid grid-cols-1 gap-x-4 gap-y-1.5 sm:grid-cols-2">
        {clusters.map((c, i) => (
          <li key={i} className="flex items-center gap-2 text-xs">
            <span className="h-3.5 w-3.5 shrink-0 rounded border border-black/15" style={{ background: c.hex }} aria-hidden="true" />
            <span className="font-medium text-ink">{c.color_label}</span>
            <span className="num text-ink-4">{c.hex}</span>
            <span className="num ml-auto text-ink-2">{pct(c.percentage)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
