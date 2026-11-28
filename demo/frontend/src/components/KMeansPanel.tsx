import { compact, INIT_LABEL, ms, pct } from "../lib/format";
import type { Analysis } from "../types";
import ColorChip from "./ColorChip";
import ElbowChart from "./ElbowChart";
import PaletteBar from "./PaletteBar";

interface Props {
  analysis: Analysis | null;
  analyzing: boolean;
}

function ImageTile({ src, caption, sub }: { src: string; caption: string; sub: string }) {
  return (
    <figure className="flex min-w-0 flex-col items-center">
      <div className="checker overflow-hidden rounded-lg border border-line">
        <img src={src} alt={caption} width={60} height={80} className="pixelated block h-[160px] w-[120px] sm:h-[200px] sm:w-[150px]" />
      </div>
      <figcaption className="mt-2 text-center">
        <span className="block text-xs font-medium text-ink">{caption}</span>
        <span className="num block text-[11px] text-ink-3">{sub}</span>
      </figcaption>
    </figure>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <p className="text-[11px] text-ink-3">{label}</p>
      <p className="num truncate text-sm font-semibold text-ink">{value}</p>
    </div>
  );
}

export default function KMeansPanel({ analysis, analyzing }: Props) {
  if (!analysis) {
    return (
      <div className="card p-5" aria-busy="true">
        <p className="eyebrow">K-Means · Colour labelling</p>
        <div className="mt-4 flex justify-center gap-6">
          <div className="h-[200px] w-[150px] animate-pulse rounded-lg bg-slate-100" />
          <div className="h-[200px] w-[150px] animate-pulse rounded-lg bg-slate-100" />
        </div>
        <div className="mt-5 h-7 animate-pulse rounded-md bg-slate-100" />
      </div>
    );
  }

  const km = analysis.kmeans;
  const mime = analysis.image_mime;
  const gt = analysis.ground_truth;
  const gtColors = new Set(gt?.colors ?? []);
  const predicted = km.predicted_colors.map((c) => c.color);

  return (
    <div className={`card transition-opacity ${analyzing ? "opacity-60" : ""}`}>
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-3.5">
        <div>
          <p className="eyebrow">K-Means · Colour labelling</p>
          <p className="mt-1 text-sm text-ink">
            Dominant colours:{" "}
            <span className="font-semibold">{predicted.join(", ")}</span>
          </p>
        </div>
        <span className="num rounded-full border border-line px-2.5 py-0.5 text-xs text-ink-2">
          K = {km.k_used} · {km.k_mode === "auto" ? "auto (WCD)" : "manual"}
        </span>
      </div>

      <div className="flex flex-col gap-5 px-5 py-4">
        <div className="flex justify-center gap-4 sm:gap-8">
          <ImageTile src={`data:${mime};base64,${analysis.original_image_b64}`} caption="Original"
            sub={analysis.input.source === "upload" ? `model input · 60 × 80 px` : "60 × 80 px"} />
          <ImageTile src={`data:${mime};base64,${analysis.segmented_image_b64}`} caption="K-Means quantized"
            sub={`each pixel → its centroid · ${km.k_used} colours`} />
        </div>

        <div className="grid grid-cols-2 gap-3 rounded-lg bg-canvas px-4 py-3 sm:grid-cols-4">
          <Stat label="Initialisation" value={INIT_LABEL[km.init]} />
          <Stat label="Iterations" value={String(km.iterations)} />
          <Stat label="WCD" value={compact(km.wcd)} />
          <Stat label={km.k_mode === "auto" ? "K search + fit" : "Fit time"} value={ms(km.fit_ms)} />
        </div>

        <div>
          <p className="mb-2 text-xs font-semibold text-ink-2">Centroid palette</p>
          <PaletteBar clusters={km.clusters} />
        </div>

        <div>
          <p className="mb-2 text-xs font-semibold text-ink-2">Predicted colour labels</p>
          <div className="flex flex-wrap gap-1.5">
            {km.predicted_colors.map((c) => (
              <ColorChip key={c.color} color={c.color} detail={pct(c.percentage, 0)} state={gt ? (gtColors.has(c.color) ? "match" : "miss") : "neutral"} />
            ))}
          </div>
          {gt && (
            <p className="mt-2 text-xs text-ink-3">
              Ground truth: <span className="text-ink-2">{gt.colors.join(", ")}</span>
              {gt.colors.filter((c) => !predicted.includes(c)).length > 0 && (
                <> · missed: <span className="text-ink-2">{gt.colors.filter((c) => !predicted.includes(c)).join(", ")}</span></>
              )}
            </p>
          )}
        </div>

        {km.notes.length > 0 && (
          <p className="rounded-md bg-brand-50 px-3 py-2 text-xs text-ink-2">{km.notes.join(" ")}</p>
        )}

        {km.wcd_by_k && km.wcd_threshold !== null && <ElbowChart points={km.wcd_by_k} selected={km.k_used} threshold={km.wcd_threshold} />}
      </div>
    </div>
  );
}
