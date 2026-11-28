import { assetUrl } from "../api";
import { METRIC_LABEL, ms, pct } from "../lib/format";
import type { Analysis } from "../types";

interface Props {
  analysis: Analysis | null;
  analyzing: boolean;
  onFindSimilar: () => void;
}

function NeighborStrip({ analysis }: { analysis: Analysis }) {
  const { neighbors, predicted_shape } = analysis.knn;
  return (
    <ol className="strip flex gap-2 overflow-x-auto pb-1" aria-label="Nearest training images">
      {neighbors.map((n) => {
        const agrees = n.label === predicted_shape;
        return (
          <li key={n.rank} className={`w-[84px] shrink-0 rounded-lg border p-1.5 ${agrees ? "border-brand-600/40 bg-brand-50" : "border-line bg-white"}`}>
            <div className="relative">
              <img src={assetUrl(n.thumbnail_url)} alt={`Neighbour ${n.rank}: ${n.label}`} width={60} height={80} loading="lazy"
                className="mx-auto h-20 w-[60px] rounded" />
              <span className="num absolute left-0 top-0 rounded-br rounded-tl bg-white/90 px-1 text-[10px] font-semibold text-ink-2">#{n.rank}</span>
            </div>
            <p className="mt-1 truncate text-center text-[11px] font-medium text-ink" title={n.label}>{n.label}</p>
            <p className="num text-center text-[10px] text-ink-3" title="Distance between grayscale pixel vectors">
              d = {n.distance < 1000 ? n.distance.toFixed(n.distance < 1 ? 4 : 1) : Math.round(n.distance).toLocaleString("en-US")}
            </p>
          </li>
        );
      })}
    </ol>
  );
}

export default function KnnPanel({ analysis, analyzing, onFindSimilar }: Props) {
  if (!analysis) {
    return (
      <div className="card p-5" aria-busy="true">
        <p className="eyebrow">KNN · Shape classification</p>
        <div className="mt-4 h-10 w-1/2 animate-pulse rounded bg-slate-100" />
        <div className="mt-4 flex gap-2">
          {Array.from({ length: 7 }, (_, i) => <div key={i} className="h-[120px] w-[84px] animate-pulse rounded-lg bg-slate-100" />)}
        </div>
      </div>
    );
  }

  const knn = analysis.knn;
  const gt = analysis.ground_truth;
  const correct = gt ? gt.shape === knn.predicted_shape : null;
  const maxCount = Math.max(...knn.votes.map((v) => v.count));

  return (
    <div className={`card transition-opacity ${analyzing ? "opacity-60" : ""}`}>
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-3.5">
        <div>
          <p className="eyebrow">KNN · Shape classification</p>
          <p className="mt-1 flex flex-wrap items-center gap-2">
            <span className="text-xl font-semibold text-ink">{knn.predicted_shape}</span>
            <span className="num text-sm text-ink-3">
              {knn.votes[0].count}/{knn.k_used} votes · {pct(knn.confidence, 0)}
            </span>
          </p>
        </div>
        {gt && (
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs ${
              correct ? "border-ok/40 bg-ok-50 text-ok" : "border-bad/40 bg-bad-50 text-bad"
            }`}
          >
            {correct ? "✓ Correct" : "✗ Wrong"} · ground truth: {gt.shape}
          </span>
        )}
      </div>

      <div className="flex flex-col gap-5 px-5 py-4">
        <div>
          <p className="mb-2 text-xs font-semibold text-ink-2">Votes among the {knn.k_used} nearest neighbours</p>
          <ul className="space-y-1.5">
            {knn.votes.map((v) => (
              <li key={v.shape} className="grid grid-cols-[96px_minmax(0,1fr)_56px] items-center gap-3 text-xs">
                <span className={`truncate ${v.shape === knn.predicted_shape ? "font-semibold text-ink" : "text-ink-2"}`}>{v.shape}</span>
                <span className="h-2.5 overflow-hidden rounded-r bg-canvas">
                  <span className="block h-full rounded-r" style={{ width: `${(v.count / maxCount) * 100}%`,
                    background: v.shape === knn.predicted_shape ? "var(--color-brand-600)" : "#cbd5e1" }} />
                </span>
                <span className="num text-right text-ink-2">
                  {v.count} · {pct(v.share, 0)}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
            <p className="text-xs font-semibold text-ink-2">Nearest training images</p>
            <p className="text-[11px] text-ink-3">ranked by {METRIC_LABEL[knn.metric]} distance on grayscale pixels</p>
          </div>
          <NeighborStrip analysis={analysis} />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-5 py-2.5 text-xs text-ink-3">
        <span className="num">
          Searched {knn.index_size.toLocaleString("en-US")} training images in {ms(knn.predict_ms)} · request {ms(analysis.latency_ms)}
        </span>
        <button type="button" onClick={onFindSimilar} className="font-medium text-brand-600 hover:text-brand">
          Find similar in catalog →
        </button>
      </div>
    </div>
  );
}
