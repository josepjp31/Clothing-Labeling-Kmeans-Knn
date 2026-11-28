import { useEffect, useRef, useState } from "react";
import { api, assetUrl, isAbort } from "../api";
import { ms, pct } from "../lib/format";
import type { Metadata, SearchQuery, SearchResponse } from "../types";
import ColorChip from "./ColorChip";

const DEBOUNCE_MS = 350;
const PAGE = 24;

interface Props {
  meta: Metadata | null;
  query: SearchQuery;
  onQuery: (q: SearchQuery) => void;
  active: boolean;
}

const MODE_TEXT: Record<SearchResponse["mode"], string> = {
  combined: "Shape and colour (retrieval_combined): mean of the KNN vote share and the colour share.",
  color: "Colour (retrieval_by_color): ranked by the share of pixels in clusters with the queried colours.",
  shape: "Shape (retrieval_by_shape): ranked by the share of KNN votes for the predicted shape.",
  browse: "No filter: the whole catalogue in dataset order. Pick a colour or a shape to rank it.",
};

export default function CatalogSearch({ meta, query, onQuery, active }: Props) {
  const [limit, setLimit] = useState(PAGE);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const first = useRef(true);

  useEffect(() => setLimit(PAGE), [query]);

  useEffect(() => {
    if (!active || !meta) return;
    const controller = new AbortController();
    const delay = first.current ? 0 : DEBOUNCE_MS;
    const timer = window.setTimeout(() => {
      first.current = false;
      setLoading(true);
      api
        .search({ ...query, limit }, controller.signal)
        .then((r) => {
          setData(r);
          setError(null);
        })
        .catch((err: unknown) => {
          if (isAbort(err) || controller.signal.aborted) return;
          setError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoading(false);
        });
    }, delay);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [query, limit, active, meta]);

  if (!meta) return <div className="card h-96 animate-pulse" aria-hidden="true" />;

  const toggleColor = (c: string) =>
    onQuery({ ...query, colors: query.colors.includes(c) ? query.colors.filter((x) => x !== c) : [...query.colors, c] });

  return (
    <section aria-label="Catalog search" className="flex flex-col gap-5">
      <div className="card px-5 py-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <p className="eyebrow">Search {meta.catalog.size.toLocaleString("en-US")} test-set garments by predicted labels</p>
          {(query.colors.length > 0 || query.shape) && (
            <button type="button" onClick={() => onQuery({ colors: [], shape: null })} className="text-xs font-medium text-ink-3 hover:text-ink">
              Clear filters
            </button>
          )}
        </div>

        <p className="mt-3 text-xs font-semibold text-ink-2">Colour (any of)</p>
        <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Colour filters">
          {meta.colors.map((c) => {
            const on = query.colors.includes(c.name);
            return (
              <button key={c.name} type="button" aria-pressed={on} onClick={() => toggleColor(c.name)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors ${
                  on ? "border-brand-600 bg-brand-50 font-medium text-ink" : "border-line bg-white text-ink-2 hover:border-ink-4"
                }`}>
                <span className="h-3 w-3 rounded-full border border-black/15" style={{ background: c.swatch }} aria-hidden="true" />
                {c.name}
              </button>
            );
          })}
        </div>

        <p className="mt-4 text-xs font-semibold text-ink-2">Shape</p>
        <div className="mt-2 flex flex-wrap gap-1.5" role="radiogroup" aria-label="Shape filter">
          {[null, ...meta.shapes].map((s) => {
            const on = query.shape === s;
            return (
              <button key={s ?? "any"} type="button" role="radio" aria-checked={on} onClick={() => onQuery({ ...query, shape: s })}
                className={`rounded-full border px-2.5 py-1 text-xs transition-colors ${
                  on ? "border-brand-600 bg-brand-50 font-medium text-ink" : "border-line bg-white text-ink-2 hover:border-ink-4"
                }`}>
                {s ?? "Any shape"}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-bad/40 bg-bad-50 px-4 py-2.5 text-sm text-ink-2">
          <span className="font-medium text-bad">Search failed:</span> {error}
        </div>
      )}

      {data && (
        <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-ink-3" aria-live="polite">
          <p>
            <span className="num font-semibold text-ink">{data.total_matches.toLocaleString("en-US")}</span> matches
            {data.precision !== null && (
              <>
                {" "}· <span className="num font-semibold text-ink">{pct(data.precision)}</span> agree with the ground truth
              </>
            )}{" "}
            · {ms(data.latency_ms)}
          </p>
          <p className="max-w-xl">{MODE_TEXT[data.mode]}</p>
        </div>
      )}

      <div className={`grid grid-cols-2 gap-3 transition-opacity sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6 ${loading ? "opacity-60" : ""}`}>
        {data
          ? data.results.map((r) => (
              <article key={r.id} className="card flex flex-col p-2.5">
                <div className="flex items-start gap-2.5">
                  <img src={assetUrl(r.thumbnail_url)} alt={`${r.pred_shape}, ${r.pred_colors.join(", ")}`} width={60} height={80}
                    loading="lazy" className="h-20 w-[60px] shrink-0 rounded" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold text-ink" title={r.pred_shape}>{r.pred_shape}</p>
                    {r.shape_correct !== null && (
                      <p className={`text-[11px] ${r.shape_correct ? "text-ok" : "text-bad"}`}>
                        {r.shape_correct ? "✓ shape" : `✗ is ${r.gt_shape}`}
                      </p>
                    )}
                    {r.score !== null && <p className="num mt-1 text-[11px] text-ink-3">score {r.score.toFixed(3)}</p>}
                    <div className="mt-1.5 flex h-2 overflow-hidden rounded-full ring-1 ring-line" aria-hidden="true" title="K-Means palette">
                      {r.palette.map((p, i) => (
                        <span key={i} style={{ width: `${p.percentage * 100}%`, background: p.hex }} />
                      ))}
                    </div>
                  </div>
                </div>
                <div className="mt-2 flex flex-wrap gap-1">
                  {r.pred_colors.map((c) => (
                    <ColorChip key={c} color={c} size="sm" state={r.gt_colors.includes(c) ? "match" : "miss"} />
                  ))}
                </div>
                <p className="mt-1.5 text-[11px] leading-snug text-ink-3">
                  Ground truth: <span className="text-ink-2">{r.gt_shape}</span> · {r.gt_colors.join(", ")}
                </p>
              </article>
            ))
          : Array.from({ length: 12 }, (_, i) => <div key={i} className="card h-[170px] animate-pulse" />)}
      </div>

      {data && data.results.length < data.total_matches && limit < 100 && (
        <button type="button" onClick={() => setLimit((l) => Math.min(100, l + PAGE))}
          className="self-center rounded-md border border-line bg-white px-4 py-2 text-xs font-medium text-ink-2 hover:bg-canvas">
          Show more ({Math.min(100, data.total_matches) - data.results.length} more, up to 100)
        </button>
      )}
    </section>
  );
}
