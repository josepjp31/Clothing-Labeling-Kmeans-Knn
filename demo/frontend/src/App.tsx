import { useCallback, useEffect, useRef, useState } from "react";
import { api, isAbort } from "./api";
import Benchmarks from "./components/Benchmarks";
import CatalogSearch from "./components/CatalogSearch";
import Footer from "./components/Footer";
import Header from "./components/Header";
import InputPanel from "./components/InputPanel";
import KMeansPanel from "./components/KMeansPanel";
import KnnPanel from "./components/KnnPanel";
import ParamControls from "./components/ParamControls";
import StatusBanner from "./components/StatusBanner";
import type { AnalyzeInput, AnalyzeParams, Analysis, Health, Metadata, SearchQuery } from "./types";

const SLOW_START_MS = 1500;
const DEBOUNCE_MS = 350;

type BootState = { phase: "loading" | "ready" | "error"; slow: boolean; error?: string };
type Tab = "inspect" | "search";

const TABS: { key: Tab; label: string; hint: string }[] = [
  { key: "inspect", label: "Garment Inspector", hint: "K-Means + KNN" },
  { key: "search", label: "Catalog Search", hint: "Image retrieval" },
];

export default function App() {
  const [boot, setBoot] = useState<BootState>({ phase: "loading", slow: false });
  const [bootAttempt, setBootAttempt] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);
  const [meta, setMeta] = useState<Metadata | null>(null);
  // The active tab is mirrored in the URL hash (#inspect / #search) so it can be linked directly
  const [tab, setTabState] = useState<Tab>(() => (window.location.hash === "#search" ? "search" : "inspect"));
  const setTab = useCallback((next: Tab) => {
    setTabState(next);
    window.history.replaceState(null, "", `#${next}`);
  }, []);

  const [input, setInput] = useState<AnalyzeInput | null>(null);
  const [params, setParams] = useState<AnalyzeParams | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<SearchQuery>({ colors: [], shape: null });

  const immediateRef = useRef(true);

  // ── Boot: health + metadata, with a discreet banner on cold starts ───────────────────────
  useEffect(() => {
    let cancelled = false;
    setBoot({ phase: "loading", slow: false });
    const slowTimer = window.setTimeout(() => !cancelled && setBoot((b) => ({ ...b, slow: true })), SLOW_START_MS);

    Promise.all([api.health(), api.metadata()])
      .then(([h, m]) => {
        if (cancelled) return;
        setHealth(h);
        setMeta(m);
        const p = m.parameters;
        immediateRef.current = true;
        setParams({ kmeans_k: p.kmeans_k.default, km_init: p.km_init.default, knn_k: p.knn_k.default, knn_metric: p.knn_metric.default });
        if (m.samples.length) setInput({ kind: "sample", id: m.samples[0].id }); // first result without a click
        setBoot({ phase: "ready", slow: false });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setBoot({ phase: "error", slow: false, error: err instanceof Error ? err.message : String(err) });
      })
      .finally(() => window.clearTimeout(slowTimer));

    return () => {
      cancelled = true;
      window.clearTimeout(slowTimer);
    };
  }, [bootAttempt]);

  // ── Analysis: immediate for a new image, debounced for parameter edits; stale requests aborted ─
  useEffect(() => {
    if (!input || !params) return;
    const controller = new AbortController();
    const delay = immediateRef.current ? 0 : DEBOUNCE_MS;

    const timer = window.setTimeout(() => {
      immediateRef.current = false;
      setAnalyzing(true);
      api
        .analyze(input, params, controller.signal)
        .then((a) => {
          setAnalysis(a);
          setAnalyzeError(null);
        })
        .catch((err: unknown) => {
          if (isAbort(err) || controller.signal.aborted) return;
          setAnalyzeError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (!controller.signal.aborted) setAnalyzing(false);
        });
    }, delay);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [input, params]);

  // Release object URLs of previous uploads
  useEffect(() => {
    const url = input?.kind === "upload" ? input.previewUrl : null;
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [input]);

  const selectInput = useCallback((next: AnalyzeInput) => {
    immediateRef.current = true;
    setInput(next);
  }, []);

  const updateParams = useCallback((patch: Partial<AnalyzeParams>) => {
    setParams((p) => (p ? { ...p, ...patch } : p));
  }, []);

  const findSimilar = useCallback(() => {
    if (!analysis) return;
    // The white background usually forms its own cluster: pre-select the main garment colour instead.
    const colors = analysis.kmeans.predicted_colors.map((c) => c.color);
    const main = colors.find((c) => c !== "White") ?? colors[0];
    setSearchQuery({ colors: main ? [main] : [], shape: analysis.knn.predicted_shape });
    setTab("search");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, [analysis, setTab]);

  return (
    <div className="min-h-screen">
      <Header health={health} />

      <StatusBanner phase={boot.phase} slow={boot.slow} error={boot.error} onRetry={() => setBootAttempt((n) => n + 1)} />

      <main className="mx-auto max-w-7xl px-4 pb-10 pt-5 sm:px-6 lg:px-8">
        <div role="tablist" aria-label="Demo sections" className="mb-5 flex gap-1 overflow-x-auto border-b border-line">
          {TABS.map((t) => {
            const selected = tab === t.key;
            return (
              <button
                key={t.key}
                id={`tab-${t.key}`}
                role="tab"
                type="button"
                aria-selected={selected}
                aria-controls={`panel-${t.key}`}
                onClick={() => setTab(t.key)}
                className={`-mb-px shrink-0 whitespace-nowrap border-b-2 px-3 py-2.5 text-sm font-medium transition-colors ${
                  selected ? "border-brand-600 text-ink" : "border-transparent text-ink-3 hover:text-ink"
                }`}
              >
                {t.label}
                <span className="ml-2 hidden text-xs font-normal text-ink-4 sm:inline">{t.hint}</span>
              </button>
            );
          })}
        </div>

        <div id="panel-inspect" role="tabpanel" aria-labelledby="tab-inspect" hidden={tab !== "inspect"}>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
            <div className="flex min-w-0 flex-col gap-5 self-start">
              <InputPanel meta={meta} input={input} onSelect={selectInput} analyzing={analyzing} />
              <ParamControls meta={meta} params={params} onChange={updateParams} analysis={analysis} />
            </div>

            <section aria-label="Analysis results" className="results-pane flex min-w-0 flex-col gap-5 lg:sticky lg:top-6 lg:self-start">
              {analyzeError && (
                <div role="alert" className="rounded-lg border border-bad/40 bg-bad-50 px-4 py-2.5 text-sm text-ink-2">
                  <span className="font-medium text-bad">Analysis failed:</span> {analyzeError}
                </div>
              )}
              <KMeansPanel analysis={analysis} analyzing={analyzing} />
              <KnnPanel analysis={analysis} analyzing={analyzing} onFindSimilar={findSimilar} />
            </section>
          </div>
        </div>

        <div id="panel-search" role="tabpanel" aria-labelledby="tab-search" hidden={tab !== "search"}>
          <CatalogSearch meta={meta} query={searchQuery} onQuery={setSearchQuery} active={tab === "search"} />
        </div>

        {meta && <Benchmarks meta={meta} />}
      </main>

      <Footer />
    </div>
  );
}
