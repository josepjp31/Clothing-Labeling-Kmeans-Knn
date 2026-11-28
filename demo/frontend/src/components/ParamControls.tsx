import type { ReactNode } from "react";
import { INIT_LABEL, METRIC_LABEL, pct100 } from "../lib/format";
import type { AnalyzeParams, Analysis, Metadata } from "../types";

interface Props {
  meta: Metadata | null;
  params: AnalyzeParams | null;
  onChange: (patch: Partial<AnalyzeParams>) => void;
  analysis: Analysis | null;
}

function Segmented<T extends string>({ options, value, onChange, label, format }: {
  options: T[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  format?: (v: T) => string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-lg border border-line bg-canvas p-0.5">
      {options.map((o) => (
        <button
          key={o}
          type="button"
          role="radio"
          aria-checked={o === value}
          onClick={() => onChange(o)}
          className={`min-w-0 flex-1 whitespace-nowrap rounded-md px-1 py-1.5 text-[11px] font-medium transition-colors sm:px-2 sm:text-xs ${
            o === value ? "bg-white text-ink shadow-sm ring-1 ring-line" : "text-ink-3 hover:text-ink"
          }`}
        >
          {format ? format(o) : o}
        </button>
      ))}
    </div>
  );
}

function Slider({ id, min, max, value, onChange, disabled, label }: {
  id: string;
  min: number;
  max: number;
  value: number;
  onChange: (v: number) => void;
  disabled?: boolean;
  label: string;
}) {
  const fill = `${((value - min) / (max - min)) * 100}%`;
  return (
    <div className="flex items-center gap-3">
      <input
        id={id}
        type="range"
        className="range"
        min={min}
        max={max}
        step={1}
        value={value}
        disabled={disabled}
        aria-label={label}
        style={{ ["--fill" as string]: fill }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className={`num w-7 text-right text-sm font-semibold ${disabled ? "text-ink-4" : "text-ink"}`}>{value}</span>
    </div>
  );
}

function Field({ label, hint, children, htmlFor }: { label: string; hint?: ReactNode; children: ReactNode; htmlFor?: string }) {
  return (
    <div className="py-3.5">
      <label htmlFor={htmlFor} className="block text-sm font-medium text-ink">
        {label}
      </label>
      <div className="mt-2">{children}</div>
      {hint && <p className="mt-1.5 text-xs leading-relaxed text-ink-3">{hint}</p>}
    </div>
  );
}

export default function ParamControls({ meta, params, onChange, analysis }: Props) {
  if (!meta || !params) {
    return <div className="card h-[380px] animate-pulse bg-white" aria-hidden="true" />;
  }
  const p = meta.parameters;
  const auto = params.kmeans_k === "auto";
  const manualK = auto ? analysis?.kmeans.k_used ?? 4 : (params.kmeans_k as number);
  const run = meta.benchmarks.knn.runs.find((r) => r.metric === params.knn_metric && r.k === params.knn_k);
  const best = meta.benchmarks.defaults;

  return (
    <section aria-label="Algorithm parameters" className="card min-w-0">
      <div className="border-b border-line px-5 py-3.5">
        <p className="eyebrow">Parameters</p>
        <p className="mt-0.5 text-xs text-ink-3">Every change re-runs both algorithms on the server.</p>
      </div>

      <div className="divide-y divide-line px-5">
        <div className="pb-1 pt-3.5">
          <p className="text-xs font-semibold text-ink-2">K-Means · colour labelling</p>
        </div>
        <Field
          label="Number of clusters (K)"
          htmlFor="kmeans-k"
          hint={
            auto
              ? `Auto uses find_bestK with the WCD heuristic: K stops growing when the WCD drops less than ${p.kmeans_k.wcd_threshold}%.`
              : "Each pixel is assigned to its nearest of K centroids; each centroid gets one of 11 colour names."
          }
        >
          <div className="flex items-center gap-3">
            <Segmented<"auto" | "manual">
              label="K selection"
              options={["auto", "manual"]}
              value={auto ? "auto" : "manual"}
              onChange={(v) => onChange({ kmeans_k: v === "auto" ? "auto" : manualK })}
              format={(v) => (v === "auto" ? "Auto" : "Manual")}
            />
          </div>
          <div className="mt-3">
            <Slider
              id="kmeans-k"
              label="K-Means K"
              min={p.kmeans_k.min}
              max={p.kmeans_k.max}
              value={manualK}
              disabled={auto}
              onChange={(v) => onChange({ kmeans_k: v })}
            />
          </div>
        </Field>
        <Field
          label="Initialisation"
          hint={
            params.km_init === "random" || params.km_init === "kmeans++"
              ? "Stochastic initialisation, seeded so the same input always gives the same result."
              : "Deterministic initialisation."
          }
        >
          <Segmented label="Initialisation" options={p.km_init.options} value={params.km_init} onChange={(v) => onChange({ km_init: v })}
            format={(v) => (v === "custom" ? "Custom" : INIT_LABEL[v])} />
        </Field>

        <div className="pb-1 pt-3.5">
          <p className="text-xs font-semibold text-ink-2">KNN · shape classification</p>
        </div>
        <Field
          label="Neighbours (K)"
          htmlFor="knn-k"
          hint={
            params.knn_k <= 2
              ? "With K ≤ 2 and ties broken by neighbour order, KNN behaves like 1-NN."
              : "Majority vote among the K nearest training images (grayscale raw pixels)."
          }
        >
          <Slider id="knn-k" label="KNN K" min={p.knn_k.min} max={p.knn_k.max} value={params.knn_k} onChange={(v) => onChange({ knn_k: v })} />
        </Field>
        <Field
          label="Distance"
          hint={
            run ? (
              <>
                Saved test accuracy for {METRIC_LABEL[run.metric]}, K = {run.k}:{" "}
                <span className="num font-medium text-ink-2">{pct100(run.accuracy)}</span>
                {run.metric === best.knn_metric && run.k === best.knn_k && " (best saved run, demo default)"}
              </>
            ) : (
              "No saved benchmark for this K (the repository evaluated K = 2–10)."
            )
          }
        >
          <Segmented label="Distance metric" options={p.knn_metric.options} value={params.knn_metric}
            onChange={(v) => onChange({ knn_metric: v })} format={(v) => METRIC_LABEL[v]} />
        </Field>
      </div>
    </section>
  );
}
