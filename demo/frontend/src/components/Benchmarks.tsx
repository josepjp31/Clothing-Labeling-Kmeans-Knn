import { useMemo, useState, type ReactNode } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { INIT_LABEL, METRIC_LABEL, ms, pct, pct100 } from "../lib/format";
import type { Metadata, RetrievalRow } from "../types";

const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; // validated categorical slots 1-5
const KM_DATASETS: { key: string; label: string }[] = [
  { key: "test-imgs", label: "test_imgs (851)" },
  { key: "imgs-cropped", label: "imgs cropped (180)" },
  { key: "imgs", label: "imgs full (180)" },
];

interface Series {
  key: string;
  label: string;
  color: string;
}

function ChartTooltip({ active, payload, label, digits }: { active?: boolean; payload?: { name: string; value: number; color: string }[]; label?: number; digits: number }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-md">
      <p className="mb-1 font-semibold text-ink">K = {label}</p>
      {[...payload].sort((a, b) => b.value - a.value).map((p) => (
        <p key={p.name} className="num flex items-center gap-1.5 text-ink-2">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color }} />
          {p.name}: <span className="font-medium text-ink">{p.value.toFixed(digits)}%</span>
        </p>
      ))}
    </div>
  );
}

function MultiLine({ data, series, ariaLabel }: { data: Record<string, number>[]; series: Series[]; ariaLabel: string }) {
  return (
    <div className="h-64" role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="#eef2f6" />
          <XAxis dataKey="k" type="number" domain={["dataMin", "dataMax"]} ticks={data.map((d) => d.k)} tick={{ fontSize: 11, fill: "#94a3b8" }}
            axisLine={{ stroke: "#cbd5e1" }} tickLine={false} label={{ value: "K", position: "insideBottomRight", offset: -2, fontSize: 11, fill: "#94a3b8" }} />
          <YAxis domain={[(min: number) => Math.floor(min - 0.5), (max: number) => Math.ceil(max + 0.5)]} tickFormatter={(v: number) => `${v}%`}
            tick={{ fontSize: 11, fill: "#94a3b8" }} axisLine={false} tickLine={false} width={44} />
          <Tooltip content={<ChartTooltip digits={2} />} cursor={{ stroke: "#cbd5e1" }} isAnimationActive={false} />
          <Legend itemSorter={null} iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: "#334155" }} />
          {series.map((s) => (
            <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} dot={{ r: 2.5, strokeWidth: 0, fill: s.color }}
              activeDot={{ r: 5, stroke: "#fff", strokeWidth: 2 }} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function SeriesTable({ data, series, digits = 2 }: { data: Record<string, number>[]; series: Series[]; digits?: number }) {
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-[420px] text-left text-xs">
        <thead className="text-ink-3">
          <tr className="border-b border-line">
            <th className="py-2 pr-3 font-medium">K</th>
            {series.map((s) => <th key={s.key} className="py-2 pr-3 text-right font-medium">{s.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {data.map((row) => {
            const best = Math.max(...series.map((s) => row[s.key]));
            return (
              <tr key={row.k} className="border-b border-line/60">
                <td className="py-1.5 pr-3 text-ink-2">{row.k}</td>
                {series.map((s) => (
                  <td key={s.key} className={`py-1.5 pr-3 text-right ${row[s.key] === best ? "font-semibold text-ink" : "text-ink-2"}`}>
                    {row[s.key].toFixed(digits)}%
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Card({ title, subtitle, action, children }: { title: string; subtitle?: ReactNode; action?: ReactNode; children: ReactNode }) {
  return (
    <div className="card min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-3.5">
        <div className="min-w-0">
          <p className="text-sm font-semibold text-ink">{title}</p>
          {subtitle && <p className="mt-0.5 text-xs leading-relaxed text-ink-3">{subtitle}</p>}
        </div>
        {action}
      </div>
      <div className="px-5 py-4">{children}</div>
    </div>
  );
}

function ViewToggle({ table, onToggle }: { table: boolean; onToggle: () => void }) {
  return (
    <button type="button" onClick={onToggle} className="shrink-0 text-xs font-medium text-ink-2 hover:text-ink">
      {table ? "Show chart" : "View as table"}
    </button>
  );
}

function Kpi({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="card px-4 py-3.5">
      <p className="text-xs text-ink-3">{label}</p>
      <p className="num mt-1 text-2xl font-semibold tracking-tight text-ink">{value}</p>
      <p className="mt-1 text-[11px] leading-snug text-ink-3">{detail}</p>
    </div>
  );
}

function RetrievalTable({ rows, label }: { rows: RetrievalRow[]; label: string }) {
  const f = (v: number | null) => (v === null ? "–" : pct(v));
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-[460px] text-left text-xs">
        <thead className="text-ink-3">
          <tr className="border-b border-line">
            <th className="py-2 pr-3 font-medium">{label}</th>
            <th className="py-2 pr-3 text-right font-medium">Retrieved</th>
            <th className="py-2 pr-3 text-right font-medium">Relevant</th>
            <th className="py-2 pr-3 text-right font-medium">Precision</th>
            <th className="py-2 pr-3 text-right font-medium">Recall</th>
            <th className="py-2 text-right font-medium">P@10</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.query} className="border-b border-line/60 text-ink-2">
              <td className="py-1.5 pr-3 text-ink">{r.query}</td>
              <td className="py-1.5 pr-3 text-right">{r.retrieved}</td>
              <td className="py-1.5 pr-3 text-right">{r.relevant}</td>
              <td className="py-1.5 pr-3 text-right">{f(r.precision)}</td>
              <td className="py-1.5 pr-3 text-right">{f(r.recall)}</td>
              <td className="py-1.5 text-right">{f(r.precision_at_10)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Benchmarks({ meta }: { meta: Metadata }) {
  const b = meta.benchmarks;
  const [knnTable, setKnnTable] = useState(false);
  const [kmTable, setKmTable] = useState(false);
  const [kmDataset, setKmDataset] = useState("test-imgs");
  const [retrievalView, setRetrievalView] = useState<"color" | "shape">("color");

  const knnSeries: Series[] = ["euclidean", "manhattan", "cosine"].map((m, i) => ({ key: m, label: METRIC_LABEL[m], color: SERIES[i] }));
  const knnData = useMemo(() => {
    const ks = [...new Set(b.knn.runs.map((r) => r.k))].sort((x, y) => x - y);
    return ks.map((k) => {
      const row: Record<string, number> = { k };
      b.knn.runs.filter((r) => r.k === k).forEach((r) => (row[r.metric] = r.accuracy));
      return row;
    });
  }, [b]);

  const km = b.kmeans.datasets[kmDataset];
  const inits = Object.keys(km.f1).map((key) => key.replace(/_WCD$/, ""));
  const kmSeries: Series[] = inits.map((init, i) => ({ key: init, label: INIT_LABEL[init] ?? init, color: SERIES[i % SERIES.length] }));
  const kmData = km.K_values.map((k, idx) => {
    const row: Record<string, number> = { k };
    inits.forEach((init) => (row[init] = km.f1[`${init}_WCD`][idx]));
    return row;
  });

  const d = b.defaults;
  const r = b.retrieval.macro;
  const crossval = b.knn.crossval_full_vs_cropped;

  return (
    <section aria-labelledby="benchmarks-title" className="mt-10">
      <div className="mb-4">
        <h2 id="benchmarks-title" className="text-base font-semibold text-ink">Benchmarks &amp; from-scratch implementation</h2>
        <p className="mt-1 max-w-3xl text-sm text-ink-3">
          Saved results of the repository (protocol <span className="num">{b.protocol}</span>, no train/test overlap), re-checked by the
          export script: {b.integrity.knn.runs_checked} KNN runs and the {b.integrity.kmeans.k_checked.length} K-Means runs with deterministic “first” initialisation reproduce
          exactly. Retrieval metrics are computed on the {b.retrieval.n_images}-image catalogue.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label="Shape accuracy (KNN)" value={pct100(d.knn_accuracy)}
          detail={`${METRIC_LABEL[d.knn_metric]}, K = ${d.knn_k}, raw pixels · test_imgs (${b.dataset.test}) · macro F1 ${d.knn_macro_f1.toFixed(4)}`} />
        <Kpi label="Colour F1 (K-Means)" value={pct100(b.catalog.color_f1)}
          detail={`Catalogue labels: K = ${b.catalog.global_k} (find_bestK, WCD), 'first' init · mean per-image F1`} />
        <Kpi label="Shape retrieval precision" value={r.shape_precision === null ? "–" : pct(r.shape_precision)}
          detail={`Macro average over ${b.retrieval.by_shape.length} shape queries · recall ${r.shape_recall === null ? "–" : pct(r.shape_recall)}`} />
        <Kpi label="Colour retrieval precision" value={r.color_precision === null ? "–" : pct(r.color_precision)}
          detail={`Macro average over ${b.retrieval.by_color.length} colour queries · recall ${r.color_recall === null ? "–" : pct(r.color_recall)}`} />
      </div>

      <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card
          title="KNN shape accuracy by K"
          subtitle={<>test_imgs, {b.knn.train_size.toLocaleString("en-US")} training images, raw grayscale pixels. {d.note}</>}
          action={<ViewToggle table={knnTable} onToggle={() => setKnnTable((t) => !t)} />}
        >
          {knnTable ? <SeriesTable data={knnData} series={knnSeries} /> : <MultiLine data={knnData} series={knnSeries} ariaLabel="KNN accuracy by K for three distance metrics" />}
          <div className="mt-4 rounded-lg bg-canvas px-4 py-3 text-xs text-ink-2">
            <p className="font-semibold text-ink">Full vs cropped images ({crossval.n_folds}-fold cross-validation, {crossval.n_images} images, mean over K)</p>
            <ul className="num mt-1.5 grid grid-cols-1 gap-x-4 gap-y-0.5 sm:grid-cols-3">
              {["full->full", "cropped->cropped", "full->cropped"].map((cond) => {
                const row = crossval.summary_raw.find((s) => s.condition === cond && s.metric === "manhattan");
                return row ? <li key={cond}>{cond.replace("->", " → ")}: <span className="font-medium text-ink">{pct100(row.mean_accuracy)}</span></li> : null;
              })}
            </ul>
            <p className="mt-1 text-ink-3">Manhattan, raw features. Cropping helps colour but hurts shape: essential parts of the silhouette are lost.</p>
          </div>
        </Card>

        <Card
          title="K-Means colour F1 by K and initialisation"
          subtitle={b.kmeans.metric}
          action={
            <div className="flex items-center gap-3">
              <select value={kmDataset} onChange={(e) => setKmDataset(e.target.value)} aria-label="K-Means dataset"
                className="rounded-md border border-line bg-white px-2 py-1 text-xs text-ink-2">
                {KM_DATASETS.map((ds) => <option key={ds.key} value={ds.key}>{ds.label}</option>)}
              </select>
              <ViewToggle table={kmTable} onToggle={() => setKmTable((t) => !t)} />
            </div>
          }
        >
          {kmTable ? <SeriesTable data={kmData} series={kmSeries} /> : <MultiLine data={kmData} series={kmSeries} ariaLabel={`K-Means colour F1 by K on ${kmDataset}`} />}
          <div className="mt-4 overflow-x-auto">
            <p className="mb-1.5 text-xs font-semibold text-ink">find_bestK heuristics (global K over all pixels, 'first' init)</p>
            <table className="num w-full min-w-[380px] text-left text-xs">
              <thead className="text-ink-3">
                <tr className="border-b border-line">
                  <th className="py-1.5 pr-3 font-medium">Dataset</th>
                  {["WCD", "elbow", "BCD", "Fisher"].map((h) => <th key={h} className="py-1.5 pr-3 text-right font-medium">{h === "elbow" ? "Elbow" : h}</th>)}
                </tr>
              </thead>
              <tbody>
                {Object.entries(b.kmeans.find_bestK).map(([name, row]) => (
                  <tr key={name} className="border-b border-line/60 text-ink-2">
                    <td className="py-1.5 pr-3 text-ink">{name}</td>
                    {["WCD", "elbow", "BCD", "Fisher"].map((h) => (
                      <td key={h} className="py-1.5 pr-3 text-right">K = {row[h].best_K} · {pct100(row[h].f1)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card
          title="Retrieval over the catalogue"
          subtitle={b.retrieval.note}
          action={
            <div role="radiogroup" aria-label="Retrieval query type" className="flex rounded-lg border border-line bg-canvas p-0.5">
              {(["color", "shape"] as const).map((v) => (
                <button key={v} type="button" role="radio" aria-checked={retrievalView === v} onClick={() => setRetrievalView(v)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${retrievalView === v ? "bg-white text-ink shadow-sm ring-1 ring-line" : "text-ink-3"}`}>
                  {v === "color" ? "By colour" : "By shape"}
                </button>
              ))}
            </div>
          }
        >
          <RetrievalTable rows={retrievalView === "color" ? b.retrieval.by_color : b.retrieval.by_shape} label={retrievalView === "color" ? "Colour" : "Shape"} />
        </Card>

        <Card title="How it is implemented" subtitle="No scikit-learn: the API imports src/Kmeans.py and src/KNN.py unchanged.">
          <ul className="space-y-3 text-sm leading-relaxed text-ink-2">
            <li>
              <span className="font-semibold text-ink">K-Means.</span> Each image becomes a cloud of 4,800 RGB points. Centroids start from one of five
              initialisations (first unique pixels, random, a diagonal of the RGB cube, k-means++, or the first principal component) and are
              recomputed until they stop moving (tolerance 0). Each centroid is named with the course's 11-colour probability model.
              <span className="block text-xs text-ink-3">find_bestK grows K from 2 and stops when the WCD improves by less than 20%.</span>
            </li>
            <li>
              <span className="font-semibold text-ink">KNN.</span> Images are converted to grayscale and flattened to 4,800-dimensional vectors.
              Distances to all {b.knn.train_size.toLocaleString("en-US")} training images come from one vectorised
              <code className="mx-1 rounded bg-canvas px-1 text-xs">cdist</code> call; the label is the majority vote of the K nearest, ties going to the
              closer neighbour.
            </li>
            <li>
              <span className="font-semibold text-ink">Retrieval.</span> Garments are ranked by colour share (pixels in matching clusters), KNN vote
              share, or their mean, as in <code className="rounded bg-canvas px-1 text-xs">retrieval_by_color / _shape / _combined</code>.
            </li>
            <li>
              <span className="font-semibold text-ink">Evaluation.</span> {b.dataset.train_overlap_removed} training images duplicated in the test set
              are removed ({b.dataset.train_total.toLocaleString("en-US")} → {b.dataset.train_used.toLocaleString("en-US")}), the correction documented in
              section 7 of the report.
            </li>
          </ul>
          <p className="num mt-4 border-t border-line pt-3 text-xs text-ink-3">
            Export machine: K-Means fit {ms(b.timing_ms.kmeans_fit_per_image)} per image at K = {b.catalog.global_k}, KNN query {ms(b.timing_ms.knn_single_query)}.
          </p>
        </Card>
      </div>
    </section>
  );
}
