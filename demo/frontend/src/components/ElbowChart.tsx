import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { compact } from "../lib/format";

interface Point {
  k: number;
  wcd: number;
  drop_pct: number | null;
}

const LINE = "#257de0";

function ElbowTooltip({ active, payload, threshold }: { active?: boolean; payload?: { payload: Point }[]; threshold: number }) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-md">
      <p className="font-semibold text-ink">K = {p.k}</p>
      <p className="num text-ink-2">WCD {compact(p.wcd)}</p>
      {p.drop_pct !== null && (
        <p className="num text-ink-3">
          {p.drop_pct.toFixed(1)}% drop vs K = {p.k - 1}{p.drop_pct < threshold ? ` (< ${threshold}%: search stops)` : ""}
        </p>
      )}
    </div>
  );
}

export default function ElbowChart({ points, selected, threshold }: { points: Point[]; selected: number; threshold: number }) {
  const sel = points.find((p) => p.k === selected);
  const last = points.at(-1);
  const stopped = last?.drop_pct !== null && last?.drop_pct !== undefined && last.drop_pct < threshold;
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-xs font-semibold text-ink-2">Within-class distance (WCD) by K</p>
        <p className="text-[11px] text-ink-3">
          Selected <span className="num font-semibold text-ink">K = {selected}</span>
          {stopped
            ? `: going to K = ${last!.k} lowers WCD by only ${last!.drop_pct!.toFixed(1)}% (< ${threshold}%)`
            : `: no drop below ${threshold}% up to K = ${last?.k}, so find_bestK keeps its initial K = 2`}
        </p>
      </div>
      <div className="mt-2 h-40" role="img" aria-label={`WCD by K from ${points[0]?.k} to ${points.at(-1)?.k}; selected K = ${selected}`}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="#eef2f6" />
            <XAxis dataKey="k" type="number" domain={["dataMin", "dataMax"]} ticks={points.map((p) => p.k)} tick={{ fontSize: 11, fill: "#94a3b8" }}
              axisLine={{ stroke: "#cbd5e1" }} tickLine={false} />
            <YAxis tickFormatter={compact} tick={{ fontSize: 11, fill: "#94a3b8" }} axisLine={false} tickLine={false} width={44} />
            <Tooltip content={<ElbowTooltip threshold={threshold} />} cursor={{ stroke: "#cbd5e1" }} isAnimationActive={false} />
            <ReferenceLine x={selected} stroke="#94a3b8" strokeDasharray="3 3" />
            <Line dataKey="wcd" stroke={LINE} strokeWidth={2} dot={{ r: 3, fill: LINE, strokeWidth: 0 }}
              activeDot={{ r: 5, stroke: "#fff", strokeWidth: 2 }} isAnimationActive={false} />
            {sel && <ReferenceDot x={sel.k} y={sel.wcd} r={6} fill={LINE} stroke="#fff" strokeWidth={2} />}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
