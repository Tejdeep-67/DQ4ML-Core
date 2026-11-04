// Charts. Every value plotted here comes straight from a saved experiment or dataset profile.
import { useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import type { Condition, HistBin } from "../engine";
import { CONDITION_COLOR, CONDITION_LABEL, fmt } from "../lib/format";

const axis = { fontSize: 11, fill: "#6a7480" };
const grid = { stroke: "#efede7" };
const tipStyle = { contentStyle: { borderRadius: 8, border: "1px solid #e4e1d8", fontSize: 12, boxShadow: "0 4px 16px rgba(23,32,44,.08)" } };

/** Grouped bars: one group per metric, one bar per condition. */
export function MetricBars({ rows, height = 260, domain }: { rows: { metric: string; baseline: number | null; corrupted: number | null; remediated: number | null }[]; height?: number; domain?: [number, number] }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 8, right: 8, left: -12, bottom: 0 }} barCategoryGap="22%">
        <CartesianGrid vertical={false} {...grid} />
        <XAxis dataKey="metric" tick={axis} tickLine={false} axisLine={{ stroke: "#e4e1d8" }} interval={0} />
        <YAxis tick={axis} tickLine={false} axisLine={false} domain={domain ?? [0, "auto"]} tickFormatter={(v) => fmt(v, 2)} width={52} />
        <Tooltip {...tipStyle} formatter={(v) => fmt(v as number)} cursor={{ fill: "rgba(31,49,87,0.04)" }} />
        {(["baseline", "corrupted", "remediated"] as Condition[]).map((c) => (
          <Bar key={c} dataKey={c} name={CONDITION_LABEL[c]} fill={CONDITION_COLOR[c]} radius={[3, 3, 0, 0]} maxBarSize={38} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Per-run values of the primary metric for each condition. */
export function RunsChart({ values, height = 220 }: { values: Record<Condition, (number | null)[]>; height?: number }) {
  const n = values.baseline.length;
  const data = Array.from({ length: n }, (_, i) => ({ run: `Run ${i + 1}`, baseline: values.baseline[i], corrupted: values.corrupted[i], remediated: values.remediated[i] }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <CartesianGrid vertical={false} {...grid} />
        <XAxis dataKey="run" tick={axis} tickLine={false} axisLine={{ stroke: "#e4e1d8" }} />
        <YAxis tick={axis} tickLine={false} axisLine={false} domain={["auto", "auto"]} tickFormatter={(v) => fmt(v, 3)} width={56} />
        <Tooltip {...tipStyle} formatter={(v) => fmt(v as number)} />
        {(["baseline", "corrupted", "remediated"] as Condition[]).map((c) => (
          <Line key={c} dataKey={c} name={CONDITION_LABEL[c]} stroke={CONDITION_COLOR[c]} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function ConfusionMatrix({ labels, matrix, color }: { labels: string[]; matrix: number[][]; color: string }) {
  const max = Math.max(1, ...matrix.flat());
  const total = matrix.flat().reduce((a, b) => a + b, 0);
  const small = labels.length > 4;
  return (
    <div className="overflow-x-auto">
      <table className="mx-auto border-separate" style={{ borderSpacing: 3 }}>
        <thead>
          <tr>
            <th />
            {labels.map((l) => <th key={l} className="max-w-[80px] truncate px-1 pb-1 text-[10.5px] font-medium text-muted" title={l}>{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th className="max-w-[90px] truncate pr-2 text-right text-[10.5px] font-medium text-muted" title={labels[i]}>{labels[i]}</th>
              {row.map((v, j) => {
                const a = v / max;
                return (
                  <td key={j} title={`true ${labels[i]} → predicted ${labels[j]}: ${v} (${((v / total) * 100).toFixed(1)}%)`}
                    className={`num rounded-md text-center ${small ? "h-9 w-9 text-[11px]" : "h-14 w-14 text-sm"} ${i === j ? "font-semibold" : ""}`}
                    style={{ background: v === 0 ? "#f6f5f1" : `color-mix(in srgb, ${color} ${Math.round(12 + a * 78)}%, white)`, color: a > 0.55 ? "white" : "#17202c" }}>
                    {v}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-1 text-center text-[10.5px] text-muted">rows: true class · columns: predicted class</div>
    </div>
  );
}

export function Histogram({ bins, color = "#3d5a8a", height = 140, fences }: { bins: HistBin[]; color?: string; height?: number; fences?: [number, number] }) {
  const data = bins.map((b) => ({ x: (b.x0 + b.x1) / 2, label: `${fmt(b.x0, 3)} – ${fmt(b.x1, 3)}`, count: b.count, out: fences ? b.x1 <= fences[0] || b.x0 >= fences[1] : false }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 4, right: 4, left: -24, bottom: 0 }} barCategoryGap={1}>
        <XAxis dataKey="x" tick={{ ...axis, fontSize: 10 }} tickFormatter={(v) => fmt(v, 2)} tickLine={false} axisLine={{ stroke: "#e4e1d8" }} minTickGap={24} />
        <YAxis tick={{ ...axis, fontSize: 10 }} tickLine={false} axisLine={false} allowDecimals={false} width={44} />
        <Tooltip {...tipStyle} labelFormatter={(_, p) => (p?.[0]?.payload as { label: string })?.label ?? ""} formatter={(v) => [v as number, "rows"]} />
        <Bar dataKey="count" isAnimationActive={false}>
          {data.map((d, i) => <Cell key={i} fill={d.out ? "#b8512e" : color} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function HBar({ items, color = "#3d5a8a", valueFmt = (v: number) => String(v), max }: { items: { label: string; value: number; sub?: string }[]; color?: string; valueFmt?: (v: number) => string; max?: number }) {
  const m = max ?? Math.max(1e-12, ...items.map((i) => i.value));
  return (
    <div className="space-y-1.5">
      {items.map((it) => (
        <div key={it.label} className="grid grid-cols-[minmax(80px,38%)_1fr_auto] items-center gap-2 text-[12.5px]">
          <span className="truncate text-ink-2" title={it.label}>{it.label}</span>
          <div className="h-2.5 overflow-hidden rounded-full bg-line-2">
            <div className="h-full rounded-full" style={{ width: `${Math.max(1, (it.value / m) * 100)}%`, background: color }} />
          </div>
          <span className="num text-[11.5px] text-ink-2">{valueFmt(it.value)}{it.sub ? <span className="text-muted"> {it.sub}</span> : null}</span>
        </div>
      ))}
    </div>
  );
}

export function RocChart({ curves, height = 260 }: { curves: Partial<Record<Condition, { fpr: number[]; tpr: number[] } | null>>; height?: number }) {
  const series = (Object.keys(curves) as Condition[]).filter((c) => curves[c]);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
        <CartesianGrid {...grid} />
        <XAxis type="number" dataKey="x" domain={[0, 1]} tick={axis} tickLine={false} label={{ value: "False positive rate", position: "insideBottom", offset: -2, fontSize: 11, fill: "#6a7480" }} height={36} />
        <YAxis type="number" domain={[0, 1]} tick={axis} tickLine={false} width={48} />
        <Tooltip {...tipStyle} formatter={(v) => fmt(v as number, 3)} labelFormatter={(v) => `FPR ${fmt(v as number, 3)}`} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#c9c5ba" strokeDasharray="4 4" />
        {series.map((c) => (
          <Line key={c} data={curves[c]!.fpr.map((x, i) => ({ x, y: curves[c]!.tpr[i] }))} dataKey="y" name={CONDITION_LABEL[c]} stroke={CONDITION_COLOR[c]} dot={false} strokeWidth={2} type="stepAfter" isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function PredScatter({ data, color, height = 240 }: { data: { y_true: number[]; y_pred: number[] }; color: string; height?: number }) {
  const pts = data.y_true.map((y, i) => ({ y, p: data.y_pred[i] }));
  const lo = Math.min(...data.y_true, ...data.y_pred);
  const hi = Math.max(...data.y_true, ...data.y_pred);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
        <CartesianGrid {...grid} />
        <XAxis type="number" dataKey="y" name="actual" domain={[lo, hi]} tick={axis} tickFormatter={(v) => fmt(v, 1)} label={{ value: "Actual", position: "insideBottom", offset: -2, fontSize: 11, fill: "#6a7480" }} height={36} />
        <YAxis type="number" dataKey="p" name="predicted" domain={[lo, hi]} tick={axis} tickFormatter={(v) => fmt(v, 1)} width={52} />
        <ZAxis range={[14, 14]} />
        <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="#c9c5ba" strokeDasharray="4 4" />
        <Tooltip {...tipStyle} formatter={(v) => fmt(v as number, 3)} />
        <Scatter data={pts} fill={color} fillOpacity={0.45} isAnimationActive={false} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

/** Mean |SHAP| per feature for the three conditions, side by side. */
export function ShapCompare({ features, values, height }: { features: string[]; values: Partial<Record<Condition, Record<string, number>>>; height?: number }) {
  const conds = (Object.keys(values) as Condition[]).filter((c) => values[c]);
  const data = features.map((f) => {
    const row: Record<string, string | number> = { feature: f.length > 26 ? f.slice(0, 25) + "…" : f, full: f };
    conds.forEach((c) => (row[c] = values[c]![f] ?? 0));
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={height ?? Math.max(220, features.length * 34 + 40)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }} barCategoryGap="18%">
        <CartesianGrid horizontal={false} {...grid} />
        <XAxis type="number" tick={axis} tickLine={false} tickFormatter={(v) => fmt(v, 2)} />
        <YAxis type="category" dataKey="feature" tick={{ ...axis, fill: "#3b4655" }} tickLine={false} axisLine={false} width={150} />
        <Tooltip {...tipStyle} formatter={(v) => fmt(v as number)} labelFormatter={(_, p) => (p?.[0]?.payload as { full: string })?.full ?? ""} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {conds.map((c) => <Bar key={c} dataKey={c} name={CONDITION_LABEL[c]} fill={CONDITION_COLOR[c]} radius={[0, 3, 3, 0]} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** SHAP beeswarm: one dot per explained test row, coloured by the feature value (low → high). */
export function Beeswarm({ rows }: { rows: { feature: string; shap: number[]; value: (number | string)[]; value_norm: number[] | null }[] }) {
  const [hover, setHover] = useState<string | null>(null);
  const W = 960, rowH = 30, left = 190, right = 20, top = 10;
  const all = rows.flatMap((r) => r.shap);
  const ext = Math.max(1e-12, ...all.map(Math.abs));
  const H = top + rows.length * rowH + 30;
  const x = (v: number) => left + ((v + ext) / (2 * ext)) * (W - left - right);
  const pts = useMemo(() => rows.map((r) => {
    // simple deterministic vertical jitter by binning
    const bins = new Map<number, number>();
    return r.shap.map((s, i) => {
      const b = Math.round(x(s) / 4);
      const k = bins.get(b) ?? 0;
      bins.set(b, k + 1);
      const off = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 3;
      return { cx: x(s), dy: Math.max(-11, Math.min(11, off)), s, v: r.value[i], n: r.value_norm ? r.value_norm[i] : null };
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [rows]);
  const colour = (n: number | null) => (n === null || Number.isNaN(n) ? "#9aa3ad" : `color-mix(in srgb, #b8512e ${Math.round(n * 100)}%, #3d5a8a)`);
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[620px]" role="img" aria-label="SHAP beeswarm plot">
        <line x1={x(0)} x2={x(0)} y1={top - 4} y2={H - 26} stroke="#c9c5ba" />
        {rows.map((r, ri) => {
          const cy = top + ri * rowH + rowH / 2;
          return (
            <g key={r.feature}>
              {ri % 2 === 0 && <rect x={0} y={cy - rowH / 2} width={W} height={rowH} fill="#faf9f6" />}
              <text x={left - 10} y={cy + 4} textAnchor="end" fontSize="11" fill="#3b4655">{r.feature.length > 24 ? r.feature.slice(0, 23) + "…" : r.feature}</text>
              {pts[ri].map((p, i) => (
                <circle key={i} cx={p.cx} cy={cy + p.dy} r={hover === `${ri}-${i}` ? 4.5 : 2.8} fill={colour(p.n)} fillOpacity={0.85}
                  onMouseEnter={() => setHover(`${ri}-${i}`)} onMouseLeave={() => setHover(null)}>
                  <title>{`${r.feature} = ${typeof p.v === "number" ? fmt(p.v, 3) : p.v}\nSHAP ${fmt(p.s, 4)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
        {[-ext, -ext / 2, 0, ext / 2, ext].map((t) => (
          <text key={t} x={x(t)} y={H - 10} textAnchor="middle" fontSize="10" fill="#6a7480">{fmt(t, 2)}</text>
        ))}
      </svg>
      <div className="mt-1 flex items-center justify-end gap-2 text-[11px] text-muted">
        <span>feature value: low</span>
        <span className="h-2 w-24 rounded-full" style={{ background: "linear-gradient(90deg,#3d5a8a,#b8512e)" }} />
        <span>high</span>
        <span className="ml-3">grey: category / missing</span>
      </div>
    </div>
  );
}
