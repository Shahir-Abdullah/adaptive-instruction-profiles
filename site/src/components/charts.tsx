import { CartesianGrid, ErrorBar, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { chartInk, setColor, useDark } from "../lib/colors";

export interface SummaryRow {
  cutoff_week: number;
  feature_set: string;
  model: string;
  [k: string]: number | string | null;
}

export const SET_LABEL: Record<string, string> = {
  A: "A: Stage 0 only",
  B: "B: + K-means one-hot",
  C: "C: + FCM memberships",
  D: "D: + DBSCAN outlier",
};

export function tooltipStyle(dark: boolean) {
  const ink = chartInk(dark);
  return {
    contentStyle: { background: ink.surface, border: `1px solid ${ink.grid}`, borderRadius: 8, fontSize: 12, color: ink.text },
    labelStyle: { color: ink.text2 },
  };
}

/** Metric against cutoff week, one line per feature set (the main result). */
export function ByWeekChart({ rows, model, metric, height = 280 }: { rows: SummaryRow[]; model: string; metric: string; height?: number }) {
  const dark = useDark();
  const ink = chartInk(dark);
  const weeks = [...new Set(rows.map((r) => r.cutoff_week))].sort();
  const data = weeks.map((w) => {
    const o: Record<string, number | [number, number]> = { week: w };
    for (const s of "ABCD") {
      const r = rows.find((x) => x.cutoff_week === w && x.model === model && x.feature_set === s);
      if (r) {
        o[s] = r[`${metric}_mean`] as number;
        o[`${s}_err`] = (r[`${metric}_sd`] as number) ?? 0;
      }
    }
    return o;
  });
  const vals = data.flatMap((d) => "ABCD".split("").map((s) => d[s] as number)).filter((v) => typeof v === "number");
  const lo = Math.floor((Math.min(...vals) - 0.02) * 50) / 50;
  const hi = Math.ceil((Math.max(...vals) + 0.02) * 50) / 50;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={ink.grid} vertical={false} />
        <XAxis dataKey="week" tickFormatter={(w) => `week ${w}`} stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 12 }} />
        <YAxis domain={[lo, hi]} stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 12 }} tickFormatter={(v) => v.toFixed(2)} width={44} />
        <Tooltip {...tooltipStyle(dark)} formatter={(v: number, name: string) => [v.toFixed(3), SET_LABEL[name] ?? name]} labelFormatter={(w) => `Cutoff week ${w}`} />
        <Legend formatter={(v) => <span style={{ color: ink.text2, fontSize: 12 }}>{SET_LABEL[v] ?? v}</span>} />
        {"ABCD".split("").map((s) => (
          <Line key={s} dataKey={s} stroke={setColor(s, dark)} strokeWidth={2} dot={{ r: 4 }} activeDot={{ r: 6 }} isAnimationActive={false}>
            <ErrorBar dataKey={`${s}_err`} stroke={setColor(s, dark)} width={4} />
          </Line>
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
