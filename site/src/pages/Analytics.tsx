import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ByWeekChart, type SummaryRow, tooltipStyle } from "../components/charts";
import { Button, Card, Explain, Loading, PageTitle, Segmented, Select, Swatch } from "../components/ui";
import { chartInk, divColor, divTextColor, profileColor, SERIES_DARK, SERIES_LIGHT, seqColor, seqTextColor, useDark } from "../lib/colors";
import { fmt, useJson } from "../lib/data";

interface ProfilesWeek {
  names: string[];
  features: string[];
  centroids_z: number[][];
  profiles: { name: string; n: number; share: number; at_risk_rate: number; mean_max_membership: number; means: Record<string, number> }[];
  by_module_presentation: { module: string; presentation: string; n: number; counts: Record<string, number>; at_risk_rate: number }[];
}
interface Som {
  size: number;
  min_count: number;
  u_matrix: number[][];
  cells: { row: number; col: number; count: number; dominant?: string; at_risk_rate?: number; averages?: Record<string, number> }[];
}
interface Engagement { profiled_at_week: number; weeks: number[]; series: Record<string, { mean: number[]; n: number }>; by_module: Record<string, Record<string, number[] | null>> }
interface Cocluster {
  method: string; k: number; skill_group_names: string[]; student_group_sizes: number[]; skill_group_sizes: number[];
  block_accuracy: number[][]; block_residual: number[][]; skill_groups: { id: number; name: string; accuracy: number; skills: string[] }[];
  n_students: number; n_skills: number;
}
interface Fair { attribute: string; group: string; n: number; base_rate: number; recall: number; fpr: number }

const FEATURE_LABEL: Record<string, string> = {
  mean_score: "Mean score", n_submitted: "Submitted", n_failed: "Failed", mean_days_late: "Days late",
  total_clicks: "Clicks", active_days: "Active days", clicks_quiz: "Quiz", clicks_forum: "Forum", clicks_content: "Content",
  clicks_resource: "Resource", days_since_last: "Days since last", click_slope: "Click trend", score_slope: "Score trend",
  click_half_change: "Recent change",
};

export default function Analytics() {
  const profiles = useJson<Record<string, ProfilesWeek>>("data/profiles.json");
  const som = useJson<Som>("data/som.json");
  const eng = useJson<Engagement>("data/engagement.json");
  const ew = useJson<{ oulad: SummaryRow[]; uci: SummaryRow[] }>("data/early_warning.json");
  const co = useJson<Cocluster>("data/cocluster.json");
  const fair = useJson<Fair[]>("data/fairness.json");
  return (
    <div className="space-y-6">
      <PageTitle title="Analytics">
        Pre-aggregated statistics from the Python pipeline. No individual student rows are published; groups below
        20 students are suppressed.
      </PageTitle>
      {profiles.data ? <ProfileExplorer data={profiles.data} /> : <Loading error={profiles.error} />}
      <div className="grid gap-6 lg:grid-cols-2">
        {som.data ? <ClassMap som={som.data} /> : <Loading error={som.error} />}
        {eng.data ? <EngagementChart eng={eng.data} /> : <Loading error={eng.error} />}
      </div>
      {ew.data ? <EarlyWarning ew={ew.data} /> : <Loading error={ew.error} />}
      <div className="grid gap-6 lg:grid-cols-2">
        {co.data ? <SkillGaps co={co.data} /> : <Loading error={co.error} />}
        {fair.data ? <Fairness rows={fair.data} /> : <Loading error={fair.error} />}
      </div>
    </div>
  );
}

function ProfileExplorer({ data }: { data: Record<string, ProfilesWeek> }) {
  const dark = useDark();
  const ink = chartInk(dark);
  const [week, setWeek] = useState("4");
  const [module, setModule] = useState("all");
  const [pres, setPres] = useState("all");
  const d = data[week];
  const modules = [...new Set(d.by_module_presentation.map((x) => x.module))].sort();
  const presentations = [...new Set(d.by_module_presentation.map((x) => x.presentation))].sort();
  const rows = d.by_module_presentation.filter((x) => (module === "all" || x.module === module) && (pres === "all" || x.presentation === pres));
  const sizes = d.names.map((n) => ({ name: n, count: rows.reduce((s, r) => s + (r.counts[n] ?? 0), 0) }));
  const total = sizes.reduce((s, x) => s + x.count, 0);
  const centroidData = d.features.map((f, j) => {
    const o: Record<string, string | number> = { feature: FEATURE_LABEL[f] ?? f };
    d.names.forEach((n, i) => (o[n] = d.centroids_z[i][j]));
    return o;
  });
  return (
    <Card title="Profile explorer">
      <div className="mb-4 flex flex-wrap gap-4">
        <Segmented label="Profiled at" value={week} onChange={setWeek} options={Object.keys(data).map((w) => ({ value: w, label: `week ${w}` }))} />
        <div className="w-56"><Select label="Module" value={module} onChange={setModule} options={[{ value: "all", label: "All" }, ...modules.map((m) => ({ value: m, label: m }))]} /></div>
        <div className="w-56"><Select label="Presentation" value={pres} onChange={setPres} options={[{ value: "all", label: "All" }, ...presentations.map((m) => ({ value: m, label: m }))]} /></div>
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <div>
          <h4 className="mb-1 text-sm font-medium">Average features per profile (z-scores, training year)</h4>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={centroidData} margin={{ top: 8, right: 8, bottom: 40, left: 0 }} barGap={2}>
              <CartesianGrid stroke={ink.grid} vertical={false} />
              <XAxis dataKey="feature" angle={-35} textAnchor="end" interval={0} stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} />
              <YAxis stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} width={36} />
              <Tooltip {...tooltipStyle(dark)} formatter={(v: number) => v.toFixed(2)} />
              {d.names.map((n) => <Bar key={n} dataKey={n} fill={profileColor(n, dark)} radius={[4, 4, 0, 0]} isAnimationActive={false} />)}
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div>
          <h4 className="mb-2 text-sm font-medium">Profile sizes {module !== "all" || pres !== "all" ? "(filtered)" : ""} · {fmt.int(total)} students</h4>
          <div className="space-y-3">
            {sizes.map((s) => {
              const p = d.profiles.find((x) => x.name === s.name)!;
              return (
                <div key={s.name}>
                  <div className="flex items-center justify-between text-sm">
                    <span className="flex items-center gap-2"><Swatch color={profileColor(s.name, dark)} />{s.name}</span>
                    <span className="tabular-nums">{fmt.pct(total ? s.count / total : 0)}</span>
                  </div>
                  <div className="mt-1 h-2 rounded bg-black/5 dark:bg-white/10"><div className="h-2 rounded" style={{ width: `${total ? (100 * s.count) / total : 0}%`, background: profileColor(s.name, dark) }} /></div>
                  <div className="mt-0.5 text-xs text-[#666] dark:text-[#9c9c9c]">fail/withdraw rate {fmt.pct(p.at_risk_rate)} · mean top membership {fmt.pct(p.mean_max_membership)}</div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
      <Explain>
        <p>Profiles are Fuzzy C-means clusters of 14 behaviour features (performance, engagement, progress), standardised on the 2013 training
          presentations. Bars show each profile centre in standard deviations from the average student. Sizes count students by their
          highest membership across both years. Names are given automatically by matching the centre to plain-language templates.</p>
      </Explain>
    </Card>
  );
}

function ClassMap({ som }: { som: Som }) {
  const dark = useDark();
  const [hover, setHover] = useState<Som["cells"][number] | null>(null);
  const max = Math.max(...som.cells.map((c) => c.count));
  const names = [...new Set(som.cells.map((c) => c.dominant).filter(Boolean))] as string[];
  return (
    <Card title="Class map (self-organising map)">
      <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${som.size}, minmax(0, 1fr))` }} onMouseLeave={() => setHover(null)}>
        {som.cells.map((c) => (
          <div key={`${c.row}-${c.col}`} onMouseEnter={() => setHover(c)}
            className="flex aspect-square items-center justify-center rounded-sm bg-black/[0.03] dark:bg-white/[0.04]">
            {c.count > 0 && (
              <div className="rounded-full ring-2 ring-white dark:ring-[#191919]" style={{
                width: `${Math.max(18, 100 * Math.sqrt(c.count / max))}%`, aspectRatio: "1",
                background: c.dominant ? profileColor(c.dominant, dark) : "#c2c2c2",
                outline: hover === c ? "2px solid currentColor" : "none",
              }} />
            )}
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-3 text-xs">
        {names.map((n) => <span key={n} className="flex items-center gap-1.5"><Swatch color={profileColor(n, dark)} />{n}</span>)}
        <span className="flex items-center gap-1.5"><Swatch color="#c2c2c2" />fewer than {som.min_count} students</span>
      </div>
      <div className="mt-3 min-h-[4.5rem] rounded-lg bg-black/[0.03] p-2 text-xs dark:bg-white/[0.05]">
        {hover ? (
          <div>
            <b>Cell ({hover.row}, {hover.col})</b> · {hover.count} students
            {hover.averages ? (
              <> · {hover.dominant} · fail/withdraw {fmt.pct(hover.at_risk_rate!)}<br />
                mean score {fmt.num(hover.averages.mean_score, 0)} · clicks {fmt.int(hover.averages.total_clicks)} · active days {fmt.num(hover.averages.active_days, 1)} · days late {fmt.num(hover.averages.mean_days_late, 1)}</>
            ) : <> · averages hidden (small group)</>}
          </div>
        ) : <span className="text-[#666] dark:text-[#9c9c9c]">Hover a cell to see its averages.</span>}
      </div>
      <Explain>
        <p>A 10×10 SOM trained on the week-4 training students. Similar students land in nearby cells; circle size is the number of
          students and colour the dominant fuzzy profile.</p>
      </Explain>
    </Card>
  );
}

function EngagementChart({ eng }: { eng: Engagement }) {
  const dark = useDark();
  const ink = chartInk(dark);
  const names = Object.keys(eng.series);
  const [on, setOn] = useState<Record<string, boolean>>(Object.fromEntries(names.map((n) => [n, true])));
  const [module, setModule] = useState("all");
  const data = eng.weeks.map((w) => {
    const o: Record<string, number | null> = { week: w };
    for (const n of names) {
      const arr = module === "all" ? eng.series[n].mean : eng.by_module[module]?.[n];
      o[n] = arr ? arr[w] : null;
    }
    return o;
  });
  return (
    <Card title="Engagement over the course">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        {names.map((n) => (
          <Button key={n} small active={on[n]} onClick={() => setOn({ ...on, [n]: !on[n] })}>
            <span className="inline-flex items-center gap-1.5"><Swatch color={profileColor(n, dark)} />{n}</span>
          </Button>
        ))}
        <div className="w-40"><Select label="Module" value={module} onChange={setModule} options={[{ value: "all", label: "All" }, ...Object.keys(eng.by_module).map((m) => ({ value: m, label: m }))]} /></div>
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
          <CartesianGrid stroke={ink.grid} vertical={false} />
          <XAxis dataKey="week" stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} label={{ value: "course week", position: "insideBottom", offset: -8, fill: ink.text2, fontSize: 11 }} />
          <YAxis stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} width={40} />
          <Tooltip {...tooltipStyle(dark)} formatter={(v: number) => (v === null ? "–" : v.toFixed(0))} labelFormatter={(w) => `Week ${w}`} />
          {names.filter((n) => on[n]).map((n) => (
            <Line key={n} dataKey={n} stroke={profileColor(n, dark)} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
      <Explain>
        <p>Mean weekly clicks over the whole course for students grouped by their week-{eng.profiled_at_week} profile. The profile is
          computed from the first {eng.profiled_at_week} weeks only, so the lines show how early behaviour carries forward.</p>
      </Explain>
    </Card>
  );
}

function EarlyWarning({ ew }: { ew: { oulad: SummaryRow[]; uci: SummaryRow[] } }) {
  const [model, setModel] = useState("logreg");
  const [dataset, setDataset] = useState<"oulad" | "uci">("oulad");
  const [metric, setMetric] = useState("f1");
  const rows = ew[dataset];
  return (
    <Card title="Early-warning results">
      <div className="mb-3 flex flex-wrap gap-4">
        <Segmented label="Dataset" value={dataset} onChange={setDataset} options={[{ value: "oulad", label: "OULAD" }, { value: "uci", label: "UCI" }]} />
        <Segmented label="Model" value={model} onChange={setModel} options={[{ value: "logreg", label: "Logistic regression" }, { value: "random_forest", label: "Random forest" }, { value: "lightgbm", label: "LightGBM" }]} />
        <Segmented label="Metric" value={metric} onChange={setMetric} options={[{ value: "f1", label: "F1" }, { value: "auc", label: "AUC" }, { value: "recall", label: "Recall" }]} />
      </div>
      {dataset === "oulad" ? <ByWeekChart rows={rows} model={model} metric={metric} /> : <UciBars rows={rows} model={model} metric={metric} />}
      <Explain>
        <p>OULAD: train on 2013 presentations, test on 2014; the decision threshold is tuned for F1 on a validation slice of the training
          year. UCI: 5-fold stratified cross-validation, predicting a final grade below 10 from the first-period grade and background. Mean ± SD over 5 seeds.</p>
      </Explain>
    </Card>
  );
}

function UciBars({ rows, model, metric }: { rows: SummaryRow[]; model: string; metric: string }) {
  const dark = useDark();
  const ink = chartInk(dark);
  const data = "ABCD".split("").map((s) => {
    const r = rows.find((x) => x.model === model && x.feature_set === s);
    return { set: s, value: r ? (r[`${metric}_mean`] as number) : 0 };
  });
  const pal = dark ? SERIES_DARK : SERIES_LIGHT;
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={ink.grid} vertical={false} />
        <XAxis dataKey="set" stroke={ink.axis} tick={{ fill: ink.text2 }} tickFormatter={(s) => `Set ${s}`} />
        <YAxis domain={[0.5, 1]} stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} width={40} />
        <Tooltip {...tooltipStyle(dark)} formatter={(v: number) => v.toFixed(3)} />
        <Bar dataKey="value" radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {data.map((_, i) => <Cell key={i} fill={pal[i]} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function SkillGaps({ co }: { co: Cocluster }) {
  const [sel, setSel] = useState<[number, number] | null>(null);
  const [view, setView] = useState<"accuracy" | "residual">("accuracy");
  const M = view === "accuracy" ? co.block_accuracy : co.block_residual;
  const flat = M.flat();
  const lo = Math.min(...flat), hi = Math.max(...flat);
  const amax = Math.max(...flat.map(Math.abs)) || 1;
  const norm = (v: number) => (hi === lo ? 0.5 : (v - lo) / (hi - lo));
  const skills = useMemo(() => (sel ? co.skill_groups[sel[1]].skills : []), [sel, co]);
  return (
    <Card title="Skill gaps (ASSISTments co-clustering)">
      <Segmented value={view} onChange={setView} options={[{ value: "accuracy", label: "First-try accuracy" }, { value: "residual", label: "Relative to expected" }]} />
      <div className="mt-3 overflow-x-auto">
        <table className="w-full border-separate border-spacing-0.5 text-xs">
          <thead>
            <tr><th />{co.skill_group_names.map((n, j) => <th key={j} className="px-1 py-1 text-left font-medium" title={n}>S{j + 1} <span className="font-normal text-[#666] dark:text-[#9c9c9c]">({co.skill_group_sizes[j]})</span></th>)}</tr>
          </thead>
          <tbody>
            {M.map((row, i) => (
              <tr key={i}>
                <th className="whitespace-nowrap pr-2 text-left font-medium">G{i + 1} <span className="font-normal text-[#666] dark:text-[#9c9c9c]">({co.student_group_sizes[i]})</span></th>
                {row.map((v, j) => {
                  const t = view === "accuracy" ? norm(v) : -v / amax; // weaker than expected -> red
                  const bg = view === "accuracy" ? seqColor(t) : divColor(t);
                  const fg = view === "accuracy" ? seqTextColor(t) : divTextColor(t);
                  return (
                    <td key={j}>
                      <button onClick={() => setSel([i, j])} className="h-10 w-full rounded text-center tabular-nums"
                        style={{ background: bg, color: fg, outline: sel && sel[0] === i && sel[1] === j ? "2px solid #191919" : "none" }}>
                        {view === "accuracy" ? fmt.pct(v) : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}`}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3 rounded-lg bg-black/[0.03] p-2 text-xs dark:bg-white/[0.05]">
        {sel ? (
          <>
            <b>Student group G{sel[0] + 1} × skill group S{sel[1] + 1}</b>: {fmt.pct(co.block_accuracy[sel[0]][sel[1]])} first-try accuracy.
            Skills: {skills.join(", ")}
          </>
        ) : view === "accuracy" ? "Click a block to see its skills. Darker blue = higher accuracy." : "Click a block to see its skills. Red = weaker than expected, blue = stronger, grey = as expected."}
      </div>
      <Explain>
        <p>{co.n_students} students × {co.n_skills} skills (skills with ≥200 answers, students with ≥10 skills). Method: {co.method.replace(/_/g, " ")}, k = {co.k}, chosen
          for the highest interaction contrast among stable fits. "Relative to expected" removes each student group's overall ability and each
          skill's overall difficulty, so a low value means a group struggles with that skill group more than expected (percentage points).</p>
      </Explain>
    </Card>
  );
}

function Fairness({ rows }: { rows: Fair[] }) {
  const dark = useDark();
  const ink = chartInk(dark);
  const attrs = [...new Set(rows.map((r) => r.attribute))];
  const [attr, setAttr] = useState(attrs[0]);
  const data = rows.filter((r) => r.attribute === attr);
  const pal = dark ? SERIES_DARK : SERIES_LIGHT;
  return (
    <Card title="Fairness check (best week-4 model)">
      <Segmented value={attr} onChange={setAttr} options={attrs.map((a) => ({ value: a, label: a.replace("_", " ") }))} />
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 12, right: 12, bottom: 4, left: 0 }} barGap={2}>
          <CartesianGrid stroke={ink.grid} vertical={false} />
          <XAxis dataKey="group" stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 12 }} />
          <YAxis domain={[0, 1]} stroke={ink.axis} tick={{ fill: ink.text2, fontSize: 11 }} width={36} />
          <Tooltip {...tooltipStyle(dark)} formatter={(v: number) => fmt.pct(v, 1)} />
          <Legend formatter={(v) => <span style={{ color: ink.text2, fontSize: 12 }}>{v === "recall" ? "Recall" : "False-positive rate"}</span>} />
          <Bar dataKey="recall" fill={pal[0]} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="fpr" fill={pal[1]} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <p className="text-xs text-[#666] dark:text-[#9c9c9c]">{data.map((d) => `${d.group}: n=${fmt.int(d.n)}, base rate ${fmt.pct(d.base_rate)}`).join(" · ")}</p>
      <Explain>
        <p>Equal recall means struggling students are caught equally often in every group; a higher false-positive rate means more false alarms for that group.</p>
      </Explain>
    </Card>
  );
}
