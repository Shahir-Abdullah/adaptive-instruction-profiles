import { useEffect, useMemo, useState } from "react";
import { Button, Card, Explain, Loading, PageTitle, Segmented, Select, Slider, Swatch } from "../components/ui";
import { profileColor, useDark } from "../lib/colors";
import { fmt, useJson } from "../lib/data";
import { predict, randomStudent, sheetFor } from "../lib/model";
import { recommend } from "../lib/recommend";
import type { Assignment, DemoInputs, Model, Recommendation, Trend } from "../lib/types";

interface ClassRow {
  module: string;
  presentation: string;
  n: number;
  memberships: Record<string, number>;
  mean_risk: number;
  share_high_risk: number;
  signals: Record<string, number>;
}

const TYPE_OPTIONS = [
  { value: "TMA" as const, label: "Tutor-marked assignment" },
  { value: "CMA" as const, label: "Computer-marked quiz" },
  { value: "Exam" as const, label: "Exam" },
];

export default function Demo() {
  const { data: model, error } = useJson<Model>("model/model.json");
  const { data: classData } = useJson<Record<string, ClassRow[]>>("data/class_mode.json");
  if (!model) return <Loading error={error} />;
  return <DemoInner model={model} classData={classData} />;
}

function DemoInner({ model, classData }: { model: Model; classData: Record<string, ClassRow[]> | null }) {
  const dark = useDark();
  const [week, setWeek] = useState(4);
  const wk = model.weeks[String(week)];
  const [preset, setPreset] = useState<string>(wk.presets[0].name);
  const [inputs, setInputs] = useState<Omit<DemoInputs, "week">>(wk.presets[0].inputs);
  const [assignment, setAssignment] = useState<Required<Assignment>>({ type: "TMA", difficulty: "hard", due_days: 3 });
  const [skillId, setSkillId] = useState<number>(0);
  const [classMode, setClassMode] = useState(false);
  const [classKey, setClassKey] = useState<string>("");

  // Profiles differ per cutoff week: reload the matching preset when the week changes.
  useEffect(() => {
    const p = wk.presets.find((x) => x.name === preset) ?? wk.presets[0];
    setPreset(p.name);
    setInputs(p.inputs);
  }, [week]);

  const pickPreset = (name: string) => {
    if (name === "Random") {
      const i = Math.floor(Math.random() * wk.distributions.length);
      setInputs(randomStudent(wk, i));
      setPreset(`Random (${wk.distributions[i].name})`);
    } else {
      setPreset(name);
      setInputs(wk.presets.find((p) => p.name === name)!.inputs);
    }
  };
  const set = <K extends keyof typeof inputs>(k: K, v: (typeof inputs)[K]) => setInputs((s) => ({ ...s, [k]: v }));

  const full: DemoInputs = { ...inputs, week };
  const pred = useMemo(() => predict(full, wk), [JSON.stringify(full), wk]);

  const classes = classData?.[String(week)] ?? [];
  const cls = classes.find((c) => `${c.module} ${c.presentation}` === classKey) ?? classes[0];

  const sheet: Recommendation[] = useMemo(() => {
    if (classMode && cls) {
      const sg = model.skill_groups[skillId];
      return recommend(model, cls.memberships, cls.mean_risk, cls.signals, assignment,
        { name: sg.name, accuracy: sg.accuracy, overall_accuracy: model.overall_accuracy });
    }
    return sheetFor(model, pred, assignment, skillId);
  }, [classMode, cls, model, pred, assignment, skillId]);

  const memberships = classMode && cls ? cls.memberships : pred.memberships;
  const risk = classMode && cls ? cls.mean_risk : pred.risk;
  const r = wk.slider_ranges;

  const sheetText = sheet.map((c, i) => `${i + 1}. ${c.title}\n   ${c.reason}`).join("\n");

  return (
    <div>
      <PageTitle title="Instruction recommender">
        Pick a student type (or a whole class), adjust the student and the assignment, and the profile, risk and
        instruction sheet update instantly. Everything is computed in your browser from small exported model files.
      </PageTitle>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        {/* ---------------- Inputs ---------------- */}
        <div className="space-y-5 print:hidden">
          <Card>
            <Segmented label="Mode" value={classMode ? "class" : "student"} onChange={(v) => setClassMode(v === "class")}
              options={[{ value: "student", label: "One student" }, { value: "class", label: "Whole class" }]} />
          </Card>

          {!classMode ? (
            <>
              <Card title="1 · Student type">
                <div className="flex flex-wrap gap-2">
                  {wk.presets.map((p) => (
                    <Button key={p.name} active={preset === p.name} onClick={() => pickPreset(p.name)}>
                      <span className="inline-flex items-center gap-1.5"><Swatch color={profileColor(p.name, dark)} />{p.name}</span>
                    </Button>
                  ))}
                  <Button active={preset.startsWith("Random")} onClick={() => pickPreset("Random")}>🎲 Random</Button>
                </div>
                {preset.startsWith("Random") && (
                  <p className="mt-2 text-xs text-[#666] dark:text-[#9c9c9c]">Synthetic student sampled from one profile's feature distribution; no real student is shown.</p>
                )}
              </Card>

              <Card title="2 · Adjust the student">
                <div className="space-y-3">
                  <Slider label="Mean score so far" value={inputs.mean_score} min={r.mean_score[0]} max={r.mean_score[1]} step={r.mean_score[2]} onChange={(v) => { set("mean_score", v); setPreset("custom"); }} />
                  <Slider label="Assessments submitted" value={inputs.n_submitted} min={r.n_submitted[0]} max={r.n_submitted[1]} step={1} onChange={(v) => { set("n_submitted", v); setPreset("custom"); }} />
                  <Slider label="Average days late" value={inputs.mean_days_late} min={r.mean_days_late[0]} max={r.mean_days_late[1]} step={r.mean_days_late[2]} onChange={(v) => { set("mean_days_late", v); setPreset("custom"); }} />
                  <Slider label="Weekly clicks" value={inputs.weekly_clicks} min={r.weekly_clicks[0]} max={r.weekly_clicks[1]} step={r.weekly_clicks[2]} onChange={(v) => { set("weekly_clicks", v); setPreset("custom"); }} />
                  <Slider label="Active days per week" value={inputs.active_days_week} min={0} max={7} step={0.5} onChange={(v) => { set("active_days_week", v); setPreset("custom"); }} />
                  <Select label="Click trend" value={inputs.trend} onChange={(v: Trend) => { set("trend", v); setPreset("custom"); }}
                    options={[{ value: "falling", label: "Falling" }, { value: "flat", label: "Flat" }, { value: "rising", label: "Rising" }]} />
                  <Select label="Cutoff week" value={week} onChange={setWeek} options={[2, 4, 6].map((w) => ({ value: w, label: `Week ${w}` }))} />
                </div>
              </Card>
            </>
          ) : (
            <Card title="Class">
              <div className="space-y-3">
                <Select label="Module (2014 presentations)" value={cls ? `${cls.module} ${cls.presentation}` : ""} onChange={setClassKey}
                  options={classes.map((c) => ({ value: `${c.module} ${c.presentation}`, label: `${c.module} ${c.presentation} · ${c.n} students` }))} />
                <Select label="Cutoff week" value={week} onChange={setWeek} options={[2, 4, 6].map((w) => ({ value: w, label: `Week ${w}` }))} />
                {cls && <p className="text-xs text-[#666] dark:text-[#9c9c9c]">Average membership and risk over {cls.n} students; {fmt.pct(cls.share_high_risk)} have predicted risk above 50%. Only these aggregates are published.</p>}
              </div>
            </Card>
          )}

          <Card title="3 · Assignment">
            <div className="space-y-3">
              <Select label="Type" value={assignment.type} onChange={(v) => setAssignment((a) => ({ ...a, type: v }))} options={TYPE_OPTIONS} />
              <Select label="Skill group" value={skillId} onChange={setSkillId}
                options={model.skill_groups.map((g) => ({ value: g.id, label: `${g.name} (${fmt.pct(g.accuracy)})` }))} />
              <Segmented label="Difficulty" value={assignment.difficulty} onChange={(v) => setAssignment((a) => ({ ...a, difficulty: v }))}
                options={[{ value: "easy", label: "Easy" }, { value: "medium", label: "Medium" }, { value: "hard", label: "Hard" }]} />
              <Slider label="Days until due" value={assignment.due_days} min={0} max={21} step={1} onChange={(v) => setAssignment((a) => ({ ...a, due_days: v }))} />
            </div>
          </Card>
        </div>

        {/* ---------------- Outputs ---------------- */}
        <div className="space-y-5">
          {!classMode && pred.outlier && (
            <div className="rounded-xl border border-[#dc3c3d]/40 bg-[#dc3c3d]/10 p-3 text-sm" role="alert">
              <strong>⚠ Needs individual attention.</strong> This student is far from every profile
              (distance {pred.nearest.toFixed(2)} &gt; {wk.outlier.distance_threshold.toFixed(2)}), so a group instruction may not fit.
            </div>
          )}

          <Card title={classMode ? "Profile mix of the class" : "Profile memberships"}>
            <div className="space-y-2">
              {Object.entries(memberships).sort((a, b) => b[1] - a[1]).map(([name, u]) => (
                <div key={name} className="grid grid-cols-[minmax(0,11rem)_1fr_3rem] items-center gap-3 text-sm">
                  <span className="truncate">{name}</span>
                  <div className="h-3 rounded bg-black/5 dark:bg-white/10">
                    <div className="h-3 rounded" style={{ width: `${u * 100}%`, background: profileColor(name, dark) }} />
                  </div>
                  <span className="text-right tabular-nums">{fmt.pct(u)}</span>
                </div>
              ))}
            </div>
            <Explain>
              <p>Inputs are log-transformed (clicks) and standardised with the training-year means and standard deviations. Hidden features
                (e.g. forum clicks, days since last login) are filled from the visible ones with a linear map fitted on training students
                (R² = {wk.hidden_map.r2.toFixed(2)}).</p>
              <p>Fuzzy C-means membership in profile <i>j</i>: u<sub>j</sub> = 1 / Σ<sub>k</sub> (d<sub>j</sub>/d<sub>k</sub>)<sup>2/(m−1)</sup>, with m = {wk.fcm.m} and d the distance to each profile centre.
                A student between two profiles gets a blend of both groups' instructions.</p>
            </Explain>
          </Card>

          <Card title={classMode ? "Average risk of fail or withdraw" : "Risk of fail or withdraw"}>
            <div className="flex items-center gap-4">
              <div className="text-4xl font-semibold tabular-nums">{fmt.pct(risk)}</div>
              <div className="h-3 flex-1 rounded bg-black/5 dark:bg-white/10" role="meter" aria-valuenow={Math.round(risk * 100)} aria-valuemin={0} aria-valuemax={100}>
                <div className="h-3 rounded" style={{ width: `${risk * 100}%`, background: risk >= 0.5 ? "#f2a600" : "#257de0" }} />
              </div>
            </div>
            {!classMode && pred.reasons.length > 0 && (
              <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">Why: {pred.reasons.join(" · ")}</p>
            )}
            <Explain>
              <p>risk = sigmoid(w · x + b), a logistic regression trained on 2013 OULAD presentations with feature set C:
                standardised behaviour features, background features (held at the training median here) and the FCM memberships.
                The reasons are the three largest positive terms w<sub>i</sub>x<sub>i</sub>.</p>
            </Explain>
          </Card>

          <Card title="Adjusted instruction sheet" className="print-sheet"
            actions={<>
              <Button small onClick={() => navigator.clipboard?.writeText(sheetText)}>Copy</Button>
              <Button small onClick={() => window.print()}>Print</Button>
            </>}>
            <ol className="divide-y divide-black/5 dark:divide-white/5">
              {sheet.map((c, i) => (
                <li key={c.id} className="py-2.5">
                  <div className="font-medium">{i + 1}. {c.title}</div>
                  <div className="text-sm text-[#555] dark:text-[#aaa]">{c.reason}</div>
                  <div className="mt-0.5 text-xs text-[#888]">{c.principle} · score {c.score.toFixed(2)}</div>
                </li>
              ))}
            </ol>
            <Explain>
              <p>score(card) = Σ<sub>p</sub> u<sub>p</sub> · relevance[card, p] + risk bonus + weak-skill bonus + assignment bonuses + signal bonuses.</p>
              <p>The relevance table (0–3 per card and profile) and every bonus live in plain files a teacher can edit
                (<code>instructions/relevance.csv</code>, <code>instructions/rules.yaml</code>). The top five cards form the sheet; the largest
                terms become each card's reason. This is a transparent rule, not a trained model: it recommends, it does not prove the instructions improve learning.</p>
            </Explain>
          </Card>
        </div>
      </div>
    </div>
  );
}
