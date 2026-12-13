// Layer 3 scoring rule — must match src/aip/recommend.py.
//   score(card) = sum_p u_p * relevance[card,p] + risk + weak-skill + assignment + signal bonuses
import type { Assignment, Model, Recommendation, Rules } from "./types";

const TYPE_LABEL: Record<string, string> = {
  TMA: "tutor-marked assignment",
  CMA: "computer-marked quiz",
  Exam: "exam coming up",
};

const pct = (x: number) => `${Math.round(x * 100)}%`;

function signalText(name: string, v: number): string {
  switch (name) {
    case "late": return `${v.toFixed(1)} days late on average`;
    case "falling": return "activity falling over recent weeks";
    case "low_activity": return `only ${v.toFixed(1)} active days a week`;
    case "low_score": return `mean score ${Math.round(v)} so far`;
    case "outlier": return "fits no profile well";
    default: return name;
  }
}

function passes(v: number, op: string, t: number): boolean {
  return op === ">=" ? v >= t : op === "<=" ? v <= t : op === "<" ? v < t : v > t;
}

export interface SkillInput {
  name: string;
  accuracy: number;
  overall_accuracy: number;
}

export function recommend(
  model: Pick<Model, "cards" | "relevance" | "rules">,
  memberships: Record<string, number>,
  risk: number,
  signals: Record<string, number> = {},
  assignment: Assignment = {},
  skill?: SkillInput,
  topK?: number,
): Recommendation[] {
  const rules: Rules = model.rules;
  const k = topK ?? rules.top_k ?? 5;
  const tagBonus: Record<string, [number, string][]> = {};
  const add = (tag: string, value: number, reason: string) => {
    if (value > 0) (tagBonus[tag] ??= []).push([value, reason]);
  };

  const r = rules.risk;
  if (risk > r.threshold) {
    const scale = (risk - r.threshold) / (1 - r.threshold);
    for (const t of r.tags) add(t, r.bonus * scale, `predicted risk is ${pct(risk)}`);
  }

  if (skill) {
    const err = 1 - skill.accuracy;
    const overallErr = Math.max(1 - skill.overall_accuracy, 1e-6);
    const weakness = Math.min(Math.max(err / overallErr, 0), 2) / 2;
    for (const t of rules.weak_skill.tags)
      add(t, rules.weak_skill.bonus * weakness, `${skill.name} has ${pct(skill.accuracy)} first-try accuracy`);
  }

  const a = rules.assignment;
  if (assignment.difficulty)
    for (const [t, v] of Object.entries(a.difficulty[assignment.difficulty] ?? {})) add(t, v, `${assignment.difficulty} assignment`);
  if (assignment.type)
    for (const [t, v] of Object.entries(a.type[assignment.type] ?? {})) add(t, v, TYPE_LABEL[assignment.type] ?? assignment.type);
  const due = assignment.due_days;
  if (due !== undefined && due <= a.due_soon.days)
    for (const [t, v] of Object.entries(a.due_soon.tags)) add(t, v, `deadline in ${due} day${due !== 1 ? "s" : ""}`);

  for (const [name, s] of Object.entries(rules.signals)) {
    const v = signals[s.feature];
    if (v !== undefined && v !== null && passes(v, s.op, s.value))
      for (const [t, w] of Object.entries(s.tags)) add(t, w, signalText(name, v));
  }

  const w = rules.profile_weight ?? 1;
  const profiles = Object.keys(memberships);
  const out = model.cards.map((card, order) => {
    const parts: [number, string][] = [];
    const rel = model.relevance[card.id];
    let profTotal = 0;
    let best = -Infinity;
    let bestName = "";
    for (const p of profiles) {
      const v = (memberships[p] ?? 0) * (rel[p] ?? 0) * w;
      profTotal += v;
      if (v > best) { best = v; bestName = p; }
    }
    if (profTotal > 0) parts.push([profTotal, `${pct(memberships[bestName])} ${bestName}`]);
    for (const t of card.needs) parts.push(...(tagBonus[t] ?? []));
    const score = parts.reduce((s, [v]) => s + v, 0);
    const reasons: string[] = [];
    for (const [, txt] of [...parts].sort((x, y) => y[0] - x[0])) if (!reasons.includes(txt)) reasons.push(txt);
    return {
      id: card.id,
      title: card.title.replace("{skill_group}", skill ? skill.name : "this skill"),
      detail: card.detail,
      principle: card.principle,
      score: Math.round(score * 1e6) / 1e6,
      reason: reasons.slice(0, 2).join("; "),
      order,
    };
  });
  out.sort((x, y) => y.score - x.score || x.order - y.order);
  return out.slice(0, k).map(({ order: _order, ...rest }) => rest);
}
