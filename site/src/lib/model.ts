// Full browser pipeline: demo inputs -> features -> FCM memberships -> risk -> instruction sheet.
// Mirrors sliders_to_raw / predict_from_z in scripts/export_for_web.py.
import { memberships, nearestDistance } from "./fcm";
import { recommend, type SkillInput } from "./recommend";
import { predictRisk } from "./riskModel";
import { zscore } from "./scaler";
import type { Assignment, DemoInputs, Model, Recommendation, WeekModel } from "./types";

export function inputsToZ(inp: DemoInputs, wk: WeekModel): number[] {
  const vis: Record<string, number> = {
    mean_score: inp.mean_score,
    n_submitted: inp.n_submitted,
    mean_days_late: inp.mean_days_late,
    total_clicks: inp.weekly_clicks * inp.week,
    active_days: inp.active_days_week * inp.week,
    click_slope: wk.trend_values[inp.trend],
  };
  const { visible, hidden, coef, intercept } = wk.hidden_map;
  const zvis = visible.map((f) => zscore(vis[f], f, wk.pre));
  const zhid = hidden.map((_, i) => intercept[i] + coef[i].reduce((s, c, j) => s + c * zvis[j], 0));
  const z = new Array(wk.pre.columns.length).fill(0);
  visible.forEach((f, i) => (z[wk.pre.columns.indexOf(f)] = zvis[i]));
  hidden.forEach((f, i) => (z[wk.pre.columns.indexOf(f)] = zhid[i]));
  return z;
}

const LABELS: Record<string, string> = {
  mean_score: "mean score",
  n_submitted: "assessments submitted",
  n_failed: "failed assessments",
  mean_days_late: "late submissions",
  total_clicks: "total clicks",
  active_days: "active days",
  clicks_quiz: "quiz activity",
  clicks_forum: "forum activity",
  clicks_content: "content views",
  clicks_resource: "resource views",
  days_since_last: "days since last login",
  click_slope: "click trend",
  score_slope: "score trend",
  click_half_change: "recent activity change",
  num_of_prev_attempts: "previous attempts",
  studied_credits: "studied credits",
  highest_education: "prior education",
};

export function describeContribution(feature: string, x: number, names: string[]): string {
  const m = feature.match(/^fcm_u(\d+)$/);
  if (m) return `${x >= 0.5 ? "mostly" : "partly"} ${names[Number(m[1])]}`;
  const label = LABELS[feature] ?? feature.replace(/_/g, " ");
  if (feature === "mean_days_late" && x > 0) return "late submissions";
  if (feature === "days_since_last" && x > 0) return "long gap since last login";
  if (feature === "click_slope" || feature === "click_half_change") return x < 0 ? "falling clicks" : "rising clicks";
  return `${x < 0 ? "low" : "high"} ${label}`;
}

export interface Prediction {
  z: number[];
  memberships: Record<string, number>;
  u: number[];
  risk: number;
  reasons: string[];
  nearest: number;
  outlier: boolean;
  signals: Record<string, number>;
}

export function predict(inp: DemoInputs, wk: WeekModel): Prediction {
  const z = inputsToZ(inp, wk);
  const u = memberships(z, wk.fcm.centers, wk.fcm.m);
  const { risk, contributions } = predictRisk(z, u, wk);
  const nearest = nearestDistance(z, wk.fcm.centers);
  const outlier = nearest > wk.outlier.distance_threshold;
  const reasons = contributions
    // Only explain with what the visitor can see: the slider inputs and the profile memberships.
    .filter((c) => c.value > 0 && (wk.hidden_map.visible.includes(c.feature) || c.feature.startsWith("fcm_u")))
    .sort((a, b) => b.value - a.value)
    .slice(0, 3)
    .map((c) => describeContribution(c.feature, c.x, wk.profile_names));
  const mem: Record<string, number> = {};
  wk.profile_names.forEach((n, i) => (mem[n] = u[i]));
  return {
    z, u, risk, reasons, nearest, outlier, memberships: mem,
    signals: {
      mean_score: inp.mean_score,
      mean_days_late: inp.mean_days_late,
      click_slope: wk.trend_values[inp.trend],
      active_days_week: inp.active_days_week,
      outlier: outlier ? 1 : 0,
    },
  };
}

export function sheetFor(model: Model, pred: Prediction, assignment: Assignment, skillId: number | null): Recommendation[] {
  const sg = skillId === null ? undefined : model.skill_groups[skillId];
  const skill: SkillInput | undefined = sg
    ? { name: sg.name, accuracy: sg.accuracy, overall_accuracy: model.overall_accuracy }
    : undefined;
  return recommend(model, pred.memberships, pred.risk, pred.signals, assignment, skill);
}

// Synthetic "random student": sampled from a profile's feature distribution (no real row is shown).
export function randomStudent(wk: WeekModel, profileIndex: number, rand: () => number = Math.random): Omit<DemoInputs, "week"> {
  const d = wk.distributions[profileIndex];
  const gauss = () => {
    const u = Math.max(rand(), 1e-9);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const r = wk.slider_ranges;
  const draw = (k: string) => {
    const [lo, hi, step] = r[k];
    const v = d.mean[k] + d.sd[k] * gauss();
    return Math.min(hi, Math.max(lo, Math.round(v / step) * step));
  };
  const t = rand();
  const s = d.trend_share;
  const trend = t < (s.falling ?? 0) ? "falling" : t < (s.falling ?? 0) + (s.flat ?? 0) ? "flat" : "rising";
  return {
    mean_score: draw("mean_score"),
    n_submitted: draw("n_submitted"),
    mean_days_late: draw("mean_days_late"),
    weekly_clicks: draw("weekly_clicks"),
    active_days_week: draw("active_days_week"),
    trend,
  };
}
