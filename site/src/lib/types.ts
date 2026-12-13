// Shapes of the JSON files written by scripts/export_for_web.py.

export type Trend = "falling" | "flat" | "rising";

export interface DemoInputs {
  mean_score: number;
  n_submitted: number;
  mean_days_late: number;
  weekly_clicks: number;
  active_days_week: number;
  trend: Trend;
  week: number;
}

export interface Preproc {
  columns: string[];
  log_columns: string[];
  median: number[];
  mean: number[];
  scale: number[];
}

export interface WeekModel {
  week: number;
  n_train: number;
  pre: Preproc;
  background: { columns: string[]; default_raw: number[]; default_z: number[] };
  fcm: { m: number; centers: number[][] };
  profile_names: string[];
  outlier: { distance_threshold: number; percentile: number; agreement_with_dbscan_test: number; dbscan_eps: number; dbscan_min_pts: number };
  logreg: { feature_names: string[]; coef: number[]; intercept: number };
  hidden_map: { visible: string[]; hidden: string[]; coef: number[][]; intercept: number[]; r2: number };
  trend_values: Record<Trend, number>;
  slider_ranges: Record<string, [number, number, number]>;
  presets: { name: string; inputs: Omit<DemoInputs, "week"> }[];
  distributions: { name: string; mean: Record<string, number>; sd: Record<string, number>; trend_share: Record<Trend, number> }[];
}

export interface Card {
  id: string;
  title: string;
  detail: string;
  principle: string;
  needs: string[];
}

export interface SignalRule {
  feature: string;
  op: ">=" | "<=" | "<" | ">";
  value: number;
  tags: Record<string, number>;
}

export interface Rules {
  profile_weight: number;
  top_k: number;
  risk: { threshold: number; bonus: number; tags: string[] };
  weak_skill: { bonus: number; tags: string[] };
  assignment: {
    difficulty: Record<string, Record<string, number> | null>;
    type: Record<string, Record<string, number> | null>;
    due_soon: { days: number; tags: Record<string, number> };
  };
  signals: Record<string, SignalRule>;
}

export interface SkillGroup {
  id: number;
  name: string;
  accuracy: number;
  skills: string[];
}

export interface Model {
  version: number;
  generated: string;
  n_profiles: number;
  profile_features: string[];
  weeks: Record<string, WeekModel>;
  cards: Card[];
  relevance: Record<string, Record<string, number>>;
  rules: Rules;
  skill_groups: SkillGroup[];
  overall_accuracy: number;
}

export interface Assignment {
  type?: "TMA" | "CMA" | "Exam";
  difficulty?: "easy" | "medium" | "hard";
  due_days?: number;
}

export interface Recommendation {
  id: string;
  title: string;
  detail: string;
  principle: string;
  score: number;
  reason: string;
}
