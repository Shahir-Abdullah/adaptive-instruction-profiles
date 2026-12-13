// Logistic regression on feature set C: [profile features z, background z, FCM memberships].
import type { WeekModel } from "./types";

export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export interface RiskResult {
  risk: number;
  contributions: { feature: string; x: number; value: number }[];
}

export function predictRisk(z: number[], u: number[], wk: WeekModel): RiskResult {
  const x = [...z, ...wk.background.default_z, ...u];
  const { coef, intercept, feature_names } = wk.logreg;
  let logit = intercept;
  const contributions = x.map((xi, i) => {
    logit += coef[i] * xi;
    return { feature: feature_names[i], x: xi, value: coef[i] * xi };
  });
  return { risk: sigmoid(logit), contributions };
}
