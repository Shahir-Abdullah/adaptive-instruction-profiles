import { useState } from "react";
import { type SummaryRow } from "../components/charts";
import { Card, Loading, PageTitle, Segmented, Table } from "../components/ui";
import { fmt, useJson } from "../lib/data";

interface Paired { cutoff_week: number; model: string; base: string; compare: string; d_f1: number; d_f1_lo: number; d_f1_hi: number; d_auc: number; d_auc_lo: number; d_auc_hi: number; p_f1: number; p_auc: number }
interface EW { oulad: SummaryRow[]; oulad_paired: Paired[]; uci: SummaryRow[]; uci_paired: Paired[]; best_model: { feature_set: string; model: string; threshold: number; confusion_matrix: number[][] }; uci_profiles: { c: number; names: string[] } }
interface Selection { choice: { c: number; m: number; per_week_choice: Record<string, number>; ward_and_hdbscan: Record<string, { ward_gap_k: number; hdbscan: { n_clusters: number; noise_share: number } }> }; stability: { cutoff_week: number; fcm_ari_mean: number; fcm_ari_std: number; kmeans_ari_mean: number; kmeans_ari_std: number }[]; table: Record<string, number>[] }
interface Fair { attribute: string; group: string; n: number; base_rate: number; recall: number; fpr: number }
interface Co { method: string; k: number; comparison: Record<string, number | string>[] }
interface Sanity { distinct_top5_sets: number; mean_pairwise_jaccard: number; deterministic: boolean; high_risk_cards_move_up_when_risk_rises: boolean; top5_by_pure_profile: Record<string, string[]> }

const MODEL_LABEL: Record<string, string> = { logreg: "Log. regression", random_forest: "Random forest", lightgbm: "LightGBM" };
const ci = (m: number, lo: number, hi: number, d = 3) => `${fmt.num(m, d)} [${fmt.num(lo, d)}, ${fmt.num(hi, d)}]`;
const ms = (m: number, s: number) => `${fmt.num(m, 3)} ± ${fmt.num(s, 3)}`;

export default function Results() {
  const ew = useJson<EW>("data/early_warning.json");
  const sel = useJson<Selection>("data/selection.json");
  const fair = useJson<Fair[]>("data/fairness.json");
  const co = useJson<Co>("data/cocluster.json");
  const san = useJson<Sanity>("data/sanity.json");
  const [dataset, setDataset] = useState<"oulad" | "uci">("oulad");
  if (!ew.data) return <Loading error={ew.error} />;
  const rows = ew.data[dataset];
  const paired = dataset === "oulad" ? ew.data.oulad_paired : ew.data.uci_paired;
  return (
    <div className="space-y-6">
      <PageTitle title="Results">
        All numbers come from <code>experiments/run_all.py</code>. F1, recall and AUC are for the at-risk class on held-out data.
        Mean ± SD over 5 seeds, with a 95% bootstrap confidence interval for seed 0.
      </PageTitle>

      <Card title="E3 / E4 · Feature sets A–D (H2, H3)">
        <Segmented value={dataset} onChange={setDataset} options={[{ value: "oulad", label: "OULAD (train 2013 → test 2014)" }, { value: "uci", label: "UCI (5-fold CV)" }]} />
        <div className="mt-3">
          <Table
            head={["Week", "Model", "Set", "F1 (mean ± SD)", "F1 95% CI", "Recall", "AUC (mean ± SD)", "AUC 95% CI"]}
            rows={rows.map((r) => [
              dataset === "oulad" ? r.cutoff_week : "P1", MODEL_LABEL[r.model], r.feature_set,
              ms(r.f1_mean as number, r.f1_sd as number), `[${fmt.num(r.f1_lo as number, 3)}, ${fmt.num(r.f1_hi as number, 3)}]`,
              fmt.num(r.recall_mean as number, 3), ms(r.auc_mean as number, r.auc_sd as number),
              `[${fmt.num(r.auc_lo as number, 3)}, ${fmt.num(r.auc_hi as number, 3)}]`,
            ])}
          />
        </div>
      </Card>

      <Card title="Paired bootstrap: does adding profiles help?">
        <p className="mb-2 text-sm text-[#555] dark:text-[#aaa]">Difference (compare − base) on the same 1,000 bootstrap resamples of the test set. A CI that excludes 0 is a reliable difference. B−A and C−A test H2; C−B tests H3 (soft vs hard profiles).</p>
        <Table
          head={["Week", "Model", "Comparison", "ΔF1 [95% CI]", "ΔAUC [95% CI]"]}
          rows={paired.map((p) => [
            dataset === "oulad" ? p.cutoff_week : "P1", MODEL_LABEL[p.model], `${p.compare} − ${p.base}`,
            <span className={p.d_f1_lo > 0 ? "font-semibold text-[#006c10] dark:text-[#53c556]" : p.d_f1_hi < 0 ? "font-semibold text-[#dc3c3d]" : ""}>{ci(p.d_f1, p.d_f1_lo, p.d_f1_hi)}</span>,
            <span className={p.d_auc_lo > 0 ? "font-semibold text-[#006c10] dark:text-[#53c556]" : p.d_auc_hi < 0 ? "font-semibold text-[#dc3c3d]" : ""}>{ci(p.d_auc, p.d_auc_lo, p.d_auc_hi)}</span>,
          ])}
        />
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        {sel.data ? (
          <Card title="E1 / E2 · Number and stability of profiles (H1)">
            <p className="text-sm">Chosen: <b>c = {sel.data.choice.c}</b> profiles with m = {sel.data.choice.m} (choice per week: {Object.entries(sel.data.choice.per_week_choice).map(([w, c]) => `week ${w}: ${c}`).join(", ")}).</p>
            <p className="mt-1 text-sm text-[#555] dark:text-[#aaa]">Ward gap suggests {Object.values(sel.data.choice.ward_and_hdbscan).map((v) => v.ward_gap_k).join(" / ")} (weeks 2/4/6); HDBSCAN finds {Object.values(sel.data.choice.ward_and_hdbscan).map((v) => v.hdbscan.n_clusters).join(" / ")} dense groups with {Object.values(sel.data.choice.ward_and_hdbscan).map((v) => fmt.pct(v.hdbscan.noise_share)).join(" / ")} noise.</p>
            <div className="mt-3">
              <Table head={["Week", "FCM ARI", "K-means ARI"]} caption="Adjusted Rand index between the full-data fit and 20 bootstrap refits"
                rows={sel.data.stability.map((s) => [s.cutoff_week, ms(s.fcm_ari_mean, s.fcm_ari_std), ms(s.kmeans_ari_mean, s.kmeans_ari_std)])} />
            </div>
          </Card>
        ) : <Loading error={sel.error} />}

        {co.data ? (
          <Card title="E5 · Co-clustering on ASSISTments (H4)">
            <p className="mb-2 text-sm">Chosen: <b>{co.data.method.replace(/_/g, " ")}</b>, k = {co.data.k}.</p>
            <Table head={["Method", "k", "Contrast", "Interaction", "Skill ARI", "Empty"]}
              rows={co.data.comparison.map((r) => [String(r.method).replace(/_/g, " "), r.k, fmt.num(r.contrast as number, 3), fmt.num(r.interaction_contrast as number, 3), ms(r.skill_ari_mean as number, r.skill_ari_sd as number), r.empty_skill_groups])} />
          </Card>
        ) : <Loading error={co.error} />}

        {fair.data ? (
          <Card title={`E6 · Fairness (week 4, set ${ew.data.best_model.feature_set}, ${MODEL_LABEL[ew.data.best_model.model]})`}>
            <Table head={["Attribute", "Group", "n", "Base rate", "Recall", "FPR"]}
              rows={fair.data.map((f) => [f.attribute, f.group, fmt.int(f.n), fmt.pct(f.base_rate), fmt.pct(f.recall, 1), fmt.pct(f.fpr, 1)])} />
          </Card>
        ) : <Loading error={fair.error} />}

        {san.data ? (
          <Card title="E7 · Recommendation sanity checks">
            <ul className="list-disc space-y-1 pl-5 text-sm">
              <li>Distinct top-5 sheets across pure profiles: <b>{san.data.distinct_top5_sets}</b> of {Object.keys(san.data.top5_by_pure_profile).length}.</li>
              <li>Mean pairwise Jaccard overlap between profile sheets: <b>{fmt.num(san.data.mean_pairwise_jaccard, 2)}</b>.</li>
              <li>Same input always gives the same output: <b>{san.data.deterministic ? "yes" : "no"}</b>.</li>
              <li>Outreach cards move up when risk rises: <b>{san.data.high_risk_cards_move_up_when_risk_rises ? "yes" : "no"}</b>.</li>
            </ul>
          </Card>
        ) : <Loading error={san.error} />}
      </div>

      <Card title="Limitations">
        <ul className="list-disc space-y-1 pl-5 text-sm">
          <li>The system <i>recommends</i> instruction changes; it does not show that they improve learning. That needs a classroom trial.</li>
          <li>The three datasets cover different students, so profiles (OULAD) and skill gaps (ASSISTments) are not linked per real student; the demo combines them as a what-if.</li>
          <li>The relevance table and bonuses are expert-written rules grounded in teaching research, not learned from outcomes.</li>
          <li>OULAD is one UK distance-learning university; results may not transfer to other settings.</li>
          <li>In the browser, background features are held at the training median and hidden features are estimated from the visible sliders.</li>
        </ul>
      </Card>
    </div>
  );
}
