import { Link } from "react-router-dom";
import { ByWeekChart, type SummaryRow } from "../components/charts";
import { REPO_URL } from "../components/Layout";
import { Card, Loading, Stat } from "../components/ui";
import { fmt, useJson } from "../lib/data";

interface EW { oulad: SummaryRow[]; best_model: { feature_set: string; model: string } }

export default function Home() {
  const { data, error } = useJson<EW>("data/early_warning.json");
  const base = import.meta.env.BASE_URL;
  const w4 = data?.oulad.filter((r) => r.cutoff_week === 4) ?? [];
  const get = (s: string, m = "logreg") => w4.find((r) => r.feature_set === s && r.model === m);
  const a = get("A"), c = get("C");
  return (
    <div className="space-y-8">
      <section className="py-4">
        <p className="text-sm font-medium uppercase tracking-wide text-accent dark:text-accent-dark">CSE 6023 · Machine Learning project</p>
        <h1 className="mt-2 max-w-3xl text-3xl font-bold leading-tight sm:text-4xl">
          Find out early which kinds of students are in the room, who is at risk, and how to adjust the instruction sheet for each.
        </h1>
        <p className="mt-4 max-w-3xl text-[#555] dark:text-[#aaa]">
          A two-layer ML system clusters students by performance, engagement and progress (fuzzy profiles), predicts who is at risk of
          failing or withdrawing, and a transparent rule turns both into a ranked set of instructions.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to="/demo" className="rounded-full bg-accent px-5 py-2 font-medium text-white hover:opacity-90">Try the demo</Link>
          <Link to="/analytics" className="rounded-full border border-black/15 px-5 py-2 hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10">Analytics</Link>
          <a href={`${base}report.pdf`} className="rounded-full border border-black/15 px-5 py-2 hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10">Report (PDF)</a>
          <a href={REPO_URL} className="rounded-full border border-black/15 px-5 py-2 hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10">GitHub</a>
        </div>
      </section>

      {!data ? <Loading error={error} /> : (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="AUC at week 4 (set A → C)" value={`${fmt.num(a?.auc_mean as number, 3)} → ${fmt.num(c?.auc_mean as number, 3)}`} sub="logistic regression, 2014 test year" />
            <Stat label="Recall for at-risk students" value={fmt.pct(c?.recall_mean as number)} sub="week 4, set C, logistic regression" />
            <Stat label="Students in the main dataset" value="32,593" sub="OULAD, 22 module presentations" />
          </div>
          <Card title="Main result: early-warning AUC by cutoff week">
            <ByWeekChart rows={data.oulad} model="logreg" metric="auc" />
            <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">
              Train on 2013 presentations, test on 2014. Mean ± SD over 5 seeds. <b>The four lines overlap:</b> adding profile
              features (B, C, D) does not improve on behaviour and background features alone (A), and fuzzy memberships do not beat
              hard labels. Profiles are still useful for describing students and choosing instructions. See <Link to="/results" className="text-accent underline dark:text-accent-dark">Results</Link> for confidence intervals and paired tests.
            </p>
          </Card>
        </>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        {[
          ["Layer 1 · Profiles", "Fuzzy C-means gives each student a membership in every profile (K-means as the hard baseline); Ward, HDBSCAN and a SOM give second opinions and a class map."],
          ["Layer 2 · Early warning", "Logistic regression, random forest and LightGBM predict fail-or-withdraw from week 2, 4 or 6 data, with and without the profile features."],
          ["Layer 3 · Instructions", "A transparent, editable scoring rule blends the instructions of each profile by membership and adds bonuses for risk, weak skills and the assignment."],
        ].map(([t, d]) => (
          <Card key={t} title={t}><p className="text-sm text-[#555] dark:text-[#aaa]">{d}</p></Card>
        ))}
      </div>
    </div>
  );
}
