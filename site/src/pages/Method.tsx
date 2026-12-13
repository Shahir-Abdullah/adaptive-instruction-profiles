import { Card, PageTitle } from "../components/ui";

function Box({ title, sub, highlight = false }: { title: string; sub: string; highlight?: boolean }) {
  return (
    <div className={`rounded-lg border p-3 text-sm ${highlight ? "border-accent bg-accent/10 dark:border-accent-dark" : "border-black/15 bg-white dark:border-white/15 dark:bg-[#191919]"}`}>
      <div className="font-semibold">{title}</div>
      <div className="mt-0.5 text-xs text-[#555] dark:text-[#aaa]">{sub}</div>
    </div>
  );
}

const Arrow = ({ label }: { label?: string }) => (
  <div className="flex flex-col items-center py-1 text-xs text-[#888]" aria-hidden>
    <span>↓</span>{label && <span>{label}</span>}
  </div>
);

export default function Method() {
  return (
    <div className="space-y-6">
      <PageTitle title="Method">
        Two learning layers do the machine learning; the third layer is a rule a teacher can read and edit.
      </PageTitle>

      <Card title="System pipeline">
        <div className="grid gap-4 md:grid-cols-3">
          <div className="md:col-span-2">
            <div className="grid grid-cols-2 gap-3">
              <Box title="OULAD (main)" sub="32,593 students · weekly data" />
              <Box title="UCI Student Performance" sub="649 students · replication" />
            </div>
            <Arrow />
            <Box title="Stage 0 · Cutoff-week features" sub="performance, engagement, progress: only data before week 2, 4 or 6" />
            <Arrow />
            <Box title="Layer 1 · Student profiles (unsupervised)" sub="Fuzzy C-means (main) · K-means baseline · Ward dendrogram · DBSCAN/HDBSCAN outliers · SOM class map" />
            <Arrow label="profiles as features" />
            <Box title="Layer 2 · Early warning (supervised)" sub="features + profile memberships → risk of fail or withdraw · logistic regression · random forest · LightGBM" />
          </div>
          <div>
            <Box title="ASSISTments 2009–10" sub="skill-builder answers" />
            <Arrow />
            <Box title="Student × skill matrix" sub="first-try accuracy per skill" />
            <Arrow />
            <Box title="Co-clustering" sub="student groups × skill groups · weak skills per group" />
          </div>
        </div>
        <Arrow label="risk · memberships · skill groups" />
        <Box highlight title="Layer 3 · Instruction recommender (transparent scoring rule)" sub="score = memberships × relevance + risk bonus + weak-skill bonus + assignment bonus → top 5 instruction cards, each with a one-line reason" />
        <div className="mt-3 grid grid-cols-2 gap-3">
          <Box title="Adjusted instruction sheet" sub="per student, or for the whole class" />
          <Box title="This website" sub="demo + analytics, models as JSON in the browser" />
        </div>
        <p className="mt-3 text-xs text-[#666] dark:text-[#9c9c9c]">The three datasets contain different students. The demo combines them as a what-if: the visitor picks the skill group, so nothing claims a real link between a student's profile and their skill gaps.</p>
      </Card>

      <div className="grid gap-6 md:grid-cols-2">
        <Card title="Stage 0 · Features">
          <ul className="list-disc space-y-1 pl-5 text-sm">
            <li><b>Performance:</b> mean score so far, assessments submitted, number failed (score &lt; 40), mean days late.</li>
            <li><b>Engagement:</b> total clicks, active days, clicks on quiz / forum / content / resource pages, days since last activity.</li>
            <li><b>Progress:</b> slope of weekly (log) clicks, slope of scores, change from first to second half of the window.</li>
            <li><b>Background (Layer 2 only):</b> previous attempts, studied credits, highest education.</li>
          </ul>
          <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">Every feature uses only rows dated before the cutoff day (14, 28 or 42). Students who had already withdrawn before the cutoff are excluded. Clicks get log1p, then everything is standardised with training-year statistics.</p>
        </Card>
        <Card title="Layer 1 · Fuzzy C-means">
          <p className="text-sm">Minimise J = Σ<sub>i</sub>Σ<sub>j</sub> u<sub>ij</sub><sup>m</sup> ‖x<sub>i</sub> − v<sub>j</sub>‖² subject to Σ<sub>j</sub> u<sub>ij</sub> = 1, alternating:</p>
          <p className="my-2 rounded bg-black/[0.03] p-2 text-center font-mono text-sm dark:bg-white/[0.05]">
            v<sub>j</sub> = Σ<sub>i</sub> u<sub>ij</sub><sup>m</sup> x<sub>i</sub> / Σ<sub>i</sub> u<sub>ij</sub><sup>m</sup>
            &nbsp;&nbsp;·&nbsp;&nbsp;
            u<sub>ij</sub> = 1 / Σ<sub>k</sub> (d<sub>ij</sub>/d<sub>ik</sub>)<sup>2/(m−1)</sup>
          </p>
          <p className="text-sm text-[#555] dark:text-[#aaa]">Written from scratch in NumPy and repeated in TypeScript; shared test vectors check both give the same memberships. The number of profiles is chosen by silhouette, Davies–Bouldin, partition coefficient and Xie–Beni. With 14 features m = 2 makes memberships nearly uniform, so m = 1.5 is used (E1 compares 1.3, 1.5 and 2.0).</p>
        </Card>
        <Card title="Layer 1 · Second opinions">
          <ul className="list-disc space-y-1 pl-5 text-sm">
            <li><b>K-means</b> (k-means++, 10 restarts): hard labels, the baseline for H3.</li>
            <li><b>Ward dendrogram</b> on a 5,000-student sample: how profiles nest; the largest gap in merge height suggests a number of profiles.</li>
            <li><b>DBSCAN</b> (MinPts = 2 × features, ε from the k-distance knee): flags students who fit no profile. A new student is an outlier if no training core point is within ε. In the browser the proxy is distance to the nearest profile centre above the training 97.5th percentile.</li>
            <li><b>HDBSCAN</b>: a density-based check of how many natural groups exist.</li>
            <li><b>SOM</b> (10 × 10): a 2-D class map for the website.</li>
          </ul>
        </Card>
        <Card title="Layer 2 · Early warning">
          <p className="text-sm">Target: at risk = final result Fail or Withdrawn. Feature sets: <b>A</b> Stage 0 only · <b>B</b> A + K-means one-hot · <b>C</b> A + FCM memberships · <b>D</b> C + DBSCAN outlier flag.</p>
          <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">Leakage rule: the scaler and all clustering are fitted on training rows only. OULAD trains on 2013 and tests on 2014; the F1 threshold is tuned on a 20% validation slice of the training year. Every model runs with 5 seeds; test-set F1 and AUC get 95% bootstrap confidence intervals and set-vs-set differences a paired bootstrap.</p>
        </Card>
        <Card title="Topic layer · Co-clustering">
          <p className="text-sm">Student × skill matrix of first-try accuracy on main problems (skills with ≥ 200 answers, students with ≥ 10 skills; gaps filled with the skill mean). Three methods are compared: spectral co-clustering, spectral biclustering (checkerboard) and K-means on rows and columns separately.</p>
          <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">Measures: contrast between blocks, interaction contrast after removing student ability and skill difficulty, and bootstrap stability (adjusted Rand index).</p>
        </Card>
        <Card title="Layer 3 · Scoring rule">
          <p className="text-sm">27 instruction cards based on established principles (worked examples, scaffolding, retrieval and spaced practice, formative feedback, peer learning, early outreach), each tagged with the needs it serves. A relevance table scores every card 0–3 for every profile.</p>
          <p className="my-2 rounded bg-black/[0.03] p-2 font-mono text-xs dark:bg-white/[0.05]">score(card) = Σ<sub>p</sub> u<sub>p</sub>·rel[card,p] + risk bonus + weak-skill bonus + assignment bonus + signal bonus</p>
          <p className="text-sm text-[#555] dark:text-[#aaa]">There is no dataset of which instruction worked for whom, so this is a rule, not a trained model. The system recommends; proving that the instructions improve learning would need a classroom trial.</p>
        </Card>
      </div>
    </div>
  );
}
