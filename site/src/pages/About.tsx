import { REPO_URL } from "../components/Layout";
import { Card, PageTitle } from "../components/ui";

export default function About() {
  const base = import.meta.env.BASE_URL;
  return (
    <div className="space-y-6">
      <PageTitle title="About">
        A CSE 6023 (Machine Learning) course project by Team 11.
      </PageTitle>
      <div className="grid gap-6 md:grid-cols-2">
        <Card title="Documents">
          <ul className="space-y-2 text-sm">
            <li><a className="text-accent underline dark:text-accent-dark" href={`${base}report.pdf`}>Report (IEEE format, PDF)</a></li>
            <li><a className="text-accent underline dark:text-accent-dark" href={`${base}slides.pdf`}>Presentation slides (PDF)</a></li>
            <li><a className="text-accent underline dark:text-accent-dark" href={REPO_URL}>Source code on GitHub</a></li>
          </ul>
        </Card>
        <Card title="Notice">
          <p className="text-sm italic">Research demo on public datasets, not for decisions about real students.</p>
          <p className="mt-2 text-sm text-[#555] dark:text-[#aaa]">Only aggregated statistics and model parameters are published here. Random students in the demo are synthetic, sampled from each profile's feature distribution.</p>
        </Card>
        <Card title="Datasets and licences" className="md:col-span-2">
          <ul className="space-y-3 text-sm">
            <li><b>Open University Learning Analytics Dataset (OULAD)</b> — Kuzilek, J., Hlosta, M. &amp; Zdrahal, Z. (2017). Open University Learning Analytics dataset. <i>Scientific Data</i> 4, 170171. Licence CC BY 4.0. <a className="text-accent underline dark:text-accent-dark" href="https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset">UCI repository</a></li>
            <li><b>Student Performance</b> — Cortez, P. &amp; Silva, A. (2008). Using data mining to predict secondary school student performance. Licence CC BY 4.0. <a className="text-accent underline dark:text-accent-dark" href="https://archive.ics.uci.edu/dataset/320/student+performance">UCI repository</a></li>
            <li><b>ASSISTments 2009–2010 Skill Builder (corrected)</b> — free for research use. <a className="text-accent underline dark:text-accent-dark" href="https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010">Dataset page</a></li>
          </ul>
        </Card>
        <Card title="How to cite" className="md:col-span-2">
          <pre className="overflow-x-auto rounded bg-black/[0.03] p-3 text-xs dark:bg-white/[0.05]">{`@misc{team11_adaptive_instruction_2027,
  title  = {Adaptive Instruction from Student Profiles: Fuzzy Profiles,
            Early Warning and Transparent Instruction Recommendation},
  author = {Shahir Abdullah sshahnoor2620025@mscse.uiu.ac.bd},
  year   = {2027},
  note   = {CSE 6023 course project},
  url    = {${REPO_URL}}
}`}</pre>
        </Card>
      </div>
    </div>
  );
}
