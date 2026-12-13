# Adaptive Instruction from Student Profiles

[![CI](https://github.com/Shahir-Abdullah/adaptive-instruction-profiles/actions/workflows/ci.yml/badge.svg)](https://github.com/Shahir-Abdullah/adaptive-instruction-profiles/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live-257de0)](https://Shahir-Abdullah.github.io/adaptive-instruction-profiles/)

A two-layer ML system that clusters students by performance, engagement and progress (**fuzzy profiles**),
predicts who is **at risk** of failing or withdrawing from the first weeks of a course, and turns both into an
**adjusted instruction sheet** for each student or class through a transparent, editable scoring rule.
CSE 6023 (Machine Learning) course project.

> Research demo on public datasets, not for decisions about real students.

![Main result](results/figures/auc_by_week.png)

<!-- RESULTS:START -->
## Results at a glance

| Hypothesis | Result | Evidence |
|---|---|---|
| **H1** stable, interpretable profiles | **Supported.** 3 profiles (*Engaged achievers* 36%, *Middle of the pack* 47%, *Low-engagement strugglers* 18%; fail/withdraw 30% / 46% / 69%) | FCM bootstrap ARI 0.95–0.96 vs K-means 0.82–0.97 (`e2_stability.csv`) |
| **H2** profiles improve early warning | **Not supported.** Week-4 AUC (logistic regression): 0.721 without profiles, 0.720 with FCM memberships; all paired ΔAUC within ±0.01 | `e3_summary.csv`, `e3_paired.csv` |
| **H3** fuzzy beats hard | **Not supported.** Set C never reliably beats set B; for random forest C is ~0.005 AUC worse | `e3_paired.csv` |
| replication on UCI | Same conclusion (AUC ≈ 0.93–0.94 for every set; LR ΔF1 C−A +0.028, CI [−0.008, 0.064]) | `e4_*.csv` |
| **H4** group-specific skill gaps | **Supported.** Spectral biclustering doubles the interaction contrast of K-means; one group is 23 pp weaker than expected on *Finding Percents / Circle Graph* | `e5_*.csv/json` |
| E6 fairness | Similar recall across groups (0.71–0.78), but more false alarms for women (FPR 49% vs 39%) | `e6_fairness.csv` |
| E7 recommender | 7/7 distinct sheets for pure profiles, deterministic, outreach rises with risk | `e7_sanity.json` |

Profiles do not raise the ceiling of early warning, because they summarise features the classifier already sees.
Their value is in describing the class, explaining risk and blending instructions for students between profiles.
<!-- RESULTS:END -->

## Research question

Does adding unsupervised student profiles (Layer 1) as features improve early prediction of at-risk students
(Layer 2), and are soft Fuzzy C-means memberships more useful than hard K-means labels?

| | Hypothesis | Experiment |
|---|---|---|
| H1 | Students form 3–6 stable, interpretable profiles | E1 (validity indices), E2 (bootstrap ARI) |
| H2 | Profile features improve week-4 F1 and AUC | E3 (OULAD), E4 (UCI replication) |
| H3 | Fuzzy memberships beat hard cluster labels | E3/E4, set C vs set B |
| H4 | Co-clustering students × skills reveals group-specific skill gaps | E5 (ASSISTments) |

E6 checks fairness (recall and false-positive rate by gender, age band, disability) and E7 checks that the
recommender behaves sensibly (different sheets per profile, deterministic, risk-responsive).

## System

```
OULAD / UCI ──► Stage 0: cutoff-week features (only data before week 2, 4 or 6)
                    │
                    ▼
               Layer 1: Fuzzy C-means profiles (+ K-means, Ward, DBSCAN/HDBSCAN, SOM)
                    │ memberships as features
                    ▼
               Layer 2: early warning (logistic regression, random forest, LightGBM; feature sets A–D)
                    │ risk                                   ASSISTments ──► student × skill co-clustering
                    ▼                                                              │ skill groups
               Layer 3: score = Σ memberships × relevance + risk + weak-skill + assignment bonuses
                    ▼
               top-5 instruction cards with one-line reasons  ──►  GitHub Pages demo (runs in the browser)
```

## Repository layout

```
adaptive-instruction-profiles/
├── data/                   # git-ignored raw/ and processed/ (see data/README.md)
├── scripts/
│   ├── download_data.py    # fetches OULAD, UCI, ASSISTments (corrected file, checksum verified)
│   ├── export_for_web.py   # writes JSON model + aggregated dashboard data into site/public/
│   └── make_report_tables.py  # LaTeX tables for the report from results/
├── src/aip/
│   ├── config.py           # paths and experiment constants
│   ├── features.py         # cutoff-week features (DuckDB over the 10.6M click rows) + preprocessing
│   ├── fcm.py              # own Fuzzy C-means + validity indices
│   ├── profiles.py         # K-means, FCM, Ward, DBSCAN/HDBSCAN, SOM, profile naming
│   ├── cocluster.py        # ASSISTments student × skill co-clustering
│   ├── early_warning.py    # Layer 2 models and feature sets A–D
│   ├── recommend.py        # Layer 3 scoring rule
│   ├── evaluate.py         # metrics, bootstrap CIs, paired bootstrap, fairness
│   ├── final.py            # final seed-0 models for figures and export
│   └── plots.py            # report figures
├── instructions/
│   ├── cards.yaml          # 27 instruction cards, each tied to a teaching principle
│   ├── relevance.csv       # card × profile relevance 0–3
│   └── rules.yaml          # every bonus and threshold of the scoring rule (teacher-editable)
├── experiments/run_all.py  # E1–E7 → results/
├── notebooks/              # exploration only
├── results/                # CSV/JSON results and figures (committed)
├── tests/                  # pytest: FCM (incl. scikit-fuzzy check), features, recommender, metrics
├── report/                 # IEEE LaTeX source (main.tex, references.bib)
├── slides/outline.md       # 12-slide talk outline and demo script
├── site/                   # Vite + React + TypeScript + Tailwind website
│   ├── public/model/       # model.json, test_vectors.json
│   ├── public/data/        # aggregated statistics only
│   └── src/{pages,lib,components}/
└── .github/workflows/      # ci.yml (ruff, pytest, site tests), deploy-site.yml (GitHub Pages)
```

## Reproduce

Requirements: Python 3.11+, Node.js 18+, ~2 GB disk, 8 GB RAM (16 GB comfortable).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python scripts/download_data.py        # ~500 MB into data/raw/
python experiments/run_all.py          # E1–E7, ~16 min on a laptop (--quick: 1 seed, 5 refits)
python scripts/export_for_web.py       # site/public/model + site/public/data
python scripts/make_report_tables.py   # report/tables/*.tex from results/
pytest -q && ruff check src scripts experiments tests

cd site && npm install
npm test                               # TypeScript reproduces the Python test vectors
npm run dev                            # http://localhost:5173/adaptive-instruction-profiles/
```

Every model runs with 5 seeds (mean ± SD); test F1 and AUC have 95% bootstrap CIs; set-vs-set differences use a
paired bootstrap. `results/experiments.csv` has one row per run (dataset, cutoff, feature set, model, seed, fold, metrics).

## Design decisions and deviations from the plan

* **Fuzzifier m = 1.5, not 2.** With 14 standardised features, m = 2 drives memberships towards uniform and centres
  collapse (Xie–Beni explodes) — a known effect of FCM in higher dimensions. E1 sweeps m ∈ {1.3, 1.5, 2.0}.
* **Number of profiles** is chosen by a fixed rule (average rank of silhouette, Davies–Bouldin, partition coefficient,
  Xie–Beni and K-means silhouette at week 4, within 3–6). Ward's dendrogram gap is reported as a second opinion.
* **Co-clustering method.** `SpectralCoclustering` (from the plan) leaves empty skill groups on this dense matrix, so E5
  compares it with `SpectralBiclustering` (checkerboard) and the plan's K-means fallback, and picks the stable method with
  the highest *interaction* contrast (after removing student ability and skill difficulty).
* **Outliers in the browser.** DBSCAN cannot be exported without individual rows, so the demo flags a student whose
  distance to the nearest profile centre exceeds the training 97.5th percentile (agreement with DBSCAN is reported in
  `model.json`).
* **Charts** use Recharts rather than Plotly to keep the static site small.
* Students who had already withdrawn before the cutoff day are excluded (their outcome is already known).

## Before publishing

1. Compile `report/main.tex` (Overleaf or `latexmk -pdf`) and copy the PDF to `site/public/report.pdf`;
   export the slides to `site/public/slides.pdf`.
2. In the GitHub repository settings, set **Pages → Source: GitHub Actions**.

## Data and credits

* **OULAD** — Kuzilek, Hlosta & Zdrahal (2017), *Scientific Data* 4:170171. CC BY 4.0.
* **UCI Student Performance** — Cortez & Silva (2008). CC BY 4.0.
* **ASSISTments 2009–2010 Skill Builder (corrected)** — free for research use;
  <https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010>.

Raw data is never committed; the website publishes only aggregated statistics and model parameters.

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.
