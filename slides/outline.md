# Presentation outline (about 12 minutes, 12 slides)

Build the deck in your usual tool, export a PDF and copy it to `site/public/slides.pdf`
so the website links to it. Figures are in `results/figures/`; numbers are in `results/*.csv`
and in `report/main.tex`.

| # | Slide | Content | Figure / source |
|---|---|---|---|
| 1 | Title | Adaptive Instruction from Student Profiles · Team 11 · CSE 6023 | `site/public/og-image.png` |
| 2 | The problem in one picture | One instruction sheet, many kinds of students; struggling students are noticed too late | (draw) |
| 3 | Research question and hypotheses | Do profiles improve early warning? Do fuzzy profiles beat hard ones? H1–H4 | — |
| 4 | Datasets | OULAD 32,593 students (main) · UCI 649 (replication) · ASSISTments (skills) | `meta.json` |
| 5 | Pipeline | Stage 0 → Layer 1 → Layer 2 → Layer 3 | Method page diagram |
| 6 | Student profiles | Profile centroids, SOM class map, stability (FCM ARI vs K-means ARI) | `profile_centroids.png`, `som_map.png`, `e2_stability.csv` |
| 7 | Main result | AUC / F1 by cutoff week, sets A–D; paired-bootstrap ΔAUC with CIs | `auc_by_week.png`, `e3_paired.csv` |
| 8 | Skill-gap co-clustering | Student groups × skill groups; residual view shows *specific* weaknesses | `cocluster_heatmap.png` |
| 9 | **Live demo** (2–3 min) | Pick "Low-engagement strugglers" → move "days late" → watch risk and sheet change; switch to class mode | website (keep a recorded GIF as backup) |
| 10 | Limitations | Recommends, does not prove; datasets not linked per student; rule-based relevance | Results page |
| 11 | Future work | Classroom pilot, learning the relevance table from teacher feedback, local (Bangladeshi) course data | — |
| 12 | Thank you | QR code to the website, GitHub link | — |

## Demo script (backup plan)
1. Open the Demo page, week 4, preset **Engaged achievers** → note low risk and extension cards.
2. Click **Low-engagement strugglers** → risk jumps, outreach and checklist cards appear.
3. Drag *Average days late* to 6 and set *Days until due* to 2 → checkpoints and reminders rise.
4. Toggle **Whole class**, pick a module → class-level sheet weighted by memberships.
5. Open *How is this calculated?* under the risk gauge.
