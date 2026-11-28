# Submission log — Group 43

Rule: **one idea tested per submission**. Record the score on BOTH leaderboards.
`.csv` files must never be committed.

| # | Time (28/11) | File | Idea tested | Valence | Arousal | Conclusion |
|---|---|---|---|---|---|---|
| 1 | 12:02 | `submission_cpu.csv` | Hand-tuned formula (Iago branch) | 0.28 | 0.43 | Baseline |
| – | 12:30 | `submission_pca_tfidf.csv` | PCA on TF-IDF (team member) | – | 0.06 | Dropped |
| – | 13:19 | `submission_heu_cpu.csv` | Heuristic (team member) | 0.28 | 0.41 | |
| – | 13:33 | `submission_ccc.csv` | (team member) | – | 0.34 | |
| 2 | 13:47-50 | `submission_lexicon_v2.csv` | VADER negation + "!" as a high-arousal word, **without** shrinkage | **0.29** | **0.44** | **Best on both → selected** |
| 3 | 13:49-50 | `submission_lexicon_v2_eb.csv` | Same **with** empirical-Bayes shrinkage | 0.22 | 0.40 | Shrinkage hurts: short speeches carry signal |
| 4 | 14:06-07 | `submission_lexicon_v2_scale1.6.csv` | Scale probe: same ranking as #2, std ×1.6 (valence ×1.41 because of the 0/1 bounds) | 0.28 | 0.40 | **The v2 scale is already ~optimal** (optimum ×1.07 valence, ×1.01 arousal → gain ≤ 0.005). The gap to the leaders comes from the RANKING, not the scale. Implied σy² + (μy − μp)² ≈ 0.114² (valence), 0.081² (arousal) |

| – | 28/11 | `submission_multiview.csv` (team member) | Multi-view valence model (`valence_multiview.py`) | **0.46** | (not used) | **Best valence** |

Optimal blend of #1, #2, #3 computed from the scores: gain ≤ +0.01 → not submitted.

**Final model = `submission_combined.csv`**: valence column identical (value by value) to `submission_multiview.csv`,
arousal column identical to `submission_lexicon_v2.csv` → expected interim scores 0.46 / 0.44.
Produced by `final_pipeline.ipynb`. Submit it on both leaderboards and tick "Use for final score" on it.
Note: the Valence page shows "Submissions still available 10/10" after 6 submissions → the limit may not be cumulative (daily?). To be confirmed.

## How to read the scale probe
CCC = 2·ρ·σy·σp / (K + σp²), with K = σy² + (μy − μp)². Same ranking ⇒ same ρ ⇒ the ratio of the two scores only depends on K,
and the CCC-optimal standard deviation is σp* = √K. Exact values: `article_figs/numbers.json` (computed by `article_figures.py`).
