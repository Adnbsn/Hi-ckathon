# Hi!ckathon #7 — AI & Democracy — Group 43

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
>
> License: GNU LGPL v3 (`LICENSE` file).
> Official Hi! PARIS Hi!ckathon repository: https://github.com/hi-paris/Hickathon
> (Hi!ckathon 2026 course resources: https://github.com/hi-paris/Pre-Hickathon_2026_course_resources).
> Web platform: https://adnbsn.github.io/Hi-ckathon/

Prediction of the **valence** (negative ↔ positive) and **arousal** (calm ↔ agitated) of parliamentary speeches
(French National Assembly, French Senate, UK House of Commons, US Congress; applied to the Italian Parliament).

## Live evaluation (preprocessing + inference on 10,000 rows)

```bash
pip install numpy pandas scikit-learn jupyter   # the only dependencies of the pipeline
jupyter notebook final_pipeline.ipynb           # set TEST_FILE / N_ROWS in the first code cell, then Run All
```
Measured time (laptop CPU, no GPU): **25 s for 10,000 rows**, 65 s for the whole test set (372,812 rows).

## Contents

| File | Role |
|---|---|
| `final_pipeline.ipynb` | **Submission notebook**: parameters → preprocessing → inference → checks → CSV |
| `valence_multiview.py` | **Valence** model (team member's multi-view model; functions copied verbatim from `distr.ipynb`, branch `Iago`) |
| `lexicon_model.py` | **Arousal** model (lexical v2) + `fit` / `predict` command line |
| `models/lexicon_v2.json` | Frozen parameters of the lexical model (aggregate statistics of the training set, no individual data) |
| `01_eda.ipynb` | Exploratory data analysis (inventory, quality, train vs test, duplicates, Italy, submission format) |
| `article_figures.py` | Figures and numbers of the paper (`article_figs/`) |
| `parliament_map.py` | Innovation track "comparing parliaments": t-SNE / UMAP maps (`--method tsne\|umap`, UMAP needs `umap-learn`) + k-NN purity numbers |
| `submissions/SUBMISSION_LOG.md` | Submission log and conclusions (ablations) |
| `latex/paper/`, `latex/white_book/` | Scientific paper (2 p.) and White Book (1 p.): LaTeX sources and PDFs |
| `docs/` | Web platform (GitHub Pages: https://adnbsn.github.io/Hi-ckathon/), rebuilt with `python docs/build_site.py` |

## Method (summary)

The training targets are **not provided** (`x_train_final.csv` has the same columns as the test set), so both
models are **unsupervised**. The best model was kept for each target (interim leaderboard, Lin's CCC):

| Target | Model | CCC |
|---|---|---|
| Valence | Multi-view: negation-corrected NRC anchor with quantiles, empirical-Bayes shrinkage (k = 5), politeness de-biasing, framing / stance / audience cues (robust z-scores), out-of-fold Ridge + HGB denoising on the 50 GloVe dimensions, reliability-adaptive blend, calibration to mean 0.50 / std 0.08 | **0.46** |
| Arousal | Lexical v2: NRC arousal where each "!" (≤ 4, as in VADER) counts as one high-arousal word (0.75); frozen mean / std whose CCC-optimality was measured with a probe submission | **0.44** |

- The arousal model uses frozen parameters: a row's prediction does not depend on other rows.
- The valence model is **transductive**: its calibration statistics and embedding models are fitted, without any
  target, on the batch being predicted; a row's prediction depends slightly on the batch
  (first 10,000 test rows predicted alone vs within the full test set: correlation 0.987, mean absolute difference 0.018).
- Ablations (arousal): empirical-Bayes shrinkage lowers the score (0.44 → 0.40); doubling the spread lowers it (0.44 → 0.40).

## Data and ethics
- No data is versioned (`*.csv` in `.gitignore`); clear notebook outputs before any `push`.
- Results are only published as **aggregates** (parliament × year): no emotion is attributed to any person.
- No pre-trained model, no AutoML, no scraping.
