# Hi!ckathon #7 — LaTeX templates for the written deliverables

Two self-contained templates. Every red `[...]` is a placeholder to replace.

| Folder | Deliverable | Hard limit | Required content |
|---|---|---|---|
| `article/article.tex` | Scientific paper (PDF) | **2 pages A4**, figures and references included | **I** Overview (problem, solution, team) · **III** Scientific approach (preprocessing, model, **environmental frugality**, **robustness**, **fairness**) · **IV** Results & perspectives (numbers, **≥ 1 visualisation**, limitations) |
| `whitebook/whitebook.tex` | White Book (PDF) | **1 page A4** | **II** Societal impact & use cases: problem, key results, societal value, real-world use case, main message |

**Exceeding a page limit means disqualification.** The footer of each PDF shows "Page X of Y": check it before submitting.

## Compile
- **Overleaf**: upload the folder (or the zip), set the main file, compile with pdfLaTeX.
- **Locally**: `pdflatex article.tex` twice (the second run updates "Page X of Y"). Same for `whitebook.tex`.
- Figures: put the image at `article/figures/fig1.png`; until it exists, a framed placeholder is drawn so the file always compiles.

## Pre-filled content
- The **Data** paragraph of the paper contains facts measured on the provided files during our exploration
  (dataset sizes, 4 parliaments at 25% each, 1988–2026, 214 features, text-grouped train/test split, Italian corpus).
  Keep them if they hold for your pipeline, otherwise edit or delete.
- The **Validation protocol** paragraph defines Lin's CCC (assumed leaderboard metric).
- Three references are included (NRC-VAD lexicon, GloVe, Lin's CCC); keep the list short.

## Checklist before Sunday 4 pm (HFactory "Submissions" form)
- [ ] Paper ≤ 2 pages, White Book ≤ 1 page (footer check)
- [ ] At least one figure in the paper; frugality, robustness and fairness each addressed
- [ ] Every number matches the final submitted model
- [ ] No opinion or emotion attributed to a named real person (paper, White Book, website, pitch)
- [ ] No red placeholder left (search for `\TODO`)
