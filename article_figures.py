# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: GNU LGPL v3
"""Figures and numbers for the paper (Group 43).

Writes to `article_figs/`:
- fig1_ablation.png : interim-leaderboard scores (ablation: shrinkage, scale)
- fig2_scale.png    : expected CCC as a function of the standard deviation of predictions (scale probe)
- fig3_trends.png   : mean predicted emotionality per year and per parliament (aggregates only)
- numbers.json      : numbers quoted in the paper (robustness per parliament, frugality, NRC coverage)

No individual-level data is exported: only means per parliament and per year.
Usage: python article_figures.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lexicon_model as lm

OUT = Path("article_figs")
PARAMS_FILE = Path("models/lexicon_v2.json")

# Interim-leaderboard scores (HFactory, 28/11/2026)
LB = {
    "V": {"hand-tuned formula": 0.28, "v2 + shrinkage": 0.22, "v2 (selected)": 0.29, "v2, std x1.6": 0.28},
    "A": {"hand-tuned formula": 0.43, "v2 + shrinkage": 0.40, "v2 (selected)": 0.44, "v2, std x1.6": 0.40},
}
# Scale probe: measured std of the two submitted files (s1, s2) and their scores (c1, c2)
PROBE = {"V": {"s1": 0.1066, "s2": 0.1500, "c1": 0.29, "c2": 0.28},
         "A": {"s1": 0.0806, "s2": 0.1270, "c1": 0.44, "c2": 0.40}}

# Reference categorical palette (fixed order) and ink colours
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b2"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress", "italia"]
NAMES = {"assemblee": "French National Assembly", "senat": "French Senate", "uk_commons": "UK House of Commons",
         "us_congress": "US Congress", "italia": "Italian Parliament"}
TITLES = {"V": "Valence", "A": "Arousal"}


def style_axes(ax):
    """Discreet axes: light horizontal grid, no top/right spines, secondary ink."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_ablation():
    """Figure 1: horizontal bars of leaderboard scores; the selected version is coloured."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    for ax, key in zip(axes, ["V", "A"]):
        names = list(LB[key])
        vals = [LB[key][n] for n in names]
        colors = [SERIES[0] if "selected" in n else MUTED for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + 0.005, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, names)
        ax.set_title(TITLES[key], fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, max(vals) * 1.18)
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
        ax.set_xlabel("CCC (interim leaderboard)", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def probe_curve(p):
    """Derive K = sigma_y^2 + (mu_y - mu_p)^2 from the probe and return (K, function CCC(sigma_p)).

    With the same ranking (same correlation rho), CCC = 2 rho sigma_y sigma_p / (K + sigma_p^2),
    so the ratio of the two measured scores only depends on K.
    """
    s1, s2, c1, c2 = p["s1"], p["s2"], p["c1"], p["c2"]
    r = c2 / c1
    K = s1 * s2 * (s1 - r * s2) / (r * s1 - s2)
    g = lambda s: s / (K + s ** 2)
    return K, lambda s: c1 * g(s) / g(s1)


def fig_scale():
    """Figure 2: expected CCC vs. standard deviation of the predictions, with the 2 measured points."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    info = {}
    for ax, key in zip(axes, ["V", "A"]):
        p = PROBE[key]
        K, f = probe_curve(p)
        s = np.linspace(0.02, 0.25, 200)
        ax.plot(s, f(s), color=SERIES[0], linewidth=2)
        ax.scatter([p["s1"], p["s2"]], [p["c1"], p["c2"]], s=36, color=SERIES[1], zorder=3,
                   edgecolor="white", linewidth=1.5, label="measured")
        ax.axvline(np.sqrt(K), color=MUTED, linestyle="--", linewidth=1)
        ax.text(np.sqrt(K), ax.get_ylim()[0], f" σ* ≈ {np.sqrt(K):.3f}", fontsize=8, color=INK2, va="bottom")
        ax.set_title(TITLES[key], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Standard deviation of predictions", fontsize=8, color=INK2)
        style_axes(ax)
        info[key] = {"K": K, "sigma_opt": float(np.sqrt(K)), "ccc_at_opt": float(f(np.sqrt(K)))}
    axes[0].set_ylabel("Expected CCC", fontsize=8, color=INK2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig, info


def predict_with_meta(path, params):
    """Predictions + year + parliament for a feature file (Italy: parliament = "italia")."""
    X = lm.load_features(path)
    meta = pd.read_csv(path, usecols=lambda c: c.strip() in ("date", "source"), low_memory=False)
    meta.columns = meta.columns.str.strip()
    pred = lm.predict(X, params)
    return pd.DataFrame({
        "year": pd.to_datetime(meta["date"], errors="coerce").dt.year,
        "source": meta["source"].astype(str) if "source" in meta else "italia",
        "V": pred[lm.TARGETS["V"]].to_numpy(),
        "A": pred[lm.TARGETS["A"]].to_numpy(),
        "n_hits": lm.n_hits(X),
    })


def fig_trends(D, min_n=300):
    """Figure 3: mean prediction per year and parliament (years with at least `min_n` speeches)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    g = D.groupby(["source", "year"])[["V", "A"]].agg(["mean", "size"])
    for ax, key in zip(axes, ["V", "A"]):
        for i, s in enumerate(SOURCES):
            if s not in g.index.get_level_values(0):
                continue
            sub = g.loc[s]
            sub = sub[sub[(key, "size")] >= min_n]
            ax.plot(sub.index, sub[(key, "mean")], color=SERIES[i], linewidth=2, label=NAMES[s])
        ax.set_title(TITLES[key], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Year", fontsize=8, color=INK2)
        style_axes(ax)
    axes[0].set_ylabel("Mean prediction", fontsize=8, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# Interim-leaderboard scores of the final paper figure (selected model per target last)
PAPER_LB = {
    "V": {"hand-tuned formula": 0.28, "lexical v2": 0.29, "lexical v2 + shrinkage": 0.22, "multi-view (selected)": 0.46},
    "A": {"hand-tuned formula": 0.43, "lexical v2 + shrinkage": 0.40, "lexical v2, std x1.6": 0.40, "lexical v2 (selected)": 0.44},
}


def fig_paper():
    """Paper figure: (a, b) interim-leaderboard CCC per submission, (c) scale probe curves for both targets."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.95), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, key, tag in zip(axes[:2], ["V", "A"], ["(a)", "(b)"]):
        names = list(PAPER_LB[key])
        vals = [PAPER_LB[key][n] for n in names]
        colors = [SERIES[0] if "selected" in n else MUTED for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v + 0.008, yi, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(y, names, fontsize=6.5)
        ax.set_xlim(0, 0.56)
        ax.set_title(f"{tag} {TITLES[key]}", fontsize=7.5, color=INK, loc="left")
        ax.set_xlabel("CCC (interim leaderboard)", fontsize=6.5, color=INK2)
        style_axes(ax)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    ax = axes[2]
    s = np.linspace(0.02, 0.25, 200)
    for i, key in enumerate(["V", "A"]):
        p = PROBE[key]
        K, f = probe_curve(p)
        ax.plot(s, f(s), color=SERIES[i], linewidth=1.6, label=f"{TITLES[key]} (lexical v2)")
        ax.scatter([p["s1"], p["s2"]], [p["c1"], p["c2"]], s=16, color=SERIES[i], zorder=3, edgecolor="white", linewidth=1)
    ax.set_title("(c) Scale probe", fontsize=7.5, color=INK, loc="left")
    ax.set_xlabel("Std of predictions", fontsize=6.5, color=INK2)
    ax.set_ylabel("Expected CCC", fontsize=6.5, color=INK2)
    style_axes(ax)
    ax.tick_params(labelsize=6.5)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout(w_pad=0.8)
    return fig


def main():
    """Generate the figures and numbers.json (`--paper-only`: only the paper figure, fast)."""
    OUT.mkdir(exist_ok=True)
    fig_paper().savefig(OUT / "fig_paper.png", dpi=300, bbox_inches="tight")
    if "--paper-only" in __import__("sys").argv:
        return
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))

    fig_ablation().savefig(OUT / "fig1_ablation.png", dpi=200, bbox_inches="tight")
    fig, scale_info = fig_scale()
    fig.savefig(OUT / "fig2_scale.png", dpi=200, bbox_inches="tight")

    t0 = time.perf_counter()
    parts = {k: predict_with_meta(f, params) for k, f in
             [("train", "x_train_final.csv"), ("test", "x_test_final.csv"), ("italia", "x_Italia.csv")]}
    t_all = time.perf_counter() - t0
    D = pd.concat(parts.values(), ignore_index=True)
    fig_trends(D).savefig(OUT / "fig3_trends.png", dpi=200, bbox_inches="tight")

    test = parts["test"]
    per_src = test.groupby("source")[["V", "A"]].agg(["mean", "std"]).round(4)
    numbers = {
        "scale_probe": scale_info,
        "per_parliament_test": {s: {f"{a}_{b}": float(per_src.loc[s, (a, b)]) for a, b in per_src.columns}
                                for s in per_src.index},
        "italia": {f"{k[0]}_{k[1]}": round(float(v), 4)
                   for k, v in parts["italia"][["V", "A"]].agg(["mean", "std"]).unstack().items()},
        "share_texts_le3_nrc_hits_test": round(float((test["n_hits"] <= 3).mean()), 4),
        "n_speeches_scored_total": int(len(D)),
        "seconds_to_score_all_with_io": round(t_all, 1),
    }
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
