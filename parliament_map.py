# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: GNU LGPL v3
"""Innovation track "Comparing parliaments": 2-D maps (UMAP, or t-SNE) of speeches from five parliaments.

Two maps are compared:
- ALL features (214 provided features): expected to separate languages / translation, i.e. form, not emotion;
- EMOTIONAL profile only (families B + H: NRC valence/arousal/dominance statistics and contextual cues).

UMAP (default) preserves the global layout better than t-SNE and is faster; t-SNE is kept as an option.
Because distances on any 2-D map are only indicative, every visual claim is backed by a number
computed in the (PCA-reduced) feature space, independent of the 2-D method:
- k-NN parliament purity: share of a speech's 10 nearest neighbours that come from the same parliament
  (chance level = 1 / number of parliaments);
- the features that best distinguish each parliament (standardised mean difference vs. the other parliaments).

Only aggregates are reported; no speaker is identified. Run time: a few minutes on a laptop CPU.
Usage: python parliament_map.py [--n-per 4000] [--method umap|tsne]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import lexicon_model as lm
import valence_multiview as vm

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)  # wide frames: harmless pandas warning

SEED = 2026
OUT = Path("article_figs")
DICT_FILE = "Features_dictionary_EN_FR.xlsx"
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress", "italia"]
NAMES = {"assemblee": "French National Assembly", "senat": "French Senate", "uk_commons": "UK House of Commons",
         "us_congress": "US Congress", "italia": "Italian Parliament"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # fixed categorical order
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#b9b8b2"


def feature_families(dict_file: str = DICT_FILE) -> dict:
    """Map each provided feature to its family letter (A, B, D, F, G, H) using the feature dictionary."""
    d = pd.read_excel(dict_file, sheet_name="English")
    d.columns = d.columns.str.strip()
    return dict(zip(d["Exact column"].astype(str).str.strip(), d["Family"]))


def load_sample(n_per: int, seed: int = SEED) -> pd.DataFrame:
    """Random sample of `n_per` speeches per parliament from the test set (4 parliaments) and the Italian corpus."""
    parts = []
    for path in ["x_test_final.csv", "x_Italia.csv"]:
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
        if "source" not in df:
            df["source"] = "italia"
        for _, g in df.groupby("source"):
            parts.append(g.sample(min(n_per, len(g)), random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    out["year"] = pd.to_datetime(out["date"], errors="coerce").dt.year
    return out


def embed(X: np.ndarray, method: str = "umap", seed: int = SEED, n_pca: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Standardise, reduce with PCA (n_pca components) and project to 2-D with UMAP or t-SNE.

    Returns (pca_space, xy). The PCA space (not the 2-D map) is the one used for all numbers.
    """
    Z = StandardScaler().fit_transform(np.nan_to_num(X))
    P = PCA(n_components=min(n_pca, Z.shape[1]), random_state=seed).fit_transform(Z)
    if method == "umap":
        import umap  # optional dependency (umap-learn), imported only when used
        xy = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(P)
    else:
        xy = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=seed).fit_transform(P)
    return P, xy


def knn_purity(P: np.ndarray, labels: np.ndarray, k: int = 10) -> dict:
    """Share of the k nearest neighbours (in PCA space) that belong to the same parliament, per parliament."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]
    same = (labels[idx] == labels[:, None]).mean(axis=1)
    res = {s: round(float(same[labels == s].mean()), 3) for s in SOURCES if (labels == s).any()}
    res["overall"] = round(float(same.mean()), 3)
    return res


def residualise_on_length(df: pd.DataFrame, cols: list, length_col: str = "log_n_tokens") -> np.ndarray:
    """Remove the linear effect of speech length from each feature (OLS residuals on [1, log length])."""
    L = np.column_stack([np.ones(len(df)), df[length_col].to_numpy(dtype=float)])
    X = np.nan_to_num(df[cols].to_numpy(dtype=float))
    beta, *_ = np.linalg.lstsq(L, X, rcond=None)
    return X - L @ beta


def pca_space(X: np.ndarray, seed: int = SEED, n_pca: int = 30) -> np.ndarray:
    """Standardise and reduce with PCA (no 2-D projection): the space used for the k-NN purity numbers."""
    Z = StandardScaler().fit_transform(np.nan_to_num(X))
    return PCA(n_components=min(n_pca, Z.shape[1]), random_state=seed).fit_transform(Z)


def top_distinguishing(df: pd.DataFrame, cols: list, n: int = 3) -> dict:
    """For each parliament, the `n` features with the largest |standardised mean difference| vs. the others."""
    out = {}
    for s in SOURCES:
        a, b = df.loc[df["source"] == s, cols], df.loc[df["source"] != s, cols]
        smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2).replace(0, np.nan)
        top = smd.abs().sort_values(ascending=False).head(n).index
        out[s] = {c: round(float(smd[c]), 2) for c in top}
    return out


def scatter(ax, xy, values, title, categorical, fs=8, size=1.2):
    """Scatter of the 2-D map: coloured by parliament (categorical) or by a predicted score (continuous)."""
    if categorical:
        # Draw all points in ONE random order: drawing parliament after parliament would let the last one
        # hide the others and visually exaggerate its weight.
        order = np.random.default_rng(SEED).permutation(len(values))
        colour = {s: SERIES[i] for i, s in enumerate(SOURCES)}
        ax.scatter(xy[order, 0], xy[order, 1], s=size, c=[colour[v] for v in values[order]], alpha=0.5, linewidths=0)
        for i, s in enumerate(SOURCES):                       # legend handles only
            ax.scatter([], [], s=12, color=SERIES[i], label=NAMES[s])
    else:
        lo, hi = np.percentile(values, [2, 98])
        sc = ax.scatter(xy[:, 0], xy[:, 1], s=size, c=values, cmap="viridis", vmin=lo, vmax=hi, alpha=0.6, linewidths=0)
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=fs - 1)
    ax.set_title(title, fontsize=fs, color=INK, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(MUTED)


def make_figure(xy_all, xy_emo, labels, v_pred, a_pred, numbers, tag, paper=False):
    """Four-panel figure: (a) all features and (b) emotional profile coloured by parliament,
    (c, d) emotional profile coloured by predicted valence / arousal.

    `paper=True` gives a compact version sized for a two-column A4 paper (caption written in LaTeX).
    Returns (figure, share of points outside the frame per map).
    """
    fs = 6.5 if paper else 8
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.15) if paper else (11, 2.9))
    pa = numbers["knn10_purity_all_features"]["overall"]
    pe = numbers["knn10_purity_emotional_profile"]["overall"]
    titles = ([f"(a) All features (purity {pa:.2f})", f"(b) Emotional profile ({pe:.2f})",
               "(c) Predicted valence", "(d) Predicted arousal"] if paper else
              [f"(a) All features — 10-NN purity {pa:.2f}", f"(b) Emotional profile — purity {pe:.2f}",
               "(c) Emotional profile — predicted valence", "(d) Emotional profile — predicted arousal"])
    size = 0.5 if paper else 1.2
    scatter(axes[0], xy_all, labels, titles[0], True, fs, size)
    scatter(axes[1], xy_emo, labels, titles[1], True, fs, size)
    scatter(axes[2], xy_emo, v_pred, titles[2], False, fs, size)
    scatter(axes[3], xy_emo, a_pred, titles[3], False, fs, size)
    outside = {}
    for ax, xy, key in [(axes[0], xy_all, "all"), (axes[1], xy_emo, "emo"), (axes[2], xy_emo, "emo"), (axes[3], xy_emo, "emo")]:
        lo, hi = np.percentile(xy, [1, 99], axis=0)              # frame on ~98% of the points (isolated outliers hidden)
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        outside[key] = round(float(((xy < lo - pad) | (xy > hi + pad)).any(axis=1).mean()), 4)
    h, l = axes[0].get_legend_handles_labels()
    if paper:
        fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=fs, markerscale=0.8,
                   bbox_to_anchor=(0.5, -0.01), handletextpad=0.1, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
    else:
        fig.text(0.01, 0.005, f"{tag} projection of a PCA (30 components) of standardised features; points outside the "
                 f"frame: {100 * max(outside.values()):.1f}% max. Purity = share of the 10 nearest neighbours (PCA space) "
                 "from the same parliament; chance = 0.20.", fontsize=6, color=INK2)
        fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, markerscale=1, bbox_to_anchor=(0.5, 0.045))
        fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig, outside


def main():
    """Build the sample, predictions, the two t-SNE maps, the purity numbers and the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=4000)
    ap.add_argument("--method", default="umap", choices=["umap", "tsne"])
    args = ap.parse_args()
    t0 = time.time()
    fam = feature_families()
    df = load_sample(args.n_per)
    all_cols = [c for c in df.columns if c in fam]
    emo_cols = [c for c in all_cols if fam[c] in ("B", "H")]

    # Predictions with the final pipeline (one batch containing all parliaments -> comparable valence)
    params = json.loads(Path("models/lexicon_v2.json").read_text(encoding="utf-8"))
    df["A_pred"] = lm.predict(df, params)[lm.TARGETS["A"]].to_numpy()
    with contextlib.redirect_stdout(io.StringIO()):
        df["V_pred"] = vm.predict_valence(df)

    labels = df["source"].to_numpy()
    P_all, xy_all = embed(df[all_cols].to_numpy(dtype=float), method=args.method)
    P_emo, xy_emo = embed(df[emo_cols].to_numpy(dtype=float), method=args.method)
    tag = args.method.upper().replace("TSNE", "t-SNE")

    numbers = {
        "n_per_parliament": args.n_per,
        "n_features": {"all": len(all_cols), "emotional_B_H": len(emo_cols)},
        "chance_purity": round(1 / len(SOURCES), 3),
        "knn10_purity_all_features": knn_purity(P_all, labels),
        "knn10_purity_emotional_profile": knn_purity(P_emo, labels),
        # Control 1: same emotional features after removing the linear effect of speech length
        "knn10_purity_emotional_length_controlled": knn_purity(pca_space(residualise_on_length(df, emo_cols)), labels),
        # Control 2: French chambers merged (Assembly + Senate share language and translation pipeline)
        "knn10_purity_emotional_french_merged": knn_purity(
            P_emo, np.where(np.isin(labels, ["assemblee", "senat"]), "assemblee", labels)),
        "corr_emotional_features_with_length_mean_abs": round(float(
            df[emo_cols].corrwith(df["log_n_tokens"]).abs().mean()), 3),
        "top_emotional_features_per_parliament_smd": top_distinguishing(df, emo_cols),
        "pred_mean_by_parliament": df.groupby("source")[["V_pred", "A_pred"]].mean().round(3).to_dict(),
    }

    numbers["projection"] = tag
    OUT.mkdir(exist_ok=True)
    for paper in (False, True):
        fig, outside = make_figure(xy_all, xy_emo, labels, df["V_pred"].to_numpy(), df["A_pred"].to_numpy(),
                                   numbers, tag, paper=paper)
        name = f"fig_parliament_map_{args.method}" + ("_paper" if paper else "") + ".png"
        fig.savefig(OUT / name, dpi=300 if paper else 250, bbox_inches="tight")
        plt.close(fig)
    numbers["share_points_outside_view"] = outside
    numbers["seconds"] = round(time.time() - t0, 1)
    (OUT / f"parliament_map_{args.method}.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
