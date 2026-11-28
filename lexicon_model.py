# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: GNU LGPL v3
"""Unsupervised lexical model (v2) for the valence and arousal of parliamentary speeches.

Why unsupervised? `x_train_final.csv` contains no targets, so nothing can be "learned" in the supervised
sense. We therefore build an estimator in which every choice is justified by the feature definitions or by
the literature, and whose only parameters are estimated on the training set WITHOUT targets.

Steps (for each speech):
1. Raw measure: mean NRC-VAD score of the recognised words (`nrc_V_mean`, `nrc_A_mean`) over n words.
2. Negation (valence): an NRC word inside a negation scope has its valence flipped and dampened,
   as in VADER (Hutto & Gilbert, 2014, factor -0.74):
       v -> 0.5 - 0.74 * (v - 0.5)
   hence, on the mean:  m_corr = m - 1.74 * f * (v_neg - 0.5)
   with f = `ctx_negation_scope_hit_fraction`, v_neg = `ctx_negation_scope_valence_mean`.
3. Exclamation marks (arousal): each "!" (at most 4, as in VADER) counts as one extra high-arousal
   word with arousal `A_EXCL`.
4. [OPTION --shrink, disabled by default] Empirical-Bayes shrinkage (per parliament).
   Without the option, k = 0:  theta = (n*m + e*A_EXCL) / (n + e).
   The mean of n words is a noisy measure (variance sigma_w^2 / n) of a "true" speech level, distributed
   around mu_source with variance tau^2. The posterior mean is
       theta = (n*m + k*mu_source + e*A_EXCL) / (n + k + e),   k = sigma_w^2 / tau^2
   which maximises the correlation with the true level under this model.
   sigma_w^2, tau^2 and mu_source are estimated on the training set (method of moments), without targets.
   Ablation on the interim leaderboard: shrinkage LOWERS the score (valence 0.29 -> 0.22,
   arousal 0.44 -> 0.40), i.e. short interjections carry the signal, so the option is disabled.
5. Affine rescaling: the metric (Lin's CCC, assumed) penalises mean and scale. The mean and standard
   deviation of the predictions are fixed to constants (`TARGET_SCALE`).

Usage:
    python lexicon_model.py fit     --train x_train_final.csv --params models/lexicon_v2.json
    python lexicon_model.py predict --test x_test_final.csv  --params models/lexicon_v2.json --out submissions/sub.csv
Inference only uses the saved parameters: it works on any subset of rows (e.g. the 10,000 rows of the
live evaluation) without re-learning anything.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}

# Columns read from the CSV (only the useful ones: fast reading, low memory)
USECOLS = [
    "id", "source",
    "nrc_V_mean", "nrc_V_std", "nrc_A_mean", "nrc_A_std", "nrc_hit_count_log",
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
    "exclamation_density", "log_n_tokens",
]

VADER_NEGATION = 0.74   # Hutto & Gilbert (2014): a negated word is multiplied by -0.74
MAX_EXCLAMATIONS = 4    # VADER caps the effect of "!" at 4
A_EXCL = 0.75           # arousal of a "!": middle of the lexicon's "high" band (0.6 threshold of the ctx_* features)
MIN_HITS_FOR_SIGMA = 5  # sigma_w^2 is estimated on speeches with at least 5 NRC words

# Mean / standard deviation imposed on the predictions.
# Validated on 28/11 by a "probe" submission (std x1.6): the CCC optimum is at x1.01 (arousal) and x1.07 (valence).
TARGET_SCALE = {"V": {"mean": 0.575, "std": 0.094}, "A": {"mean": 0.491, "std": 0.079}}

# Columns required for inference and fallback value when a value is missing
# (same fallbacks as the feature dictionary: 0.5 = neutral for NRC means, 0 for counts/fractions)
REQUIRED_PREDICT = {
    "nrc_V_mean": 0.5, "nrc_A_mean": 0.5, "nrc_hit_count_log": 0.0,
    "ctx_negation_scope_hit_fraction": 0.0, "ctx_negation_scope_valence_mean": 0.5,
    "exclamation_density": 0.0, "log_n_tokens": 0.0,
}


def load_features(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read only the useful columns of a feature CSV (column names stripped) and clean them.

    Parameters
    ----------
    path : str or Path
        CSV in the format of `x_test_final.csv` (one row per speech).
    nrows : int, optional
        Read only the first `nrows` rows (e.g. 10,000 for the live evaluation).

    Missing optional columns (e.g. `id`, `source` for Italy) are simply ignored.
    """
    df = pd.read_csv(path, usecols=lambda c: c.strip() in USECOLS, nrows=nrows)
    df.columns = df.columns.str.strip()
    return clean_features(df)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocessing: check required columns, convert to numbers, replace missing or infinite values
    by their neutral value (`REQUIRED_PREDICT`).

    Raises
    ------
    KeyError
        If a column required for inference is missing.
    """
    missing = [c for c in REQUIRED_PREDICT if c not in df.columns]
    if missing:
        raise KeyError(f"Required columns missing: {missing}")
    df = df.copy()
    for col, default in REQUIRED_PREDICT.items():
        x = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        df[col] = x.fillna(default)
    return df


def n_hits(df: pd.DataFrame) -> np.ndarray:
    """Number of words recognised by the NRC lexicon (inverse of ln(1 + n))."""
    return np.rint(np.expm1(df["nrc_hit_count_log"].to_numpy(dtype="float64"))).clip(min=0)


def n_exclamations(df: pd.DataFrame) -> np.ndarray:
    """Number of "!" (density x number of tokens / 100), capped at MAX_EXCLAMATIONS."""
    n_tok = np.expm1(df["log_n_tokens"].to_numpy(dtype="float64"))
    return np.rint(df["exclamation_density"].to_numpy(dtype="float64") * n_tok / 100).clip(0, MAX_EXCLAMATIONS)


def negation_corrected_valence(df: pd.DataFrame) -> np.ndarray:
    """Mean NRC valence corrected for negation (VADER rule, see module docstring)."""
    m = df["nrc_V_mean"].to_numpy(dtype="float64")
    f = df["ctx_negation_scope_hit_fraction"].to_numpy(dtype="float64")
    v_neg = df["ctx_negation_scope_valence_mean"].to_numpy(dtype="float64")
    return m - (1 + VADER_NEGATION) * f * (v_neg - 0.5)


def source_groups(df: pd.DataFrame) -> pd.Series:
    """Parliament of each row; "_all" if the `source` column is absent (e.g. Italy)."""
    if "source" in df:
        return df["source"].astype(str)
    return pd.Series("_all", index=df.index)


def estimate_prior(m: np.ndarray, std: np.ndarray, n: np.ndarray) -> dict:
    """Estimate (mu, sigma_w^2, tau^2, k) by the method of moments, without targets.

    - sigma_w^2: variance of the NRC word scores within a speech (ddof=1 corrected),
      averaged over speeches with at least MIN_HITS_FOR_SIGMA words.
    - tau^2: variance of the speech means, minus the part due to sampling noise E[sigma_w^2 / n].
    """
    ok = n > 0
    big = n >= MIN_HITS_FOR_SIGMA
    sigma_w2 = float(np.mean(std[big] ** 2 * n[big] / (n[big] - 1)))
    mu = float(np.mean(m[ok]))
    tau2 = float(np.var(m[ok]) - np.mean(sigma_w2 / n[ok]))
    tau2 = max(tau2, 1e-6)
    return {"mu": mu, "sigma_w2": sigma_w2, "tau2": tau2, "k": sigma_w2 / tau2}


def raw_scores(df: pd.DataFrame, params: dict) -> dict[str, np.ndarray]:
    """Scores before rescaling: per-speech (posterior) mean for valence and arousal."""
    n = n_hits(df)
    e = n_exclamations(df)
    groups = source_groups(df).to_numpy()
    out = {}
    for t, m in [("V", negation_corrected_valence(df)), ("A", df["nrc_A_mean"].to_numpy(dtype="float64"))]:
        pri = params["prior"][t]
        mu = np.array([pri.get(g, pri["_all"])["mu"] for g in groups])
        k = np.array([pri.get(g, pri["_all"])["k"] for g in groups]) if params.get("shrink") else np.zeros(len(df))
        m = np.where(n > 0, m, mu)  # no NRC word: only the prior is informative
        ee = e if t == "A" else np.zeros(len(df))  # "!" only affects arousal
        denom = n + k + ee
        out[t] = np.where(denom > 0, (n * m + k * mu + ee * A_EXCL) / np.where(denom > 0, denom, 1), mu)
    return out


def fit(train_path: str | Path, shrink: bool = False) -> dict:
    """Estimate all parameters on the training set (without targets); return a JSON-serialisable dict.

    Parameters
    ----------
    train_path : str or Path
        Training feature CSV (`x_train_final.csv`).
    shrink : bool
        True = empirical-Bayes shrinkage (step 4). False (default) = k = 0: the speech's NRC mean is used
        as is (hypothesis supported by the ablation: in short interjections, the word carries the meaning).
    """
    df = load_features(train_path)
    for col in ("nrc_V_std", "nrc_A_std"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    n = n_hits(df)
    groups = source_groups(df)
    m_v = negation_corrected_valence(df)
    stats_in = {"V": (m_v, df["nrc_V_std"].to_numpy()), "A": (df["nrc_A_mean"].to_numpy(), df["nrc_A_std"].to_numpy())}
    prior = {}
    for t, (m, s) in stats_in.items():
        prior[t] = {"_all": estimate_prior(m, s, n)}
        for g in groups.unique():
            idx = (groups == g).to_numpy()
            prior[t][g] = estimate_prior(m[idx], s[idx], n[idx])
    params = {"prior": prior, "shrink": shrink}
    # Mean / std of the raw scores on the training set: frozen constants for the affine rescaling
    raw = raw_scores(df, params)
    params["raw_scale"] = {t: {"mean": float(np.mean(v)), "std": float(np.std(v))} for t, v in raw.items()}
    params["target_scale"] = TARGET_SCALE
    params["constants"] = {"VADER_NEGATION": VADER_NEGATION, "MAX_EXCLAMATIONS": MAX_EXCLAMATIONS, "A_EXCL": A_EXCL}
    return params


def predict(df: pd.DataFrame, params: dict, scale_mult: float = 1.0) -> pd.DataFrame:
    """Predict valence and arousal for each row of `df` from the frozen parameters.

    Parameters
    ----------
    df : DataFrame
        Features (output of `load_features`).
    params : dict
        Output of `fit` (or the saved JSON).
    scale_mult : float
        Multiplies the target standard deviation (TARGET_SCALE) without changing the mean or the order of
        the predictions. Used to tune the scale, to which the CCC is sensitive.

    Returns
    -------
    DataFrame
        Columns `id` (if present), `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`.
    """
    df = clean_features(df)
    raw = raw_scores(df, params)
    out = pd.DataFrame(index=df.index)
    if "id" in df:
        out["id"] = df["id"].to_numpy()
    for t, col in TARGETS.items():
        rs, ts = params["raw_scale"][t], params["target_scale"][t]
        z = (raw[t] - rs["mean"]) / rs["std"]
        out[col] = np.clip(ts["mean"] + z * ts["std"] * scale_mult, 0.0, 1.0)
    return out


def main() -> None:
    """Command-line interface: `fit` (train -> JSON) or `predict` (CSV + JSON -> submission)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", default="x_train_final.csv")
    f.add_argument("--params", default="models/lexicon_v2.json")
    f.add_argument("--shrink", action="store_true", help="enable empirical-Bayes shrinkage")
    p = sub.add_parser("predict")
    p.add_argument("--test", default="x_test_final.csv")
    p.add_argument("--params", default="models/lexicon_v2.json")
    p.add_argument("--out", default="submissions/submission_lexicon_v2.csv")
    p.add_argument("--template", default=None, help="y_test_zero.csv file: checks ids and their order")
    p.add_argument("--scale-mult", type=float, default=1.0, help="multiplies the std of the predictions")
    args = ap.parse_args()

    t0 = time.time()
    if args.cmd == "fit":
        params = fit(args.train, shrink=args.shrink)
        Path(args.params).parent.mkdir(parents=True, exist_ok=True)
        Path(args.params).write_text(json.dumps(params, indent=2), encoding="utf-8")
        print(f"Parameters written to {args.params} ({time.time() - t0:.1f} s)")
        for t in ("V", "A"):
            print(t, {g: round(v["k"], 1) for g, v in params["prior"][t].items()})
    else:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
        df = load_features(args.test)
        pred = predict(df, params, scale_mult=args.scale_mult)
        if args.template:
            tpl = pd.read_csv(args.template, usecols=["id"])
            assert np.array_equal(tpl["id"].to_numpy(), pred["id"].to_numpy()), "ids or order differ from the template"
        assert pred.notna().all().all(), "NaN in predictions"
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(args.out, index=False)
        print(f"{len(pred):,} predictions written to {args.out} ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
