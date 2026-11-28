# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: GNU LGPL v3
"""Unsupervised multi-view VALENCE model (team member's model, interim-leaderboard CCC 0.46).

The functions below are copied verbatim from the author's notebook (`distr.ipynb`, branch `Iago` of this repository);
only `predict_valence` was added: it runs the author's pipeline (steps 1-4) on the rows it receives.

Important property (documented in the paper): the model is *transductive*. Robust z-scores, the
empirical-Bayes global mean, the politeness de-biasing coefficients, the out-of-fold Ridge/HGB embedding
models and the final calibration (mean 0.50, std 0.08) are all computed on the batch being predicted,
without any target. Predictions for a row therefore depend slightly on the other rows of the batch.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def robust_zscore(series: pd.Series, clip_q: float = 0.005) -> np.ndarray:
    """Fill NaNs with median, winsorize tails, and standardize to mean=0, std=1."""
    arr = series.to_numpy(dtype=np.float64, copy=True)
    med = np.nanmedian(arr)
    if np.isnan(med):
        med = 0.0
    arr = np.where(np.isnan(arr), med, arr)

    low = np.quantile(arr, clip_q)
    high = np.quantile(arr, 1.0 - clip_q)
    arr = np.clip(arr, low, high)

    std = float(np.std(arr))
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def eb_shrink(values: np.ndarray, counts: np.ndarray, prior_k: float = 5.0) -> np.ndarray:
    """Empirical Bayes shrinkage toward the global mean for short utterances."""
    global_mean = float(np.mean(values))
    safe_counts = np.clip(counts, 0.0, None)
    weight = safe_counts / (safe_counts + prior_k)
    return weight * values + (1.0 - weight) * global_mean


def build_explicit_va_anchors(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build standardized, negation-corrected, shrunk Valence and Arousal scores
    from all interpretable families (A, B, F, G, H) in X_test_final.csv.
    Returns (z_v_explicit, z_a_explicit, reliability_weight).
    """
    hit_log = df["nrc_hit_count_log"].fillna(0.0).to_numpy(dtype=np.float64)
    n_hits = np.expm1(np.clip(hit_log, 0.0, 15.0))
    reliability_weight = n_hits / (n_hits + 5.0)

    # --- 1. Valence Anchor (Analytical Negation Inversion + EB Shrinkage + Etiquette Debias) ---
    v_raw = df["nrc_V_mean"].fillna(df["nrc_V_mean"].median()).to_numpy(dtype=np.float64)
    v_med = df["nrc_V_median"].fillna(df["nrc_V_median"].median()).to_numpy(dtype=np.float64)
    v_q10 = df["nrc_V_q10"].fillna(df["nrc_V_q10"].median()).to_numpy(dtype=np.float64)
    v_q90 = df["nrc_V_q90"].fillna(df["nrc_V_q90"].median()).to_numpy(dtype=np.float64)

    neg_hit_frac = df["ctx_negation_scope_hit_fraction"].fillna(0.0).to_numpy(dtype=np.float64)
    neg_v_mean = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype=np.float64)

    v_neg_corrected = v_raw - 0.85 * neg_hit_frac * (neg_v_mean - 0.5)
    v_core = 0.60 * v_neg_corrected + 0.25 * v_med + 0.15 * (0.5 * (v_q10 + v_q90))
    v_core_shrunk = eb_shrink(v_core, n_hits, prior_k=5.0)

    # Remove positive valence inflation correlated with formal address boilerplate
    addr_x = np.column_stack(
        [
            df["en_polite_address_density"].fillna(0.0).to_numpy(dtype=np.float64),
            df["native_address_density"].fillna(0.0).to_numpy(dtype=np.float64),
        ]
    )
    addr_x = addr_x - addr_x.mean(axis=0, keepdims=True)
    beta_addr, _, _, _ = np.linalg.lstsq(
        addr_x, v_core_shrunk - v_core_shrunk.mean(), rcond=None
    )
    beta_addr = np.clip(beta_addr, 0.0, None)
    v_debiased = v_core_shrunk - addr_x @ beta_addr

    v_tail_balance = (
        df["nrc_V_fraction_above_060"].fillna(0.0)
        - df["nrc_V_fraction_below_040"].fillna(0.0)
    )
    v_extreme_balance = (
        df["ctx_extreme_positive_fraction"].fillna(0.0)
        - df["ctx_extreme_negative_fraction"].fillna(0.0)
    )
    v_high_a_balance = (
        df["ctx_positive_high_arousal_fraction"].fillna(0.0)
        - df["ctx_negative_high_arousal_fraction"].fillna(0.0)
    )
    v_neg_flip = (
        df["ctx_negation_scope_negative_fraction"].fillna(0.0)
        - df["ctx_negation_scope_positive_fraction"].fillna(0.0)
    )
    en_frame_balance = (
        df["en_positive_frame_density"].fillna(0.0)
        - df["en_negative_frame_density"].fillna(0.0)
    )
    native_frame_balance = (
        df["native_positive_frame_density"].fillna(0.0)
        - df["native_negative_frame_density"].fillna(0.0)
    )
    parliament_stance = (
        df["en_cooperation_density"].fillna(0.0)
        + df["en_thanks_density"].fillna(0.0)
        - df["en_confrontation_density"].fillna(0.0)
    )
    audience_v = (
        df["native_applause_cue"].fillna(0.0)
        + 0.5 * df["native_laughter_cue"].fillna(0.0)
        - df["native_interruption_cue"].fillna(0.0)
    )
    contrast_pen = (
        df["en_contrast_density"].fillna(0.0)
        + df["native_contrast_density"].fillna(0.0)
    )
    mixed_damp = 1.0 - 0.15 * (
        df["ctx_mixed_valence_local_fraction"]
        .fillna(0.0)
        .clip(0.0, 1.0)
        .to_numpy(dtype=np.float64)
    )

    z_v_raw = (
        1.00 * robust_zscore(pd.Series(v_debiased))
        + 0.30 * robust_zscore(v_tail_balance)
        + 0.25 * robust_zscore(v_extreme_balance)
        + 0.20 * robust_zscore(v_high_a_balance)
        + 0.15 * robust_zscore(v_neg_flip)
        + 0.30 * robust_zscore(en_frame_balance)
        - 0.20 * robust_zscore(df["en_negative_positive_frame_ratio"])
        + 0.20 * robust_zscore(native_frame_balance)
        + 0.30 * robust_zscore(parliament_stance)
        + 0.08 * robust_zscore(audience_v)
        - 0.10 * robust_zscore(contrast_pen)
        + 0.12 * robust_zscore(df["nrc_D_mean"])
    ) * mixed_damp
    z_v_explicit = (z_v_raw - z_v_raw.mean()) / (z_v_raw.std() + 1e-12)

    # --- 2. Arousal Anchor (NRC A + Intensity/Urgency/Punctuation + Circumplex |z_V|) ---
    a_raw = df["nrc_A_mean"].fillna(df["nrc_A_mean"].median()).to_numpy(dtype=np.float64)
    a_med = df["nrc_A_median"].fillna(df["nrc_A_median"].median()).to_numpy(dtype=np.float64)
    a_q90 = df["nrc_A_q90"].fillna(df["nrc_A_q90"].median()).to_numpy(dtype=np.float64)

    a_core = 0.65 * a_raw + 0.20 * a_med + 0.15 * a_q90
    a_core_shrunk = eb_shrink(a_core, n_hits, prior_k=5.0)

    a_tail_balance = (
        df["nrc_A_fraction_above_060"].fillna(0.0)
        - df["nrc_A_fraction_below_040"].fillna(0.0)
    )
    a_intensity_lex = (
        df["en_intensifier_density"].fillna(0.0)
        + df["en_emphasis_density"].fillna(0.0)
        + df["en_certainty_density"].fillna(0.0)
        + df["native_certainty_density"].fillna(0.0)
        + df["en_obligation_density"].fillna(0.0)
        + df["native_obligation_density"].fillna(0.0)
    )
    a_calm_hedging = (
        df["en_downtoner_density"].fillna(0.0)
        + df["en_hedging_density"].fillna(0.0)
        + df["native_uncertainty_density"].fillna(0.0)
        + df["en_evidence_density"].fillna(0.0)
        + df["numeric_token_fraction"].fillna(0.0)
    )
    a_conflict_urgency = (
        df["en_confrontation_density"].fillna(0.0)
        + df["en_negative_frame_density"].fillna(0.0)
        + df["native_negative_frame_density"].fillna(0.0)
        + df["ctx_negative_high_arousal_fraction"].fillna(0.0)
    )
    a_punct_energy = (
        df["exclamation_density"].fillna(0.0)
        + 0.5 * df["question_density"].fillna(0.0)
        + df["repeated_punctuation_density"].fillna(0.0)
        + df["en_exclamation_sentence_fraction"].fillna(0.0)
        + df["native_exclamation_sentence_fraction"].fillna(0.0)
        + df["uppercase_word_fraction"].fillna(0.0)
        + 0.3 * df["interruption_cue_present"].fillna(0.0)
    )
    excl_delta = (
        df["exclamation_present"].fillna(0.0).to_numpy(dtype=np.float64)
        * (
            df["ctx_before_exclamation_arousal_mean"].fillna(0.5).to_numpy(dtype=np.float64)
            - a_raw
        )
    )

    z_a_raw = (
        1.00 * robust_zscore(pd.Series(a_core_shrunk))
        + 0.30 * robust_zscore(a_tail_balance)
        + 0.25 * robust_zscore(df["ctx_high_arousal_fraction"])
        + 0.20 * robust_zscore(df["ctx_lexical_emotional_magnitude_mean"])
        + 0.15 * robust_zscore(df["ctx_arousal_abs_neutral_q90"])
        + 0.15 * robust_zscore(df["ctx_intensifier_scope_hit_fraction"])
        + 0.12 * robust_zscore(df["ctx_intensifier_scope_magnitude_mean"])
        + 0.10 * robust_zscore(df["ctx_emotional_run_mean"])
        + 0.20 * robust_zscore(a_intensity_lex)
        - 0.15 * robust_zscore(a_calm_hedging)
        + 0.22 * robust_zscore(a_conflict_urgency)
        + 0.18 * robust_zscore(a_punct_energy)
        + 0.08 * robust_zscore(pd.Series(excl_delta))
        + 0.15 * robust_zscore(pd.Series(np.abs(z_v_explicit)))
    )
    z_a_explicit = (z_a_raw - z_a_raw.mean()) / (z_a_raw.std() + 1e-12)

    return z_v_explicit, z_a_explicit, reliability_weight


def multiview_embedding_denoise(
    x_emb: np.ndarray,
    z_target: np.ndarray,
    sample_weight: np.ndarray,
    label: str,
    n_splits: int = 5,
) -> np.ndarray:
    """
    Fit 5-fold OOF Ridge + HistGradientBoostingRegressor on the 178 embedding
    columns already inside X_test_final.csv (GloVe + Word SVD + Char SVD),
    weighted by speech reliability, to extract denoised semantic predictions.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=2026)
    oof_ridge = np.zeros(len(x_emb), dtype=np.float64)
    oof_hgb = np.zeros(len(x_emb), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(x_emb)):
        scaler = StandardScaler()
        x_tr_scaled = scaler.fit_transform(x_emb[tr_idx])
        x_va_scaled = scaler.transform(x_emb[va_idx])

        ridge = Ridge(alpha=1000.0)
        ridge.fit(x_tr_scaled, z_target[tr_idx], sample_weight=sample_weight[tr_idx])
        oof_ridge[va_idx] = ridge.predict(x_va_scaled)

        hgb = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=10.0,
            random_state=2026 + fold_idx,
        )
        hgb.fit(x_emb[tr_idx], z_target[tr_idx], sample_weight=sample_weight[tr_idx])
        oof_hgb[va_idx] = hgb.predict(x_emb[va_idx])

        corr_fold = float(np.corrcoef(z_target[va_idx], 0.5 * oof_ridge[va_idx] + 0.5 * oof_hgb[va_idx])[0, 1])
        print(f"[{label}] Fold {fold_idx + 1}/{n_splits} done | OOF corr with anchor: {corr_fold:.4f}")

    z_ridge = (oof_ridge - oof_ridge.mean()) / (oof_ridge.std() + 1e-12)
    z_hgb = (oof_hgb - oof_hgb.mean()) / (oof_hgb.std() + 1e-12)
    z_emb = 0.55 * z_ridge + 0.45 * z_hgb
    return (z_emb - z_emb.mean()) / (z_emb.std() + 1e-12)


def scale_and_clip(z_scores: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    """Map standardized scores to (target_mean, target_std) and clip to [0, 1]."""
    return np.clip(target_mean + target_std * z_scores, 0.0, 1.0)


def save_submission(
    sub_template: pd.DataFrame,
    v_pred: np.ndarray,
    a_pred: np.ndarray,
    output_path: str,
) -> None:
    """Validate and save submission CSV matching exact competition format."""
    out = sub_template.copy()
    out["valence_chunks_weighted_mean"] = np.nan_to_num(v_pred, nan=0.5)
    out["arousal_chunks_weighted_mean"] = np.nan_to_num(a_pred, nan=0.5)

    assert len(out) == 372812, "Row count mismatch!"
    assert out.isna().sum().sum() == 0, "NaN values detected!"

    out.to_csv(output_path, index=False)
    print(
        f"Saved {output_path} | "
        f"V(mean={out['valence_chunks_weighted_mean'].mean():.6f}, "
        f"std={out['valence_chunks_weighted_mean'].std():.6f}) | "
        f"A(mean={out['arousal_chunks_weighted_mean'].mean():.6f}, "
        f"std={out['arousal_chunks_weighted_mean'].std():.6f})"
    )


# Final calibration chosen by the author for Lin's CCC
VALENCE_TARGET_MEAN = 0.50
VALENCE_TARGET_STD = 0.08


def embedding_columns(df: pd.DataFrame) -> list:
    """Embedding / SVD columns, detected exactly as in the author's pipeline (here: the 50 glove_mean_* columns)."""
    return [c for c in df.columns
            if c.lower().startswith("glove_") or "tfidf" in c.lower() or "svd" in c.lower() or "emb" in c.lower()]


def predict_valence(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Run the author's valence pipeline on the rows of `df` (any number of rows, original order kept).

    Steps: (1) explicit anchor from families A, B, F, G, H; (2) out-of-fold Ridge + HGB denoising on the
    embedding columns; (3) reliability-adaptive blend alpha_i = 0.40 + 0.35 * w_i; (4) calibration to
    mean 0.50 / std 0.08 and clipping to [0, 1].

    Returns
    -------
    np.ndarray
        One valence prediction per row of `df`.
    """
    df = df.reset_index(drop=True)
    z_v_exp, _z_a_exp, rel_weight = build_explicit_va_anchors(df)
    emb_cols = embedding_columns(df)
    if not emb_cols:
        raise KeyError("No embedding column (glove_mean_*) found in the input.")
    x_emb = df[emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    z_v_emb = multiview_embedding_denoise(x_emb, z_v_exp, rel_weight, label="Valence", n_splits=n_splits)
    alpha_exp = 0.40 + 0.35 * rel_weight
    z_v_final = alpha_exp * z_v_exp + (1.0 - alpha_exp) * z_v_emb
    z_v_final = (z_v_final - z_v_final.mean()) / (z_v_final.std() + 1e-12)
    return scale_and_clip(z_v_final, target_mean=VALENCE_TARGET_MEAN, target_std=VALENCE_TARGET_STD)
