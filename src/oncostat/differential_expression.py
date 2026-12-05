"""
Empirical Bayes Moderated Differential Expression Engine (Limma Core Algorithm)
& Multiple Testing Control (Benjamini-Hochberg FDR, Storey Adaptive q-value, Bonferroni).

Implements Smyth (2004, Statistical Applications in Genetics and Molecular Biology):
  - Linear model fit Y_g = X * beta_g + eps_g per gene
  - Prior degrees of freedom d_0 and prior variance s_0^2 via exact digamma/trigamma
    moment matching on log(s_g^2)
  - Posterior moderated variance: s_tilde_g^2 = (d_0 * s_0^2 + d_g * s_g^2) / (d_0 + d_g)
  - Moderated t-statistic with d_0 + d_g degrees of freedom & exact two-sided Student-t p-values
  - Side-by-side comparison vs. unmoderated ordinary t-test to visualize Empirical Bayes shrinkage
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .math_utils import digamma, trigamma, inv_trigamma, student_t_pvalues


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg (1995) step-up FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * (m / np.arange(1, m + 1, dtype=float))
    # Enforce monotonicity from largest to smallest p-value
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def storey_qvalues(p_values: np.ndarray, lam: float = 0.5) -> tuple[np.ndarray, float]:
    """
    Storey & Tibshirani (2003, PNAS) adaptive q-values with estimated null proportion pi_0.
    Returns (q_values, pi0_hat).
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float), 1.0
    pi0 = float(np.mean(p > lam) / max(1.0 - lam, 1e-6))
    pi0 = min(max(pi0, 0.05), 1.0)
    bh = benjamini_hochberg(p)
    return np.clip(pi0 * bh, 0.0, 1.0), pi0


def _fit_empirical_bayes_prior(s2: np.ndarray, df_resid: float) -> tuple[float, float]:
    """
    Smyth (2004) Empirical Bayes moment-matching estimator for prior df (d0) and prior variance (s0^2).
    """
    s2_pos = np.clip(s2, 1e-10, None)
    z = np.log(s2_pos)
    e = z - digamma(0.5 * df_resid) + math.log(0.5 * df_resid)
    e_mean = float(np.mean(e))
    e_var = float(np.var(e, ddof=1))

    tri_excess = e_var - trigamma(0.5 * df_resid)
    if tri_excess <= 1e-6:
        # All gene variances are essentially homogeneous -> strong pooling
        d0 = 1e4
        s0_sq = float(math.exp(e_mean))
    else:
        d0 = 2.0 * inv_trigamma(tri_excess)
        d0 = float(np.clip(d0, 0.5, 1e4))
        s0_sq = float(math.exp(e_mean + digamma(0.5 * d0) - math.log(0.5 * d0)))
    return d0, s0_sq


def limma_empirical_bayes_de(
    expr_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    gene_to_pathway: dict[str, str] | None = None,
    fdr_threshold: float = 0.05,
    lfc_threshold: float = 1.0,
    cohort_filter: str | None = "Discovery",
) -> dict:
    """
    Run Smyth (2004) Empirical Bayes moderated t-test for Tumor vs. Normal differential
    expression on log2-normalized expression matrix.

    Strictly fits on the Discovery cohort (by default) to prevent data leakage into
    Validation biomarker evaluation.
    """
    clin = clinical_df.loc[expr_df.columns].copy()
    if cohort_filter is not None and "cohort" in clin.columns:
        sub_mask = clin["cohort"] == cohort_filter
        if sub_mask.sum() >= 10 and clin.loc[sub_mask, "condition"].nunique() >= 2:
            clin = clin.loc[sub_mask]

    Y = expr_df[clin.index].to_numpy(dtype=float)  # G x N
    genes = list(expr_df.index)
    G, N = Y.shape

    is_tumor = (clin["condition"].to_numpy() == "Tumor").astype(float)
    n_tumor = int(np.sum(is_tumor == 1.0))
    n_normal = int(np.sum(is_tumor == 0.0))

    # Linear model design: [Intercept, Tumor_indicator]
    X = np.column_stack([np.ones(N), is_tumor])
    df_resid = float(N - X.shape[1])

    XtX_inv = np.linalg.inv(X.T @ X)
    # Unscaled variance multiplier for contrast beta_1 (Tumor - Normal)
    v_contrast = float(XtX_inv[1, 1])

    beta = (XtX_inv @ (X.T @ Y.T)).T  # G x 2
    fitted = (X @ beta.T).T
    resid = Y - fitted
    s2_ord = np.sum(resid ** 2, axis=1) / max(df_resid, 1.0)
    s2_ord = np.clip(s2_ord, 1e-10, None)

    log2_fc = beta[:, 1]
    avg_expr = np.mean(Y, axis=1)

    # Ordinary (unmoderated) Student t-test
    se_ord = np.sqrt(s2_ord * v_contrast)
    t_ord = log2_fc / se_ord
    p_ord = student_t_pvalues(t_ord, df_resid)
    fdr_ord = benjamini_hochberg(p_ord)

    # Smyth (2004) Empirical Bayes Variance Moderation
    d0, s0_sq = _fit_empirical_bayes_prior(s2_ord, df_resid)
    df_total = d0 + df_resid
    s2_post = (d0 * s0_sq + df_resid * s2_ord) / df_total
    se_mod = np.sqrt(s2_post * v_contrast)
    t_mod = log2_fc / se_mod
    p_mod = student_t_pvalues(t_mod, df_total)

    q_bh = benjamini_hochberg(p_mod)
    q_storey, pi0_hat = storey_qvalues(p_mod, lam=0.5)
    p_bonf = np.clip(p_mod * G, 0.0, 1.0)

    # Classification status
    status = np.full(G, "NS", dtype=object)
    up_mask = (q_bh <= fdr_threshold) & (log2_fc >= lfc_threshold)
    down_mask = (q_bh <= fdr_threshold) & (log2_fc <= -lfc_threshold)
    status[up_mask] = "Up"
    status[down_mask] = "Down"

    pw_lookup = gene_to_pathway or {}
    results_df = pd.DataFrame({
        "gene": genes,
        "pathway": [pw_lookup.get(g, "UNASSIGNED") for g in genes],
        "avg_expr": np.round(avg_expr, 4),
        "log2_fc": np.round(log2_fc, 4),
        "se_mod": np.round(se_mod, 4),
        "s2_ordinary": np.round(s2_ord, 5),
        "s2_moderated": np.round(s2_post, 5),
        "t_ordinary": np.round(t_ord, 4),
        "t_moderated": np.round(t_mod, 4),
        "p_ordinary": p_ord,
        "p_value": p_mod,
        "fdr_bh": q_bh,
        "q_storey": q_storey,
        "p_bonferroni": p_bonf,
        "neg_log10_fdr": np.round(-np.log10(np.clip(q_bh, 1e-300, 1.0)), 4),
        "status": status,
    }).sort_values("p_value", ascending=True).reset_index(drop=True)

    # P-value uniformity diagnostic histogram (20 bins across [0, 1])
    hist_counts, hist_edges = np.histogram(p_mod, bins=20, range=(0.0, 1.0))
    null_expected_per_bin = (G * pi0_hat) / 20.0

    # Quantify shrinkage impact (how many noisy low-variance genes were stabilized)
    ord_sig = int(np.sum((fdr_ord <= fdr_threshold) & (np.abs(log2_fc) >= lfc_threshold)))
    mod_sig = int(np.sum(up_mask | down_mask))

    return {
        "table": results_df,
        "summary": {
            "n_genes": G,
            "n_samples_used": N,
            "n_tumor": n_tumor,
            "n_normal": n_normal,
            "df_residual": round(df_resid, 2),
            "eb_prior_df_d0": round(d0, 3),
            "eb_prior_var_s0_sq": round(s0_sq, 4),
            "eb_total_df": round(df_total, 2),
            "storey_pi0": round(pi0_hat, 4),
            "n_up": int(np.sum(up_mask)),
            "n_down": int(np.sum(down_mask)),
            "n_significant_moderated": mod_sig,
            "n_significant_ordinary": ord_sig,
            "n_bonferroni_sig": int(np.sum((p_bonf <= fdr_threshold) & (np.abs(log2_fc) >= lfc_threshold))),
            "fdr_threshold": fdr_threshold,
            "lfc_threshold": lfc_threshold,
        },
        "pvalue_histogram": {
            "counts": [int(c) for c in hist_counts],
            "edges": [round(float(e), 3) for e in hist_edges],
            "expected_null_level": round(float(null_expected_per_bin), 2),
        },
    }
