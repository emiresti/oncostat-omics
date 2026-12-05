"""
RNA-Seq Normalization, Empirical Bayes Batch Correction (ComBat), and PCA Diagnostics.

Implements:
  1. DESeq2 Median-of-Ratios library-size normalization (Anders & Huber 2010; Love et al. 2014)
  2. Parametric Empirical Bayes ComBat location-scale batch correction (Johnson, Li & Rabinovic 2007)
  3. SVD-based PCA with Batch R^2 & Biological Condition R^2 variance-decomposition metrics
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def deseq2_median_of_ratios(counts_df: pd.DataFrame) -> dict:
    """
    Compute DESeq2 median-of-ratios size factors and log2-normalized expression matrix.

    Parameters
    ----------
    counts_df : pd.DataFrame
        Raw integer count matrix (genes x samples).

    Returns
    -------
    dict with keys:
        size_factors : pd.Series (indexed by sample_id)
        norm_counts  : pd.DataFrame (genes x samples)
        log2_expr    : pd.DataFrame (genes x samples, log2(norm_counts + 1))
        library_sizes: pd.Series (total raw counts per sample)
    """
    K = counts_df.to_numpy(dtype=float)
    lib_sizes = np.sum(K, axis=0)

    # Geometric mean pseudo-reference across samples (only genes with strictly positive counts)
    with np.errstate(divide="ignore"):
        log_k = np.where(K > 0, np.log(K), np.nan)

    valid_genes = np.all(np.isfinite(log_k), axis=1)
    if np.sum(valid_genes) < 10:
        # Fallback: add small pseudocount if matrix is sparse
        log_k = np.log(K + 1.0)
        valid_genes = np.ones(K.shape[0], dtype=bool)

    geo_mean_log = np.mean(log_k[valid_genes], axis=1)
    log_ratios = log_k[valid_genes] - geo_mean_log[:, None]
    size_factors = np.exp(np.median(log_ratios, axis=0))
    # Normalize size factors so geometric mean equals 1.0
    size_factors = size_factors / np.exp(np.mean(np.log(np.clip(size_factors, 1e-8, None))))

    norm_counts = K / size_factors[None, :]
    log2_expr = np.log2(norm_counts + 1.0)

    return {
        "size_factors": pd.Series(size_factors, index=counts_df.columns, name="size_factor"),
        "norm_counts": pd.DataFrame(norm_counts, index=counts_df.index, columns=counts_df.columns),
        "log2_expr": pd.DataFrame(log2_expr, index=counts_df.index, columns=counts_df.columns),
        "library_sizes": pd.Series(lib_sizes, index=counts_df.columns, name="library_size"),
    }


def _it_sol(sdat: np.ndarray, g_hat: np.ndarray, d_hat: np.ndarray,
            g_bar: float, t2: float, a: float, b: float,
            conv: float = 1e-4, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Empirical Bayes fixed-point iterator for ComBat posterior (gamma*, delta^2*)."""
    n = np.sum(np.isfinite(sdat), axis=1)
    g_old = g_hat.copy()
    d_old = d_hat.copy()
    for _ in range(max_iter):
        g_new = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old)
        sum2 = np.sum((sdat - g_new[:, None]) ** 2, axis=1)
        d_new = (0.5 * sum2 + b) / (0.5 * n + a - 1.0)
        d_new = np.clip(d_new, 1e-4, 1e4)
        change = max(
            float(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8))),
            float(np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8))),
        )
        g_old, d_old = g_new, d_new
        if change < conv:
            break
    return g_old, d_old


def combat_empirical_bayes(
    expr_df: pd.DataFrame,
    batch: pd.Series | np.ndarray,
    condition: pd.Series | np.ndarray | None = None,
) -> dict:
    """
    Parametric Empirical Bayes ComBat location-scale batch correction
    (Johnson, Li & Rabinovic, Biostatistics 2007).

    Preserves biological covariates (e.g. Tumor vs Normal) in the design matrix while
    shrinking noisy gene-level batch location (gamma) and scale (delta^2) estimates
    toward cross-gene empirical priors.
    """
    Y = expr_df.to_numpy(dtype=float)  # G x N
    G, N = Y.shape
    batch_arr = np.asarray(batch)
    batches = list(dict.fromkeys(batch_arr.tolist()))

    if len(batches) < 2:
        return {
            "corrected": expr_df.copy(),
            "batch_effects": {},
            "batches": batches,
        }

    # Design matrix: batch indicators (no intercept) + optional biological covariate
    n_b = len(batches)
    B_design = np.zeros((N, n_b), dtype=float)
    batch_indices: list[np.ndarray] = []
    for j, b_val in enumerate(batches):
        idx = np.where(batch_arr == b_val)[0]
        batch_indices.append(idx)
        B_design[idx, j] = 1.0

    if condition is not None:
        cond_arr = np.asarray(condition)
        cond_levels = list(dict.fromkeys(cond_arr.tolist()))
        if len(cond_levels) >= 2:
            # Dummy columns for condition (drop first level to keep full rank with batch indicators)
            C_cols = [(cond_arr == lvl).astype(float)[:, None] for lvl in cond_levels[1:]]
            C_design = np.hstack(C_cols)
            X = np.hstack([B_design, C_design])
        else:
            C_design = np.zeros((N, 0))
            X = B_design
    else:
        C_design = np.zeros((N, 0))
        X = B_design

    # Step 1: OLS fit across all genes -> grand mean alpha_hat & biological effect beta_cond
    B_hat, _, _, _ = np.linalg.lstsq(X, Y.T, rcond=None)  # (p x G)
    B_hat = B_hat.T  # (G x p)
    n_per_batch = np.array([len(idx) for idx in batch_indices], dtype=float)
    grand_mean = (B_hat[:, :n_b] @ n_per_batch) / float(N)  # weighted grand mean (G,)

    # Pooled gene variance across residuals
    resid = Y - (X @ B_hat.T).T
    var_pooled = np.mean(resid ** 2, axis=1)
    var_pooled = np.clip(var_pooled, 1e-6, None)
    sd_pooled = np.sqrt(var_pooled)

    # Stand_mean = grand_mean + biological covariate effects (preserved!)
    stand_mean = np.tile(grand_mean[:, None], (1, N))
    if C_design.shape[1] > 0:
        cond_beta = B_hat[:, n_b:]  # G x c
        # Center biological covariate contribution around sample mean
        C_centered = C_design - np.mean(C_design, axis=0, keepdims=True)
        stand_mean += cond_beta @ C_centered.T

    # Step 2: Standardize data Z_ij = (Y_ij - stand_mean_ij) / sd_pooled_i
    Z = (Y - stand_mean) / sd_pooled[:, None]

    # Step 3: Estimate raw & Empirical Bayes shrunk batch parameters (gamma*, delta^2*)
    gamma_star = np.zeros((n_b, G))
    delta_star = np.ones((n_b, G))
    batch_summary = {}

    for j, idx in enumerate(batch_indices):
        Zb = Z[:, idx]
        g_hat = np.mean(Zb, axis=1)
        d_hat = np.var(Zb, axis=1, ddof=1)
        d_hat = np.clip(d_hat, 1e-4, None)

        # Hyperparameter method-of-moments (Normal prior for gamma, Inv-Gamma for delta^2)
        g_bar = float(np.mean(g_hat))
        t2 = float(max(np.var(g_hat, ddof=1), 1e-4))
        m_d = float(np.mean(d_hat))
        s2_d = float(max(np.var(d_hat, ddof=1), 1e-4))
        a_prior = (2.0 * s2_d + m_d * m_d) / s2_d
        b_prior = (m_d * s2_d + m_d ** 3) / s2_d

        g_post, d_post = _it_sol(Zb, g_hat, d_hat, g_bar, t2, a_prior, b_prior)
        gamma_star[j] = g_post
        delta_star[j] = d_post
        batch_summary[str(batches[j])] = {
            "n_samples": int(len(idx)),
            "mean_gamma_shift": round(float(np.mean(np.abs(g_post))), 4),
            "median_scale_factor": round(float(np.median(np.sqrt(d_post))), 4),
        }

    # Step 4: Adjust data back to original scale
    Z_adj = np.empty_like(Z)
    for j, idx in enumerate(batch_indices):
        Z_adj[:, idx] = (Z[:, idx] - gamma_star[j][:, None]) / np.sqrt(delta_star[j])[:, None]

    Y_corrected = Z_adj * sd_pooled[:, None] + stand_mean
    corrected_df = pd.DataFrame(Y_corrected, index=expr_df.index, columns=expr_df.columns)

    return {
        "corrected": corrected_df,
        "batch_effects": batch_summary,
        "batches": [str(b) for b in batches],
    }


def _eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Proportion of variance in `values` explained by categorical `groups` (R^2 / eta^2)."""
    grand = np.mean(values)
    ss_tot = float(np.sum((values - grand) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    ss_between = 0.0
    for g in np.unique(groups):
        sub = values[groups == g]
        if len(sub) > 0:
            ss_between += len(sub) * float((np.mean(sub) - grand) ** 2)
    return float(ss_between / ss_tot)


def compute_pca_diagnostics(
    expr_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
) -> dict:
    """
    Compute 2D PCA via centered SVD across samples and quantify variance explained by
    Sequencing Batch vs. Biological Condition (Tumor vs. Normal) on PC1 & PC2.
    """
    X = expr_df.to_numpy(dtype=float).T  # samples x genes
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X_centered, full_matrices=False)
    eigvals = (S ** 2) / max(X.shape[0] - 1, 1)
    total_var = float(np.sum(eigvals))
    var_ratio = eigvals / max(total_var, 1e-12)

    pc1 = U[:, 0] * S[0]
    pc2 = U[:, 1] * S[1] if U.shape[1] > 1 else np.zeros_like(pc1)

    clin = clinical_df.loc[expr_df.columns]
    batch_arr = clin["batch"].to_numpy()
    cond_arr = clin["condition"].to_numpy()

    # Weighted batch R^2 across top 2 PCs
    w1, w2 = float(var_ratio[0]), float(var_ratio[1]) if len(var_ratio) > 1 else 0.0
    w_sum = max(w1 + w2, 1e-9)
    batch_r2 = (w1 * _eta_squared(pc1, batch_arr) + w2 * _eta_squared(pc2, batch_arr)) / w_sum
    cond_r2 = (w1 * _eta_squared(pc1, cond_arr) + w2 * _eta_squared(pc2, cond_arr)) / w_sum

    points = []
    for i, sid in enumerate(expr_df.columns):
        row = clin.loc[sid]
        points.append({
            "sample_id": str(sid),
            "pc1": round(float(pc1[i]), 3),
            "pc2": round(float(pc2[i]), 3),
            "batch": str(row["batch"]),
            "condition": str(row["condition"]),
            "cohort": str(row["cohort"]),
        })

    return {
        "pc1_var_pct": round(w1 * 100.0, 2),
        "pc2_var_pct": round(w2 * 100.0, 2),
        "batch_r2_pct": round(batch_r2 * 100.0, 2),
        "condition_r2_pct": round(cond_r2 * 100.0, 2),
        "points": points,
    }
