"""
Pathway Enrichment Engine:
  1. Fast Vectorized Pre-Ranked Gene Set Enrichment Analysis (GSEA; Subramanian et al., PNAS 2005)
     with exact weighted running Enrichment Score, NES, permutation p-values, BH-FDR,
     leading-edge gene extraction, and mountain-plot curve coordinates.
  2. Exact Over-Representation Analysis (ORA) via Hypergeometric / Fisher Exact test.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from .math_utils import hypergeom_sf
from .differential_expression import benjamini_hochberg


def _running_es(in_set_mask: np.ndarray, abs_scores: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Compute weighted (p=1) GSEA running enrichment score curve and peak."""
    N = len(abs_scores)
    n_hit = int(np.sum(in_set_mask))
    n_miss = N - n_hit
    if n_hit == 0 or n_miss == 0:
        return 0.0, 0, np.zeros(N, dtype=float)

    hit_weights = np.where(in_set_mask, abs_scores, 0.0)
    nr = float(np.sum(hit_weights))
    if nr <= 1e-12:
        hit_inc = np.where(in_set_mask, 1.0 / n_hit, 0.0)
    else:
        hit_inc = hit_weights / nr

    miss_dec = np.where(in_set_mask, 0.0, 1.0 / n_miss)
    running = np.cumsum(hit_inc - miss_dec)

    idx_max = int(np.argmax(running))
    idx_min = int(np.argmin(running))
    if abs(running[idx_max]) >= abs(running[idx_min]):
        return float(running[idx_max]), idx_max, running
    return float(running[idx_min]), idx_min, running


def run_preranked_gsea_and_ora(
    de_table: pd.DataFrame,
    pathways: dict[str, list[str]],
    n_perm: int = 800,
    seed: int = 42,
) -> dict:
    """
    Run both Pre-Ranked GSEA (ranked by Empirical Bayes moderated t-statistic) and
    Hypergeometric Over-Representation Analysis (ORA) across curated Hallmark pathways.
    """
    # Rank genes descending by moderated t-statistic
    ranked_df = de_table.sort_values("t_moderated", ascending=False).reset_index(drop=True)
    ranked_genes = ranked_df["gene"].tolist()
    gene_index = {g: i for i, g in enumerate(ranked_genes)}
    scores = ranked_df["t_moderated"].to_numpy(dtype=float)
    abs_scores = np.abs(scores)
    N = len(ranked_genes)

    sig_genes = set(de_table.loc[de_table["status"] != "NS", "gene"].tolist())
    n_sig_total = len(sig_genes)

    rng = np.random.default_rng(seed)
    rows = []
    curves = {}

    for pw_name, members in pathways.items():
        present = [g for g in members if g in gene_index]
        n_hit = len(present)
        if n_hit < 5 or n_hit >= N - 5:
            continue

        hit_idx = sorted(gene_index[g] for g in present)
        mask = np.zeros(N, dtype=bool)
        mask[hit_idx] = True

        es, peak_idx, running = _running_es(mask, abs_scores)

        # Leading-edge subset: hits before peak (if ES >= 0) or after peak (if ES < 0)
        if es >= 0:
            le_indices = [i for i in hit_idx if i <= peak_idx]
        else:
            le_indices = [i for i in hit_idx if i >= peak_idx]
        leading_edge = [ranked_genes[i] for i in le_indices]

        # Fast vectorized permutation null distribution (random subsets of size n_hit)
        null_es = np.empty(n_perm, dtype=float)
        miss_step = 1.0 / (N - n_hit)
        for b in range(n_perm):
            perm_idx = rng.choice(N, size=n_hit, replace=False)
            p_mask = np.zeros(N, dtype=bool)
            p_mask[perm_idx] = True
            hw = np.where(p_mask, abs_scores, 0.0)
            nr = float(np.sum(hw))
            inc = (hw / nr) if nr > 1e-12 else np.where(p_mask, 1.0 / n_hit, 0.0)
            rc = np.cumsum(inc - np.where(p_mask, 0.0, miss_step))
            mx = float(np.max(rc))
            mn = float(np.min(rc))
            null_es[b] = mx if abs(mx) >= abs(mn) else mn

        # Subramanian (2005) directional NES normalization
        if es >= 0:
            pos_null = null_es[null_es >= 0]
            mean_pos = float(np.mean(pos_null)) if len(pos_null) > 0 else 1e-6
            nes = es / max(mean_pos, 1e-6)
            perm_p = float((np.sum(null_es >= es) + 1) / (n_perm + 1))
        else:
            neg_null = null_es[null_es < 0]
            mean_neg = float(np.mean(np.abs(neg_null))) if len(neg_null) > 0 else 1e-6
            nes = es / max(mean_neg, 1e-6)
            perm_p = float((np.sum(null_es <= es) + 1) / (n_perm + 1))

        # Exact Hypergeometric ORA on significant DE genes
        overlap_genes = [g for g in present if g in sig_genes]
        k_ov = len(overlap_genes)
        ora_p = hypergeom_sf(k_ov, N, n_hit, n_sig_total)
        # Haldane-Anscombe corrected Odds Ratio
        a = k_ov + 0.5
        b_c = (n_hit - k_ov) + 0.5
        c_c = (n_sig_total - k_ov) + 0.5
        d_c = (N - n_hit - n_sig_total + k_ov) + 0.5
        odds_ratio = (a * d_c) / (b_c * c_c)

        display_name = pw_name.replace("HALLMARK_", "").replace("_", " ").title()
        rows.append({
            "pathway_id": pw_name,
            "pathway_name": display_name,
            "size": n_hit,
            "es": round(es, 4),
            "nes": round(nes, 4),
            "gsea_p": round(perm_p, 5),
            "direction": "Activated (Tumor ↑)" if es >= 0 else "Suppressed (Tumor ↓)",
            "leading_edge_count": len(leading_edge),
            "leading_edge_genes": leading_edge[:10],
            "ora_overlap": k_ov,
            "ora_odds_ratio": round(float(odds_ratio), 2),
            "ora_p": ora_p,
        })

        # Downsample running ES curve smoothly (~130 points) + exact hit positions for mountain plot
        step = max(1, N // 130)
        sample_idx = sorted(set(list(range(0, N, step)) + [peak_idx, N - 1]))
        curves[pw_name] = {
            "pathway_name": display_name,
            "n_total_genes": N,
            "peak_rank": peak_idx,
            "es": round(es, 4),
            "nes": round(nes, 4),
            "ranks": [int(i) for i in sample_idx],
            "running_es": [round(float(running[i]), 4) for i in sample_idx],
            "hit_ranks": [int(i) for i in hit_idx],
            "leading_edge_genes": leading_edge[:12],
        }

    res_df = pd.DataFrame(rows)
    if len(res_df) > 0:
        res_df["gsea_fdr"] = np.round(benjamini_hochberg(res_df["gsea_p"].to_numpy()), 5)
        res_df["ora_fdr"] = np.round(benjamini_hochberg(res_df["ora_p"].to_numpy()), 5)
        res_df = res_df.sort_values("nes", key=np.abs, ascending=False).reset_index(drop=True)

    return {
        "table": res_df,
        "curves": curves,
        "ranked_metric": {
            "min_t": round(float(np.min(scores)), 2),
            "max_t": round(float(np.max(scores)), 2),
            "zero_crossing_rank": int(np.argmin(np.abs(scores))),
        },
    }
