"""
End-to-End Translational Biostatistics Pipeline Orchestrator + Table 1 Demographics
+ Custom CSV Cohort Loader.
"""

from __future__ import annotations
import io
import time
import numpy as np
import pandas as pd

from .cohort_simulator import generate_oncology_cohort, PATHWAY_GENES
from .normalization import deseq2_median_of_ratios, combat_empirical_bayes, compute_pca_diagnostics
from .differential_expression import limma_empirical_bayes_de
from .pathway_enrichment import run_preranked_gsea_and_ora
from .biomarker_survival import build_and_validate_signature


def build_table1_demographics(clinical_df: pd.DataFrame) -> list[dict]:
    """Generate clinical publication-standard Table 1 comparing Discovery vs. Validation cohorts."""
    disc = clinical_df[clinical_df["cohort"] == "Discovery"]
    val = clinical_df[clinical_df["cohort"] == "Validation"]
    overall = clinical_df

    def _fmt_mean_sd(series: pd.Series) -> str:
        if len(series) == 0:
            return "—"
        return f"{series.mean():.1f} ± {series.std():.1f}"

    def _fmt_n_pct(mask: pd.Series, total: int) -> str:
        if total == 0:
            return "—"
        c = int(mask.sum())
        return f"{c} ({100.0 * c / total:.1f}%)"

    def _fmt_med_iqr(series: pd.Series) -> str:
        if len(series) == 0:
            return "—"
        q25, q50, q75 = np.percentile(series.to_numpy(dtype=float), [25, 50, 75])
        return f"{q50:.1f} [{q25:.1f}–{q75:.1f}]"

    rows = [
        {"characteristic": "Total Samples (N)", "overall": str(len(overall)), "discovery": str(len(disc)), "validation": str(len(val))},
        {"characteristic": "Tumor Samples, n (%)", "overall": _fmt_n_pct(overall["condition"] == "Tumor", len(overall)), "discovery": _fmt_n_pct(disc["condition"] == "Tumor", len(disc)), "validation": _fmt_n_pct(val["condition"] == "Tumor", len(val))},
        {"characteristic": "Adjacent Normal Controls, n (%)", "overall": _fmt_n_pct(overall["condition"] == "Normal", len(overall)), "discovery": _fmt_n_pct(disc["condition"] == "Normal", len(disc)), "validation": _fmt_n_pct(val["condition"] == "Normal", len(val))},
        {"characteristic": "Age (years), Mean ± SD", "overall": _fmt_mean_sd(overall["age"]), "discovery": _fmt_mean_sd(disc["age"]), "validation": _fmt_mean_sd(val["age"])},
        {"characteristic": "Female Sex, n (%)", "overall": _fmt_n_pct(overall["sex"] == "Female", len(overall)), "discovery": _fmt_n_pct(disc["sex"] == "Female", len(disc)), "validation": _fmt_n_pct(val["sex"] == "Female", len(val))},
        {"characteristic": "Advanced Stage III/IV, n (%)", "overall": _fmt_n_pct(overall["stage_high"] == 1, len(overall)), "discovery": _fmt_n_pct(disc["stage_high"] == 1, len(disc)), "validation": _fmt_n_pct(val["stage_high"] == 1, len(val))},
        {"characteristic": "TP53 Mutated (Tumor), n (%)", "overall": _fmt_n_pct(overall["tp53_mut"] == 1, len(overall)), "discovery": _fmt_n_pct(disc["tp53_mut"] == 1, len(disc)), "validation": _fmt_n_pct(val["tp53_mut"] == 1, len(val))},
        {"characteristic": "Sequencing Batch Center_B, n (%)", "overall": _fmt_n_pct(overall["batch"] == "Center_B", len(overall)), "discovery": _fmt_n_pct(disc["batch"] == "Center_B", len(disc)), "validation": _fmt_n_pct(val["batch"] == "Center_B", len(val))},
        {"characteristic": "Follow-up OS (months), Median [IQR]", "overall": _fmt_med_iqr(overall.loc[overall["condition"] == "Tumor", "os_months"]), "discovery": _fmt_med_iqr(disc.loc[disc["condition"] == "Tumor", "os_months"]), "validation": _fmt_med_iqr(val.loc[val["condition"] == "Tumor", "os_months"])},
        {"characteristic": "OS Events Observed (Tumor), n (%)", "overall": _fmt_n_pct(overall.loc[overall["condition"] == "Tumor", "os_event"] == 1, int((overall["condition"] == "Tumor").sum())), "discovery": _fmt_n_pct(disc.loc[disc["condition"] == "Tumor", "os_event"] == 1, int((disc["condition"] == "Tumor").sum())), "validation": _fmt_n_pct(val.loc[val["condition"] == "Tumor", "os_event"] == 1, int((val["condition"] == "Tumor").sum()))},
    ]
    return rows


def run_full_pipeline(
    cohort_id: str = "nsclc_io",
    fdr_threshold: float = 0.05,
    lfc_threshold: float = 1.0,
    apply_combat: bool = True,
    max_sig_genes: int = 12,
    custom_dataset: dict | None = None,
) -> dict:
    """
    Execute the complete end-to-end biostatistical omics workflow:
      1. Raw RNA-Seq QC & DESeq2 Median-of-Ratios Normalization
      2. Empirical Bayes ComBat Batch Harmonization + Before/After PCA Decomposition
      3. Smyth (2004) Limma Empirical Bayes Differential Expression + BH-FDR / Storey q-values
      4. Pre-Ranked GSEA (NES/FDR/Mountain Curves) + Hypergeometric ORA
      5. Leakage-Free Penalized Cox Signature Discovery (5-Fold CV) & External Validation
    """
    t0 = time.perf_counter()

    dataset = custom_dataset if custom_dataset is not None else generate_oncology_cohort(cohort_id)
    counts_df: pd.DataFrame = dataset["counts"]
    clinical_df: pd.DataFrame = dataset["clinical"]
    gene_to_pathway: dict[str, str] = dataset["gene_to_pathway"]
    pathways: dict[str, list[str]] = dataset["pathways"]
    spec: dict = dataset["spec"]

    # Step 1: DESeq2 Median-of-Ratios Normalization
    norm = deseq2_median_of_ratios(counts_df)
    log2_raw = norm["log2_expr"]

    # Step 2: PCA Before Batch Correction + Empirical Bayes ComBat
    pca_before = compute_pca_diagnostics(log2_raw, clinical_df)
    combat = combat_empirical_bayes(
        log2_raw,
        batch=clinical_df.loc[log2_raw.columns, "batch"],
        condition=clinical_df.loc[log2_raw.columns, "condition"],
    )
    expr_active = combat["corrected"] if apply_combat else log2_raw
    pca_after = compute_pca_diagnostics(combat["corrected"], clinical_df)

    # Step 3: Smyth (2004) Limma Empirical Bayes Differential Expression (Discovery only!)
    de = limma_empirical_bayes_de(
        expr_active,
        clinical_df,
        gene_to_pathway=gene_to_pathway,
        fdr_threshold=fdr_threshold,
        lfc_threshold=lfc_threshold,
        cohort_filter="Discovery",
    )

    # Step 4: Pre-Ranked GSEA & Hypergeometric ORA
    enrichment = run_preranked_gsea_and_ora(de["table"], pathways, n_perm=700, seed=42)

    # Step 5: Leakage-Free Penalized Cox Risk Signature & External Validation
    survival = build_and_validate_signature(
        expr_active,
        clinical_df,
        de["table"],
        gene_to_pathway=gene_to_pathway,
        max_genes=max_sig_genes,
    )

    # QC summary stats
    lib_sizes = norm["library_sizes"]
    size_factors = norm["size_factors"]
    qc = {
        "n_genes": int(counts_df.shape[0]),
        "n_samples": int(counts_df.shape[1]),
        "median_library_size": int(round(float(lib_sizes.median()))),
        "min_library_size": int(round(float(lib_sizes.min()))),
        "max_library_size": int(round(float(lib_sizes.max()))),
        "size_factor_range": [round(float(size_factors.min()), 3), round(float(size_factors.max()), 3)],
        "combat_applied": bool(apply_combat),
        "batch_r2_before_pct": pca_before["batch_r2_pct"],
        "batch_r2_after_pct": pca_after["batch_r2_pct"],
        "batch_r2_reduction_pct": round(
            100.0 * max(pca_before["batch_r2_pct"] - pca_after["batch_r2_pct"], 0.0) / max(pca_before["batch_r2_pct"], 0.01),
            1,
        ),
        "condition_r2_before_pct": pca_before["condition_r2_pct"],
        "condition_r2_after_pct": pca_after["condition_r2_pct"],
        "batch_effects": combat["batch_effects"],
        "size_factor_samples": [
            {
                "sample_id": str(sid),
                "library_size": int(round(float(lib_sizes[sid]))),
                "size_factor": round(float(size_factors[sid]), 3),
                "batch": str(clinical_df.loc[sid, "batch"]),
            }
            for sid in counts_df.columns[:60]
        ],
    }

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "meta": {
            "cohort_id": spec["id"],
            "cohort_name": spec["name"],
            "cancer_type": spec["cancer_type"],
            "runtime_ms": runtime_ms,
            "parameters": {
                "fdr_threshold": fdr_threshold,
                "lfc_threshold": lfc_threshold,
                "apply_combat": apply_combat,
                "max_sig_genes": max_sig_genes,
            },
        },
        "table1": build_table1_demographics(clinical_df),
        "qc": qc,
        "pca_before": pca_before,
        "pca_after": pca_after,
        "de": de,
        "enrichment": enrichment,
        "survival": survival,
        # Keep in-memory DataFrames for fast single-gene inspection & CSV/PDF export
        "_internal": {
            "expr_active": expr_active,
            "clinical_df": clinical_df,
            "de_table": de["table"],
            "enrichment_table": enrichment["table"],
            "validation_scores_df": survival["validation_scores_df"],
        },
    }


def parse_custom_csvs(counts_csv_bytes: bytes, clinical_csv_bytes: bytes, name: str = "Uploaded Custom Cohort") -> dict:
    """
    Parse user-uploaded RNA-Seq raw counts CSV (rows=genes, first col=gene symbol, cols=sample_ids)
    and clinical CSV (required cols: sample_id, condition, os_months, os_event; optional: cohort, batch, age, sex, stage_high, tp53_mut).
    """
    counts_df = pd.read_csv(io.BytesIO(counts_csv_bytes), index_col=0)
    clinical_df = pd.read_csv(io.BytesIO(clinical_csv_bytes))

    if "sample_id" not in clinical_df.columns:
        raise ValueError("Clinical CSV must contain a 'sample_id' column.")
    clinical_df = clinical_df.set_index("sample_id")

    shared = [s for s in counts_df.columns if s in clinical_df.index]
    if len(shared) < 16:
        raise ValueError(f"Need at least 16 overlapping sample IDs between counts and clinical CSVs (found {len(shared)}).")

    counts_df = counts_df[shared].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    clinical_df = clinical_df.loc[shared].copy()

    # Validate / populate sensible defaults for optional covariates
    if "condition" not in clinical_df.columns:
        raise ValueError("Clinical CSV must contain a 'condition' column ('Tumor' / 'Normal').")
    if "os_months" not in clinical_df.columns or "os_event" not in clinical_df.columns:
        raise ValueError("Clinical CSV must contain 'os_months' and 'os_event' columns.")

    if "cohort" not in clinical_df.columns:
        n = len(clinical_df)
        clinical_df["cohort"] = ["Discovery" if i < int(n * 0.65) else "Validation" for i in range(n)]
    if "batch" not in clinical_df.columns:
        clinical_df["batch"] = "Center_A"
    if "age" not in clinical_df.columns:
        clinical_df["age"] = 62.0
    if "sex" not in clinical_df.columns:
        clinical_df["sex"] = "Female"
    if "stage" not in clinical_df.columns:
        clinical_df["stage"] = "Stage II"
    if "stage_high" not in clinical_df.columns:
        clinical_df["stage_high"] = clinical_df["stage"].astype(str).str.contains("III|IV|3|4", case=False).astype(int)
    if "subtype" not in clinical_df.columns:
        clinical_df["subtype"] = "Primary"
    if "tp53_mut" not in clinical_df.columns:
        clinical_df["tp53_mut"] = 0

    gene_to_pathway = {}
    for pw, members in PATHWAY_GENES.items():
        for g in members:
            gene_to_pathway[g] = pw

    return {
        "spec": {
            "id": "custom_upload",
            "name": name,
            "cancer_type": "User-Uploaded Clinical Omics Cohort",
        },
        "counts": counts_df,
        "clinical": clinical_df,
        "gene_to_pathway": gene_to_pathway,
        "pathways": PATHWAY_GENES,
    }
