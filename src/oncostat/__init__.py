"""OncoStat-Omics: Empirical Bayes Multi-Omic Biostatistics & Survival Validation Suite."""

from .pipeline import run_full_pipeline, parse_custom_csvs
from .cohort_simulator import COHORT_SPECS, PATHWAY_GENES, generate_oncology_cohort
from .normalization import deseq2_median_of_ratios, combat_empirical_bayes, compute_pca_diagnostics
from .differential_expression import limma_empirical_bayes_de, benjamini_hochberg, storey_qvalues
from .pathway_enrichment import run_preranked_gsea_and_ora
from .biomarker_survival import (
    kaplan_meier,
    log_rank_test,
    rmst_difference,
    fit_cox_ph,
    harrell_c_index,
    time_dependent_roc_ipcw,
    build_and_validate_signature,
    inspect_single_gene,
)

__all__ = [
    "run_full_pipeline",
    "parse_custom_csvs",
    "COHORT_SPECS",
    "PATHWAY_GENES",
    "generate_oncology_cohort",
    "deseq2_median_of_ratios",
    "combat_empirical_bayes",
    "compute_pca_diagnostics",
    "limma_empirical_bayes_de",
    "benjamini_hochberg",
    "storey_qvalues",
    "run_preranked_gsea_and_ora",
    "kaplan_meier",
    "log_rank_test",
    "rmst_difference",
    "fit_cox_ph",
    "harrell_c_index",
    "time_dependent_roc_ipcw",
    "build_and_validate_signature",
    "inspect_single_gene",
]
