"""
Realistic Multi-Omic Oncology Cohort Generator & Pathway Catalog.

Generates biologically faithful RNA-Seq raw count matrices + matched clinical survival
metadata for two landmark translational oncology cohorts:
  1. NSCLC-IO (Non-Small Cell Lung Cancer — Checkpoint + Targeted Biomarker Study)
     N = 300 patients (180 Discovery + 120 Independent External Validation), 520 genes
  2. TNBC-CR (Triple-Negative Breast Cancer — Chemoresistance & EMT Signature Study)
     N = 240 patients (144 Discovery + 96 Independent External Validation), 520 genes

Key statistical realism properties built in:
  - True Negative Binomial RNA-Seq count overdispersion (mean-variance relationship)
  - Sample-level sequencing depth (library size 0.55x–1.90x) & composition shifts
  - Two-center sequencing batch effects (additive log-location + multiplicative scale shifts)
    partially confounded across sites so ComBat Empirical Bayes batch correction has a genuine,
    quantifiable effect!
  - Eight curated Hallmark Oncology Pathways with realistic HGNC gene symbols and latent
    pathway co-expression covariance blocks
  - Weibull-Cox survival times driven by latent pathway hazard + clinical Stage + Age +
    TP53 status with independent non-informative right censoring (~42% censored)
"""

from __future__ import annotations
import numpy as np
import pandas as pd

PATHWAY_GENES: dict[str, list[str]] = {
    "HALLMARK_E2F_CELL_CYCLE": [
        "MKI67", "CDK1", "CCNB1", "CCNA2", "TOP2A", "BIRC5", "AURKA", "AURKB",
        "PLK1", "CDC20", "BUB1", "BUB1B", "MCM2", "MCM4", "MCM6", "E2F1",
        "FOXM1", "RRM2", "TYMS", "PCNA", "UBE2C", "KIF11", "KIF2C", "TTK",
        "CHEK1", "CENPA", "CENPE", "CENPF", "NUSAP1", "TPX2", "MELK", "PRC1",
    ],
    "HALLMARK_EMT_INVASION": [
        "VIM", "CDH2", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "FN1",
        "COL1A1", "COL3A1", "COL5A1", "MMP2", "MMP9", "MMP14", "LOX", "LOXL2",
        "POSTN", "FAP", "ACTA2", "SPARC", "THBS1", "THBS2", "TGFB1", "SERPINE1",
        "ITGB1", "ITGA5", "TAGLN", "TIMP1", "LUM", "DCN", "SFRP2", "CTHRC1",
    ],
    "HALLMARK_IFN_IMMUNE_CHECKPOINT": [
        "CD274", "PDCD1", "CTLA4", "LAG3", "TIGIT", "IFNG", "CXCL9", "CXCL10",
        "CXCL11", "STAT1", "IRF1", "GBP1", "GBP4", "IDO1", "GZMA", "GZMB",
        "PRF1", "CD8A", "CD8B", "CD3D", "CD3E", "HLA-DRA", "HLA-DQA1", "B2M",
        "TAP1", "TAP2", "PSMB9", "NKG7", "CCL5", "ICOS", "LCK", "ZAP70",
    ],
    "HALLMARK_PI3K_AKT_MTOR": [
        "PIK3CA", "PIK3CB", "AKT1", "AKT2", "MTOR", "RPTOR", "RICTOR", "RPS6KB1",
        "EIF4EBP1", "TSC1", "TSC2", "PTEN", "PDK1", "SGK1", "FOXO1", "FOXO3",
        "GSK3B", "MYC", "CCND1", "CDK4", "CDK6", "EIF4E", "HIF1A", "SLC2A1",
        "HK2", "LDHA", "PKM", "PFKFB3", "ACLY", "FASN", "SREBF1", "MDM2",
    ],
    "HALLMARK_P53_TUMOR_SUPPRESSOR": [
        "TP53", "CDKN1A", "CDKN2A", "BAX", "BBC3", "PMAIP1", "GADD45A", "GADD45B",
        "DDB2", "XPC", "SESN1", "SESN2", "BTG2", "FAS", "TNFRSF10B", "AEN",
        "ZMAT3", "RPS27L", "PHLDA3", "PERP", "TIGAR", "SCO2", "FDXR", "POLH",
        "RRM2B", "CCNG1", "PPM1D", "TP53I3", "EI24", "SFN", "NOTCH1", "LIF",
    ],
    "HALLMARK_ANGIOGENESIS_HYPOXIA": [
        "VEGFA", "VEGFB", "KDR", "FLT1", "ANGPT2", "TEK", "PECAM1", "CDH5",
        "ENG", "NRP1", "PGF", "ADM", "CA9", "EPO", "BNIP3", "BNIP3L",
        "NDRG1", "PDGFB", "PDGFRB", "ESM1", "DLL4", "NOTCH4", "VWF", "MCAM",
        "RGS5", "PROCR", "STC1", "SERPINB2", "EGLN3", "P4HA1", "PLOD1", "PLOD2",
    ],
    "HALLMARK_DNA_DAMAGE_HRR": [
        "BRCA1", "BRCA2", "RAD51", "RAD51C", "PALB2", "ATM", "ATR", "CHEK2",
        "BARD1", "BRIP1", "FANCA", "FANCD2", "FANCG", "XRCC2", "XRCC3", "MRE11",
        "RAD50", "NBN", "PARP1", "PARP2", "EXO1", "BLM", "WRN", "ERCC1",
        "MSH2", "MSH6", "MLH1", "PMS2", "RPA1", "RPA2", "LIG1", "POLD1",
    ],
    "HALLMARK_OXPHOS_METABOLISM": [
        "NDUFA1", "NDUFA4", "NDUFB8", "NDUFS1", "SDHA", "SDHB", "UQCRC1", "UQCRC2",
        "COX4I1", "COX5A", "COX6C", "COX7A2", "ATP5F1A", "ATP5F1B", "ATP5MC1", "ATP5PD",
        "CS", "IDH2", "IDH3A", "OGDH", "MDH2", "FH", "DLAT", "PDHA1",
        "CYCS", "VDAC1", "TOMM20", "TIMM23", "PPARGC1A", "TFAM", "CPT1A", "ACADM",
    ],
}

COHORT_SPECS = {
    "nsclc_io": {
        "id": "nsclc_io",
        "name": "NSCLC Precision Oncology Cohort (TCGA-LUAD / Validation Benchmark)",
        "cancer_type": "Non-Small Cell Lung Cancer (LUAD / LUSC)",
        "n_discovery": 180,
        "n_validation": 120,
        "n_bg_genes": 264,
        "seed": 202601,
        # Pathway mean log2-FC shifts in Tumor vs Normal (and prognostic hazard weights!)
        "pathway_de_shift": {
            "HALLMARK_E2F_CELL_CYCLE": +1.65,
            "HALLMARK_EMT_INVASION": +1.20,
            "HALLMARK_IFN_IMMUNE_CHECKPOINT": +0.85,
            "HALLMARK_PI3K_AKT_MTOR": +0.95,
            "HALLMARK_P53_TUMOR_SUPPRESSOR": -1.15,
            "HALLMARK_ANGIOGENESIS_HYPOXIA": +1.10,
            "HALLMARK_DNA_DAMAGE_HRR": +0.65,
            "HALLMARK_OXPHOS_METABOLISM": -0.95,
        },
        # True latent pathway log-hazard effects on patient overall survival
        "pathway_hazard": {
            "HALLMARK_E2F_CELL_CYCLE": +0.68,
            "HALLMARK_EMT_INVASION": +0.55,
            "HALLMARK_ANGIOGENESIS_HYPOXIA": +0.42,
            "HALLMARK_IFN_IMMUNE_CHECKPOINT": -0.58,  # Immune infiltration is protective!
            "HALLMARK_P53_TUMOR_SUPPRESSOR": -0.35,
        },
        "subtypes": ["LUAD-EGFR", "LUAD-KRAS", "LUSC"],
    },
    "tnbc_cr": {
        "id": "tnbc_cr",
        "name": "Triple-Negative Breast Cancer Chemoresistance Cohort (METABRIC Benchmark)",
        "cancer_type": "Triple-Negative Breast Cancer (TNBC)",
        "n_discovery": 144,
        "n_validation": 96,
        "n_bg_genes": 264,
        "seed": 202609,
        "pathway_de_shift": {
            "HALLMARK_E2F_CELL_CYCLE": +1.85,
            "HALLMARK_EMT_INVASION": +1.45,
            "HALLMARK_IFN_IMMUNE_CHECKPOINT": +1.05,
            "HALLMARK_PI3K_AKT_MTOR": +1.15,
            "HALLMARK_P53_TUMOR_SUPPRESSOR": -1.40,
            "HALLMARK_ANGIOGENESIS_HYPOXIA": +0.85,
            "HALLMARK_DNA_DAMAGE_HRR": -0.90,  # BRCAness / HRD down-regulation!
            "HALLMARK_OXPHOS_METABOLISM": -0.75,
        },
        "pathway_hazard": {
            "HALLMARK_EMT_INVASION": +0.74,
            "HALLMARK_PI3K_AKT_MTOR": +0.52,
            "HALLMARK_E2F_CELL_CYCLE": +0.48,
            "HALLMARK_IFN_IMMUNE_CHECKPOINT": -0.66,
            "HALLMARK_DNA_DAMAGE_HRR": -0.32,
        },
        "subtypes": ["Basal-Like 1", "Mesenchymal", "Immunomodulatory"],
    },
}


def get_gene_catalog(n_bg_genes: int = 264) -> tuple[list[str], dict[str, str]]:
    """Return ordered gene symbols and gene->pathway lookup."""
    genes: list[str] = []
    gene_to_pathway: dict[str, str] = {}
    for pw, members in PATHWAY_GENES.items():
        for g in members:
            if g not in gene_to_pathway:
                genes.append(g)
                gene_to_pathway[g] = pw
    for i in range(1, n_bg_genes + 1):
        sym = f"C{1 + (i % 22)}orf{100 + i}"
        genes.append(sym)
        gene_to_pathway[sym] = "BACKGROUND_NULL"
    return genes, gene_to_pathway


def generate_oncology_cohort(cohort_id: str = "nsclc_io", seed: int | None = None) -> dict:
    """
    Generate paired RNA-Seq raw counts DataFrame (genes x samples) and clinical metadata
    DataFrame with Discovery/Validation split, sequencing batch, Tumor/Normal condition,
    clinical covariates, and right-censored survival outcomes.
    """
    spec = COHORT_SPECS.get(cohort_id, COHORT_SPECS["nsclc_io"])
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)

    genes, gene_to_pathway = get_gene_catalog(spec["n_bg_genes"])
    n_genes = len(genes)
    n_disc = spec["n_discovery"]
    n_val = spec["n_validation"]
    n_total = n_disc + n_val

    sample_ids = (
        [f"DISC-{i+1:03d}" for i in range(n_disc)]
        + [f"VAL-{i+1:03d}" for i in range(n_val)]
    )
    cohort_split = np.array(["Discovery"] * n_disc + ["Validation"] * n_val)

    # Condition: ~72% Tumor, ~28% Adjacent Normal in Discovery (for DE); all Validation are Tumor for clinical prognosis!
    condition = np.empty(n_total, dtype=object)
    n_norm_disc = int(round(n_disc * 0.28))
    disc_cond = np.array(["Normal"] * n_norm_disc + ["Tumor"] * (n_disc - n_norm_disc))
    rng.shuffle(disc_cond)
    condition[:n_disc] = disc_cond
    condition[n_disc:] = "Tumor"

    # Two sequencing centers (Batch A vs Batch B) — mildly imbalanced to test ComBat properly
    batch = np.empty(n_total, dtype=object)
    for i in range(n_total):
        p_b = 0.58 if condition[i] == "Tumor" else 0.36
        if cohort_split[i] == "Validation":
            p_b = 0.50
        batch[i] = "Center_B" if rng.random() < p_b else "Center_A"

    # Clinical covariates
    age = np.clip(rng.normal(63.0, 9.8, size=n_total), 34, 86).round(1)
    sex = rng.choice(["Female", "Male"], size=n_total, p=[0.48, 0.52])
    stage_num = rng.choice([1, 2, 3, 4], size=n_total, p=[0.22, 0.30, 0.28, 0.20])
    stage_lbl = np.array([f"Stage {['I', 'II', 'III', 'IV'][s-1]}" for s in stage_num])
    stage_high = (stage_num >= 3).astype(int)
    subtype = rng.choice(spec["subtypes"], size=n_total)
    tp53_mut = (rng.random(n_total) < np.where(condition == "Tumor", 0.44, 0.02)).astype(int)

    # Latent biological pathway scores per patient (standard normal, shifted in Tumor)
    pathway_names = list(PATHWAY_GENES.keys())
    latent_pw = {pw: rng.normal(0.0, 1.0, size=n_total) for pw in pathway_names}

    # Baseline gene log2 mean expression (realistic dynamic range 5..12)
    base_mu_log2 = rng.uniform(5.2, 11.4, size=n_genes)

    # Batch effects: Center_B shifts gene means & scales dispersion noticeably
    batch_loc_shift = rng.normal(0.0, 0.72, size=n_genes)
    batch_scale_mult = np.exp(rng.normal(0.0, 0.22, size=n_genes))

    # Construct log2 expected expression matrix (genes x samples)
    log2_expr = np.tile(base_mu_log2[:, None], (1, n_total))
    is_tumor = (condition == "Tumor").astype(float)
    is_batch_b = (batch == "Center_B").astype(float)

    gene_dispersion = rng.uniform(0.08, 0.32, size=n_genes)
    # Give a few background genes tiny sample variance to showcase Empirical Bayes shrinkage!
    bg_start = n_genes - spec["n_bg_genes"]
    gene_dispersion[bg_start : bg_start + 35] = rng.uniform(0.03, 0.06, size=35)

    for g_idx, g_sym in enumerate(genes):
        pw = gene_to_pathway[g_sym]
        if pw != "BACKGROUND_NULL":
            de_mean = spec["pathway_de_shift"][pw]
            # Individual gene responsiveness within pathway (65% strong responders, 35% modest)
            loading = rng.uniform(0.65, 1.35) if (g_idx % 3 != 0) else rng.uniform(0.20, 0.55)
            log2_expr[g_idx] += is_tumor * (de_mean * loading)
            # Co-expression with latent pathway score (drives survival correlation!)
            log2_expr[g_idx] += latent_pw[pw] * (0.58 * loading)
        else:
            # Pure biological noise around null
            log2_expr[g_idx] += rng.normal(0.0, 0.28, size=n_total)

        # Apply Center_B batch location + scale shift
        noise = rng.normal(0.0, np.sqrt(gene_dispersion[g_idx]), size=n_total)
        noise = np.where(is_batch_b > 0.5, noise * batch_scale_mult[g_idx], noise)
        log2_expr[g_idx] += is_batch_b * batch_loc_shift[g_idx] + noise

    # Sample-specific sequencing depth (library size factor 0.58x .. 1.85x)
    true_size_factors = np.exp(rng.normal(0.0, 0.28, size=n_total))
    true_size_factors = np.clip(true_size_factors, 0.55, 1.95)

    # Convert log2 expression to Negative-Binomial-like integer RNA-Seq counts
    expected_counts = np.power(2.0, np.clip(log2_expr, 1.0, 15.5)) * true_size_factors[None, :]
    # Gamma-Poisson sampling for realistic overdispersed RNA-Seq counts
    nb_r = 1.0 / np.clip(gene_dispersion * 0.45, 0.02, 0.5)[:, None]
    gamma_rate = rng.gamma(shape=nb_r, scale=expected_counts / nb_r)
    raw_counts = rng.poisson(np.clip(gamma_rate, 0.1, 2e6)).astype(np.int64)

    # Generate Weibull-Cox survival outcomes for Tumor patients
    lin_pred = np.zeros(n_total)
    for pw, beta in spec["pathway_hazard"].items():
        lin_pred += beta * latent_pw[pw]
    lin_pred += 0.52 * stage_high + 0.022 * (age - 63.0) + 0.34 * tp53_mut
    # Standardize risk slightly for realistic 5-year oncology survival curves
    lin_pred = lin_pred - np.mean(lin_pred[condition == "Tumor"])

    # Weibull baseline: shape k = 1.25, median survival ~34 months
    weibull_k = 1.25
    baseline_scale = 38.0
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=n_total)
    true_time = baseline_scale * np.power(-np.log(u) / np.exp(lin_pred), 1.0 / weibull_k)
    censor_time = rng.uniform(14.0, 76.0, size=n_total)

    obs_time = np.minimum(true_time, censor_time)
    obs_time = np.clip(obs_time, 0.5, 72.0).round(2)
    event = (true_time <= censor_time).astype(int)
    # Normal controls have no cancer progression event
    event = np.where(condition == "Normal", 0, event)
    obs_time = np.where(condition == "Normal", 60.0, obs_time)

    counts_df = pd.DataFrame(raw_counts, index=genes, columns=sample_ids)
    clinical_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "cohort": cohort_split,
            "condition": condition,
            "batch": batch,
            "age": age,
            "sex": sex,
            "stage": stage_lbl,
            "stage_high": stage_high,
            "subtype": subtype,
            "tp53_mut": tp53_mut,
            "os_months": obs_time,
            "os_event": event,
        }
    ).set_index("sample_id")

    return {
        "spec": spec,
        "counts": counts_df,
        "clinical": clinical_df,
        "gene_to_pathway": gene_to_pathway,
        "pathways": PATHWAY_GENES,
    }
