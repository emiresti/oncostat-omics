# OncoStat-Omics

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-emiresti.github.io/oncostat--omics-0d9488?style=for-the-badge&labelColor=0f172a)](https://emiresti.github.io/oncostat-omics/)
[![Biostatistical Verification CI](https://github.com/emiresti/oncostat-omics/actions/workflows/ci.yml/badge.svg)](https://github.com/emiresti/oncostat-omics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0d9488.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/unit%20tests-14%2F14%20passing-10b981.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f172a.svg)](LICENSE)

**Empirical Bayes Multi-Omic Differential Expression, Pre-Ranked GSEA & Leakage-Free Prognostic Cox Survival Validation Suite**

OncoStat-Omics is an end-to-end translational biostatistics platform and auditable Python statistical library engineered to pharmaceutical / computational oncology standards (ICH E9 & TRIPOD Level 2b/3). Every statistical estimator—from DESeq2 normalization and ComBat Empirical Bayes batch harmonization to Smyth (2004) moderated *t*-statistics, Subramanian (2005) Pre-Ranked GSEA, and Breslow Elastic-Net Cox Proportional Hazards—is implemented transparently from first principles in vectorized NumPy/Pandas and verified by an automated mathematical test suite.

---

## Visual Overview

### 1. DESeq2 Normalization & Parametric ComBat Empirical Bayes Batch Harmonization
*Reduces sequencing-center variance (`Batch R²`: 65.6% → 1.3%, −98%) while preserving biological Tumor vs. Normal separation (`Condition R²`: 60.8%).*

![ComBat PCA Harmonization](docs/preview_combat_pca.png)

### 2. Smyth (2004) Limma Empirical Bayes Differential Expression & Variance Shrinkage
*Interactive 520-gene Volcano Plot (click any gene for single-gene survival drill-down), Empirical Bayes variance shrinkage toward prior `s₀²`, and `p`-value calibration diagnostics.*

![Volcano and Empirical Bayes Shrinkage](docs/preview_volcano_ebayes.png)

### 3. Leakage-Free External Survival Validation & Multivariable Cox PH Forest Plot
*Discovery 5-fold CV Elastic-Net Cox signature frozen and validated on untouched external patients (External C-index = `0.746 [0.70–0.80]`, Log-Rank `p = 8.98e-10`, 60-Month RMST Gain = `+24.34 mo`, Adjusted HR = `3.46`).*

![External Survival Validation and Forest Plot](docs/preview_survival_forest.png)

---

## Key Biostatistical Capabilities

| Analytical Stage | Methodology Implemented | Clinical / Translational Value |
|---|---|---|
| **1. RNA-Seq Normalization** | DESeq2 Median-of-Ratios size factors (`norm = K / s_j`) + `log2(norm + 1)` | Eliminates library-depth and RNA composition bias across samples |
| **2. Batch Harmonization** | Parametric Empirical Bayes **ComBat** (Johnson, Li & Rabinovic, *Biostatistics* 2007) | Collapses sequencing-center variance (`Batch R²`) while preserving Tumor/Normal biology |
| **3. Differential Expression** | **Smyth (2004) Limma Empirical Bayes** moderated *t*-test (`d₀`, `s₀²` via digamma/trigamma moment matching) | Stabilizes noisy small-sample gene variances and increases statistical power |
| **4. Multiple Testing Control** | **Benjamini–Hochberg FDR**, **Storey Adaptive `q`-value (`π₀`)**, Bonferroni FWER + *p*-value calibration histogram | Rigorously controls false discoveries across hundreds of simultaneous gene hypotheses |
| **5. Pathway Enrichment** | Weighted (`p=1`) **Pre-Ranked GSEA** (NES, permutation *p*, FDR, Leading-Edge, Mountain Plots) + Exact Hypergeometric **ORA** | Connects gene-level statistics to Hallmark oncology pathways (E2F, EMT, IFN/Immune, PI3K, p53, HRR) |
| **6. Prognostic Signature & Survival** | Leakage-free Discovery 5-Fold CV **Elastic-Net Cox PH** → Frozen External Validation (`KM` + Greenwood log-log 95% CI, exact Mantel–Haenszel **Log-Rank**, **60-Mo RMST**, **Multivariable Cox Forest Plot**, Bootstrap **Harrell's C-Index**, **IPCW Time-Dependent ROC 1y/3y/5y**, **Decision Curve Analysis**) | Demonstrates independent, out-of-sample prognostic clinical utility beyond Tumor Stage, Age, and TP53 status |
| **7. Reporting & Custom Data** | One-click **Executive PDF Statistical Analysis Report**, DE & Validation CSV exports, and **Custom RNA-Seq + Clinical CSV Upload** | Production translational workflow ready for biomarker committees & TCGA/GEO datasets |

---

## Quick Start

```bash
# 1. Run the mathematical & statistical unit test suite (14 tests)
python -m unittest discover -s tests -v

# 2. Launch the interactive web studio & REST API
python server.py
# Open http://127.0.0.1:8095
```

On Windows, you can also double-click `run_oncostat.bat`.

---

## Project Architecture

```text
oncostat-omics/
├── src/oncostat/
│   ├── math_utils.py              # Exact special functions: incomplete beta Student-t, chi2, digamma/trigamma, hypergeom
│   ├── cohort_simulator.py        # Biologically faithful NSCLC & TNBC RNA-Seq + Weibull-Cox cohort generator
│   ├── normalization.py           # DESeq2 Median-of-Ratios, ComBat Empirical Bayes, SVD PCA variance decomposition
│   ├── differential_expression.py # Smyth (2004) Limma Empirical Bayes moderated t-test, BH-FDR & Storey q-values
│   ├── pathway_enrichment.py      # Vectorized Pre-Ranked GSEA (Subramanian 2005) & exact Hypergeometric ORA
│   ├── biomarker_survival.py      # Penalized Breslow Cox PH, Greenwood KM, Log-Rank, RMST, IPCW ROC & DCA
│   ├── pipeline.py                # Leakage-free pipeline orchestrator, Table 1 builder & Custom CSV parser
│   └── pdf_report.py              # Publication-grade multi-page Executive PDF Biostatistics Report
├── tests/
│   └── test_oncostat.py           # 14 analytical & end-to-end biostatistics unit tests
├── web/                           # Editorial cBioPortal/Nature-style interactive SVG studio
├── server.py                      # Starlette + Uvicorn REST API
└── pyproject.toml
```

---

## REST API Endpoints

- `GET /api/health` — Service health & cohort registry
- `GET /api/analyze?cohort=nsclc_io&fdr=0.05&lfc=1.0&combat=true&max_genes=12` — Complete multi-stage statistical analysis payload
- `GET /api/gene/{symbol}` — Single-gene Tumor vs. Normal distribution + Kaplan–Meier survival & Cox HR
- `POST /api/upload` — Run full pipeline on custom `counts_csv` + `clinical_csv`
- `GET /api/report/pdf` — Download multi-page Executive Biostatistics PDF Report
- `GET /api/export/de.csv` & `GET /api/export/validation.csv` — Export tidy analysis tables

---

## Suggested CV / Resume Bullet Points

- **Built OncoStat-Omics**, an end-to-end Python translational biostatistics platform implementing DESeq2 normalization, parametric ComBat Empirical Bayes batch correction, and Smyth (2004) *limma* moderated *t*-tests with BH-FDR & Storey `π₀` control from first principles in vectorized NumPy/Pandas.
- Engineered a **leakage-free Elastic-Net Cox Proportional Hazards biomarker pipeline** (5-fold CV inside Discovery → frozen standardization, weights, and cutpoints evaluated on independent External Validation) incorporating Greenwood log-log Kaplan–Meier CIs, 60-month RMST, Multivariable Cox adjustment, Bootstrap Harrell's C-index, IPCW Time-Dependent ROC (1/3/5-yr), and Vickers–Elkin Decision Curve Analysis.
- Verified statistical accuracy with **14 automated unit tests** covering exact special functions, ComBat batch variance collapse, Empirical Bayes variance shrinkage, and hand-calculated Kaplan–Meier estimators; deployed via **Starlette/Uvicorn REST API** with interactive SVG visualizations and automated **Executive PDF Statistical Reporting**.
