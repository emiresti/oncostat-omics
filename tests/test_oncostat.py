"""
Rigorous Mathematical & Biostatistical Unit Test Suite for OncoStat-Omics.

Validates exact analytical identities, statistical guarantees, numerical precision,
anti-leakage discipline, and end-to-end PDF/pipeline integrity.
"""

from __future__ import annotations
import math
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oncostat.math_utils import (
    norm_cdf,
    norm_ppf,
    student_t_two_sided_p,
    chi2_sf,
    digamma,
    trigamma,
    inv_trigamma,
    hypergeom_sf,
)
from oncostat.normalization import deseq2_median_of_ratios, combat_empirical_bayes, compute_pca_diagnostics
from oncostat.differential_expression import benjamini_hochberg, storey_qvalues, limma_empirical_bayes_de
from oncostat.biomarker_survival import kaplan_meier, log_rank_test, rmst_difference, fit_cox_ph, harrell_c_index
from oncostat.pipeline import run_full_pipeline
from oncostat.pdf_report import generate_biostatistics_pdf


class TestSpecialMathFunctions(unittest.TestCase):
    def test_normal_cdf_and_ppf_identities(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=10)
        self.assertAlmostEqual(norm_cdf(1.9599639845), 0.975, places=7)
        self.assertAlmostEqual(norm_ppf(0.975), 1.9599639845, places=6)
        self.assertAlmostEqual(norm_ppf(0.025), -1.9599639845, places=6)

    def test_student_t_exact_reference_values(self):
        # Critical value t_{0.975, df=10} = 2.22813885 -> two-sided p = 0.05
        self.assertAlmostEqual(student_t_two_sided_p(2.22813885, 10.0), 0.05, places=5)
        # Critical value t_{0.995, df=30} = 2.75000 -> two-sided p = 0.01
        self.assertAlmostEqual(student_t_two_sided_p(2.75000, 30.0), 0.01, places=4)
        self.assertAlmostEqual(student_t_two_sided_p(0.0, 25.0), 1.0, places=10)

    def test_chi2_sf_exact_values(self):
        # Chi2(df=1) = 3.8414588 -> p = 0.05
        self.assertAlmostEqual(chi2_sf(3.8414588, 1.0), 0.05, places=5)
        # Chi2(df=2) = 5.9914645 -> exp(-5.9914645/2) = 0.05
        self.assertAlmostEqual(chi2_sf(5.9914645, 2.0), 0.05, places=5)

    def test_digamma_trigamma_and_inverse(self):
        # psi(1) = -gamma = -0.5772156649, psi_1(1) = pi^2 / 6 = 1.6449340668
        self.assertAlmostEqual(digamma(1.0), -0.5772156649, places=6)
        self.assertAlmostEqual(trigamma(1.0), math.pi ** 2 / 6.0, places=6)
        for target_x in [0.6, 2.5, 12.0]:
            y = trigamma(target_x)
            recovered = inv_trigamma(y)
            self.assertAlmostEqual(recovered, target_x, places=4)

    def test_hypergeometric_exact_tail(self):
        # Population 20, 5 pathway genes, 4 drawn, overlap >= 4 -> C(5,4)*C(15,0)/C(20,4) = 5 / 4845
        self.assertAlmostEqual(hypergeom_sf(4, 20, 5, 4), 5.0 / 4845.0, places=10)


class TestNormalizationAndComBat(unittest.TestCase):
    def test_deseq2_exact_size_factor_recovery(self):
        rng = np.random.default_rng(7)
        base = rng.integers(50, 500, size=(60, 1))
        true_sf = np.array([0.5, 1.0, 2.0, 1.0, 0.5, 2.0])
        counts = pd.DataFrame(
            np.round(base * true_sf[None, :]),
            index=[f"G{i}" for i in range(60)],
            columns=[f"S{j}" for j in range(6)],
        )
        res = deseq2_median_of_ratios(counts)
        sf = res["size_factors"].to_numpy()
        # Ratio between S2 (2.0) and S0 (0.5) must equal 4.0
        self.assertAlmostEqual(sf[2] / sf[0], 4.0, places=2)
        self.assertAlmostEqual(sf[2] / sf[1], 2.0, places=2)

    def test_combat_collapses_batch_variance_and_preserves_biology(self):
        rng = np.random.default_rng(11)
        G, N = 80, 60
        cond = np.array(["Normal"] * 30 + ["Tumor"] * 30)
        batch = np.array((["Center_A"] * 15 + ["Center_B"] * 15) * 2)
        Y = rng.normal(8.0, 0.4, size=(G, N))
        # Strong biology on first 20 genes
        Y[:20, cond == "Tumor"] += 2.0
        # Massive batch effect on all genes in Center_B
        Y[:, batch == "Center_B"] += rng.normal(0.0, 1.8, size=(G, 1))

        df = pd.DataFrame(Y, index=[f"G{i}" for i in range(G)], columns=[f"S{j}" for j in range(N)])
        clin = pd.DataFrame({"batch": batch, "condition": cond, "cohort": "Discovery"}, index=df.columns)

        pca_pre = compute_pca_diagnostics(df, clin)
        corr = combat_empirical_bayes(df, batch=batch, condition=cond)["corrected"]
        pca_post = compute_pca_diagnostics(corr, clin)

        self.assertGreater(pca_pre["batch_r2_pct"], 25.0)
        self.assertLess(pca_post["batch_r2_pct"], 3.0)
        # Biological Tumor-Normal mean diff on gene 0 must remain ~2.0!
        diff_post = float(corr.iloc[0, cond == "Tumor"].mean() - corr.iloc[0, cond == "Normal"].mean())
        self.assertAlmostEqual(diff_post, 2.0, delta=0.35)


class TestDifferentialExpression(unittest.TestCase):
    def test_bh_fdr_monotonicity_and_bounds(self):
        p = np.array([0.001, 0.04, 0.03, 0.50, 0.90])
        q = benjamini_hochberg(p)
        self.assertTrue(np.all((q >= 0.0) & (q <= 1.0)))
        self.assertTrue(np.all(q >= p - 1e-12))
        order = np.argsort(p)
        self.assertTrue(np.all(np.diff(q[order]) >= -1e-12))

    def test_storey_pi0_on_uniform_null(self):
        p = np.linspace(0.005, 0.995, 200)
        q, pi0 = storey_qvalues(p, lam=0.5)
        self.assertGreater(pi0, 0.90)
        self.assertLessEqual(pi0, 1.0)

    def test_empirical_bayes_shrinks_extreme_variances(self):
        rng = np.random.default_rng(99)
        G, N = 120, 24
        cond = np.array(["Normal"] * 12 + ["Tumor"] * 12)
        Y = rng.normal(7.0, 0.6, size=(G, N))
        # Make gene 0 artificially tiny variance and gene 1 huge variance
        Y[0] = 7.0 + rng.normal(0.0, 0.05, size=N)
        Y[1] = 7.0 + rng.normal(0.0, 3.0, size=N)
        df = pd.DataFrame(Y, index=[f"G{i}" for i in range(G)], columns=[f"S{j}" for j in range(N)])
        clin = pd.DataFrame({"condition": cond, "cohort": "Discovery"}, index=df.columns)
        res = limma_empirical_bayes_de(df, clin)
        tbl = res["table"].set_index("gene")
        # Shrinkage pulls tiny variance UP and huge variance DOWN toward s0^2!
        self.assertGreater(tbl.loc["G0", "s2_moderated"], tbl.loc["G0", "s2_ordinary"])
        self.assertLess(tbl.loc["G1", "s2_moderated"], tbl.loc["G1", "s2_ordinary"])
        self.assertGreater(res["summary"]["eb_total_df"], res["summary"]["df_residual"])


class TestSurvivalAndCox(unittest.TestCase):
    def test_kaplan_meier_hand_calculated_exact(self):
        # 5 patients: events at t=2, 5, 8; censored at t=3, 10
        # t=2: 1/5 -> S = 0.80
        # t=5: 1/3 -> S = 0.80 * (2/3) = 0.5333
        # t=8: 1/2 -> S = 0.5333 * (1/2) = 0.2667
        km = kaplan_meier(np.array([2, 3, 5, 8, 10]), np.array([1, 0, 1, 1, 0]))
        self.assertAlmostEqual(km["surv"][1], 0.80, places=3)
        self.assertAlmostEqual(km["surv"][2], 0.5333, places=3)
        self.assertAlmostEqual(km["surv"][3], 0.2667, places=3)
        self.assertEqual(km["median"], 8.0)
        for lo, s, hi in zip(km["ci_low"], km["surv"], km["ci_high"]):
            self.assertLessEqual(lo, s + 1e-6)
            self.assertGreaterEqual(hi, s - 1e-6)

    def test_log_rank_and_rmst_detect_survival_benefit(self):
        t_low = np.array([30, 36, 42, 48, 52, 55, 60, 60, 45, 50], dtype=float)
        e_low = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
        t_high = np.array([4, 6, 8, 10, 12, 15, 18, 20, 9, 14], dtype=float)
        e_high = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1])
        lr = log_rank_test(t_high, e_high, t_low, e_low)
        rmst = rmst_difference(t_low, e_low, t_high, e_high, tau=60.0)
        self.assertLess(lr["p_value"], 0.001)
        self.assertGreater(rmst["diff_months"], 25.0)

    def test_cox_ph_recovers_positive_hazard_and_c_index(self):
        rng = np.random.default_rng(2026)
        n = 160
        x = rng.normal(0.0, 1.0, size=(n, 1))
        u = rng.uniform(1e-5, 1.0 - 1e-5, size=n)
        t = -np.log(u) / np.exp(1.1 * x[:, 0]) * 24.0
        e = (t < 40.0).astype(int)
        t = np.minimum(t, 40.0)
        fit = fit_cox_ph(x, t, e, ["biomarker"], l2=0.01)
        self.assertAlmostEqual(fit["beta"][0], 1.1, delta=0.35)
        c = harrell_c_index(t, e, x[:, 0])
        self.assertGreater(c, 0.72)


class TestEndToEndPipelineAndPDF(unittest.TestCase):
    def test_full_pipeline_nsclc_and_pdf_generation(self):
        res = run_full_pipeline("nsclc_io")
        # ComBat should sharply reduce batch R^2
        self.assertLess(res["qc"]["batch_r2_after_pct"], res["qc"]["batch_r2_before_pct"] * 0.25)
        # Significant DE genes detected
        self.assertGreater(res["de"]["summary"]["n_significant_moderated"], 40)
        # Top pathway GSEA strong enrichment
        enr_df = res["enrichment"]["table"]
        self.assertGreater(float(enr_df["nes"].abs().max()), 1.5)
        # External validation demonstrates meaningful prognostic stratification
        val = res["survival"]["validation"]
        self.assertGreater(val["c_index"]["c_index"], 0.65)
        self.assertLess(val["log_rank"]["p_value"], 0.05)
        # PDF compiles cleanly to valid PDF binary header
        pdf_bytes = generate_biostatistics_pdf(res)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 4000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
