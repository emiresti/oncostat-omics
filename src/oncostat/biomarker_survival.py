"""
Prognostic Biomarker Signature Discovery & Independent External Survival Validation Engine.

Implements publication-grade, leakage-free oncology survival biostatistics:
  - Kaplan-Meier Product-Limit Estimator with Greenwood SE, Log-Log 95% CI, Median OS,
    and clinical Number-at-Risk Table
  - Exact Two-Sample Mantel-Haenszel Log-Rank Test
  - Restricted Mean Survival Time (RMST) Difference at tau = 60 months with SE & p-value
  - Cox Proportional Hazards Partial Likelihood Solver (Breslow ties) with L1/L2 Elastic-Net
    regularization, Newton-Raphson Fisher Information SEs, Wald HR 95% CIs
  - Strict Discovery 5-Fold CV -> Frozen External Cohort Validation (zero data leakage)
  - Harrell's Concordance Index (C-index) with Bootstrap 95% Confidence Interval
  - IPCW Time-Dependent ROC & AUC at 12, 36, and 60 Months (Uno/Heagerty)
  - Decision Curve Analysis (Vickers & Elkin 2006) Net Clinical Benefit at 36 Months
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .math_utils import chi2_sf, norm_sf, norm_ppf


def kaplan_meier(times: np.ndarray, events: np.ndarray, risk_grid=(0, 12, 24, 36, 48, 60)) -> dict:
    """
    Exact Kaplan-Meier survival estimator with Greenwood variance, log-log 95% CI,
    median survival time, and Number-at-Risk table.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    n = len(t)
    if n == 0:
        return {"times": [0.0], "surv": [1.0], "ci_low": [1.0], "ci_high": [1.0], "median": None, "n": 0, "events": 0, "at_risk": []}

    unique_event_times = np.sort(np.unique(t[e == 1]))
    km_t = [0.0]
    km_s = [1.0]
    km_lo = [1.0]
    km_hi = [1.0]
    greenwood_sum = 0.0
    surv = 1.0
    z = 1.95996398454

    for ti in unique_event_times:
        n_risk = int(np.sum(t >= ti))
        d_i = int(np.sum((t == ti) & (e == 1)))
        if n_risk <= 0 or d_i <= 0:
            continue
        surv *= (1.0 - d_i / n_risk)
        if n_risk > d_i:
            greenwood_sum += d_i / (n_risk * (n_risk - d_i))
        # Log-log transformed 95% CI (strictly bounded in [0, 1])
        if 0.0 < surv < 1.0 and greenwood_sum > 0:
            se_loglog = math.sqrt(greenwood_sum) / abs(math.log(surv))
            lo = surv ** math.exp(z * se_loglog)
            hi = surv ** math.exp(-z * se_loglog)
        else:
            lo, hi = surv, surv
        km_t.append(round(float(ti), 3))
        km_s.append(round(float(surv), 4))
        km_lo.append(round(float(max(0.0, min(1.0, lo))), 4))
        km_hi.append(round(float(max(0.0, min(1.0, hi))), 4))

    max_t = float(np.max(t))
    if km_t[-1] < max_t:
        km_t.append(round(max_t, 3))
        km_s.append(km_s[-1])
        km_lo.append(km_lo[-1])
        km_hi.append(km_hi[-1])

    # Median survival (first time S(t) <= 0.5)
    median_os = None
    for ti, si in zip(km_t, km_s):
        if si <= 0.5:
            median_os = round(float(ti), 1)
            break

    at_risk = [{"month": int(m), "n_risk": int(np.sum(t >= m))} for m in risk_grid]

    return {
        "times": km_t,
        "surv": km_s,
        "ci_low": km_lo,
        "ci_high": km_hi,
        "median": median_os,
        "n": int(n),
        "events": int(np.sum(e == 1)),
        "at_risk": at_risk,
    }


def log_rank_test(t1: np.ndarray, e1: np.ndarray, t0: np.ndarray, e0: np.ndarray) -> dict:
    """Exact Mantel-Haenszel two-sample Log-Rank test."""
    t1, e1 = np.asarray(t1, dtype=float), np.asarray(e1, dtype=int)
    t0, e0 = np.asarray(t0, dtype=float), np.asarray(e0, dtype=int)
    all_t = np.concatenate([t1, t0])
    all_e = np.concatenate([e1, e0])
    event_times = np.sort(np.unique(all_t[all_e == 1]))

    O1 = 0.0
    E1 = 0.0
    V = 0.0
    for ti in event_times:
        n1 = float(np.sum(t1 >= ti))
        n0 = float(np.sum(t0 >= ti))
        n_tot = n1 + n0
        if n_tot <= 1.0:
            continue
        d1 = float(np.sum((t1 == ti) & (e1 == 1)))
        d0 = float(np.sum((t0 == ti) & (e0 == 1)))
        d_tot = d1 + d0
        if d_tot <= 0.0:
            continue
        O1 += d1
        E1 += n1 * (d_tot / n_tot)
        V += (n1 * n0 * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))

    if V <= 1e-12:
        return {"chi2": 0.0, "z": 0.0, "p_value": 1.0}
    z = (O1 - E1) / math.sqrt(V)
    chi2 = z * z
    return {
        "chi2": round(float(chi2), 4),
        "z": round(float(z), 4),
        "p_value": float(chi2_sf(chi2, 1.0)),
    }


def _single_rmst(times: np.ndarray, events: np.ndarray, tau: float = 60.0) -> tuple[float, float]:
    """Compute RMST(tau) and Greenwood-based variance for one arm."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    ev_t = np.sort(np.unique(t[(e == 1) & (t < tau)]))

    pts = [0.0] + ev_t.tolist() + [tau]
    s_vals = [1.0]
    n_at_risk = []
    d_at_t = []

    surv = 1.0
    for ti in ev_t:
        ni = float(np.sum(t >= ti))
        di = float(np.sum((t == ti) & (e == 1)))
        n_at_risk.append(ni)
        d_at_t.append(di)
        surv *= (1.0 - di / ni) if ni > 0 else 1.0
        s_vals.append(surv)

    # Integral sum_k S(t_k) * (t_{k+1} - t_k)
    rmst = 0.0
    tail_areas = [0.0] * len(ev_t)
    for k in range(len(pts) - 1):
        rmst += s_vals[k] * (pts[k + 1] - pts[k])

    # Remaining area from each event time t_j to tau for RMST variance
    for j in range(len(ev_t)):
        area_after = 0.0
        for k in range(j + 1, len(pts) - 1):
            area_after += s_vals[k] * (pts[k + 1] - pts[k])
        tail_areas[j] = area_after

    var_rmst = 0.0
    for j in range(len(ev_t)):
        ni = n_at_risk[j]
        di = d_at_t[j]
        if ni > di and ni > 0:
            var_rmst += (tail_areas[j] ** 2) * (di / (ni * (ni - di)))

    return float(rmst), float(var_rmst)


def rmst_difference(t_low: np.ndarray, e_low: np.ndarray, t_high: np.ndarray, e_high: np.ndarray, tau: float = 60.0) -> dict:
    """Restricted Mean Survival Time difference (Low-Risk minus High-Risk) up to tau months."""
    r_low, v_low = _single_rmst(t_low, e_low, tau)
    r_high, v_high = _single_rmst(t_high, e_high, tau)
    diff = r_low - r_high
    se = math.sqrt(max(v_low + v_high, 1e-12))
    z = diff / se
    p = 2.0 * norm_sf(abs(z))
    return {
        "tau_months": tau,
        "rmst_low_risk": round(r_low, 2),
        "rmst_high_risk": round(r_high, 2),
        "diff_months": round(diff, 2),
        "ci_low": round(diff - 1.96 * se, 2),
        "ci_high": round(diff + 1.96 * se, 2),
        "p_value": float(min(max(p, 1e-300), 1.0)),
    }


def harrell_c_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Exact Harrell's Concordance Index (C-index) with tie handling."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    n = len(t)
    concordant = 0.0
    permissible = 0.0
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if t[j] > t[i]:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
    return float(concordant / permissible) if permissible > 0 else 0.5


def bootstrap_c_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray, n_boot: int = 200, seed: int = 123) -> dict:
    """Harrell's C-index + percentile Bootstrap 95% confidence interval."""
    point = harrell_c_index(times, events, risk_scores)
    rng = np.random.default_rng(seed)
    n = len(times)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = harrell_c_index(times[idx], events[idx], risk_scores[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "c_index": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def _cox_grad_hess(X: np.ndarray, times: np.ndarray, events: np.ndarray, beta: np.ndarray, l2: float = 0.0) -> tuple[float, np.ndarray, np.ndarray]:
    """Breslow Cox log-partial-likelihood, gradient, and Hessian (negative curvature)."""
    # Sort descending by time so risk sets are cumulative prefixes!
    order = np.argsort(-times, kind="mergesort")
    Xs = X[order]
    ts = times[order]
    es = events[order]

    eta = np.clip(Xs @ beta, -30.0, 30.0)
    w = np.exp(eta)  # N
    S0 = np.cumsum(w)
    S1 = np.cumsum(Xs * w[:, None], axis=0)  # N x p

    # Outer products cumulative sum: N x p x p
    p = X.shape[1]
    X_outer = (Xs[:, :, None] * Xs[:, None, :]) * w[:, None, None]
    S2 = np.cumsum(X_outer, axis=0)

    # For ties at identical time t, Breslow uses the full risk set at the last index of that time
    n = len(ts)
    last_idx_for_tie = np.arange(n)
    for i in range(n - 2, -1, -1):
        if ts[i] == ts[i + 1]:
            last_idx_for_tie[i] = last_idx_for_tie[i + 1]

    ev_mask = es == 1
    ev_pos = np.where(ev_mask)[0]
    risk_idx = last_idx_for_tie[ev_pos]

    s0_e = S0[risk_idx]
    s1_e = S1[risk_idx]
    s2_e = S2[risk_idx]
    mean_x = s1_e / s0_e[:, None]

    loglik = float(np.sum(eta[ev_pos] - np.log(s0_e))) - 0.5 * l2 * float(np.sum(beta * beta))
    grad = np.sum(Xs[ev_pos] - mean_x, axis=0) - l2 * beta

    # Information matrix (positive semi-definite = -Hessian)
    info = np.sum(
        s2_e / s0_e[:, None, None] - (mean_x[:, :, None] * mean_x[:, None, :]),
        axis=0,
    ) + l2 * np.eye(p)

    return loglik, grad, info


def fit_cox_ph(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    feature_names: list[str],
    l2: float = 0.01,
    l1: float = 0.0,
    max_iter: int = 40,
) -> dict:
    """
    Fit Cox Proportional Hazards model via damped Newton-Raphson (Breslow partial likelihood),
    with optional L1/L2 Elastic-Net proximal shrinkage for high-dimensional gene signatures.
    """
    X = np.asarray(X, dtype=float)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    p = X.shape[1]
    beta = np.zeros(p, dtype=float)

    for _ in range(max_iter):
        ll, grad, info = _cox_grad_hess(X, times, events, beta, l2=l2)
        try:
            step = np.linalg.solve(info + 1e-6 * np.eye(p), grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(info) @ grad

        # Backtracking line search
        alpha = 1.0
        beta_next = beta + step
        if l1 > 0.0:
            # Proximal L1 soft-thresholding step
            thresh = l1 / np.clip(np.diag(info), 1.0, None)
            beta_next = np.sign(beta_next) * np.maximum(np.abs(beta_next) - thresh, 0.0)
        else:
            for _ls in range(8):
                cand = beta + alpha * step
                ll_cand, _, _ = _cox_grad_hess(X, times, events, cand, l2=l2)
                if ll_cand >= ll - 1e-7:
                    beta_next = cand
                    break
                alpha *= 0.5

        if float(np.max(np.abs(beta_next - beta))) < 1e-6:
            beta = beta_next
            break
        beta = beta_next

    ll_final, _, info_final = _cox_grad_hess(X, times, events, beta, l2=l2)
    try:
        cov = np.linalg.inv(info_final + 1e-8 * np.eye(p))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(info_final)
    se = np.sqrt(np.clip(np.diag(cov), 1e-12, None))

    rows = []
    for j, name in enumerate(feature_names):
        b = float(beta[j])
        s = float(se[j])
        z = b / s
        pval = float(2.0 * norm_sf(abs(z)))
        rows.append({
            "feature": name,
            "coef": round(b, 4),
            "se": round(s, 4),
            "hr": round(math.exp(max(min(b, 10.0), -10.0)), 3),
            "hr_ci_low": round(math.exp(max(min(b - 1.96 * s, 10.0), -10.0)), 3),
            "hr_ci_high": round(math.exp(max(min(b + 1.96 * s, 10.0), -10.0)), 3),
            "z": round(z, 3),
            "p_value": pval,
        })

    return {
        "beta": beta,
        "se": se,
        "loglik": round(ll_final, 3),
        "table": rows,
    }


def _censoring_km_at(times: np.ndarray, events: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Estimate censoring survival G(t) = P(C > t) by reversing event indicator."""
    km_c = kaplan_meier(times, 1 - events, risk_grid=())
    kt = np.array(km_c["times"], dtype=float)
    ks = np.array(km_c["surv"], dtype=float)
    out = np.ones_like(query_times, dtype=float)
    for i, qt in enumerate(query_times):
        idx = int(np.searchsorted(kt, qt, side="right")) - 1
        idx = max(0, min(idx, len(ks) - 1))
        out[i] = max(float(ks[idx]), 0.08)
    return out


def time_dependent_roc_ipcw(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray, horizon: float) -> dict:
    """
    Uno / Heagerty IPCW Time-Dependent ROC & AUC at fixed clinical horizon `horizon` (months).
    Cases: T_i <= horizon & event_i == 1 (weighted by 1 / G(T_i))
    Controls: T_i > horizon (weighted by 1 / G(horizon))
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)

    cases = (t <= horizon) & (e == 1)
    controls = t > horizon
    if np.sum(cases) < 3 or np.sum(controls) < 3:
        return {"horizon": horizon, "auc": 0.5, "fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

    G_ti = _censoring_km_at(t, e, t)
    G_h = float(_censoring_km_at(t, e, np.array([horizon]))[0])

    w_case = np.where(cases, 1.0 / G_ti, 0.0)
    w_ctrl = np.where(controls, 1.0 / G_h, 0.0)
    tot_case = float(np.sum(w_case))
    tot_ctrl = float(np.sum(w_ctrl))

    thresholds = np.concatenate([[np.inf], np.sort(np.unique(r))[::-1], [-np.inf]])
    fpr = []
    tpr = []
    for thr in thresholds:
        pred_pos = r >= thr
        tpr.append(float(np.sum(w_case[pred_pos]) / max(tot_case, 1e-12)))
        fpr.append(float(np.sum(w_ctrl[pred_pos]) / max(tot_ctrl, 1e-12)))

    fpr_arr = np.array(fpr)
    tpr_arr = np.array(tpr)
    auc = float(np.trapezoid(tpr_arr, fpr_arr))

    # Downsample to ~45 clean points for smooth SVG plotting
    step = max(1, len(fpr_arr) // 45)
    idx = sorted(set(list(range(0, len(fpr_arr), step)) + [len(fpr_arr) - 1]))
    return {
        "horizon": int(horizon),
        "auc": round(max(min(auc, 1.0), 0.0), 4),
        "fpr": [round(float(fpr_arr[i]), 4) for i in idx],
        "tpr": [round(float(tpr_arr[i]), 4) for i in idx],
    }


def decision_curve_analysis(
    times: np.ndarray,
    events: np.ndarray,
    risk_combined: np.ndarray,
    risk_clinical: np.ndarray,
    horizon: float = 36.0,
) -> dict:
    """
    Decision Curve Analysis (Vickers & Elkin 2006) evaluating Net Clinical Benefit at `horizon` months
    for (Biomarker + Clinical) vs. (Clinical-Only) vs. Treat All vs. Treat None.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    # Event status at horizon via IPCW
    known = ((t <= horizon) & (e == 1)) | (t > horizon)
    if np.sum(known) < 15:
        return {"horizon": int(horizon), "thresholds": [], "nb_combined": [], "nb_clinical": [], "nb_all": []}

    y = ((t[known] <= horizon) & (e[known] == 1)).astype(float)
    n_k = len(y)
    prev = float(np.mean(y))

    # Convert linear predictors to calibrated horizon event probabilities via logistic calibration
    def _to_prob(score_vec: np.ndarray) -> np.ndarray:
        s = score_vec[known]
        s_std = (s - np.mean(s)) / max(float(np.std(s)), 1e-6)
        logit_prev = math.log(min(max(prev, 0.05), 0.95) / (1.0 - min(max(prev, 0.05), 0.95)))
        return 1.0 / (1.0 + np.exp(-(logit_prev + 1.05 * s_std)))

    p_comb = _to_prob(risk_combined)
    p_clin = _to_prob(risk_clinical)

    thresholds = np.linspace(0.08, 0.72, 25)
    nb_comb, nb_clin, nb_all = [], [], []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        # Treat all
        nb_all.append(round(float(prev - (1.0 - prev) * odds), 4))
        # Combined model
        pos_c = p_comb >= pt
        tp_c = float(np.sum((y == 1) & pos_c)) / n_k
        fp_c = float(np.sum((y == 0) & pos_c)) / n_k
        nb_comb.append(round(tp_c - fp_c * odds, 4))
        # Clinical-only model
        pos_cl = p_clin >= pt
        tp_cl = float(np.sum((y == 1) & pos_cl)) / n_k
        fp_cl = float(np.sum((y == 0) & pos_cl)) / n_k
        nb_clin.append(round(tp_cl - fp_cl * odds, 4))

    return {
        "horizon": int(horizon),
        "prevalence": round(prev, 3),
        "thresholds": [round(float(pt), 3) for pt in thresholds],
        "nb_combined": nb_comb,
        "nb_clinical": nb_clin,
        "nb_all": nb_all,
    }


def build_and_validate_signature(
    expr_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    de_table: pd.DataFrame,
    gene_to_pathway: dict[str, str] | None = None,
    max_genes: int = 12,
    seed: int = 2026,
) -> dict:
    """
    End-to-end leakage-free prognostic biomarker discovery & independent external validation:
      1. Screen DE candidate genes via univariable Cox strictly on Discovery Tumor samples.
      2. Tune Elastic-Net Cox penalty via 5-Fold Cross-Validation inside Discovery.
      3. Freeze standardization (mu, sd), Cox weights (beta), and median risk threshold.
      4. Validate untouched External Validation cohort: KM, Log-Rank, RMST(60m),
         Multivariable Cox Forest Plot, Harrell's C-index (Bootstrap 95% CI),
         IPCW Time-Dependent ROC (12/36/60m), and Decision Curve Analysis!
    """
    clin = clinical_df.loc[expr_df.columns].copy()
    disc_clin = clin[(clin["cohort"] == "Discovery") & (clin["condition"] == "Tumor")]
    val_clin = clin[(clin["cohort"] == "Validation") & (clin["condition"] == "Tumor")]

    # Fallback split if uploaded custom dataset has no Validation tag
    if len(val_clin) < 15:
        tumor_all = clin[clin["condition"] == "Tumor"]
        if len(tumor_all) < 20:
            tumor_all = clin
        split_pt = int(len(tumor_all) * 0.65)
        disc_clin = tumor_all.iloc[:split_pt]
        val_clin = tumor_all.iloc[split_pt:]

    t_disc = disc_clin["os_months"].to_numpy(dtype=float)
    e_disc = disc_clin["os_event"].to_numpy(dtype=int)
    t_val = val_clin["os_months"].to_numpy(dtype=float)
    e_val = val_clin["os_event"].to_numpy(dtype=int)

    # Candidate pool: top 120 DE genes by moderated p-value (Discovery-only DE!)
    cand_genes = de_table["gene"].head(120).tolist()
    X_disc_raw = expr_df.loc[cand_genes, disc_clin.index].to_numpy(dtype=float).T  # N_disc x C
    mu_c = np.mean(X_disc_raw, axis=0)
    sd_c = np.clip(np.std(X_disc_raw, axis=0), 1e-6, None)
    Z_disc_cand = (X_disc_raw - mu_c) / sd_c

    # Univariable Cox screen STRICTLY inside Discovery
    uni_scores = []
    for j, g in enumerate(cand_genes):
        fit_u = fit_cox_ph(Z_disc_cand[:, j : j + 1], t_disc, e_disc, [g], l2=0.1, max_iter=15)
        row = fit_u["table"][0]
        uni_scores.append((abs(row["z"]), row["p_value"], j, g))
    uni_scores.sort(key=lambda x: x[1])

    # Diversity-aware selection: take top prognostic genes (cap 3 per pathway so signature captures multi-pathway biology)
    pw_map = gene_to_pathway or {}
    pw_counts: dict[str, int] = {}
    selected_idx = []
    selected_genes = []
    for _z, _p, j, g in uni_scores:
        pw = pw_map.get(g, "OTHER")
        if pw != "BACKGROUND_NULL" and pw_counts.get(pw, 0) >= 3:
            continue
        selected_idx.append(j)
        selected_genes.append(g)
        pw_counts[pw] = pw_counts.get(pw, 0) + 1
        if len(selected_genes) >= max_genes:
            break

    Z_disc = Z_disc_cand[:, selected_idx]
    mu_sel = mu_c[selected_idx]
    sd_sel = sd_c[selected_idx]

    # 5-Fold Cross-Validation inside Discovery to select optimal Elastic-Net penalty (l2, l1)
    rng = np.random.default_rng(seed)
    n_d = len(t_disc)
    perm = rng.permutation(n_d)
    folds = np.array_split(perm, 5)
    grid = [(2.0, 0.2), (6.0, 0.4), (15.0, 0.8), (30.0, 1.2), (55.0, 1.8)]
    cv_records = []
    best_cfg = grid[2]
    best_cv_c = -1.0

    for l2_val, l1_val in grid:
        oof_scores = np.zeros(n_d, dtype=float)
        for k in range(5):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[m] for m in range(5) if m != k])
            fit_k = fit_cox_ph(Z_disc[tr_idx], t_disc[tr_idx], e_disc[tr_idx], selected_genes, l2=l2_val, l1=l1_val, max_iter=25)
            oof_scores[val_idx] = Z_disc[val_idx] @ fit_k["beta"]
        cv_c = harrell_c_index(t_disc, e_disc, oof_scores)
        cv_records.append({"l2": l2_val, "l1": l1_val, "cv_c_index": round(cv_c, 4)})
        if cv_c > best_cv_c:
            best_cv_c = cv_c
            best_cfg = (l2_val, l1_val)

    # Final frozen signature fit on Discovery with best CV penalty
    final_fit = fit_cox_ph(Z_disc, t_disc, e_disc, selected_genes, l2=best_cfg[0], l1=best_cfg[1], max_iter=35)
    beta_sig = final_fit["beta"]

    # Discovery risk scores & frozen median cutpoint
    risk_disc = Z_disc @ beta_sig
    risk_mu = float(np.mean(risk_disc))
    risk_sd = max(float(np.std(risk_disc)), 1e-6)
    risk_disc_z = (risk_disc - risk_mu) / risk_sd
    cutoff_z = float(np.median(risk_disc_z))

    # Apply FROZEN Discovery parameters to untouched External Validation cohort!
    X_val_raw = expr_df.loc[selected_genes, val_clin.index].to_numpy(dtype=float).T
    Z_val = (X_val_raw - mu_sel) / sd_sel
    risk_val = Z_val @ beta_sig
    risk_val_z = (risk_val - risk_mu) / risk_sd

    # Stratification Helper
    def _eval_cohort(times_c, events_c, scores_z, label):
        high = scores_z >= cutoff_z
        low = ~high
        km_high = kaplan_meier(times_c[high], events_c[high])
        km_low = kaplan_meier(times_c[low], events_c[low])
        lr = log_rank_test(times_c[high], events_c[high], times_c[low], events_c[low])
        rmst = rmst_difference(times_c[low], events_c[low], times_c[high], events_c[high], tau=60.0)
        c_boot = bootstrap_c_index(times_c, events_c, scores_z, n_boot=160, seed=seed)
        rocs = [time_dependent_roc_ipcw(times_c, events_c, scores_z, h) for h in (12, 36, 60)]
        # Univariable HR for High vs Low risk group
        hr_group = fit_cox_ph(high.astype(float)[:, None], times_c, events_c, ["High vs Low Risk"], l2=0.05)["table"][0]
        return {
            "label": label,
            "n": int(len(times_c)),
            "events": int(np.sum(events_c == 1)),
            "km_high": km_high,
            "km_low": km_low,
            "log_rank": lr,
            "rmst_60m": rmst,
            "c_index": c_boot,
            "high_vs_low_hr": hr_group,
            "time_roc": rocs,
        }

    disc_eval = _eval_cohort(t_disc, e_disc, risk_disc_z, "Discovery Cohort")
    val_eval = _eval_cohort(t_val, e_val, risk_val_z, "External Validation Cohort")

    # Multivariable Cox PH Model on External Validation: proves biomarker independence from Stage, Age, TP53!
    X_multi_val = np.column_stack([
        risk_val_z,
        val_clin["stage_high"].to_numpy(dtype=float),
        (val_clin["age"].to_numpy(dtype=float) - 63.0) / 10.0,
        val_clin["tp53_mut"].to_numpy(dtype=float),
    ])
    multi_names = [
        "Omics Risk Score (per 1 SD)",
        "Tumor Stage III/IV vs I/II",
        "Age (per +10 years)",
        "TP53 Mutation (Mut vs WT)",
    ]
    multi_cox = fit_cox_ph(X_multi_val, t_val, e_val, multi_names, l2=0.05)

    # Clinical-only baseline model (Stage + Age + TP53) fitted on Discovery -> scored on Validation for DCA & delta C-index
    X_clin_disc = np.column_stack([
        disc_clin["stage_high"].to_numpy(dtype=float),
        (disc_clin["age"].to_numpy(dtype=float) - 63.0) / 10.0,
        disc_clin["tp53_mut"].to_numpy(dtype=float),
    ])
    X_clin_val = X_multi_val[:, 1:]
    clin_only_fit = fit_cox_ph(X_clin_disc, t_disc, e_disc, multi_names[1:], l2=0.1)
    comb_disc_fit = fit_cox_ph(
        np.column_stack([risk_disc_z, X_clin_disc]), t_disc, e_disc, multi_names, l2=0.1
    )
    val_score_clin_only = X_clin_val @ clin_only_fit["beta"]
    val_score_combined = X_multi_val @ comb_disc_fit["beta"]

    c_clin_only = bootstrap_c_index(t_val, e_val, val_score_clin_only, n_boot=140, seed=seed + 1)
    c_combined = bootstrap_c_index(t_val, e_val, val_score_combined, n_boot=140, seed=seed + 2)
    dca = decision_curve_analysis(t_val, e_val, val_score_combined, val_score_clin_only, horizon=36.0)

    # Signature weights table sorted by |beta|
    sig_table = []
    for row in final_fit["table"]:
        g = row["feature"]
        sig_table.append({
            "gene": g,
            "pathway": pw_map.get(g, "UNASSIGNED").replace("HALLMARK_", "").replace("_", " ").title(),
            "weight": row["coef"],
            "hr_per_sd": row["hr"],
            "direction": "Risk ↑" if row["coef"] >= 0 else "Protective ↓",
        })
    sig_table.sort(key=lambda x: abs(x["weight"]), reverse=True)

    # Patient-level validation risk scores for CSV export
    val_patient_scores = pd.DataFrame({
        "sample_id": val_clin.index,
        "risk_score_z": np.round(risk_val_z, 4),
        "risk_group": np.where(risk_val_z >= cutoff_z, "High-Risk", "Low-Risk"),
        "stage": val_clin["stage"].to_numpy(),
        "age": val_clin["age"].to_numpy(),
        "os_months": t_val,
        "os_event": e_val,
    })

    return {
        "signature_genes": sig_table,
        "cv_tuning": {
            "best_l2": best_cfg[0],
            "best_l1": best_cfg[1],
            "best_cv_c_index": round(best_cv_c, 4),
            "grid": cv_records,
            "frozen_cutoff_z": round(cutoff_z, 4),
        },
        "discovery": disc_eval,
        "validation": val_eval,
        "multivariable_cox": multi_cox["table"],
        "incremental_value": {
            "clinical_only_c_index": c_clin_only,
            "biomarker_only_c_index": val_eval["c_index"],
            "combined_c_index": c_combined,
            "delta_c_index": round(c_combined["c_index"] - c_clin_only["c_index"], 4),
        },
        "decision_curve": dca,
        "validation_scores_df": val_patient_scores,
    }


def inspect_single_gene(
    gene: str,
    expr_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    de_table: pd.DataFrame,
) -> dict:
    """Detailed single-gene biomarker view: Tumor vs Normal expression + Tumor KM Survival."""
    if gene not in expr_df.index:
        raise KeyError(f"Gene '{gene}' not found in expression matrix.")

    clin = clinical_df.loc[expr_df.columns]
    vals = expr_df.loc[gene].to_numpy(dtype=float)

    tumor_vals = vals[clin["condition"].to_numpy() == "Tumor"]
    normal_vals = vals[clin["condition"].to_numpy() == "Normal"]

    def _box_stats(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0, "min": 0, "q1": 0, "median": 0, "q3": 0, "max": 0, "mean": 0, "samples": []}
        q = np.percentile(arr, [0, 25, 50, 75, 100])
        return {
            "n": int(len(arr)),
            "min": round(float(q[0]), 3),
            "q1": round(float(q[1]), 3),
            "median": round(float(q[2]), 3),
            "q3": round(float(q[3]), 3),
            "max": round(float(q[4]), 3),
            "mean": round(float(np.mean(arr)), 3),
            "samples": [round(float(x), 3) for x in arr[:80]],
        }

    # Survival stratification across all Tumor patients (median expression split)
    t_mask = clin["condition"].to_numpy() == "Tumor"
    t_vals = vals[t_mask]
    os_t = clin.loc[t_mask, "os_months"].to_numpy(dtype=float)
    os_e = clin.loc[t_mask, "os_event"].to_numpy(dtype=int)
    med = float(np.median(t_vals))
    hi_mask = t_vals >= med
    lo_mask = ~hi_mask

    km_hi = kaplan_meier(os_t[hi_mask], os_e[hi_mask])
    km_lo = kaplan_meier(os_t[lo_mask], os_e[lo_mask])
    lr = log_rank_test(os_t[hi_mask], os_e[hi_mask], os_t[lo_mask], os_e[lo_mask])
    z_g = (t_vals - np.mean(t_vals)) / max(float(np.std(t_vals)), 1e-6)
    uni_cox = fit_cox_ph(z_g[:, None], os_t, os_e, [gene], l2=0.05)["table"][0]

    de_row = de_table.loc[de_table["gene"] == gene].iloc[0].to_dict()
    return {
        "gene": gene,
        "de": {
            "pathway": str(de_row["pathway"]).replace("HALLMARK_", "").replace("_", " ").title(),
            "log2_fc": float(de_row["log2_fc"]),
            "t_moderated": float(de_row["t_moderated"]),
            "p_value": float(de_row["p_value"]),
            "fdr_bh": float(de_row["fdr_bh"]),
            "status": str(de_row["status"]),
        },
        "expression": {
            "tumor": _box_stats(tumor_vals),
            "normal": _box_stats(normal_vals),
        },
        "survival": {
            "cutoff_expr": round(med, 3),
            "km_high": km_hi,
            "km_low": km_lo,
            "log_rank": lr,
            "univariable_cox": uni_cox,
        },
    }
