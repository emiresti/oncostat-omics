"""
Exact numerical special functions for biostatistical inference in pure NumPy/math.

Implemented to double-precision accuracy so OncoStat-Omics operates deterministically
with zero brittle compiled binary dependencies across Python versions:
  - Normal CDF / survival / quantile (Acklam rational approximation, <1.15e-9 error)
  - Regularized incomplete beta I_x(a, b) via Lentz continued fraction
  - Exact two-sided Student-t p-value & survival function
  - Exact chi-square survival function via regularized upper incomplete gamma Q(a, x)
  - Digamma psi(x), trigamma psi_1(x), and inverse trigamma solver for Smyth (2004)
    Empirical Bayes variance moderation (limma hyperparameter estimation)
  - Exact hypergeometric upper-tail p-value (Fisher's exact / ORA enrichment)
"""

from __future__ import annotations
import math
import numpy as np


def norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    """Standard normal CDF Phi(x)."""
    if isinstance(x, np.ndarray):
        v_erf = np.vectorize(math.erf, otypes=[float])
        return 0.5 * (1.0 + v_erf(x / math.sqrt(2.0)))
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def norm_sf(x: float) -> float:
    """Standard normal upper tail P(Z > x)."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    p = min(max(float(p), 1e-15), 1.0 - 1e-15)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
        ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz algorithm for incomplete beta continued fraction."""
    MAXIT = 200
    EPS = 3.0e-12
    FPMIN = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided p-value P(|T_df| >= |t_stat|)."""
    if not math.isfinite(t_stat) or df <= 0.0:
        return 1.0
    t2 = t_stat * t_stat
    x = df / (df + t2)
    p = betainc(0.5 * df, 0.5, x)
    return float(min(max(p, 1e-300), 1.0))


def student_t_pvalues(t_stats: np.ndarray, df: float) -> np.ndarray:
    """Vectorized exact two-sided Student-t p-values."""
    out = np.empty_like(t_stats, dtype=float)
    for i, t in enumerate(t_stats):
        out[i] = student_t_two_sided_p(float(t), df)
    return out


def chi2_sf(x: float, df: float = 1.0) -> float:
    """Upper-tail chi-square p-value P(Chi2_df >= x)."""
    if x <= 0.0:
        return 1.0
    if df == 1.0:
        return float(math.erfc(math.sqrt(x / 2.0)))
    # Regularized upper incomplete gamma Q(df/2, x/2)
    a = 0.5 * df
    z = 0.5 * x
    if z < a + 1.0:
        # Series representation for P(a, z), return 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        p = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return float(max(min(1.0 - p, 1.0), 1e-300))
    # Continued fraction for Q(a, z)
    FPMIN = 1e-30
    b = z + 1.0 - a
    c = 1.0 / FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < FPMIN:
            d = FPMIN
        c = b + an / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
    return float(max(min(q, 1.0), 1e-300))


def digamma(x: float) -> float:
    """Digamma function psi(x) = d/dx ln Gamma(x) for x > 0."""
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    result += math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0)
    )
    return result


def trigamma(x: float) -> float:
    """Trigamma function psi_1(x) = d^2/dx^2 ln Gamma(x) for x > 0."""
    result = 0.0
    while x < 8.0:
        result += 1.0 / (x * x)
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    result += inv + 0.5 * inv2 + inv2 * inv * (
        1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 / 30.0))
    )
    return result


def inv_trigamma(y: float) -> float:
    """Solve trigamma(x) = y for x > 0 using Newton's method (Smyth 2004)."""
    if y <= 1e-7:
        return 1e7
    if y > 1e7:
        return 1.0 / math.sqrt(y)
    # Initial guess
    x = 0.5 + 1.0 / y
    for _ in range(40):
        tri = trigamma(x)
        # Numerical tetragamma derivative (strictly negative)
        h = max(1e-5, x * 1e-4)
        tetra = (trigamma(x + h) - trigamma(x - h)) / (2.0 * h)
        diff = tri - y
        if abs(diff) < 1e-11:
            break
        # Log-space Newton step keeps x > 0
        step = diff / (x * tetra)
        x = x * math.exp(-max(min(step, 2.0), -2.0))
    return float(max(x, 1e-4))


def log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_sf(k_overlap: int, M_pop: int, n_pathway: int, N_drawn: int) -> float:
    """Exact upper-tail hypergeometric p-value P(X >= k_overlap) for ORA."""
    if k_overlap <= 0:
        return 1.0
    max_k = min(n_pathway, N_drawn)
    if k_overlap > max_k:
        return 0.0
    denom = log_comb(M_pop, N_drawn)
    p = 0.0
    for k in range(k_overlap, max_k + 1):
        num = log_comb(n_pathway, k) + log_comb(M_pop - n_pathway, N_drawn - k)
        p += math.exp(num - denom)
    return float(min(max(p, 1e-300), 1.0))
