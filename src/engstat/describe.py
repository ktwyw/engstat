"""Descriptive statistics, confidence intervals, tolerance intervals and the bootstrap.

>>> from engstat import describe
>>> s = describe.summary([9.8, 10.1, 10.0, 9.9, 10.2])
>>> round(s.mean, 3), round(s.std, 4)
(10.0, 0.1581)
>>> [round(v, 3) for v in describe.mean_ci([9.8, 10.1, 10.0, 9.9, 10.2])]
[9.804, 10.196]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, stats

from ._common import as_1d, check_conf


@dataclass(frozen=True)
class Summary:
    """Descriptive statistics of a sample. ``mad`` is scaled to estimate sigma for normal data."""

    n: int
    mean: float
    std: float
    se: float
    cv: float
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float
    iqr: float
    mad: float
    skewness: float
    excess_kurtosis: float

    def __str__(self) -> str:
        rows = [("n", self.n), ("mean", self.mean), ("std. dev.", self.std), ("std. error", self.se),
                ("CV", self.cv), ("min", self.minimum), ("Q1", self.q1), ("median", self.median),
                ("Q3", self.q3), ("max", self.maximum), ("IQR", self.iqr), ("MAD (sigma-scaled)", self.mad),
                ("skewness", self.skewness), ("excess kurtosis", self.excess_kurtosis)]
        return "\n".join(f"{k:<20}{v:.6g}" for k, v in rows)


def summary(x) -> Summary:
    """Location, spread and shape of a sample (sample std with n - 1)."""
    a = as_1d(x, min_n=2)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    sd = a.std(ddof=1)
    vals = dict(
        mean=a.mean(), std=sd, se=sd / np.sqrt(a.size), cv=sd / a.mean() if a.mean() else np.nan,
        minimum=a.min(), q1=q1, median=med, q3=q3, maximum=a.max(), iqr=q3 - q1,
        mad=stats.median_abs_deviation(a, scale="normal"),
        skewness=stats.skew(a, bias=False), excess_kurtosis=stats.kurtosis(a, bias=False),
    )
    return Summary(n=int(a.size), **{k: float(v) for k, v in vals.items()})


def mean_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Student-t confidence interval for the mean."""
    a = as_1d(x, min_n=2)
    half = stats.t.ppf(0.5 + check_conf(conf) / 2, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size)
    return float(a.mean() - half), float(a.mean() + half)


def variance_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Chi-square confidence interval for the variance (assumes normal data)."""
    a = as_1d(x, min_n=2)
    nu, alpha = a.size - 1, 1 - check_conf(conf)
    s2 = a.var(ddof=1)
    return float(nu * s2 / stats.chi2.ppf(1 - alpha / 2, nu)), float(nu * s2 / stats.chi2.ppf(alpha / 2, nu))


def std_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Confidence interval for the standard deviation (square root of :func:`variance_ci`)."""
    lo, hi = variance_ci(x, conf)
    return float(np.sqrt(lo)), float(np.sqrt(hi))


def proportion_ci(successes: int, n: int, conf: float = 0.95, method: str = "wilson") -> tuple[float, float]:
    """Confidence interval for a proportion: 'wilson' (recommended), 'clopper-pearson' (exact) or 'wald'."""
    if not 0 <= successes <= n or n < 1:
        raise ValueError("Need 0 <= successes <= n and n >= 1.")
    alpha = 1 - check_conf(conf)
    p = successes / n
    z = stats.norm.ppf(1 - alpha / 2)
    if method == "wald":
        h = z * np.sqrt(p * (1 - p) / n)
        return float(max(0.0, p - h)), float(min(1.0, p + h))
    if method == "wilson":
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return float(max(0.0, centre - h)), float(min(1.0, centre + h))
    if method == "clopper-pearson":
        lo = 0.0 if successes == 0 else stats.beta.ppf(alpha / 2, successes, n - successes + 1)
        hi = 1.0 if successes == n else stats.beta.ppf(1 - alpha / 2, successes + 1, n - successes)
        return float(lo), float(hi)
    raise ValueError("method must be 'wilson', 'clopper-pearson' or 'wald'.")


def bootstrap_ci(x, statistic=np.mean, conf: float = 0.95, n_resamples: int = 9999, method: str = "BCa",
                 seed: int | None = 0) -> tuple[float, float]:
    """Bootstrap confidence interval for any statistic (default: bias-corrected and accelerated, BCa)."""
    a = as_1d(x, min_n=3)
    res = stats.bootstrap((a,), statistic, confidence_level=check_conf(conf), n_resamples=n_resamples,
                          method=method, random_state=seed)
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


# ---------------------------------------------------------------------------- tolerance intervals
def tolerance_factor(n: int, coverage: float = 0.99, conf: float = 0.95, sides: int = 2) -> float:
    """Normal tolerance factor k: mean +/- k s contains ``coverage`` of the population with confidence ``conf``.

    One-sided: exact, k = t'_{conf}(n - 1, z_p sqrt(n)) / sqrt(n) (noncentral t).
    Two-sided: exact, by solving (Odeh & Owen)
        conf = integral phi_n(z) P[chi2_{n-1} > (n-1) r(z)^2 / k^2] dz,
    where r(z) is defined by Phi(z + r) - Phi(z - r) = coverage and z = (xbar - mu)/sigma ~ N(0, 1/n).
    """
    if n < 2:
        raise ValueError("n must be at least 2.")
    check_conf(conf)
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1.")
    nu = n - 1
    if sides == 1:
        return float(stats.nct.ppf(conf, nu, stats.norm.ppf(coverage) * np.sqrt(n)) / np.sqrt(n))
    if sides != 2:
        raise ValueError("sides must be 1 or 2.")

    def r_of_z(z):  # half-width that captures `coverage` of N(0,1) around z
        return optimize.brentq(lambda r: stats.norm.cdf(z + r) - stats.norm.cdf(z - r) - coverage, 0.0, 40.0)

    def confidence(k):
        sd = 1 / np.sqrt(n)
        f = lambda z: 2 * stats.norm.pdf(z, scale=sd) * stats.chi2.sf(nu * r_of_z(z) ** 2 / k**2, nu)  # noqa: E731
        return integrate.quad(f, 0.0, 10 * sd, limit=200)[0]  # integrand is symmetric in z

    return float(optimize.brentq(lambda k: confidence(k) - conf, 0.5, 200.0, xtol=1e-10))


def tolerance_interval(x, coverage: float = 0.99, conf: float = 0.95, kind: str = "two-sided") -> tuple[float, float]:
    """Normal tolerance interval; ``kind`` is 'two-sided', 'lower' (bound, +inf) or 'upper' (-inf, bound)."""
    a = as_1d(x, min_n=2)
    m, s = a.mean(), a.std(ddof=1)
    if kind == "two-sided":
        k = tolerance_factor(a.size, coverage, conf, sides=2)
        return float(m - k * s), float(m + k * s)
    k = tolerance_factor(a.size, coverage, conf, sides=1)
    if kind == "lower":
        return float(m - k * s), float("inf")
    if kind == "upper":
        return float("-inf"), float(m + k * s)
    raise ValueError("kind must be 'two-sided', 'lower' or 'upper'.")
