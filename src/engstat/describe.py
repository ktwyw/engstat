"""Descriptive statistics, confidence intervals, tolerance intervals, and the bootstrap.

>>> from engstat import describe
>>> s = describe.summary([9.8, 10.1, 10.0, 9.9, 10.2])
>>> round(s.mean, 3), round(s.std, 4)
(10.0, 0.1581)
>>> [round(v, 3) for v in describe.mean_ci([9.8, 10.1, 10.0, 9.9, 10.2])]
[9.804, 10.196]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, stats

from ._common import as_1d, as_int_param, check_conf

__all__ = [
    "Summary",
    "bootstrap_ci",
    "mean_ci",
    "proportion_ci",
    "std_ci",
    "summary",
    "tolerance_factor",
    "tolerance_interval",
    "variance_ci",
]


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

    def summary(self) -> str:
        rows = [
            ("n", self.n),
            ("mean", self.mean),
            ("std. dev.", self.std),
            ("std. error", self.se),
            ("CV", self.cv),
            ("min", self.minimum),
            ("Q1", self.q1),
            ("median", self.median),
            ("Q3", self.q3),
            ("max", self.maximum),
            ("IQR", self.iqr),
            ("MAD (sigma-scaled)", self.mad),
            ("skewness", self.skewness),
            ("excess kurtosis", self.excess_kurtosis),
        ]
        return "\n".join(f"{k:<20}{v:.6g}" for k, v in rows)

    def __str__(self) -> str:
        return self.summary()


def _scaled_deviations(a: np.ndarray):
    """Shift by the sample median and scale by maximum absolute deviation to prevent cancellation and overflow."""
    med = float(np.median(a))
    d = a - med
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return med, 0.0, np.zeros_like(a), 0.0, 0.0
    u = d / scale
    u_mean = float(np.mean(u))
    c = u - u_mean
    m2_sum = float(np.sum(c * c))
    u_sd = float(np.sqrt(m2_sum / (a.size - 1)))
    return med, scale, u, u_mean, u_sd


def summary(x) -> Summary:
    """Location, spread, and shape of a sample (sample standard deviation with n - 1)."""
    a = as_1d(x, min_n=2)
    n = int(a.size)
    med, scale, u, u_mean, u_sd = _scaled_deviations(a)

    if scale == 0.0:
        mean = med
        sd = 0.0
        se = 0.0
        cv = 0.0 if mean != 0.0 else float(np.nan)
        q1 = med
        q3 = med
        iqr = 0.0
        mad = 0.0
        skew = float(np.nan)
        kurt = float(np.nan)
    else:
        mean = float(med + scale * u_mean)
        sd = float(scale * u_sd)
        se = float(sd / np.sqrt(n))
        cv = float(sd / mean) if mean != 0.0 else float(np.nan)
        uq1, _, uq3 = np.percentile(u, [25, 50, 75])
        q1 = float(med + scale * uq1)
        q3 = float(med + scale * uq3)
        iqr = float(scale * (uq3 - uq1))
        mad = float(scale * stats.median_abs_deviation(u, scale="normal"))
        if u_sd == 0.0 or n < 3:
            skew = float(np.nan)
            kurt = float(np.nan)
        else:
            z = (u - u_mean) / u_sd
            skew = float((n / ((n - 1) * (n - 2))) * np.sum(z**3))
            if n < 4:
                kurt = float(np.nan)
            else:
                kurt = float(
                    (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * np.sum(z**4)
                    - (3.0 * (n - 1) ** 2) / ((n - 2) * (n - 3))
                )

    return Summary(
        n=n,
        mean=mean,
        std=sd,
        se=se,
        cv=cv,
        minimum=float(a.min()),
        q1=q1,
        median=med,
        q3=q3,
        maximum=float(a.max()),
        iqr=iqr,
        mad=mad,
        skewness=skew,
        excess_kurtosis=kurt,
    )


def mean_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Student-t confidence interval for the mean."""
    a = as_1d(x, min_n=2)
    c = check_conf(conf)
    med, scale, _, u_mean, u_sd = _scaled_deviations(a)
    mean = float(med + scale * u_mean)
    if scale == 0.0 or u_sd == 0.0:
        return mean, mean
    sd = scale * u_sd
    t_crit = float(stats.t.isf((1.0 - c) / 2.0, a.size - 1))
    half = t_crit * (sd / np.sqrt(a.size))
    return float(mean - half), float(mean + half)


def variance_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Chi-square confidence interval for the variance (assumes normal data)."""
    a = as_1d(x, min_n=2)
    alpha = 1.0 - check_conf(conf)
    nu = a.size - 1
    _, scale, _, _, u_sd = _scaled_deviations(a)
    if scale == 0.0 or u_sd == 0.0:
        return 0.0, 0.0
    u_ss = nu * (u_sd * u_sd)
    u_lo = u_ss / float(stats.chi2.isf(alpha / 2.0, nu))
    u_hi = u_ss / float(stats.chi2.ppf(alpha / 2.0, nu))
    return float((u_lo * scale) * scale), float((u_hi * scale) * scale)


def std_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """Confidence interval for the standard deviation (scale-safe square root of :func:`variance_ci`)."""
    a = as_1d(x, min_n=2)
    alpha = 1.0 - check_conf(conf)
    nu = a.size - 1
    _, scale, _, _, u_sd = _scaled_deviations(a)
    if scale == 0.0 or u_sd == 0.0:
        return 0.0, 0.0
    sd = scale * u_sd
    lo = sd * np.sqrt(nu / float(stats.chi2.isf(alpha / 2.0, nu)))
    hi = sd * np.sqrt(nu / float(stats.chi2.ppf(alpha / 2.0, nu)))
    return float(lo), float(hi)


def proportion_ci(successes: int, n: int, conf: float = 0.95, method: str = "wilson") -> tuple[float, float]:
    """Confidence interval for a binomial proportion: 'wilson' (recommended), 'clopper-pearson' (exact), or 'wald'."""
    k = as_int_param(successes, "successes", min_val=0)
    n_int = as_int_param(n, "n", min_val=1)
    if k > n_int:
        raise ValueError("Need 0 <= successes <= n and n >= 1.")
    alpha = 1.0 - check_conf(conf)
    if not isinstance(method, str):
        raise ValueError("method must be 'wilson', 'clopper-pearson', or 'wald'.")
    m = method.lower()
    if m not in ("wilson", "clopper-pearson", "wald"):
        raise ValueError("method must be 'wilson', 'clopper-pearson', or 'wald'.")

    p = k / n_int
    z = float(stats.norm.isf(alpha / 2.0))
    if m == "wald":
        h = z * np.sqrt(p * (1.0 - p) / n_int)
        lo = 0.0 if k == 0 else float(max(0.0, p - h))
        hi = 1.0 if k == n_int else float(min(1.0, p + h))
        return lo, hi
    if m == "wilson":
        z2 = z * z
        denom = 1.0 + z2 / n_int
        centre = (p + z2 / (2.0 * n_int)) / denom
        h = (z / denom) * np.sqrt(p * (1.0 - p) / n_int + z2 / (4.0 * n_int * n_int))
        lo = 0.0 if k == 0 else float(max(0.0, centre - h))
        hi = 1.0 if k == n_int else float(min(1.0, centre + h))
        return lo, hi
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n_int - k + 1))
    hi = 1.0 if k == n_int else float(stats.beta.isf(alpha / 2.0, k + 1, n_int - k))
    return lo, hi


def bootstrap_ci(
    x,
    statistic=np.mean,
    conf: float = 0.95,
    n_resamples: int = 9999,
    method: str = "BCa",
    seed: int | None = 0,
    *,
    n_boot: int | None = None,
) -> tuple[float, float]:
    """Bootstrap confidence interval for a univariate statistic (default: bias-corrected and accelerated, BCa)."""
    a = as_1d(x, min_n=3)
    c = check_conf(conf)
    if n_boot is not None:
        nb = as_int_param(n_boot, "n_boot", min_val=10)
    else:
        nb = as_int_param(n_resamples, "n_resamples", min_val=10)
    if not isinstance(method, str) or method.lower() not in ("bca", "percentile"):
        raise ValueError("method must be 'BCa' or 'percentile'.")
    scipy_method = "BCa" if method.lower() == "bca" else "percentile"

    if np.all(a == a[0]):
        val = float(np.asarray(statistic(a)).item())
        return val, val

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = stats.bootstrap(
            (a,),
            statistic,
            confidence_level=c,
            n_resamples=nb,
            method=scipy_method,
            random_state=seed,
        )
    lo = float(res.confidence_interval.low)
    hi = float(res.confidence_interval.high)
    if scipy_method == "BCa" and (not np.isfinite(lo) or not np.isfinite(hi)):
        warnings.warn(
            "BCa bootstrap interval is degenerate for this sample and statistic; falling back to percentile.",
            RuntimeWarning,
            stacklevel=2,
        )
        res_pct = stats.bootstrap(
            (a,),
            statistic,
            confidence_level=c,
            n_resamples=nb,
            method="percentile",
            random_state=seed,
        )
        lo = float(res_pct.confidence_interval.low)
        hi = float(res_pct.confidence_interval.high)
    return lo, hi


# ---------------------------------------------------------------------------- tolerance intervals
def tolerance_factor(n: int, coverage: float = 0.99, conf: float = 0.95, sides: int = 2) -> float:
    """Normal tolerance factor k: mean +/- k s contains ``coverage`` of the population with confidence ``conf``.

    One-sided: exact, k = t'_{conf}(n - 1, z_p sqrt(n)) / sqrt(n) (noncentral t).
    Two-sided: exact, by solving (Odeh and Owen 1980)
        conf = integral phi_n(z) P[chi2_{n-1} > (n-1) r(z)^2 / k^2] dz,
    where r(z) is defined by Phi(z + r) - Phi(z - r) = coverage and z = (xbar - mu)/sigma ~ N(0, 1/n).
    """
    n_int = as_int_param(n, "n", min_val=2)
    p = check_conf(coverage)
    gamma = check_conf(conf)
    sides_int = as_int_param(sides, "sides")
    if sides_int not in (1, 2):
        raise ValueError("sides must be 1 or 2.")

    nu = n_int - 1
    if sides_int == 1:
        zp = float(stats.norm.isf(1.0 - p))
        nc = zp * np.sqrt(n_int)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            k_val = float(stats.nct.ppf(gamma, nu, nc) / np.sqrt(n_int))
        if not np.isfinite(k_val):
            # Large-sample normal / Cornish-Fisher approximation when SciPy nct overflows
            z_gamma = float(stats.norm.isf(1.0 - gamma))
            a_coef = 1.0 - z_gamma**2 / (2.0 * nu)
            if a_coef <= 0.0 or gamma < 0.5:
                k_val = float(zp + z_gamma * np.sqrt(1.0 / n_int + (zp * zp) / (2.0 * nu)))
            else:
                b_coef = zp**2 - z_gamma**2 / n_int
                disc = zp**2 - a_coef * b_coef
                if disc >= 0.0:
                    k_val = float((zp + np.sqrt(disc)) / a_coef)
                else:
                    k_val = float(zp + z_gamma * np.sqrt(1.0 / n_int + (zp * zp) / (2.0 * nu)))
        return k_val

    tail = 1.0 - p
    z_half = float(stats.norm.isf(tail / 2.0))
    z_p = float(stats.norm.isf(tail))

    def r_of_z(z: float) -> float:
        az = abs(float(z))
        if az == 0.0:
            return z_half
        r_lo = max(z_half, az + z_p)
        r_hi = az + z_half

        def g(r: float) -> float:
            return tail - (float(stats.norm.sf(az + r)) + float(stats.norm.sf(r - az)))

        glo = g(r_lo)
        if glo >= 0.0:
            return r_lo
        ghi = g(r_hi)
        while ghi <= 0.0:
            r_hi = az + 2.0 * (r_hi - az)
            ghi = g(r_hi)
        return float(optimize.brentq(g, r_lo, r_hi, xtol=1e-13, rtol=1e-13))

    sd = 1.0 / np.sqrt(n_int)
    z_upper = 12.0 * sd

    def confidence(k: float) -> float:
        def integrand(z: float) -> float:
            rz = r_of_z(z)
            return float(2.0 * stats.norm.pdf(z, scale=sd) * stats.chi2.sf(nu * (rz / k) ** 2, nu))

        val, _ = integrate.quad(integrand, 0.0, z_upper, limit=200, epsabs=1e-12, epsrel=1e-11)
        return float(val)

    chi2_q = float(stats.chi2.isf(gamma, nu))
    k0 = max(float(z_half * np.sqrt((1.0 + 1.0 / n_int) * nu / chi2_q)), 1e-8)
    lo = 0.8 * k0
    hi = 1.25 * k0
    while confidence(lo) > gamma:
        hi = lo
        lo *= 0.5
    while confidence(hi) < gamma:
        lo = hi
        hi *= 2.0
    return float(optimize.brentq(lambda k: confidence(k) - gamma, lo, hi, xtol=1e-11 * k0, rtol=1e-11))


def tolerance_interval(
    x,
    coverage: float = 0.99,
    conf: float = 0.95,
    kind: str = "two-sided",
) -> tuple[float, float]:
    """Normal tolerance interval; ``kind`` is 'two-sided', 'lower' (bound, +inf), or 'upper' (-inf, bound)."""
    if not isinstance(kind, str) or kind not in ("two-sided", "lower", "upper"):
        raise ValueError("kind must be 'two-sided', 'lower', or 'upper'.")
    a = as_1d(x, min_n=2)
    med, scale, _, u_mean, u_sd = _scaled_deviations(a)
    m = float(med + scale * u_mean)
    s = float(scale * u_sd)
    if kind == "two-sided":
        k = tolerance_factor(a.size, coverage, conf, sides=2)
        return float(m - k * s), float(m + k * s)
    k = tolerance_factor(a.size, coverage, conf, sides=1)
    if kind == "lower":
        return float(m - k * s), float("inf")
    return float("-inf"), float(m + k * s)
