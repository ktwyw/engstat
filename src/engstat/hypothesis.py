"""Hypothesis tests, equivalence testing (TOST), power and sample size, and outlier detection.

Every test returns a :class:`TestResult` with the statistic, p-value, degrees of freedom, the
estimate with its confidence interval where meaningful, and a plain-language ``conclusion()``.

>>> from engstat import hypothesis as ht
>>> r = ht.t_test_1samp([10.2, 10.4, 10.1, 10.5, 10.3], mu0=10.0)
>>> round(r.statistic, 3), round(r.p_value, 4)
(4.243, 0.0132)
>>> ht.sample_size_t(delta=1.0, sd=1.0, power=0.8)   # per group, two-sample, alpha = 0.05
17
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import as_1d, as_2d, as_int_param, as_paired_1d, as_real_float, check_alpha, check_conf

__all__ = [
    "TestResult",
    "chi2_independence",
    "f_test_variances",
    "grubbs",
    "levene",
    "mann_whitney",
    "normality",
    "power_t",
    "sample_size_t",
    "t_test_1samp",
    "t_test_2samp",
    "t_test_paired",
    "tost",
    "wilcoxon_signed_rank",
]

_ALTERNATIVES = ("two-sided", "greater", "less")


def _check_alternative(alternative: str) -> str:
    if not isinstance(alternative, str) or alternative not in _ALTERNATIVES:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'.")
    return alternative


def _sample_moments(a: np.ndarray):
    """Median-shifted and max-deviation-scaled sample moments immune to cancellation and overflow."""
    med = float(np.median(a))
    d = a - med
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return med, 0.0, np.zeros_like(a), 0.0, 0.0
    u = d / scale
    u_mean = float(np.mean(u))
    c = u - u_mean
    u_sd = float(np.sqrt(np.sum(c * c) / (a.size - 1)))
    return med, scale, u, u_mean, u_sd


def _t_pvalue(t_stat: float, df: float, alternative: str) -> float:
    if alternative == "two-sided":
        return float(min(1.0, 2.0 * stats.t.sf(abs(t_stat), df)))
    if alternative == "greater":
        return float(stats.t.sf(t_stat, df))
    return float(stats.t.cdf(t_stat, df))


def _zero_se_t_result(diff: float, alternative: str) -> tuple[float, float]:
    if diff == 0.0:
        return 0.0, 1.0
    if diff > 0.0:
        p = 0.0 if alternative in ("two-sided", "greater") else 1.0
        return float(np.inf), p
    p = 0.0 if alternative in ("two-sided", "less") else 1.0
    return float(-np.inf), p


@dataclass
class TestResult:
    """Outcome of a statistical hypothesis test."""

    __test__ = False

    name: str
    statistic: float
    p_value: float
    df: float | tuple | None = None
    estimate: float | None = None
    ci: tuple[float, float] | None = None
    alternative: str = "two-sided"
    extra: dict = field(default_factory=dict)
    _default_alpha: float = field(default=0.05, repr=False)

    def significant(self, alpha: float | None = None) -> bool:
        a = self._default_alpha if alpha is None else check_alpha(alpha)
        return bool(self.p_value < a)

    def conclusion(self, alpha: float | None = None) -> str:
        a = self._default_alpha if alpha is None else check_alpha(alpha)
        verdict = "reject H0" if self.significant(a) else "do not reject H0"
        return f"{self.name}: p = {self.p_value:.4g} -> {verdict} at alpha = {a:g}"

    def summary(self) -> str:
        lines = [
            f"{self.name}",
            f"  statistic = {self.statistic:.6g}",
            f"  p-value   = {self.p_value:.4g}",
        ]
        if self.df is not None:
            lines.append(f"  df        = {self.df}")
        if self.estimate is not None:
            ci = f"  [{self.ci[0]:.6g}, {self.ci[1]:.6g}]" if self.ci else ""
            lines.append(f"  estimate  = {self.estimate:.6g}{ci}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _t_ci(est: float, se: float, df: float, conf: float, alternative: str) -> tuple[float, float]:
    alpha = 1.0 - check_conf(conf)
    if se == 0.0:
        if alternative == "two-sided":
            return float(est), float(est)
        return (float(est), float(np.inf)) if alternative == "greater" else (float(-np.inf), float(est))
    if alternative == "two-sided":
        h = float(stats.t.isf(alpha / 2.0, df)) * se
        return float(est - h), float(est + h)
    h = float(stats.t.isf(alpha, df)) * se
    return (float(est - h), float(np.inf)) if alternative == "greater" else (float(-np.inf), float(est + h))


def t_test_1samp(
    x,
    mu0: float = 0.0,
    alternative: str = "two-sided",
    conf: float = 0.95,
) -> TestResult:
    """One-sample t test of H0: mean = mu0."""
    a = as_1d(x, min_n=2)
    mu0_f = as_real_float(mu0, "mu0")
    alt = _check_alternative(alternative)
    check_conf(conf)

    n = int(a.size)
    df = n - 1
    med, scale, _, u_mean, u_sd = _sample_moments(a)
    est = float(med + scale * u_mean)
    diff = float((med - mu0_f) + scale * u_mean)

    if scale == 0.0 or u_sd == 0.0:
        se = 0.0
        t_stat, p_val = _zero_se_t_result(diff, alt)
    else:
        sd = scale * u_sd
        se = float(sd / np.sqrt(n))
        u_se = u_sd / np.sqrt(n)
        t_stat = float(((med - mu0_f) / scale + u_mean) / u_se)
        p_val = _t_pvalue(t_stat, df, alt)

    ci = _t_ci(est, se, df, conf, alt)
    return TestResult("one-sample t test", t_stat, p_val, df, est, ci, alt)


def t_test_2samp(
    x,
    y,
    equal_var: bool = False,
    alternative: str = "two-sided",
    conf: float = 0.95,
) -> TestResult:
    """Two-sample t test of H0: mean(x) = mean(y). Welch's version (unequal variances) by default."""
    if not isinstance(equal_var, (bool, np.bool_)):
        raise TypeError("equal_var must be a boolean.")
    alt = _check_alternative(alternative)
    check_conf(conf)
    a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)

    med_a, scale_a, _, u_mean_a, u_sd_a = _sample_moments(a)
    med_b, scale_b, _, u_mean_b, u_sd_b = _sample_moments(b)
    sd_a = scale_a * u_sd_a
    sd_b = scale_b * u_sd_b
    diff = float((med_a - med_b) + (scale_a * u_mean_a - scale_b * u_mean_b))

    sc = max(sd_a, sd_b)
    name = "pooled two-sample t test" if equal_var else "Welch two-sample t test"
    if sc == 0.0:
        df = float(a.size + b.size - 2)
        se = 0.0
        t_stat, p_val = _zero_se_t_result(diff, alt)
    else:
        sa = sd_a / sc
        sb = sd_b / sc
        if equal_var:
            df = float(a.size + b.size - 2)
            sp2_s = ((a.size - 1) * sa * sa + (b.size - 1) * sb * sb) / df
            se_s = float(np.sqrt(sp2_s * (1.0 / a.size + 1.0 / b.size)))
        else:
            va_s = (sa * sa) / a.size
            vb_s = (sb * sb) / b.size
            df = float((va_s + vb_s) ** 2 / (va_s**2 / (a.size - 1) + vb_s**2 / (b.size - 1)))
            se_s = float(np.sqrt(va_s + vb_s))
        se = float(sc * se_s)
        t_stat = float((diff / sc) / se_s)
        p_val = _t_pvalue(t_stat, df, alt)

    ci = _t_ci(diff, se, df, conf, alt)
    return TestResult(name, t_stat, p_val, df, diff, ci, alt)


def t_test_paired(
    x,
    y,
    alternative: str = "two-sided",
    conf: float = 0.95,
) -> TestResult:
    """Paired t test (e.g. two methods measuring the same specimens)."""
    alt = _check_alternative(alternative)
    check_conf(conf)
    a, b = as_paired_1d(x, y, "x", "y", min_n=2)
    res = t_test_1samp(a - b, 0.0, alt, conf)
    res.name = "paired t test"
    return res


def f_test_variances(x, y, alternative: str = "two-sided", conf: float = 0.95) -> TestResult:
    """F test of H0: var(x) = var(y) with exact F-ratio confidence interval.

    Sensitive to non-normality; consider :func:`levene` for non-Gaussian samples.
    """
    alt = _check_alternative(alternative)
    alpha = 1.0 - check_conf(conf)
    a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
    _, scale_a, _, _, u_sd_a = _sample_moments(a)
    _, scale_b, _, _, u_sd_b = _sample_moments(b)
    sd_a = scale_a * u_sd_a
    sd_b = scale_b * u_sd_b
    d1, d2 = int(a.size - 1), int(b.size - 1)

    if sd_a == 0.0 and sd_b == 0.0:
        f_stat, p_val = 1.0, 1.0
        ci: tuple[float, float] = (0.0, float(np.inf))
    elif sd_b == 0.0:
        f_stat = float(np.inf)
        p_val = 0.0 if alt in ("two-sided", "greater") else 1.0
        ci = (0.0, float(np.inf)) if alt == "less" else (float(np.inf), float(np.inf))
    elif sd_a == 0.0:
        f_stat = 0.0
        p_val = 0.0 if alt in ("two-sided", "less") else 1.0
        ci = (0.0, float(np.inf)) if alt == "greater" else (0.0, 0.0)
    else:
        f_stat = float((sd_a / sd_b) ** 2)
        if alt == "greater":
            p_val = float(stats.f.sf(f_stat, d1, d2))
            ci = (float(f_stat / stats.f.isf(alpha, d1, d2)), float(np.inf))
        elif alt == "less":
            p_val = float(stats.f.cdf(f_stat, d1, d2))
            ci = (0.0, float(f_stat / stats.f.ppf(alpha, d1, d2)))
        else:
            p_val = float(min(1.0, 2.0 * min(stats.f.cdf(f_stat, d1, d2), stats.f.sf(f_stat, d1, d2))))
            ci = (
                float(f_stat / stats.f.isf(alpha / 2.0, d1, d2)),
                float(f_stat / stats.f.ppf(alpha / 2.0, d1, d2)),
            )
    return TestResult("F test for equal variances", f_stat, p_val, (d1, d2), f_stat, ci, alt)


def levene(*groups) -> TestResult:
    """Brown-Forsythe/Levene test for equal variances (median-centred, robust)."""
    if len(groups) < 2:
        raise ValueError("levene requires at least two groups.")
    gs = [as_1d(g, f"group {i + 1}", min_n=2) for i, g in enumerate(groups)]
    df_b = len(gs) - 1
    df_w = int(sum(g.size for g in gs) - len(gs))
    df_pair = (float(df_b), float(df_w))
    devs = [np.abs(g - float(np.median(g))) for g in gs]
    max_dev = max(float(np.max(d)) for d in devs)
    if max_dev == 0.0:
        return TestResult("Levene (Brown-Forsythe) test", 0.0, 1.0, df=df_pair)
    z_groups = [d / max_dev for d in devs]
    z_means = [float(np.mean(z)) for z in z_groups]
    ss_w = float(sum(np.sum((z - zm) ** 2) for z, zm in zip(z_groups, z_means)))
    z_all = np.concatenate(z_groups)
    z_grand = float(np.mean(z_all))
    ss_b = float(sum(z.size * (zm - z_grand) ** 2 for z, zm in zip(z_groups, z_means)))
    if ss_w == 0.0:
        if ss_b == 0.0:
            return TestResult("Levene (Brown-Forsythe) test", 0.0, 1.0, df=df_pair)
        return TestResult("Levene (Brown-Forsythe) test", float(np.inf), 0.0, df=df_pair)
    f_stat = float((ss_b / df_b) / (ss_w / df_w))
    p_val = float(stats.f.sf(f_stat, df_b, df_w))
    return TestResult("Levene (Brown-Forsythe) test", f_stat, p_val, df=df_pair)


def chi2_independence(table) -> TestResult:
    """Chi-square test of independence for a 2D contingency table."""
    tab = as_2d(table, "table", min_rows=2, min_cols=2)
    if np.any(tab < 0.0):
        raise ValueError("Contingency table counts must be non-negative.")
    if np.any(tab.sum(axis=1) <= 0.0) or np.any(tab.sum(axis=0) <= 0.0):
        raise ValueError("Contingency table must have strictly positive row and column totals.")
    chi2, p, dof, expected = stats.chi2_contingency(tab)
    res = TestResult("chi-square test of independence", float(chi2), float(p), int(dof))
    res.extra["expected"] = expected
    if (expected < 5).any():
        res.extra["warning"] = "Some expected counts are below 5; consider Fisher's exact test."
    return res


def normality(x) -> dict[str, TestResult]:
    """Shapiro-Wilk and Anderson-Darling tests of normality."""
    a = as_1d(x, min_n=3)
    _, scale, u, u_mean, u_sd = _sample_moments(a)
    if scale == 0.0 or u_sd == 0.0:
        raise ValueError("Normality tests require non-constant data with positive variance.")
    sw = stats.shapiro(u)
    n = u.size
    z = np.sort((u - u_mean) / u_sd)
    i = np.arange(1, n + 1)
    ad_stat = float(-n - np.mean((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1]))))
    # p-value (D'Agostino and Stephens 1986, case 3: parameters estimated)
    a2 = ad_stat * (1.0 + 0.75 / n + 2.25 / n**2)
    if a2 >= 0.6:
        p = np.exp(1.2937 - 5.709 * a2 + 0.0186 * a2**2)
    elif a2 >= 0.34:
        p = np.exp(0.9177 - 4.279 * a2 - 1.38 * a2**2)
    elif a2 >= 0.2:
        p = 1.0 - np.exp(-8.318 + 42.796 * a2 - 59.938 * a2**2)
    else:
        p = 1.0 - np.exp(-13.436 + 101.14 * a2 - 223.73 * a2**2)
    return {
        "shapiro-wilk": TestResult("Shapiro-Wilk", float(sw.statistic), float(sw.pvalue)),
        "anderson-darling": TestResult("Anderson-Darling", ad_stat, float(min(max(p, 0.0), 1.0))),
    }


def mann_whitney(x, y, alternative: str = "two-sided") -> TestResult:
    """Mann-Whitney U (Wilcoxon rank-sum) test: nonparametric alternative to the two-sample t test."""
    alt = _check_alternative(alternative)
    r = stats.mannwhitneyu(as_1d(x, "x", min_n=1), as_1d(y, "y", min_n=1), alternative=alt)
    return TestResult("Mann-Whitney U test", float(r.statistic), float(r.pvalue), alternative=alt)


def wilcoxon_signed_rank(x, y=None, alternative: str = "two-sided") -> TestResult:
    """Wilcoxon signed-rank test (one sample about 0, or paired x - y)."""
    alt = _check_alternative(alternative)
    if y is None:
        d = as_1d(x, "x", min_n=1)
    else:
        ax, ay = as_paired_1d(x, y, "x", "y", min_n=1)
        d = ax - ay
    if np.all(d == 0.0):
        raise ValueError("Wilcoxon signed-rank test requires at least one non-zero difference.")
    r = stats.wilcoxon(d, alternative=alt)
    return TestResult("Wilcoxon signed-rank test", float(r.statistic), float(r.pvalue), alternative=alt)


# ---------------------------------------------------------------------------- equivalence
def tost(
    x,
    y=None,
    low: float = -1.0,
    high: float = 1.0,
    conf: float = 0.95,
    paired: bool = False,
) -> TestResult:
    """Two one-sided tests (TOST) for equivalence: H0 is difference outside (low, high).

    A small p-value supports equivalence (e.g. a new method agrees with the reference within
    +/- delta). The reported CI is the (1 - 2 alpha) interval: equivalence <=> CI inside [low, high].
    One sample (y=None): tests the mean of x; two samples: Welch difference; paired: mean of x - y.
    """
    low_f = as_real_float(low, "low")
    high_f = as_real_float(high, "high")
    if not low_f < high_f:
        raise ValueError("TOST equivalence bounds require low < high.")
    c = check_conf(conf)
    if c <= 0.5:
        raise ValueError("TOST requires 0.5 < conf < 1.0 so the (1 - 2*alpha) equivalence CI is well-defined.")
    if not isinstance(paired, (bool, np.bool_)):
        raise TypeError("paired must be a boolean.")
    if paired and y is None:
        raise ValueError("paired=True requires two samples (x and y).")

    alpha = 1.0 - c
    if y is None or paired:
        if y is None:
            d = as_1d(x, "x", min_n=2)
        else:
            ax, ay = as_paired_1d(x, y, "x", "y", min_n=2)
            d = ax - ay
        med, scale, _, u_mean, u_sd = _sample_moments(d)
        est = float(med + scale * u_mean)
        se = float((scale * u_sd) / np.sqrt(d.size))
        df = float(d.size - 1)
    else:
        a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
        med_a, scale_a, _, u_mean_a, u_sd_a = _sample_moments(a)
        med_b, scale_b, _, u_mean_b, u_sd_b = _sample_moments(b)
        sd_a = scale_a * u_sd_a
        sd_b = scale_b * u_sd_b
        est = float((med_a - med_b) + (scale_a * u_mean_a - scale_b * u_mean_b))
        sc = max(sd_a, sd_b)
        if sc == 0.0:
            se = 0.0
            df = float(a.size + b.size - 2)
        else:
            va_s = ((sd_a / sc) ** 2) / a.size
            vb_s = ((sd_b / sc) ** 2) / b.size
            se = float(sc * np.sqrt(va_s + vb_s))
            df = float((va_s + vb_s) ** 2 / (va_s**2 / (a.size - 1) + vb_s**2 / (b.size - 1)))

    if se == 0.0:
        p_low = 0.0 if est > low_f else 1.0
        p_high = 0.0 if est < high_f else 1.0
        t_low = float(np.inf) if est > low_f else (float(-np.inf) if est < low_f else 0.0)
        t_high = float(np.inf) if est < high_f else (float(-np.inf) if est > high_f else 0.0)
        stat = float(min(t_low, t_high))
        p_val = float(max(p_low, p_high))
        ci = (est, est)
    else:
        t_low = (est - low_f) / se
        t_high = (high_f - est) / se
        p_low = float(stats.t.sf(t_low, df))
        p_high = float(stats.t.sf(t_high, df))
        h = float(stats.t.isf(alpha, df)) * se
        stat = float(min(t_low, t_high))
        p_val = float(max(p_low, p_high))
        ci = (float(est - h), float(est + h))

    res = TestResult("TOST equivalence test", stat, p_val, df, est, ci, _default_alpha=alpha)
    res.extra.update(low=low_f, high=high_f, p_low=p_low, p_high=p_high)
    return res


# ---------------------------------------------------------------------------- power and sample size
def _resolve_t_kind(kind: str, two_sample: bool | None) -> str:
    if two_sample is not None:
        if not isinstance(two_sample, (bool, np.bool_)):
            raise TypeError("two_sample must be a boolean.")
        return "two-sample" if two_sample else "one-sample"
    if not isinstance(kind, str) or kind not in ("two-sample", "one-sample", "paired"):
        raise ValueError("kind must be 'two-sample', 'one-sample', or 'paired'.")
    return kind


def power_t(
    n: int,
    delta: float,
    sd: float,
    alpha: float = 0.05,
    kind: str = "two-sample",
    alternative: str = "two-sided",
    *,
    two_sample: bool | None = None,
) -> float:
    """Power of a t test to detect a true difference ``delta`` (n = per group for two-sample tests).

    Exact noncentral-t calculation (same as R's power.t.test with strict=TRUE).
    """
    n_int = as_int_param(n, "n", min_val=2)
    delta_f = as_real_float(delta, "delta")
    sd_f = as_real_float(sd, "sd")
    if sd_f <= 0.0:
        raise ValueError("sd must be strictly positive.")
    alpha_f = check_alpha(alpha)
    alt = _check_alternative(alternative)
    resolved_kind = _resolve_t_kind(kind, two_sample)

    if resolved_kind == "two-sample":
        df = 2 * n_int - 2
        nc = (delta_f / sd_f) * np.sqrt(n_int / 2.0)
    else:
        df = n_int - 1
        nc = (delta_f / sd_f) * np.sqrt(n_int)

    if alt == "two-sided":
        tc = float(stats.t.isf(alpha_f / 2.0, df))
        pw = float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
        approx = float(stats.norm.sf(tc - nc) + stats.norm.cdf(-tc - nc))
    elif alt == "greater":
        tc = float(stats.t.isf(alpha_f, df))
        pw = float(stats.nct.sf(tc, df, nc))
        approx = float(stats.norm.sf(tc - nc))
    else:
        tc = float(stats.t.isf(alpha_f, df))
        pw = float(stats.nct.sf(tc, df, -nc))
        approx = float(stats.norm.sf(tc + nc))

    val = approx if not np.isfinite(pw) else pw
    return float(min(max(val, 0.0), 1.0))


def sample_size_t(
    delta: float,
    sd: float,
    power: float = 0.8,
    alpha: float = 0.05,
    kind: str = "two-sample",
    alternative: str = "two-sided",
    *,
    two_sample: bool | None = None,
) -> int:
    """Smallest n (per group for two-sample) giving at least the requested power."""
    delta_f = as_real_float(delta, "delta")
    sd_f = as_real_float(sd, "sd")
    if sd_f <= 0.0:
        raise ValueError("sd must be strictly positive.")
    power_f = as_real_float(power, "power")
    if not 0.0 < power_f < 1.0:
        raise ValueError("power must be strictly between 0 and 1.")
    alpha_f = check_alpha(alpha)
    if power_f <= alpha_f:
        raise ValueError("Target power must exceed significance level alpha.")
    alt = _check_alternative(alternative)
    resolved_kind = _resolve_t_kind(kind, two_sample)

    if delta_f == 0.0:
        raise ValueError("Need a non-zero delta to compute sample size.")
    if alt == "greater" and delta_f <= 0.0:
        raise ValueError("alternative='greater' requires delta > 0.")
    if alt == "less" and delta_f >= 0.0:
        raise ValueError("alternative='less' requires delta < 0.")

    def pw(n_cand: int) -> float:
        return power_t(n_cand, delta_f, sd_f, alpha_f, resolved_kind, alt)

    if pw(2) >= power_f:
        return 2
    lo, hi = 2, 4
    while pw(hi) < power_f:
        lo, hi = hi, hi * 2
        if hi > 10**8:
            raise ValueError("Required sample size exceeds 1e8.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if pw(mid) < power_f else (lo, mid)
    return hi


# ---------------------------------------------------------------------------- outliers
def grubbs(x, alpha: float = 0.05) -> TestResult:
    """Grubbs' test for a single outlier (two-sided), assuming the rest of the data are normal."""
    alpha_f = check_alpha(alpha)
    a = as_1d(x, min_n=3)
    n = int(a.size)
    _, scale, u, u_mean, u_sd = _sample_moments(a)
    t_crit = float(stats.t.isf(alpha_f / (2.0 * n), n - 2))
    g_crit = float((n - 1) / np.sqrt(n) * np.sqrt(t_crit * t_crit / (n - 2 + t_crit * t_crit)))

    if scale == 0.0 or u_sd == 0.0:
        res = TestResult("Grubbs outlier test", 0.0, 1.0)
        res.extra.update(index=0, value=float(a[0]), critical_value=g_crit)
        return res

    dev = np.abs(u - u_mean)
    i = int(np.argmax(dev))
    g = float(dev[i] / u_sd)
    denom = (n - 1) ** 2 - n * g**2
    t_obs = float(np.sqrt(n * (n - 2) * g**2 / denom)) if denom > 0.0 else float(np.inf)
    p = float(min(1.0, 2.0 * n * stats.t.sf(t_obs, n - 2)))
    res = TestResult("Grubbs outlier test", g, p)
    res.extra.update(index=i, value=float(a[i]), critical_value=g_crit)
    return res
