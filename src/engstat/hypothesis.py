"""Hypothesis tests, equivalence testing (TOST), power and sample size, outliers.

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

from ._common import as_1d, check_conf


@dataclass
class TestResult:
    """Outcome of a statistical test."""

    name: str
    statistic: float
    p_value: float
    df: float | tuple | None = None
    estimate: float | None = None
    ci: tuple[float, float] | None = None
    alternative: str = "two-sided"
    extra: dict = field(default_factory=dict)

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def conclusion(self, alpha: float = 0.05) -> str:
        verdict = "reject H0" if self.significant(alpha) else "do not reject H0"
        return f"{self.name}: p = {self.p_value:.4g} -> {verdict} at alpha = {alpha:g}"

    def __str__(self) -> str:
        lines = [f"{self.name}", f"  statistic = {self.statistic:.6g}", f"  p-value   = {self.p_value:.4g}"]
        if self.df is not None:
            lines.append(f"  df        = {self.df}")
        if self.estimate is not None:
            ci = f"  [{self.ci[0]:.6g}, {self.ci[1]:.6g}]" if self.ci else ""
            lines.append(f"  estimate  = {self.estimate:.6g}{ci}")
        return "\n".join(lines)


def _t_ci(est, se, df, conf, alternative):
    alpha = 1 - check_conf(conf)
    if alternative == "two-sided":
        h = stats.t.ppf(1 - alpha / 2, df) * se
        return float(est - h), float(est + h)
    h = stats.t.ppf(1 - alpha, df) * se
    return (float(est - h), np.inf) if alternative == "greater" else (-np.inf, float(est + h))


def t_test_1samp(x, mu0: float = 0.0, alternative: str = "two-sided", conf: float = 0.95) -> TestResult:
    """One-sample t test of H0: mean = mu0."""
    a = as_1d(x, min_n=2)
    r = stats.ttest_1samp(a, mu0, alternative=alternative)
    se = a.std(ddof=1) / np.sqrt(a.size)
    return TestResult("one-sample t test", float(r.statistic), float(r.pvalue), a.size - 1,
                      float(a.mean()),
                      _t_ci(a.mean(), se, a.size - 1, conf, alternative), alternative)


def t_test_2samp(x, y, equal_var: bool = False, alternative: str = "two-sided", conf: float = 0.95) -> TestResult:
    """Two-sample t test of H0: mean(x) = mean(y). Welch's version (unequal variances) by default."""
    a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
    r = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if equal_var:
        df = a.size + b.size - 2
        sp2 = ((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / df
        se = np.sqrt(sp2 * (1 / a.size + 1 / b.size))
    else:
        df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))  # Welch-Satterthwaite
        se = np.sqrt(va + vb)
    diff = float(a.mean() - b.mean())
    name = "pooled two-sample t test" if equal_var else "Welch two-sample t test"
    ci = _t_ci(diff, se, df, conf, alternative)
    return TestResult(name, float(r.statistic), float(r.pvalue), float(df), diff, ci, alternative)


def t_test_paired(x, y, alternative: str = "two-sided", conf: float = 0.95) -> TestResult:
    """Paired t test (e.g. two methods measuring the same specimens)."""
    a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
    if a.size != b.size:
        raise ValueError("Paired samples must have the same length.")
    res = t_test_1samp(a - b, 0.0, alternative, conf)
    res.name = "paired t test"
    return res


def f_test_variances(x, y, alternative: str = "two-sided") -> TestResult:
    """F test of H0: var(x) = var(y). Sensitive to non-normality - consider :func:`levene`."""
    a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
    f = a.var(ddof=1) / b.var(ddof=1)
    d1, d2 = a.size - 1, b.size - 1
    if alternative == "greater":
        p = stats.f.sf(f, d1, d2)
    elif alternative == "less":
        p = stats.f.cdf(f, d1, d2)
    else:
        p = 2 * min(stats.f.cdf(f, d1, d2), stats.f.sf(f, d1, d2))
    return TestResult("F test for equal variances", f, float(min(p, 1.0)), (d1, d2), f, None, alternative)


def levene(*groups) -> TestResult:
    """Brown-Forsythe/Levene test for equal variances (median-centred, robust)."""
    r = stats.levene(*[as_1d(g, min_n=2) for g in groups], center="median")
    return TestResult("Levene (Brown-Forsythe) test", float(r.statistic), float(r.pvalue))


def chi2_independence(table) -> TestResult:
    """Chi-square test of independence for a contingency table."""
    chi2, p, dof, expected = stats.chi2_contingency(np.asarray(table))
    res = TestResult("chi-square test of independence", float(chi2), float(p), int(dof))
    res.extra["expected"] = expected
    if (expected < 5).any():
        res.extra["warning"] = "Some expected counts are below 5; consider Fisher's exact test."
    return res


def normality(x) -> dict[str, TestResult]:
    """Shapiro-Wilk and Anderson-Darling tests of normality."""
    a = as_1d(x, min_n=3)
    sw = stats.shapiro(a)
    # Anderson-Darling statistic from its definition (mean and std estimated from the data)
    n = a.size
    z = np.sort((a - a.mean()) / a.std(ddof=1))
    i = np.arange(1, n + 1)
    ad_stat = -n - np.mean((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
    # p-value (D'Agostino & Stephens 1986, case 3: parameters estimated)
    a2 = ad_stat * (1 + 0.75 / n + 2.25 / n**2)
    if a2 >= 0.6:
        p = np.exp(1.2937 - 5.709 * a2 + 0.0186 * a2**2)
    elif a2 >= 0.34:
        p = np.exp(0.9177 - 4.279 * a2 - 1.38 * a2**2)
    elif a2 >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a2 - 59.938 * a2**2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a2 - 223.73 * a2**2)
    return {"shapiro-wilk": TestResult("Shapiro-Wilk", float(sw.statistic), float(sw.pvalue)),
            "anderson-darling": TestResult("Anderson-Darling", float(ad_stat), float(min(max(p, 0.0), 1.0)))}


def mann_whitney(x, y, alternative: str = "two-sided") -> TestResult:
    """Mann-Whitney U (Wilcoxon rank-sum) test: nonparametric alternative to the two-sample t test."""
    r = stats.mannwhitneyu(as_1d(x), as_1d(y), alternative=alternative)
    return TestResult("Mann-Whitney U test", float(r.statistic), float(r.pvalue), alternative=alternative)


def wilcoxon_signed_rank(x, y=None, alternative: str = "two-sided") -> TestResult:
    """Wilcoxon signed-rank test (one sample about 0, or paired x - y)."""
    d = as_1d(x) if y is None else as_1d(x) - as_1d(y)
    r = stats.wilcoxon(d, alternative=alternative)
    return TestResult("Wilcoxon signed-rank test", float(r.statistic), float(r.pvalue), alternative=alternative)


# ---------------------------------------------------------------------------- equivalence
def tost(x, y=None, low: float = -1.0, high: float = 1.0, conf: float = 0.95, paired: bool = False) -> TestResult:
    """Two one-sided tests (TOST) for EQUIVALENCE: H0 is |difference| outside [low, high].

    A small p-value supports equivalence (e.g. a new method agrees with the reference within
    +/- delta). The reported CI is the (1 - 2 alpha) interval: equivalence <=> CI inside [low, high].
    One sample (y=None): tests the mean of x; two samples: Welch difference; paired: mean of x - y.
    """
    alpha = 1 - check_conf(conf)
    if y is None or paired:
        d = as_1d(x, min_n=2) if y is None else as_1d(x, min_n=2) - as_1d(y, min_n=2)
        est, se, df = d.mean(), d.std(ddof=1) / np.sqrt(d.size), d.size - 1
    else:
        a, b = as_1d(x, "x", 2), as_1d(y, "y", 2)
        va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
        est, se = a.mean() - b.mean(), np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    p_low = stats.t.sf((est - low) / se, df)  # H0: diff <= low
    p_high = stats.t.cdf((est - high) / se, df)  # H0: diff >= high
    h = stats.t.ppf(1 - alpha, df) * se
    res = TestResult("TOST equivalence test", float(min((est - low) / se, (high - est) / se)),
                     float(max(p_low, p_high)),
                     float(df), float(est), (float(est - h), float(est + h)))
    res.extra.update(low=low, high=high, p_low=float(p_low), p_high=float(p_high))
    return res


# ---------------------------------------------------------------------------- power and sample size
def power_t(n: int, delta: float, sd: float, alpha: float = 0.05, kind: str = "two-sample",
            alternative: str = "two-sided") -> float:
    """Power of a t test to detect a true difference ``delta`` (n = per group for two-sample tests).

    Exact noncentral-t calculation (same as R's power.t.test with strict=TRUE)."""
    if kind == "two-sample":
        df, nc = 2 * n - 2, delta / sd * np.sqrt(n / 2)
    elif kind in ("one-sample", "paired"):
        df, nc = n - 1, delta / sd * np.sqrt(n)
    else:
        raise ValueError("kind must be 'two-sample', 'one-sample' or 'paired'.")
    if alternative == "two-sided":
        tc = stats.t.ppf(1 - alpha / 2, df)
        pw = stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        approx = stats.norm.sf(tc - abs(nc))
    else:
        tc = stats.t.ppf(1 - alpha, df)
        pw = stats.nct.sf(tc, df, abs(nc))
        approx = stats.norm.sf(tc - abs(nc))
    # SciPy's noncentral t can return NaN for very large noncentrality; power is then ~ normal approx.
    return float(approx if not np.isfinite(pw) else pw)


def sample_size_t(delta: float, sd: float, power: float = 0.8, alpha: float = 0.05, kind: str = "two-sample",
                  alternative: str = "two-sided") -> int:
    """Smallest n (per group for two-sample) giving at least the requested power."""
    if not 0 < power < 1 or delta == 0:
        raise ValueError("Need 0 < power < 1 and a non-zero delta.")
    pw = lambda n: power_t(n, delta, sd, alpha, kind, alternative)  # noqa: E731
    lo, hi = 1, 2  # power increases with n: double until reached, then bisect on integers
    while pw(hi) < power:
        lo, hi = hi, hi * 2
        if hi > 10**8:
            raise ValueError("Required sample size exceeds 1e8.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    return hi


# ---------------------------------------------------------------------------- outliers
def grubbs(x, alpha: float = 0.05) -> TestResult:
    """Grubbs' test for a single outlier (two-sided), assuming the rest of the data are normal."""
    a = as_1d(x, min_n=3)
    n = a.size
    dev = np.abs(a - a.mean())
    i = int(np.argmax(dev))
    g = dev[i] / a.std(ddof=1)
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    g_crit = (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t))
    # p-value via the t distribution (Bonferroni-type, conservative)
    t_obs = np.sqrt(n * (n - 2) * g**2 / ((n - 1) ** 2 - n * g**2)) if g**2 < (n - 1) ** 2 / n else np.inf
    p = min(1.0, 2 * n * stats.t.sf(t_obs, n - 2))
    res = TestResult("Grubbs outlier test", float(g), float(p))
    res.extra.update(index=i, value=float(a[i]), critical_value=float(g_crit))
    return res
