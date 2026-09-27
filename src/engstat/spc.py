"""Statistical process control: control charts, run rules, and process capability.

Control-chart constants (d2, d3, c4 and the A, B, D factors) are COMPUTED from their
definitions (range and standard-deviation distributions of normal samples), not copied from
tables; they reproduce the tabulated values.

>>> from engstat import spc
>>> round(spc.d2(5), 3), round(spc.c4(5), 4), round(spc.A2(5), 3)
(2.326, 0.94, 0.577)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy import integrate, special, stats

from ._common import as_1d, check_conf


# ---------------------------------------------------------------------------- constants
@cache
def d2(n: int) -> float:
    """Mean of the range of n standard-normal values: integral of 1 - Phi^n - (1 - Phi)^n."""
    if n < 2:
        raise ValueError("n must be >= 2")
    f = lambda x: 1 - stats.norm.cdf(x) ** n - stats.norm.sf(x) ** n  # noqa: E731
    return float(integrate.quad(f, -np.inf, np.inf)[0])


@cache
def d3(n: int) -> float:
    """Standard deviation of the range of n standard-normal values (double integral)."""
    if n < 2:
        raise ValueError("n must be >= 2")

    def inner(x):  # integral over y > x of 1 - Phi(y)^n - (1-Phi(x))^n + (Phi(y) - Phi(x))^n
        F = stats.norm.cdf
        g = lambda y: 1 - F(y) ** n - (1 - F(x)) ** n + (F(y) - F(x)) ** n  # noqa: E731
        return integrate.quad(g, x, np.inf, limit=200)[0]

    e_w2 = 2 * integrate.quad(inner, -np.inf, np.inf, limit=200)[0]
    return float(np.sqrt(e_w2 - d2(n) ** 2))


def c4(n: int) -> float:
    """E[s] / sigma for samples of size n: sqrt(2/(n-1)) Gamma(n/2) / Gamma((n-1)/2)."""
    return float(np.sqrt(2 / (n - 1)) * np.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2)))


def A2(n: int) -> float:
    return float(3 / (d2(n) * np.sqrt(n)))


def D3(n: int) -> float:
    return float(max(0.0, 1 - 3 * d3(n) / d2(n)))


def D4(n: int) -> float:
    return float(1 + 3 * d3(n) / d2(n))


def A3(n: int) -> float:
    return float(3 / (c4(n) * np.sqrt(n)))


def B3(n: int) -> float:
    return float(max(0.0, 1 - 3 * np.sqrt(1 - c4(n) ** 2) / c4(n)))


def B4(n: int) -> float:
    return float(1 + 3 * np.sqrt(1 - c4(n) ** 2) / c4(n))


# ---------------------------------------------------------------------------- charts
@dataclass
class ControlChart:
    """A control chart: plotted points, centre line and limits (arrays, so varying limits work)."""

    name: str
    points: np.ndarray
    center: np.ndarray
    lcl: np.ndarray
    ucl: np.ndarray
    sigma: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def out_of_control(self) -> np.ndarray:
        """Indices of points beyond the control limits (rule 1)."""
        return np.where((self.points > self.ucl) | (self.points < self.lcl))[0]

    def rule_violations(self) -> list[tuple[int, str]]:
        """Western Electric rules 1-4 (requires a symmetric chart with known sigma of the points)."""
        return western_electric(self.points, self.center, (self.ucl - self.center) / 3)

    def __str__(self) -> str:
        return (f"{self.name}: CL = {np.mean(self.center):.5g}, LCL = {np.mean(self.lcl):.5g}, "
                f"UCL = {np.mean(self.ucl):.5g}; points outside: {self.out_of_control.tolist()}")


def _subgroups(data) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Give subgroups as a 2D array: one row per subgroup, n >= 2 columns.")
    return arr


def xbar_r(subgroups) -> tuple[ControlChart, ControlChart]:
    """X-bar and R charts from rational subgroups (rows)."""
    x = _subgroups(subgroups)
    n = x.shape[1]
    means, ranges = x.mean(axis=1), np.ptp(x, axis=1)
    xbb, rbar = means.mean(), ranges.mean()
    m = np.ones(len(means))
    sigma = rbar / d2(n)
    xc = ControlChart("X-bar chart", means, xbb * m, (xbb - A2(n) * rbar) * m, (xbb + A2(n) * rbar) * m, sigma)
    rc = ControlChart("R chart", ranges, rbar * m, D3(n) * rbar * m, D4(n) * rbar * m)
    return xc, rc


def xbar_s(subgroups) -> tuple[ControlChart, ControlChart]:
    """X-bar and S charts (preferred for subgroups larger than about 10)."""
    x = _subgroups(subgroups)
    n = x.shape[1]
    means, sds = x.mean(axis=1), x.std(axis=1, ddof=1)
    xbb, sbar = means.mean(), sds.mean()
    m = np.ones(len(means))
    xc = ControlChart("X-bar chart", means, xbb * m, (xbb - A3(n) * sbar) * m, (xbb + A3(n) * sbar) * m,
                      sbar / c4(n))
    sc = ControlChart("S chart", sds, sbar * m, B3(n) * sbar * m, B4(n) * sbar * m)
    return xc, sc


def imr(x, target: float | None = None, sigma: float | None = None) -> tuple[ControlChart, ControlChart]:
    """Individuals and moving-range charts.

    Phase I (default): centre = sample mean, sigma = MRbar / d2(2) = MRbar / 1.128.
    Phase II (monitoring): pass the known/standard ``target`` and ``sigma``."""
    a = as_1d(x, min_n=3)
    mr = np.abs(np.diff(a))
    mrbar = mr.mean()
    sig = mrbar / d2(2) if sigma is None else float(sigma)
    mu = a.mean() if target is None else float(target)
    m = np.ones(a.size)
    ic = ControlChart("Individuals chart", a, mu * m, (mu - 3 * sig) * m, (mu + 3 * sig) * m, sig)
    if sigma is not None:
        mrbar = d2(2) * sig
    mm = np.ones(mr.size)
    mc = ControlChart("Moving-range chart", mr, mrbar * mm, 0 * mm, D4(2) * mrbar * mm)
    return ic, mc


def p_chart(defectives, sizes) -> ControlChart:
    """Fraction nonconforming (limits vary with subgroup size)."""
    d, n = np.asarray(defectives, dtype=float), np.asarray(sizes, dtype=float) * np.ones(len(defectives))
    pbar = d.sum() / n.sum()
    s = np.sqrt(pbar * (1 - pbar) / n)
    return ControlChart("p chart", d / n, pbar * np.ones(d.size), np.maximum(0, pbar - 3 * s), pbar + 3 * s)


def np_chart(defectives, size: int) -> ControlChart:
    d = np.asarray(defectives, dtype=float)
    pbar = d.mean() / size
    s = np.sqrt(size * pbar * (1 - pbar))
    m = np.ones(d.size)
    return ControlChart("np chart", d, size * pbar * m, max(0, size * pbar - 3 * s) * m, (size * pbar + 3 * s) * m)


def c_chart(counts) -> ControlChart:
    c = np.asarray(counts, dtype=float)
    cbar = c.mean()
    m = np.ones(c.size)
    return ControlChart("c chart", c, cbar * m, max(0, cbar - 3 * np.sqrt(cbar)) * m, (cbar + 3 * np.sqrt(cbar)) * m)


def u_chart(counts, units) -> ControlChart:
    c, n = np.asarray(counts, dtype=float), np.asarray(units, dtype=float) * np.ones(len(counts))
    ubar = c.sum() / n.sum()
    s = np.sqrt(ubar / n)
    return ControlChart("u chart", c / n, ubar * np.ones(c.size), np.maximum(0, ubar - 3 * s), ubar + 3 * s)


def ewma(x, target: float | None = None, sigma: float | None = None, lam: float = 0.2, L: float = 3.0) -> ControlChart:
    """EWMA chart z_i = lam x_i + (1 - lam) z_{i-1}, with exact time-varying limits.
    Detects small sustained shifts much faster than a Shewhart chart."""
    a = as_1d(x, min_n=2)
    mu = a.mean() if target is None else target
    sig = imr(a)[0].sigma if sigma is None else sigma
    z = np.empty(a.size)
    prev = mu
    for i, v in enumerate(a):
        prev = lam * v + (1 - lam) * prev
        z[i] = prev
    i = np.arange(1, a.size + 1)
    w = L * sig * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * i)))
    return ControlChart("EWMA chart", z, mu * np.ones(a.size), mu - w, mu + w, sig, {"lambda": lam, "L": L})


def cusum(x, target: float | None = None, sigma: float | None = None, k: float = 0.5, h: float = 5.0) -> ControlChart:
    """Tabular CUSUM with reference value k and decision interval h (in units of sigma).
    ``points`` holds C+ and ``extra['lower']`` holds C-; a signal occurs when either exceeds h sigma."""
    a = as_1d(x, min_n=2)
    mu = a.mean() if target is None else target
    sig = imr(a)[0].sigma if sigma is None else sigma
    cp, cm = np.zeros(a.size), np.zeros(a.size)
    hi = lo = 0.0
    for i, v in enumerate(a):
        hi = max(0.0, hi + v - mu - k * sig)
        lo = max(0.0, lo + mu - k * sig - v)
        cp[i], cm[i] = hi, lo
    m = np.ones(a.size)
    chart = ControlChart("CUSUM chart", cp, 0 * m, -h * sig * m, h * sig * m, sig, {"lower": cm, "k": k, "h": h})
    chart.extra["signals"] = np.where((cp > h * sig) | (cm > h * sig))[0]
    return chart


def western_electric(points, center, sigma) -> list[tuple[int, str]]:
    """Western Electric rules: (1) 1 point beyond 3 sigma; (2) 2 of 3 beyond 2 sigma on one side;
    (3) 4 of 5 beyond 1 sigma on one side; (4) 8 in a row on one side of the centre line."""
    x = np.asarray(points, dtype=float)
    c = np.asarray(center, dtype=float) * np.ones(x.size)
    s = np.asarray(sigma, dtype=float) * np.ones(x.size)
    z = (x - c) / s
    out = []
    for i in range(x.size):
        if abs(z[i]) > 3:
            out.append((i, "rule 1: beyond 3 sigma"))
        for side in (1, -1):
            if i >= 2 and np.sum(side * z[i - 2 : i + 1] > 2) >= 2 and side * z[i] > 2:
                out.append((i, "rule 2: 2 of 3 beyond 2 sigma"))
            if i >= 4 and np.sum(side * z[i - 4 : i + 1] > 1) >= 4 and side * z[i] > 1:
                out.append((i, "rule 3: 4 of 5 beyond 1 sigma"))
            if i >= 7 and np.all(side * z[i - 7 : i + 1] > 0):
                out.append((i, "rule 4: 8 in a row on one side"))
    return out


def arl_shewhart(shift: float, L: float = 3.0, n: int = 1) -> float:
    """Average run length of an X-bar chart for a mean shift of ``shift`` process sigmas."""
    d = shift * np.sqrt(n)
    p = stats.norm.sf(L - d) + stats.norm.cdf(-L - d)
    return float(1 / p)


# ---------------------------------------------------------------------------- capability
@dataclass
class Capability:
    n: int
    mean: float
    sigma_within: float
    sigma_overall: float
    cp: float
    cpk: float
    pp: float
    ppk: float
    cp_ci: tuple[float, float]
    cpk_ci: tuple[float, float]
    ppm_expected: float

    def __str__(self) -> str:
        return (f"n = {self.n}, mean = {self.mean:.5g}, sigma within = {self.sigma_within:.4g}, "
                f"overall = {self.sigma_overall:.4g}\n"
                f"Cp  = {self.cp:.3f}  [{self.cp_ci[0]:.3f}, {self.cp_ci[1]:.3f}]\n"
                f"Cpk = {self.cpk:.3f}  [{self.cpk_ci[0]:.3f}, {self.cpk_ci[1]:.3f}]\n"
                f"Pp  = {self.pp:.3f},  Ppk = {self.ppk:.3f}\n"
                f"expected nonconforming (overall sigma) = {self.ppm_expected:.1f} ppm")


def capability(x, lsl: float, usl: float, sigma_within: float | None = None, conf: float = 0.95) -> Capability:
    """Process capability. Cp/Cpk use the within-subgroup sigma (default: from the moving range),
    Pp/Ppk the overall sample sigma. CIs: exact chi-square for Cp, Bissell (1990) for Cpk."""
    a = as_1d(x, min_n=5)
    n, mu, s_all = a.size, a.mean(), a.std(ddof=1)
    s_w = imr(a)[0].sigma if sigma_within is None else sigma_within
    cp = (usl - lsl) / (6 * s_w)
    cpk = min(usl - mu, mu - lsl) / (3 * s_w)
    pp = (usl - lsl) / (6 * s_all)
    ppk = min(usl - mu, mu - lsl) / (3 * s_all)
    alpha = 1 - check_conf(conf)
    nu = n - 1
    cp_ci = (cp * np.sqrt(stats.chi2.ppf(alpha / 2, nu) / nu), cp * np.sqrt(stats.chi2.ppf(1 - alpha / 2, nu) / nu))
    z = stats.norm.ppf(1 - alpha / 2)
    se_cpk = np.sqrt(1 / (9 * n) + cpk**2 / (2 * (n - 1)))
    ppm = 1e6 * (stats.norm.cdf((lsl - mu) / s_all) + stats.norm.sf((usl - mu) / s_all))
    return Capability(n, mu, s_w, s_all, cp, cpk, pp, ppk, cp_ci, (cpk - z * se_cpk, cpk + z * se_cpk), ppm)


# ---------------------------------------------------------------------------- non-normal capability
@dataclass
class NonNormalCapability:
    method: str
    n: int
    distribution: str
    params: tuple
    pp: float
    ppk: float
    ppl: float
    ppu: float
    ppm_expected: float
    ppm_observed: float
    boxcox_lambda: float | None = None

    def __str__(self) -> str:
        how = (f"Box-Cox transformation (lambda = {self.boxcox_lambda:.3f})" if self.method == "boxcox"
               else f"percentile method, fitted {self.distribution}")
        return (f"non-normal capability ({how}), n = {self.n}\n"
                f"Pp = {self.pp:.3f}, Ppk = {self.ppk:.3f} (Ppl = {self.ppl:.3f}, Ppu = {self.ppu:.3f})\n"
                f"expected nonconforming {self.ppm_expected:.1f} ppm, observed {self.ppm_observed:.0f} ppm")


def capability_nonnormal(x, lsl: float | None = None, usl: float | None = None, dist: str = "auto",
                         method: str = "percentile") -> NonNormalCapability:
    """Process performance for non-normal data. One or both specification limits may be given.

    ``method='percentile'`` (ISO 22514-2, Clements): fit a distribution (``dist`` = a scipy.stats name,
    or 'auto' to choose the best of lognormal, Weibull, gamma and normal by AIC) and replace the normal
    6-sigma spread by its 0.135 % and 99.865 % quantiles, measured from the median.
    ``method='boxcox'``: transform data and limits with the maximum-likelihood Box-Cox lambda (positive
    data only) and compute normal indices on the transformed scale.
    Undefined one-sided indices are reported as nan."""
    from .distributions import fit_best

    a = as_1d(x, "x", 10)
    if lsl is None and usl is None:
        raise ValueError("Give at least one specification limit.")
    nan = float("nan")
    observed = 1e6 * np.mean((a < lsl if lsl is not None else False) | (a > usl if usl is not None else False))
    if method == "percentile":
        if dist == "auto":
            best = fit_best(a, candidates=("lognorm", "weibull_min", "gamma", "norm"))[0]
            name, params = best.name, tuple(float(v) for v in best.params)
        else:
            name = dist
            d = getattr(stats, dist)
            params = tuple(float(v) for v in (d.fit(a, floc=0) if dist in ("lognorm", "weibull_min", "gamma", "expon")
                                             and a.min() > 0 else d.fit(a)))
        fd = getattr(stats, name)(*params)
        tail_p = stats.norm.cdf(-3.0)                   # "0.135 %" exactly: the normal tail beyond 3 sigma
        lo_q, med, hi_q = fd.ppf(tail_p), fd.ppf(0.5), fd.isf(tail_p)
        ppu = (usl - med) / (hi_q - med) if usl is not None else nan
        ppl = (med - lsl) / (med - lo_q) if lsl is not None else nan
        pp = (usl - lsl) / (hi_q - lo_q) if lsl is not None and usl is not None else nan
        tail = (fd.cdf(lsl) if lsl is not None else 0.0) + (fd.sf(usl) if usl is not None else 0.0)
        return NonNormalCapability("percentile", a.size, name, params, float(pp), float(np.nanmin([ppl, ppu])),
                                   float(ppl), float(ppu), float(1e6 * tail), float(observed))
    if method == "boxcox":
        if a.min() <= 0 or (lsl is not None and lsl <= 0) or (usl is not None and usl <= 0):
            raise ValueError("Box-Cox needs positive data and positive specification limits.")
        t, lam = stats.boxcox(a)
        tf = (lambda v: np.log(v)) if abs(lam) < 1e-12 else (lambda v: (v**lam - 1) / lam)
        mu, sd = t.mean(), t.std(ddof=1)
        # (v^lam - 1)/lam increases with v for every lam, so the transformed limits keep their order
        tl, tu = (tf(lsl) if lsl is not None else None), (tf(usl) if usl is not None else None)
        ppu = (tu - mu) / (3 * sd) if tu is not None else nan
        ppl = (mu - tl) / (3 * sd) if tl is not None else nan
        pp = (tu - tl) / (6 * sd) if tl is not None and tu is not None else nan
        tail = ((stats.norm.cdf(tl, mu, sd) if tl is not None else 0.0)
                + (stats.norm.sf(tu, mu, sd) if tu is not None else 0.0))
        return NonNormalCapability("boxcox", a.size, "normal (transformed)", (float(mu), float(sd)), float(pp),
                                   float(np.nanmin([ppl, ppu])), float(ppl), float(ppu), float(1e6 * tail),
                                   float(observed), float(lam))
    raise ValueError("method must be 'percentile' or 'boxcox'.")
