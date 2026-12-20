"""Reliability and life data: Weibull analysis with censoring, Kaplan-Meier, and exponential MTBF.

>>> from engstat import reliability as rel
>>> rel.median_ranks(4).round(4).tolist()
[0.1591, 0.3864, 0.6136, 0.8409]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from ._common import _reject_bool_complex, as_1d, as_int_param, as_real_float, check_conf, table

__all__ = [
    "KaplanMeier",
    "WeibullFit",
    "adjusted_ranks",
    "kaplan_meier",
    "median_ranks",
    "mtbf_ci",
    "weibull_fit",
]


def _as_nonneg_time(t) -> tuple[np.ndarray, bool]:
    raw = np.asarray(t)
    _reject_bool_complex(raw, "t")
    t_arr = np.asarray(raw, dtype=float)
    if np.isnan(t_arr).any() or np.any(t_arr < 0.0):
        raise ValueError("t must be non-negative and must not contain NaN.")
    return t_arr, raw.ndim == 0


def _as_failed_mask(failed, n: int) -> np.ndarray:
    if failed is None:
        return np.ones(n, dtype=bool)
    raw = np.asarray(failed)
    if raw.ndim != 1 or raw.size != n:
        raise ValueError(f"failed must be a 1D sequence of length {n}, got shape {raw.shape}.")
    if np.issubdtype(raw.dtype, np.bool_):
        return raw.astype(bool, copy=True)
    if np.iscomplexobj(raw):
        raise TypeError("failed must contain boolean or 0/1 values, not complex.")
    arr = np.asarray(raw, dtype=float)
    if not np.isfinite(arr).all() or not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("failed must contain only boolean or 0/1 values.")
    return arr.astype(bool)


def median_ranks(n: int) -> np.ndarray:
    """Benard's approximation to median ranks: ``(i - 0.3) / (n + 0.4)``."""
    n_i = as_int_param(n, "n", min_val=1)
    i = np.arange(1, n_i + 1, dtype=float)
    return (i - 0.3) / (n_i + 0.4)


def adjusted_ranks(times, failed=None) -> tuple[np.ndarray, np.ndarray]:
    """Failure times and their plotting positions ``F`` using Johnson's adjusted ranks for suspensions
    and Benard's median-rank formula. Ties between failures and suspensions place failures first.
    """
    t = as_1d(times, "times", min_n=1, allow_nan=False)
    if np.any(t < 0.0):
        raise ValueError("times must be non-negative.")
    f = _as_failed_mask(failed, t.size)
    order = np.lexsort((~f, t))
    ts, fs = t[order], f[order]
    n = t.size
    out_t, out_r, prev = [], [], 0.0
    for i, (ti, fi) in enumerate(zip(ts, fs)):
        if fi:
            prev += (n + 1.0 - prev) / (1.0 + (n - i))
            out_t.append(ti)
            out_r.append(prev)
    r = np.asarray(out_r, dtype=float)
    return np.asarray(out_t, dtype=float), (r - 0.3) / (n + 0.4)


@dataclass
class WeibullFit:
    """Two-parameter Weibull fit: ``R(t) = exp(-(t / eta) ** beta)``."""

    beta: float
    eta: float
    method: str
    beta_ci: tuple[float, float] | None = None
    eta_ci: tuple[float, float] | None = None
    n_failures: int = 0
    n_censored: int = 0
    cov_log: np.ndarray | None = None

    def reliability(self, t):
        t_arr, is_scalar = _as_nonneg_time(t)
        with np.errstate(over="ignore"):
            out = np.exp(-((t_arr / self.eta) ** self.beta))
        return float(out) if is_scalar else out

    def cdf(self, t):
        t_arr, is_scalar = _as_nonneg_time(t)
        with np.errstate(over="ignore"):
            out = -np.expm1(-((t_arr / self.eta) ** self.beta))
        return float(out) if is_scalar else out

    def hazard(self, t):
        t_arr, is_scalar = _as_nonneg_time(t)
        z_val = np.inf if self.beta < 1.0 else (1.0 / self.eta if self.beta == 1.0 else 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            h = (self.beta / self.eta) * ((t_arr / self.eta) ** (self.beta - 1.0))
        out = np.where(t_arr == 0.0, z_val, h)
        return float(out) if is_scalar else out

    def b_life(self, percent: float = 10.0) -> float:
        """Time by which ``percent`` % of units have failed (for example, ``B10`` life at ``10.0``)."""
        p = as_real_float(percent, "percent")
        if not 0.0 < p < 100.0:
            raise ValueError("percent must be strictly between 0 and 100.")
        return float(self.eta * (-np.log1p(-p / 100.0)) ** (1.0 / self.beta))

    def b_life_ci(self, percent: float = 10.0, conf: float = 0.95) -> tuple[float, float]:
        """Two-sided Wald confidence interval for ``B_p`` life on the log-time scale using the full
        ``2 x 2`` covariance matrix of ``(ln beta, ln eta)``.
        """
        c_level = check_conf(conf)
        bp = self.b_life(percent)
        if self.cov_log is None:
            raise ValueError("b_life_ci requires a log-parameter covariance matrix (fit with method='mle').")
        cov = np.asarray(self.cov_log, dtype=float)
        c = float(np.log(-np.log1p(-float(percent) / 100.0)))
        grad = np.array([-c / self.beta, 1.0], dtype=float)
        var_log = max(0.0, float(grad @ cov @ grad))
        se_log = float(np.sqrt(var_log))
        z = float(stats.norm.ppf(0.5 + 0.5 * c_level))
        with np.errstate(over="ignore"):
            lo = float(bp * np.exp(-z * se_log))
            hi = float(bp * np.exp(z * se_log))
        return lo, hi

    @property
    def mean_life(self) -> float:
        return float(self.eta * special.gamma(1.0 + 1.0 / self.beta))

    def summary(self) -> str:
        ci_b = f" [{self.beta_ci[0]:.4g}, {self.beta_ci[1]:.4g}]" if self.beta_ci else ""
        ci_e = f" [{self.eta_ci[0]:.4g}, {self.eta_ci[1]:.4g}]" if self.eta_ci else ""
        mode = (
            "infant mortality (beta < 1)"
            if self.beta < 0.95
            else "random failures (beta ~ 1)"
            if self.beta <= 1.05
            else "wear-out (beta > 1)"
        )
        return (
            f"Weibull ({self.method}), {self.n_failures} failures, {self.n_censored} suspensions\n"
            f"  shape beta = {self.beta:.4g}{ci_b}  -> {mode}\n"
            f"  scale eta  = {self.eta:.4g}{ci_e}\n"
            f"  B10 life = {self.b_life(10):.4g}, mean life = {self.mean_life:.4g}"
        )

    def __str__(self) -> str:
        return self.summary()


def weibull_fit(times, failed=None, method: str = "mle", conf: float = 0.95) -> WeibullFit:
    """Fit a two-parameter Weibull distribution to positive life data with optional right censoring.

    ``failed`` is a boolean or 0/1 array (``True`` = failure, ``False`` = right-censored suspension).
    ``method='mle'`` solves the scale-normalized 1D profile score equation via ``brentq`` and forms
    exact analytical observed Fisher information intervals on ``(ln beta, ln eta)``.
    ``method='rank_regression'`` regresses ``ln t`` on ``ln(-ln(1 - F))`` using Johnson's adjusted ranks.
    """
    c_level = check_conf(conf)
    t = as_1d(times, "times", min_n=2, allow_nan=False)
    if np.any(t <= 0.0):
        raise ValueError("Times must be positive.")
    f = _as_failed_mask(failed, t.size)
    r = int(f.sum())
    if r < 2:
        raise ValueError("Need at least two failures.")

    if method == "rank_regression":
        tt, F = adjusted_ranks(t, f)
        if np.ptp(tt) <= 0.0:
            raise ValueError("Rank regression requires at least two distinct failure times.")
        x, y = np.log(tt), np.log(-np.log1p(-F))
        slope, intercept = np.polyfit(y, x, 1)
        beta = float(1.0 / slope)
        eta = float(np.exp(intercept))
        return WeibullFit(beta, eta, "rank regression", n_failures=r, n_censored=int((~f).sum()))

    if method != "mle":
        raise ValueError("method must be 'mle' or 'rank_regression'.")

    tmax = float(np.max(t))
    u = np.log(t / tmax)
    uf_mean = float(np.mean(u[f]))
    if uf_mean >= 0.0:
        raise ValueError(
            "Weibull MLE is degenerate when all failures occur at the maximum observed time with zero spread."
        )

    def profile_score(b_val: float) -> float:
        w = np.exp(b_val * u)
        s0 = float(np.sum(w))
        s1 = float(np.dot(u, w))
        return 1.0 / b_val + uf_mean - s1 / s0

    sd_uf = float(np.std(u[f]))
    b_seed = 1.2 / sd_uf if sd_uf > 0.0 else 1.0
    lo_b = hi_b = max(b_seed, 1e-6)
    for _ in range(200):
        if profile_score(lo_b) > 0.0:
            break
        lo_b *= 0.5
    else:
        raise RuntimeError("Failed to bracket lower Weibull shape parameter.")
    for _ in range(200):
        if profile_score(hi_b) < 0.0:
            break
        hi_b *= 2.0
    else:
        raise RuntimeError("Failed to bracket upper Weibull shape parameter.")

    beta = float(optimize.brentq(profile_score, lo_b, hi_b, xtol=1e-14, rtol=1e-14, maxiter=200))
    w = np.exp(beta * u)
    s0 = float(np.sum(w))
    log_s0_over_r = float(np.log(s0 / r))
    log_eta_tilde = log_s0_over_r / beta
    with np.errstate(over="ignore"):
        eta = float(tmax * np.exp(log_eta_tilde))

    p = w / s0
    bv = beta * u - log_s0_over_r
    i11 = r * (1.0 + float(np.dot(bv * bv, p)))
    i12 = -r * beta * float(np.dot(bv, p))
    i22 = r * beta * beta
    det = i11 * i22 - i12 * i12
    cov_log = np.array([[i22, -i12], [-i12, i11]], dtype=float) / det

    z = float(stats.norm.ppf(0.5 + 0.5 * c_level))
    sb = float(np.sqrt(cov_log[0, 0]))
    se = float(np.sqrt(cov_log[1, 1]))
    with np.errstate(over="ignore"):
        beta_ci = (float(beta * np.exp(-z * sb)), float(beta * np.exp(z * sb)))
        eta_ci = (float(eta * np.exp(-z * se)), float(eta * np.exp(z * se)))

    return WeibullFit(
        beta,
        eta,
        "maximum likelihood",
        beta_ci,
        eta_ci,
        n_failures=r,
        n_censored=int((~f).sum()),
        cov_log=cov_log,
    )


@dataclass
class KaplanMeier:
    time: np.ndarray
    survival: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    at_risk: np.ndarray

    def summary(self) -> str:
        rows = [
            (float(t), int(n_r), float(s), float(lo), float(hi))
            for t, n_r, s, lo, hi in zip(self.time, self.at_risk, self.survival, self.lower, self.upper)
        ]
        return table(["time", "at_risk", "survival", "lower", "upper"], rows)

    def __str__(self) -> str:
        return self.summary()


def kaplan_meier(times, failed=None, conf: float = 0.95) -> KaplanMeier:
    """Kaplan-Meier survival estimate with log-log transformed Greenwood confidence limits."""
    c_level = check_conf(conf)
    t = as_1d(times, "times", min_n=1, allow_nan=False)
    if np.any(t < 0.0):
        raise ValueError("times must be non-negative.")
    f = _as_failed_mask(failed, t.size)
    uniq = np.unique(t[f])
    s, var_sum = 1.0, 0.0
    z = float(stats.norm.ppf(0.5 + 0.5 * c_level))
    out_t, out_s, lo, hi, risk = [], [], [], [], []
    for u in uniq:
        n_risk = int(np.sum(t >= u))
        d = int(np.sum((t == u) & f))
        s *= 1.0 - d / n_risk
        if n_risk > d:
            var_sum += d / (n_risk * (n_risk - d))
        out_t.append(float(u))
        out_s.append(float(s))
        risk.append(n_risk)
        if 0.0 < s < 1.0:
            se = np.sqrt(var_sum) / abs(np.log(s))
            lo.append(float(s ** np.exp(z * se)))
            hi.append(float(s ** np.exp(-z * se)))
        elif s <= 0.0:
            lo.append(0.0)
            hi.append(float("nan"))
        else:
            lo.append(1.0)
            hi.append(1.0)
    return KaplanMeier(
        np.asarray(out_t, dtype=float),
        np.asarray(out_s, dtype=float),
        np.asarray(lo, dtype=float),
        np.asarray(hi, dtype=float),
        np.asarray(risk, dtype=int),
    )


def mtbf_ci(
    total_time: float,
    failures: int,
    conf: float = 0.95,
    time_terminated: bool = True,
) -> tuple[float, tuple[float, float]]:
    """Exponential (constant failure rate) MTBF estimate and chi-square confidence interval.

    For ``failures >= 1``, returns the two-sided ``conf`` interval (Type I when ``time_terminated=True``,
    Type II when ``time_terminated=False``). For ``failures == 0`` with ``time_terminated=True``, returns
    ``(inf, (lower_one_sided, inf))`` at confidence level ``conf``; ``failures == 0`` is invalid for a
    failure-terminated test.
    """
    if not isinstance(time_terminated, (bool, np.bool_)):
        raise TypeError("time_terminated must be a boolean.")
    tt = as_real_float(total_time, "total_time")
    if tt <= 0.0:
        raise ValueError("total_time must be positive.")
    r = as_int_param(failures, "failures", min_val=0)
    c_level = check_conf(conf)
    if not time_terminated and r < 1:
        raise ValueError("Failure-terminated test (time_terminated=False) requires failures >= 1.")
    if r == 0:
        lo = float(2.0 * tt / stats.chi2.ppf(c_level, 2))
        return float("inf"), (lo, float("inf"))
    alpha = 1.0 - c_level
    mtbf = float(tt / r)
    df_low = 2 * r + 2 if time_terminated else 2 * r
    lo = float(2.0 * tt / stats.chi2.ppf(1.0 - 0.5 * alpha, df_low))
    hi = float(2.0 * tt / stats.chi2.ppf(0.5 * alpha, 2 * r))
    return mtbf, (lo, hi)
