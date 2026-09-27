"""Reliability and life data: Weibull analysis with censoring, Kaplan-Meier, exponential MTBF.

>>> from engstat import reliability as rel
>>> rel.median_ranks(4).round(4).tolist()
[0.1591, 0.3864, 0.6136, 0.8409]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from ._common import as_1d, check_conf


def median_ranks(n: int) -> np.ndarray:
    """Benard's approximation to median ranks, (i - 0.3) / (n + 0.4)."""
    i = np.arange(1, n + 1)
    return (i - 0.3) / (n + 0.4)


def adjusted_ranks(times, failed=None) -> tuple[np.ndarray, np.ndarray]:
    """Failure times and their plotting positions F, using Johnson's adjusted ranks for suspensions
    and Benard's median-rank formula. Returns (failure_times, F), sorted by time."""
    t = as_1d(times, "times", 1)
    f = np.ones(t.size, bool) if failed is None else np.asarray(failed, bool).ravel()
    order = np.argsort(t, kind="stable")
    ts, fs = t[order], f[order]
    n = t.size
    out_t, out_r, prev = [], [], 0.0
    for i, (ti, fi) in enumerate(zip(ts, fs)):
        if fi:
            prev += (n + 1 - prev) / (1 + (n - i))  # (n + 1 - previous rank) / (1 + items remaining)
            out_t.append(ti)
            out_r.append(prev)
    r = np.array(out_r)
    return np.array(out_t), (r - 0.3) / (n + 0.4)


@dataclass
class WeibullFit:
    """Two-parameter Weibull: R(t) = exp(-(t/eta)^beta)."""

    beta: float
    eta: float
    method: str
    beta_ci: tuple[float, float] | None = None
    eta_ci: tuple[float, float] | None = None
    n_failures: int = 0
    n_censored: int = 0

    def reliability(self, t):
        return np.exp(-((np.asarray(t, dtype=float) / self.eta) ** self.beta))

    def cdf(self, t):
        return 1 - self.reliability(t)

    def hazard(self, t):
        t = np.asarray(t, dtype=float)
        return self.beta / self.eta * (t / self.eta) ** (self.beta - 1)

    def b_life(self, percent: float = 10.0) -> float:
        """Time by which ``percent`` % of units have failed (B10 life for 10)."""
        return float(self.eta * (-np.log(1 - percent / 100)) ** (1 / self.beta))

    @property
    def mean_life(self) -> float:
        from scipy.special import gamma

        return float(self.eta * gamma(1 + 1 / self.beta))

    def __str__(self) -> str:
        ci_b = f" [{self.beta_ci[0]:.4g}, {self.beta_ci[1]:.4g}]" if self.beta_ci else ""
        ci_e = f" [{self.eta_ci[0]:.4g}, {self.eta_ci[1]:.4g}]" if self.eta_ci else ""
        mode = ("infant mortality (beta < 1)" if self.beta < 0.95 else
                "random failures (beta ~ 1)" if self.beta <= 1.05 else "wear-out (beta > 1)")
        return (f"Weibull ({self.method}), {self.n_failures} failures, {self.n_censored} suspensions\n"
                f"  shape beta = {self.beta:.4g}{ci_b}  -> {mode}\n  scale eta  = {self.eta:.4g}{ci_e}\n"
                f"  B10 life = {self.b_life(10):.4g}, mean life = {self.mean_life:.4g}")


def weibull_fit(times, failed=None, method: str = "mle", conf: float = 0.95) -> WeibullFit:
    """Fit a Weibull distribution to failure times with optional right censoring.

    ``failed`` is a boolean array (True = failure, False = suspension/censored); default all failures.
    method='mle' (maximum likelihood, with likelihood-based Wald CIs on log scale) or
    'rank_regression' (median-rank regression of x on y, the classical Weibull-paper method)."""
    t = as_1d(times, "times", 2)
    f = np.ones(t.size, bool) if failed is None else np.asarray(failed, bool).ravel()
    if f.sum() < 2:
        raise ValueError("Need at least two failures.")
    if np.any(t <= 0):
        raise ValueError("Times must be positive.")
    if method == "rank_regression":
        tt, F = adjusted_ranks(t, f)
        x, y = np.log(tt), np.log(-np.log(1 - F))
        slope, intercept = np.polyfit(y, x, 1)  # regress x on y (rank regression on X)
        beta = 1 / slope
        eta = float(np.exp(intercept))
        return WeibullFit(float(beta), eta, "rank regression", n_failures=int(f.sum()), n_censored=int((~f).sum()))
    if method != "mle":
        raise ValueError("method must be 'mle' or 'rank_regression'.")
    logt = np.log(t)

    def negll(params):  # parameters on log scale keep beta and eta positive
        lb, le = params
        b, e = np.exp(lb), np.exp(le)
        z = (t / e) ** b
        return -(np.sum(f * (np.log(b) - np.log(e) + (b - 1) * (logt - np.log(e)))) - np.sum(z))

    b0 = 1.2 / np.std(logt[f]) if np.std(logt[f]) > 0 else 1.0
    start = np.array([np.log(b0), np.log(np.mean(t))])
    res = optimize.minimize(negll, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12,
                                                                         "maxiter": 5000})
    res = optimize.minimize(negll, res.x, method="BFGS")
    lb, le = res.x
    # observed information on the log scale by finite differences
    h = 1e-4
    H = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            e_i, e_j = np.eye(2)[i] * h, np.eye(2)[j] * h
            H[i, j] = (negll(res.x + e_i + e_j) - negll(res.x + e_i - e_j) - negll(res.x - e_i + e_j)
                       + negll(res.x - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.inv(H)
    z = stats.norm.ppf(0.5 + check_conf(conf) / 2)
    sb, se_ = np.sqrt(np.diag(cov))
    return WeibullFit(float(np.exp(lb)), float(np.exp(le)), "maximum likelihood",
                      (float(np.exp(lb - z * sb)), float(np.exp(lb + z * sb))),
                      (float(np.exp(le - z * se_)), float(np.exp(le + z * se_))), int(f.sum()), int((~f).sum()))


@dataclass
class KaplanMeier:
    time: np.ndarray
    survival: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    at_risk: np.ndarray


def kaplan_meier(times, failed=None, conf: float = 0.95) -> KaplanMeier:
    """Kaplan-Meier survival estimate with Greenwood confidence limits (log-log transformed)."""
    t = as_1d(times, "times", 1)
    f = np.ones(t.size, bool) if failed is None else np.asarray(failed, bool).ravel()
    uniq = np.unique(t[f])
    s, var_sum = 1.0, 0.0
    z = stats.norm.ppf(0.5 + check_conf(conf) / 2)
    out_t, out_s, lo, hi, risk = [], [], [], [], []
    for u in uniq:
        n_risk = np.sum(t >= u)
        d = np.sum((t == u) & f)
        s *= 1 - d / n_risk
        if n_risk > d:
            var_sum += d / (n_risk * (n_risk - d))
        out_t.append(u)
        out_s.append(s)
        risk.append(n_risk)
        if 0 < s < 1:
            se = np.sqrt(var_sum) / abs(np.log(s))
            lo.append(s ** np.exp(z * se))
            hi.append(s ** np.exp(-z * se))
        else:
            lo.append(s)
            hi.append(s)
    return KaplanMeier(np.array(out_t), np.array(out_s), np.array(lo), np.array(hi), np.array(risk))


def mtbf_ci(total_time: float, failures: int, conf: float = 0.95, time_terminated: bool = True) -> tuple:
    """Exponential (constant failure rate) MTBF estimate and two-sided chi-square confidence interval."""
    alpha = 1 - check_conf(conf)
    mtbf = total_time / failures if failures else np.inf
    df_low = 2 * failures + 2 if time_terminated else 2 * failures
    lo = 2 * total_time / stats.chi2.ppf(1 - alpha / 2, df_low)
    hi = 2 * total_time / stats.chi2.ppf(alpha / 2, 2 * failures) if failures else np.inf
    return mtbf, (lo, hi)
