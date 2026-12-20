"""Fitting and comparing probability distributions; probability-plot coordinates.

>>> import numpy as np
>>> from engstat import distributions as dist
>>> x = np.random.default_rng(1).lognormal(1.0, 0.4, 300)
>>> dist.fit_best(x)[0].name
'lognorm'
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._common import as_1d, as_real_float, table

__all__ = [
    "CANDIDATES",
    "DistFit",
    "comparison_table",
    "fit_best",
    "probability_plot_data",
]

CANDIDATES = ("norm", "lognorm", "weibull_min", "gamma", "expon", "logistic")
_POSITIVE_DISTS = ("lognorm", "weibull_min", "gamma", "expon")


@dataclass
class DistFit:
    name: str
    params: tuple
    loglik: float
    aic: float
    bic: float
    ks_p: float

    @property
    def dist(self):
        return getattr(stats, self.name)(*self.params)

    def summary(self) -> str:
        p_str = ", ".join(f"{float(v):.4g}" for v in self.params)
        return (
            f"DistFit({self.name}, params=({p_str})): "
            f"log-lik = {self.loglik:.6g}, AIC = {self.aic:.6g}, BIC = {self.bic:.6g}, KS p = {self.ks_p:.4g}"
        )

    def __str__(self) -> str:
        return self.summary()


def _get_scipy_dist(name: str):
    if not isinstance(name, str) or not hasattr(stats, name):
        raise ValueError(f"Unknown SciPy continuous distribution '{name}'.")
    d = getattr(stats, name)
    if not hasattr(d, "fit") or not hasattr(d, "logpdf"):
        raise ValueError(f"Distribution '{name}' is not a continuous distribution supporting MLE fitting.")
    return d


def fit_best(x, candidates=CANDIDATES, positive_loc_zero: bool = True) -> list[DistFit]:
    """Fit candidate distributions by maximum likelihood and rank them by AIC (lowest first).

    For positive-valued families the location is fixed at 0 (two-parameter forms), as usual in
    engineering practice. The KS p-value is approximate because parameters were estimated.
    """
    a = as_1d(x, min_n=5)
    if float(np.ptp(a)) == 0.0:
        raise ValueError("Cannot fit continuous probability distributions to constant (zero-variance) data.")
    cand_list = list(candidates)
    if not cand_list:
        raise ValueError("candidates must contain at least one distribution name.")

    out: list[DistFit] = []
    for name in cand_list:
        d = _get_scipy_dist(name)
        if name in _POSITIVE_DISTS and positive_loc_zero:
            if np.any(a <= 0.0):
                continue
            params = tuple(float(v) for v in d.fit(a, floc=0))
            k = len(params) - 1
        else:
            params = tuple(float(v) for v in d.fit(a))
            k = len(params)
        ll = float(np.sum(d.logpdf(a, *params)))
        if not np.isfinite(ll):
            continue
        # Pass the fitted distribution's CDF callable so all SciPy versions accept loc/scale parameters.
        ks = stats.kstest(a, d(*params).cdf).pvalue
        out.append(DistFit(name, params, ll, 2 * k - 2 * ll, k * float(np.log(a.size)) - 2 * ll, float(ks)))

    if not out:
        raise ValueError("No candidate distribution could be fitted to the supplied data.")
    return sorted(out, key=lambda r: r.aic)


def comparison_table(fits: list[DistFit]) -> str:
    """Format fitted distributions ranked by AIC into a plain-text comparison table."""
    if not fits:
        raise ValueError("fits must contain at least one DistFit entry.")
    best = fits[0].aic
    rows = [(f.name, f.loglik, f.aic, f.aic - best, f.ks_p) for f in fits]
    return table(["distribution", "log-lik", "AIC", "delta AIC", "KS p (approx.)"], rows)


def probability_plot_data(x, dist: str = "norm", params: tuple | None = None):
    """Coordinates for a probability plot: (theoretical quantiles, ordered data, (slope, intercept, r))."""
    a = np.sort(as_1d(x, min_n=3))
    if float(np.ptp(a)) == 0.0:
        raise ValueError("Cannot construct a probability plot for constant (zero-variance) data.")
    d = _get_scipy_dist(dist)
    n_shapes = int(d.numargs)

    loc = 0.0
    scale = 1.0
    apply_loc_scale = False

    if params is None:
        if dist in _POSITIVE_DISTS:
            if np.any(a <= 0.0):
                raise ValueError(f"Distribution '{dist}' requires strictly positive data values.")
            fitted = d.fit(a, floc=0)
        else:
            fitted = d.fit(a)
        shape = tuple(float(v) for v in fitted[:-2])
    else:
        p_tuple = tuple(as_real_float(v, "param") for v in params)
        if len(p_tuple) == n_shapes:
            shape = p_tuple
            if dist in _POSITIVE_DISTS and np.any(a <= 0.0):
                raise ValueError(f"Distribution '{dist}' requires strictly positive data values.")
        elif len(p_tuple) == n_shapes + 2:
            shape = p_tuple[:n_shapes]
            loc = p_tuple[n_shapes]
            scale = p_tuple[n_shapes + 1]
            if scale <= 0.0:
                raise ValueError("Distribution scale parameter must be strictly positive.")
            if dist in _POSITIVE_DISTS and np.any(a <= loc):
                raise ValueError(f"Distribution '{dist}' with loc={loc:g} requires data strictly greater than loc.")
            apply_loc_scale = True
        else:
            raise ValueError(
                f"params for '{dist}' must have length {n_shapes} (shape) or {n_shapes + 2} (shape, loc, scale), "
                f"got {len(p_tuple)}."
            )

    (osm, osr), (slope, intercept, r) = stats.probplot(a, sparams=shape, dist=d)
    osm = np.asarray(osm, dtype=float)
    osr = np.asarray(osr, dtype=float)
    slope_f = float(slope)
    intercept_f = float(intercept)
    r_f = float(r)

    if apply_loc_scale:
        osm = loc + scale * osm
        slope_f = slope_f / scale
        intercept_f = intercept_f - slope_f * loc

    return osm, osr, (float(slope_f), float(intercept_f), r_f)
