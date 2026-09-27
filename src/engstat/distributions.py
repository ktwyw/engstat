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

from ._common import as_1d, table

CANDIDATES = ("norm", "lognorm", "weibull_min", "gamma", "expon", "logistic")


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


def fit_best(x, candidates=CANDIDATES, positive_loc_zero: bool = True) -> list[DistFit]:
    """Fit candidate distributions by maximum likelihood and rank them by AIC (lowest first).

    For positive-valued families the location is fixed at 0 (two-parameter forms), as usual in
    engineering practice. The KS p-value is approximate because parameters were estimated."""
    a = as_1d(x, min_n=5)
    out = []
    for name in candidates:
        d = getattr(stats, name)
        if name in ("lognorm", "weibull_min", "gamma", "expon") and positive_loc_zero:
            if np.any(a <= 0):
                continue
            params = d.fit(a, floc=0)
            k = len(params) - 1
        else:
            params = d.fit(a)
            k = len(params)
        ll = float(np.sum(d.logpdf(a, *params)))
        # pass the fitted distribution's CDF as a function: works on every SciPy version (SciPy 1.18
        # routes some distribution *names* to special functions that reject loc/scale arguments)
        ks = stats.kstest(a, getattr(stats, name)(*params).cdf).pvalue
        out.append(DistFit(name, params, ll, 2 * k - 2 * ll, k * np.log(a.size) - 2 * ll, float(ks)))
    return sorted(out, key=lambda r: r.aic)


def comparison_table(fits: list[DistFit]) -> str:
    best = fits[0].aic
    rows = [(f.name, f.loglik, f.aic, f.aic - best, f.ks_p) for f in fits]
    return table(["distribution", "log-lik", "AIC", "delta AIC", "KS p (approx.)"], rows)


def probability_plot_data(x, dist: str = "norm", params: tuple | None = None):
    """Coordinates for a probability plot: (theoretical quantiles, ordered data, (slope, intercept, r))."""
    a = np.sort(as_1d(x, min_n=3))
    d = getattr(stats, dist)
    if params is None:
        params = d.fit(a, floc=0) if dist in ("lognorm", "weibull_min", "gamma", "expon") else d.fit(a)
    shape = params[:-2]
    (osm, osr), (slope, intercept, r) = stats.probplot(a, sparams=shape, dist=d)
    return osm, osr, (slope, intercept, r)
