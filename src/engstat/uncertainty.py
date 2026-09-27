"""Measurement uncertainty: the GUM law of propagation and Monte Carlo (GUM Supplement 1).

>>> from engstat import uncertainty as unc
>>> r = unc.propagate(lambda V, I: V / I, {"V": 12.0, "I": 2.0}, {"V": 0.05, "I": 0.01})
>>> round(r.value, 3), round(r.u, 4)
(6.0, 0.0391)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._common import check_conf, table


@dataclass
class Budget:
    """Uncertainty budget from :func:`propagate`."""

    value: float
    u: float
    sensitivity: dict
    contribution: dict  # u_i(y) = c_i u(x_i)
    percent: dict  # share of the variance
    dof_eff: float
    k: float
    U: float
    conf: float

    def __str__(self) -> str:
        rows = [(n, self.sensitivity[n], self.contribution[n], self.percent[n]) for n in self.sensitivity]
        return (table(["input", "sensitivity c_i", "|c_i| u(x_i)", "% of variance"], rows)
                + f"\n\ny = {self.value:.6g}, combined u = {self.u:.4g}, nu_eff = {self.dof_eff:.3g}, "
                  f"k = {self.k:.3f}, U ({self.conf:.0%}) = {self.U:.4g}")


def propagate(func, values: dict, uncertainties: dict, dof: dict | None = None, correlation=None,
              conf: float = 0.95) -> Budget:
    """First-order (GUM) propagation with numerical sensitivity coefficients.

    ``values`` and ``uncertainties`` are dicts keyed by argument name (standard uncertainties).
    ``dof`` gives degrees of freedom per input (default: infinite, i.e. Type B); the effective dof
    follows Welch-Satterthwaite and sets the coverage factor k = t_{nu_eff}. ``correlation`` is an
    optional correlation matrix in the order of ``values``."""
    names = list(values)
    x = np.array([values[n] for n in names], dtype=float)
    u = np.array([uncertainties.get(n, 0.0) for n in names], dtype=float)
    f = lambda v: float(func(**dict(zip(names, v))))  # noqa: E731
    y = f(x)
    c = np.empty(x.size)
    for i in range(x.size):
        h = 1e-6 * max(abs(x[i]), u[i], 1e-12)
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        c[i] = (f(up) - f(dn)) / (2 * h)
    cu = c * u
    R = np.eye(x.size) if correlation is None else np.asarray(correlation, dtype=float)
    var = float(cu @ R @ cu)
    uc = np.sqrt(var)
    dof = dof or {}
    nus = np.array([dof.get(n, np.inf) for n in names], dtype=float)
    denom = np.sum(np.where(np.isinf(nus), 0.0, cu**4 / np.where(np.isinf(nus), 1.0, nus)))
    nu_eff = np.inf if denom == 0 else var**2 / denom
    k = stats.norm.ppf(0.5 + check_conf(conf) / 2) if np.isinf(nu_eff) else stats.t.ppf(0.5 + conf / 2, nu_eff)
    pct = {n: 100 * v**2 / var if var else 0.0 for n, v in zip(names, cu)}
    return Budget(y, float(uc), {n: float(v) for n, v in zip(names, c)},
                  {n: float(v) for n, v in zip(names, np.abs(cu))},
                  {n: float(v) for n, v in pct.items()}, float(nu_eff), float(k),
                  float(k * uc), conf)


# ---------------------------------------------------------------------------- Monte Carlo
def normal(mean: float, u: float):
    """Normal input with standard uncertainty u."""
    return lambda rng, n: rng.normal(mean, u, n)


def rectangular(value: float, half_width: float):
    """Rectangular (uniform) input value +/- half_width; standard uncertainty = half_width / sqrt(3)."""
    return lambda rng, n: rng.uniform(value - half_width, value + half_width, n)


def triangular(value: float, half_width: float):
    """Symmetric triangular input; standard uncertainty = half_width / sqrt(6)."""
    return lambda rng, n: rng.triangular(value - half_width, value, value + half_width, n)


def student_t(mean: float, u: float, dof: float):
    """Scaled-and-shifted t input (GUM-S1 for a Type A mean with dof degrees of freedom).
    Its standard deviation is u sqrt(dof/(dof-2))."""
    return lambda rng, n: mean + u * rng.standard_t(dof, n)


@dataclass
class MonteCarloResult:
    samples: np.ndarray
    mean: float
    u: float
    interval: tuple[float, float]
    conf: float
    kind: str = "shortest"

    def __str__(self) -> str:
        return (f"Monte Carlo ({self.samples.size:,} trials): y = {self.mean:.6g}, u = {self.u:.4g}, "
                f"{self.conf:.0%} {self.kind} coverage interval [{self.interval[0]:.6g}, {self.interval[1]:.6g}]")


def monte_carlo(func, inputs: dict, n: int = 1_000_000, conf: float = 0.95, seed: int | None = 0,
                interval: str = "shortest") -> MonteCarloResult:
    """Propagation of distributions (JCGM 101:2008). ``inputs`` maps argument names to generators such
    as :func:`normal` or :func:`rectangular`; ``func`` must accept NumPy arrays (vectorised).

    ``interval`` = 'shortest' (JCGM 101 7.7.2; best for asymmetric outputs) or 'symmetric'
    (probabilistically symmetric, 7.7.1; unique even for flat distributions)."""
    rng = np.random.default_rng(seed)
    draws = {name: gen(rng, n) for name, gen in inputs.items()}
    ys = np.asarray(func(**draws), dtype=float)
    ys_sorted = np.sort(ys)
    m = int(np.floor(check_conf(conf) * n))
    if interval == "symmetric":
        lo, hi = np.quantile(ys, [(1 - conf) / 2, (1 + conf) / 2])
    elif interval == "shortest":
        widths = ys_sorted[m:] - ys_sorted[: n - m]
        j = int(np.argmin(widths))
        lo, hi = ys_sorted[j], ys_sorted[j + m]
    else:
        raise ValueError("interval must be 'shortest' or 'symmetric'.")
    return MonteCarloResult(ys, float(ys.mean()), float(ys.std(ddof=1)), (float(lo), float(hi)), conf, interval)
