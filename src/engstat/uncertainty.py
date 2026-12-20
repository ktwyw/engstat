"""Measurement uncertainty: the GUM law of propagation and Monte Carlo (JCGM 100 and JCGM 101).

>>> from engstat import uncertainty as unc
>>> r = unc.propagate(lambda V, I: V / I, {"V": 12.0, "I": 2.0}, {"V": 0.05, "I": 0.01})
>>> round(r.value, 3), round(r.u, 4)
(6.0, 0.0391)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._common import as_2d, as_int_param, as_real_float, check_conf, table

__all__ = [
    "Budget",
    "MonteCarloResult",
    "monte_carlo",
    "normal",
    "propagate",
    "rectangular",
    "student_t",
    "triangular",
]

_EPS_CBRT = float(np.finfo(float).eps ** (1.0 / 3.0))


@dataclass
class Budget:
    """Uncertainty budget from :func:`propagate`."""

    value: float
    u: float
    sensitivity: dict
    contribution: dict  # u_i(y) = |c_i| u(x_i)
    percent: dict  # share of combined variance (signed when inputs are correlated)
    dof_eff: float
    k: float
    U: float
    conf: float

    def summary(self) -> str:
        rows = [(n, self.sensitivity[n], self.contribution[n], self.percent[n]) for n in self.sensitivity]
        return (
            table(["input", "sensitivity c_i", "|c_i| u(x_i)", "% of variance"], rows)
            + f"\n\ny = {self.value:.6g}, combined u = {self.u:.4g}, nu_eff = {self.dof_eff:.3g}, "
            f"k = {self.k:.3f}, U ({self.conf:.0%}) = {self.U:.4g}"
        )

    def __str__(self) -> str:
        return self.summary()


def _parse_dof(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive real number or inf, not boolean.")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a positive real number or inf, not complex.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a positive real number or inf.") from exc
    if math.isnan(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val!r}.")
    return fv


def propagate(
    func,
    values: dict,
    uncertainties: dict,
    dof: dict | None = None,
    correlation=None,
    conf: float = 0.95,
) -> Budget:
    """First-order (GUM, JCGM 100:2008) uncertainty propagation with adaptive central differences.

    ``values`` and ``uncertainties`` are dicts keyed by argument name (standard uncertainties ``>= 0``).
    ``dof`` gives degrees of freedom per input (default: ``inf``, Type B); for uncorrelated inputs, the
    effective degrees of freedom follow Welch-Satterthwaite and determine ``k = t_{nu_eff}``.
    ``correlation`` is an optional symmetric positive-semidefinite correlation matrix ordered as ``values``.
    """
    c_level = check_conf(conf)
    if not values:
        raise ValueError("values must not be empty.")
    extra_u = set(uncertainties) - set(values)
    if extra_u:
        raise ValueError(f"uncertainties contains keys not present in values: {sorted(extra_u)}.")
    dof_map = dof or {}
    extra_dof = set(dof_map) - set(values)
    if extra_dof:
        raise ValueError(f"dof contains keys not present in values: {sorted(extra_dof)}.")
    names = list(values)
    m = len(names)
    x = np.array([as_real_float(values[n], f"values[{n!r}]") for n in names], dtype=float)
    u = np.empty(m, dtype=float)
    for i, n in enumerate(names):
        ui = as_real_float(uncertainties.get(n, 0.0), f"uncertainties[{n!r}]")
        if ui < 0.0:
            raise ValueError(f"uncertainties[{n!r}] must be non-negative, got {ui}.")
        u[i] = ui

    nus = np.empty(m, dtype=float)
    for i, n in enumerate(names):
        raw_nu = dof_map.get(n, np.inf)
        nus[i] = np.inf if raw_nu is None else _parse_dof(raw_nu, f"dof[{n!r}]")

    if correlation is None:
        R = np.eye(m, dtype=float)
        has_offdiag = False
    else:
        R_in = as_2d(correlation, "correlation", min_rows=m, min_cols=m)
        if R_in.shape != (m, m):
            raise ValueError(f"correlation must have shape ({m}, {m}), got {R_in.shape}.")
        if not np.allclose(R_in, R_in.T, rtol=0.0, atol=1e-10):
            raise ValueError("correlation matrix must be symmetric.")
        R = 0.5 * (R_in + R_in.T)
        if not np.allclose(np.diag(R), 1.0, rtol=0.0, atol=1e-10):
            raise ValueError("correlation matrix must have unit diagonal.")
        eigs = np.linalg.eigvalsh(R)
        if float(np.min(eigs)) < -1e-10:
            raise ValueError("correlation matrix must be positive semidefinite.")
        has_offdiag = not np.allclose(R, np.eye(m, dtype=float), rtol=0.0, atol=1e-12)

    def eval_f(vec: np.ndarray) -> float:
        out = float(func(**dict(zip(names, vec))))
        if not np.isfinite(out):
            raise ValueError("Model function returned a non-finite value during uncertainty propagation.")
        return out

    y = eval_f(x)
    c = np.empty(m, dtype=float)
    for i in range(m):
        scale = abs(x[i]) if x[i] != 0.0 else (u[i] if u[i] > 0.0 else 1.0)
        h = _EPS_CBRT * scale
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        delta = up[i] - dn[i]
        c[i] = (eval_f(up) - eval_f(dn)) / delta

    cu = c * u
    rcu = R @ cu
    var = max(0.0, float(cu @ rcu))
    uc = float(np.sqrt(var))

    if uc == 0.0 and np.any(u > 0.0):
        warnings.warn(
            "Combined first-order uncertainty is zero despite positive input uncertainties "
            "(zero gradient at a stationary point); use uncertainty.monte_carlo for higher-order propagation.",
            RuntimeWarning,
            stacklevel=2,
        )

    if has_offdiag and np.any(np.isfinite(nus)):
        warnings.warn(
            "Welch-Satterthwaite effective degrees of freedom (JCGM 100 G.4) assumes uncorrelated inputs; "
            "using normal coverage factor (nu_eff = inf) because off-diagonal correlations are nonzero.",
            RuntimeWarning,
            stacklevel=2,
        )
        nu_eff = float("inf")
    else:
        finite = np.isfinite(nus)
        denom = float(np.sum((cu[finite] ** 4) / nus[finite])) if np.any(finite) else 0.0
        if denom == 0.0 or var == 0.0:
            nu_eff = float("inf")
        else:
            nu_eff = max(1.0, float((var * var) / denom))

    k = (
        float(stats.norm.ppf(0.5 + 0.5 * c_level))
        if np.isinf(nu_eff)
        else float(stats.t.ppf(0.5 + 0.5 * c_level, nu_eff))
    )
    pct = {
        n: (float(100.0 * cu_i * rcu_i / var) if var > 0.0 else 0.0)
        for n, cu_i, rcu_i in zip(names, cu, rcu)
    }
    return Budget(
        y,
        uc,
        {n: float(v) for n, v in zip(names, c)},
        {n: float(v) for n, v in zip(names, np.abs(cu))},
        pct,
        nu_eff,
        k,
        float(k * uc),
        c_level,
    )


# ---------------------------------------------------------------------------- Monte Carlo
def normal(mean: float, u: float):
    """Normal input distribution with mean ``mean`` and standard uncertainty ``u >= 0``."""
    m = as_real_float(mean, "mean")
    sd = as_real_float(u, "u")
    if sd < 0.0:
        raise ValueError("u must be non-negative.")
    return lambda rng, n: rng.normal(m, sd, n)


def rectangular(value: float, half_width: float):
    """Rectangular (uniform) input ``value +/- half_width``; standard uncertainty is ``half_width / sqrt(3)``."""
    v = as_real_float(value, "value")
    hw = as_real_float(half_width, "half_width")
    if hw < 0.0:
        raise ValueError("half_width must be non-negative.")
    return lambda rng, n: rng.uniform(v - hw, v + hw, n)


def triangular(value: float, half_width: float):
    """Symmetric triangular input ``value +/- half_width``; standard uncertainty is ``half_width / sqrt(6)``."""
    v = as_real_float(value, "value")
    hw = as_real_float(half_width, "half_width")
    if hw < 0.0:
        raise ValueError("half_width must be non-negative.")
    if hw == 0.0:
        return lambda rng, n: np.full(n, v, dtype=float)
    return lambda rng, n: rng.triangular(v - hw, v, v + hw, n)


def student_t(mean: float, u: float, dof: float):
    """Scaled-and-shifted Student-t input (JCGM 101 for a Type A mean with ``dof > 0`` degrees of freedom)."""
    m = as_real_float(mean, "mean")
    sd = as_real_float(u, "u")
    if sd < 0.0:
        raise ValueError("u must be non-negative.")
    nu = as_real_float(dof, "dof")
    if nu <= 0.0:
        raise ValueError("dof must be positive.")
    return lambda rng, n: m + sd * rng.standard_t(nu, n)


@dataclass
class MonteCarloResult:
    samples: np.ndarray
    mean: float
    u: float
    interval: tuple[float, float]
    conf: float
    kind: str = "shortest"

    def summary(self) -> str:
        return (
            f"Monte Carlo ({self.samples.size:,} trials): y = {self.mean:.6g}, u = {self.u:.4g}, "
            f"{self.conf:.0%} {self.kind} coverage interval [{self.interval[0]:.6g}, {self.interval[1]:.6g}]"
        )

    def __str__(self) -> str:
        return self.summary()


def monte_carlo(
    func,
    inputs: dict,
    n: int = 1_000_000,
    conf: float = 0.95,
    seed: int | None = 0,
    interval: str = "shortest",
) -> MonteCarloResult:
    """Propagation of distributions by Monte Carlo simulation (JCGM 101:2008).

    ``inputs`` maps argument names to distribution generators (:func:`normal`, :func:`rectangular`,
    :func:`triangular`, :func:`student_t`); ``func`` must accept 1D NumPy arrays.
    ``interval`` is ``'shortest'`` (JCGM 101 7.7.2) or ``'symmetric'`` (probabilistically symmetric, 7.7.1).
    """
    n_i = as_int_param(n, "n", min_val=2)
    c_level = check_conf(conf)
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if interval not in ("shortest", "symmetric"):
        raise ValueError("interval must be 'shortest' or 'symmetric'.")
    rng = np.random.default_rng(seed)
    draws = {name: gen(rng, n_i) for name, gen in inputs.items()}
    ys = np.asarray(func(**draws), dtype=float).ravel()
    if ys.size != n_i or not np.isfinite(ys).all():
        raise ValueError("Model function must return n finite real values.")
    ys_sorted = np.sort(ys)
    if interval == "symmetric":
        lo, hi = np.quantile(ys_sorted, [0.5 * (1.0 - c_level), 0.5 * (1.0 + c_level)])
    else:
        m = min(n_i - 1, max(1, int(np.floor(c_level * n_i + 0.5))))
        widths = ys_sorted[m:] - ys_sorted[: n_i - m]
        j = int(np.argmin(widths))
        lo, hi = ys_sorted[j], ys_sorted[j + m]
    return MonteCarloResult(
        ys,
        float(ys.mean()),
        float(ys.std(ddof=1)),
        (float(lo), float(hi)),
        c_level,
        interval,
    )
