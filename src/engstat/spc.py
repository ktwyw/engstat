"""Statistical process control: control charts, run rules, average run lengths, and process capability.

Control-chart constants (d2, d3, c4 and the A, B, D factors) are computed directly from their
definitions (range and standard-deviation distributions of normal samples) via 128-node
Gauss-Legendre quadrature and exact gamma / asymptotic expansions, rather than copied from tables.

>>> from engstat import spc
>>> round(spc.d2(5), 3), round(spc.c4(5), 4), round(spc.A2(5), 3)
(2.326, 0.94, 0.577)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy import special, stats

from ._common import _reject_bool_complex, as_1d, as_2d, as_int_param, as_real_float, check_conf

__all__ = [
    "A2",
    "A3",
    "B3",
    "B4",
    "Capability",
    "CapabilityResult",
    "ControlChart",
    "D3",
    "D4",
    "NonNormalCapability",
    "arl_cusum",
    "arl_ewma",
    "arl_shewhart",
    "c4",
    "c_chart",
    "capability",
    "capability_nonnormal",
    "cusum",
    "d2",
    "d3",
    "ewma",
    "imr",
    "np_chart",
    "p_chart",
    "u_chart",
    "western_electric",
    "xbar_r",
    "xbar_s",
]

_GL64_T, _GL64_W = special.roots_legendre(64)
_GL128_T, _GL128_W = special.roots_legendre(128)


# ---------------------------------------------------------------------------- constants
@cache
def _d2_cached(n: int) -> float:
    b_out = float(-special.ndtri(max(1e-300, 1e-18 / n)))
    p_in = -math.expm1(-42.0 / n)
    b_in = max(0.0, float(-special.ndtri(p_in))) if p_in < 0.5 else 0.0
    p_med = -math.expm1(-math.log(2.0) / n)
    b_med = max(b_in, float(-special.ndtri(p_med))) if p_med < 0.5 else 0.5 * b_out
    edges = [0.0]
    for e in (b_in, b_med, b_out):
        if e > edges[-1]:
            edges.append(e)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = 0.5 * (hi - lo) * _GL128_T + 0.5 * (hi + lo)
        wx = 0.5 * (hi - lo) * _GL128_W
        lp = special.log_ndtr(x)
        lq = special.log_ndtr(-x)
        total += float(np.dot(wx, -np.expm1(n * lp) - np.exp(n * lq)))
    return 2.0 * total


@cache
def _d3_cached(n: int) -> float:
    d2_n = _d2_cached(n)
    if n < 200:
        p_tail = max(1e-300, 1e-18 / n)
        a = float(stats.norm.ppf(p_tail))
        b = float(stats.norm.isf(p_tail))
        x = 0.5 * (b - a) * _GL128_T + 0.5 * (b + a)
        wx = 0.5 * (b - a) * _GL128_W
        half = 0.5 * (b - x)[:, None]
        mid = 0.5 * (b + x)[:, None]
        y = half * _GL128_T[None, :] + mid
        wy = half * _GL128_W[None, :]
        lp_y = special.log_ndtr(y)
        lq_x = special.log_ndtr(-x)[:, None]
        fx = special.ndtr(x)[:, None]
        fy = special.ndtr(y)
        sx = special.ndtr(-x)[:, None]
        sy = special.ndtr(-y)
        diff = np.where(x[:, None] > 0.0, np.maximum(0.0, sx - sy), np.maximum(0.0, fy - fx))
        integrand = -np.expm1(n * lp_y) - np.exp(n * lq_x) + diff**n
        ew2 = 2.0 * float(np.dot(wx, np.sum(wy * integrand, axis=1)))
        return float(np.sqrt(max(0.0, ew2 - d2_n * d2_n)))

    # For large n >= 200, concentrate quadrature nodes onto the narrow upper/lower extreme-value layers
    # via Var(X_(n) - X_(1)) = 2 Var(X_(n)) - 2 Cov(X_(1), X_(n)), avoiding plateau dilution and cancellation.
    mu_n = 0.5 * d2_n
    a_xn = float(-special.ndtri(-math.expm1(-45.0 / (n - 1))))
    b_xn = float(-special.ndtri(max(1e-300, 1e-18 / n)))
    m_xn = float(-special.ndtri(-math.expm1(-math.log(2.0) / n)))
    edges_v = [a_xn]
    if a_xn < m_xn < b_xn:
        edges_v.append(m_xn)
    edges_v.append(b_xn)
    var_xn = 0.0
    ln_n = math.log(n)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for lo, hi in zip(edges_v[:-1], edges_v[1:]):
        xv = 0.5 * (hi - lo) * _GL128_T + 0.5 * (hi + lo)
        wxv = 0.5 * (hi - lo) * _GL128_W
        log_dens = ln_n - 0.5 * xv * xv + (n - 1) * special.log_ndtr(xv)
        dens = inv_sqrt_2pi * np.exp(log_dens)
        var_xn += float(np.dot(wxv, ((xv - mu_n) ** 2) * dens))

    y_lo = float(-special.ndtri(-math.expm1(-45.0 / n)))
    y_edges = [y_lo]
    if y_lo < m_xn < b_xn:
        y_edges.append(m_xn)
    y_edges.append(b_xn)
    ys, wys = [], []
    for lo, hi in zip(y_edges[:-1], y_edges[1:]):
        ys.append(0.5 * (hi - lo) * _GL64_T + 0.5 * (hi + lo))
        wys.append(0.5 * (hi - lo) * _GL64_W)
    y_grid = np.concatenate(ys)
    wy_grid = np.concatenate(wys)
    x_grid = -y_grid[::-1]
    wx_grid = wy_grid[::-1]

    lq_x = special.log_ndtr(-x_grid)[:, None]
    lp_y = special.log_ndtr(y_grid)[None, :]
    sn_fn = np.exp(n * (lq_x + lp_y))
    px = special.ndtr(x_grid)[:, None]
    qy = special.ndtr(-y_grid)[None, :]
    qx = special.ndtr(-x_grid)[:, None]
    py = special.ndtr(y_grid)[None, :]
    r_mat = (px * qy) / (qx * py)
    ker = -sn_fn * np.expm1(n * np.log1p(-r_mat))
    cov = float(wx_grid @ ker @ wy_grid)
    return float(np.sqrt(max(0.0, 2.0 * var_xn - 2.0 * cov)))


def _c4_and_one_minus_sq(n: int) -> tuple[float, float]:
    """Return ``(c4(n), 1 - c4(n)**2)`` without catastrophic cancellation for arbitrarily large ``n``."""
    if n >= 10_000:
        inv = 1.0 / n
        delta = inv * (0.25 + inv * (7.0 / 32.0 + inv * (19.0 / 128.0 - inv * (25.0 / 2048.0))))
        c = 1.0 - delta
    else:
        c = float(np.sqrt(2.0 / (n - 1)) * np.exp(special.gammaln(0.5 * n) - special.gammaln(0.5 * (n - 1))))
        delta = max(0.0, 1.0 - c)
    return c, delta * (2.0 - delta)


def d2(n: int) -> float:
    """Mean of the range of ``n`` standard-normal values: integral of ``1 - Phi^n - (1 - Phi)^n``."""
    n_i = as_int_param(n, "n", min_val=2)
    return _d2_cached(n_i)


def d3(n: int) -> float:
    """Standard deviation of the range of ``n`` standard-normal values."""
    n_i = as_int_param(n, "n", min_val=2)
    return _d3_cached(n_i)


def c4(n: int) -> float:
    """``E[s] / sigma`` for normal samples of size ``n``: ``sqrt(2/(n-1)) Gamma(n/2) / Gamma((n-1)/2)``."""
    n_i = as_int_param(n, "n", min_val=2)
    return _c4_and_one_minus_sq(n_i)[0]


def A2(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    return float(3.0 / (_d2_cached(n_i) * np.sqrt(n_i)))


def D3(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    return float(max(0.0, 1.0 - 3.0 * _d3_cached(n_i) / _d2_cached(n_i)))


def D4(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    return float(1.0 + 3.0 * _d3_cached(n_i) / _d2_cached(n_i))


def A3(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    c, _ = _c4_and_one_minus_sq(n_i)
    return float(3.0 / (c * np.sqrt(n_i)))


def B3(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    c, one_m_c2 = _c4_and_one_minus_sq(n_i)
    return float(max(0.0, 1.0 - 3.0 * np.sqrt(one_m_c2) / c))


def B4(n: int) -> float:
    n_i = as_int_param(n, "n", min_val=2)
    c, one_m_c2 = _c4_and_one_minus_sq(n_i)
    return float(1.0 + 3.0 * np.sqrt(one_m_c2) / c)


# ---------------------------------------------------------------------------- charts
@dataclass
class ControlChart:
    """A control chart: plotted points, center line, and control limits (stored as arrays)."""

    name: str
    points: np.ndarray
    center: np.ndarray
    lcl: np.ndarray
    ucl: np.ndarray
    sigma: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def out_of_control(self) -> np.ndarray:
        """Indices of points beyond the control limits (rule 1, including downward CUSUM shifts)."""
        bad = (self.points > self.ucl) | (self.points < self.lcl)
        if "lower" in self.extra:
            bad = bad | (-np.asarray(self.extra["lower"], dtype=float) < self.lcl)
        return np.where(bad)[0]

    def rule_violations(self) -> list[tuple[int, str]]:
        """Western Electric rules 1-4 (requires a symmetric chart with known point sigma)."""
        if "lower" in self.extra:
            raise ValueError("Western Electric run rules do not apply to CUSUM charts.")
        upper_half = self.ucl - self.center
        lower_half = self.center - self.lcl
        if not np.allclose(upper_half, lower_half, rtol=1e-6, atol=1e-12):
            raise ValueError("Western Electric run rules require symmetric control limits around the center line.")
        mult = as_real_float(self.extra.get("L", 3.0), "L")
        if mult <= 0.0:
            raise ValueError("Control limit multiplier L must be positive.")
        return western_electric(self.points, self.center, upper_half / mult)

    def summary(self) -> str:
        return (
            f"{self.name}: CL = {np.mean(self.center):.5g}, LCL = {np.mean(self.lcl):.5g}, "
            f"UCL = {np.mean(self.ucl):.5g}; points outside: {self.out_of_control.tolist()}"
        )

    def __str__(self) -> str:
        return self.summary()


def _as_1d_strict(x, name: str = "x", min_n: int = 1, *, allow_nan: bool = False) -> np.ndarray:
    raw = np.asarray(x)
    _reject_bool_complex(raw, name)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence, got {raw.ndim}D.")
    return as_1d(raw, name, min_n=min_n, allow_nan=allow_nan)


def _check_integer_values(arr: np.ndarray, name: str, *, min_val: int = 0) -> None:
    if np.any(arr < min_val) or not np.all(arr == np.floor(arr)):
        raise ValueError(f"{name} must contain integer values >= {min_val}.")


def _subgroups(data) -> np.ndarray:
    raw = np.asarray(data)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError("Give subgroups as a 2D array: one row per subgroup, n >= 2 columns.")
    return as_2d(data, "subgroups", min_rows=1, min_cols=2)


def _broadcast_1d(val, size: int, name: str) -> np.ndarray:
    raw = np.asarray(val)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 0:
        arr = np.full(size, float(arr), dtype=float)
    elif arr.ndim == 1:
        if arr.size != size:
            raise ValueError(f"{name} must be a scalar or have length {size}, got {arr.size}.")
    else:
        raise ValueError(f"{name} must be a scalar or 1D array, got {arr.ndim}D.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric values.")
    return arr


def _validate_positive_sigma(sigma: float, name: str = "sigma") -> float:
    s = as_real_float(sigma, name)
    if s <= 0.0:
        raise ValueError(f"{name} must be positive, got {s}.")
    return s


def xbar_r(
    subgroups,
    target: float | None = None,
    sigma: float | None = None,
) -> tuple[ControlChart, ControlChart]:
    """X-bar and R charts from rational subgroups (rows). Supports Phase II known ``target`` and ``sigma``."""
    x = _subgroups(subgroups)
    n = x.shape[1]
    means, ranges = x.mean(axis=1), np.ptp(x, axis=1)
    mu = float(means.mean()) if target is None else as_real_float(target, "target")
    if sigma is None:
        r_center = float(ranges.mean())
        sig = r_center / d2(n)
    else:
        sig = _validate_positive_sigma(sigma, "sigma")
        r_center = d2(n) * sig
    m = np.ones(len(means))
    half_x = 3.0 * sig / np.sqrt(n)
    xc = ControlChart("X-bar chart", means, mu * m, (mu - half_x) * m, (mu + half_x) * m, sig)
    rc = ControlChart("R chart", ranges, r_center * m, D3(n) * r_center * m, D4(n) * r_center * m)
    return xc, rc


def xbar_s(
    subgroups,
    target: float | None = None,
    sigma: float | None = None,
) -> tuple[ControlChart, ControlChart]:
    """X-bar and S charts (preferred for larger subgroups). Supports Phase II known ``target`` and ``sigma``."""
    x = _subgroups(subgroups)
    n = x.shape[1]
    means, sds = x.mean(axis=1), x.std(axis=1, ddof=1)
    mu = float(means.mean()) if target is None else as_real_float(target, "target")
    if sigma is None:
        s_center = float(sds.mean())
        sig = s_center / c4(n)
    else:
        sig = _validate_positive_sigma(sigma, "sigma")
        s_center = c4(n) * sig
    m = np.ones(len(means))
    half_x = 3.0 * sig / np.sqrt(n)
    xc = ControlChart("X-bar chart", means, mu * m, (mu - half_x) * m, (mu + half_x) * m, sig)
    sc = ControlChart("S chart", sds, s_center * m, B3(n) * s_center * m, B4(n) * s_center * m)
    return xc, sc


def imr(
    x,
    target: float | None = None,
    sigma: float | None = None,
) -> tuple[ControlChart, ControlChart]:
    """Individuals and moving-range charts.

    Phase I (default): center = sample mean, sigma = MRbar / d2(2).
    Phase II (monitoring): pass the known/standard ``target`` and ``sigma``.
    """
    a = _as_1d_strict(x, "x", min_n=3, allow_nan=False)
    mr = np.abs(np.diff(a))
    mrbar = float(mr.mean())
    sig = mrbar / d2(2) if sigma is None else _validate_positive_sigma(sigma, "sigma")
    mu = float(a.mean()) if target is None else as_real_float(target, "target")
    m = np.ones(a.size)
    ic = ControlChart("Individuals chart", a, mu * m, (mu - 3.0 * sig) * m, (mu + 3.0 * sig) * m, sig)
    if sigma is not None:
        mrbar = d2(2) * sig
    mm = np.ones(mr.size)
    mc = ControlChart("Moving-range chart", mr, mrbar * mm, 0.0 * mm, D4(2) * mrbar * mm)
    return ic, mc


def p_chart(defectives, sizes, p0: float | None = None) -> ControlChart:
    """Fraction-nonconforming chart (limits vary with subgroup size, clamped to ``[0, 1]``)."""
    d = _as_1d_strict(defectives, "defectives", min_n=1, allow_nan=False)
    _check_integer_values(d, "defectives", min_val=0)
    n = _broadcast_1d(sizes, d.size, "sizes")
    _check_integer_values(n, "sizes", min_val=1)
    if np.any(d > n):
        raise ValueError("defectives must satisfy 0 <= defectives <= sizes.")
    if p0 is None:
        pbar = float(d.sum() / n.sum())
    else:
        pbar = as_real_float(p0, "p0")
        if not 0.0 < pbar < 1.0:
            raise ValueError("p0 must satisfy 0 < p0 < 1.")
    s = np.sqrt(pbar * (1.0 - pbar) / n)
    lcl = np.maximum(0.0, pbar - 3.0 * s)
    ucl = np.minimum(1.0, pbar + 3.0 * s)
    return ControlChart("p chart", d / n, pbar * np.ones(d.size), lcl, ucl)


def np_chart(defectives, size: int, p0: float | None = None) -> ControlChart:
    """Number-nonconforming chart for constant subgroup ``size`` (limits clamped to ``[0, size]``)."""
    sz = as_int_param(size, "size", min_val=1)
    d = _as_1d_strict(defectives, "defectives", min_n=1, allow_nan=False)
    _check_integer_values(d, "defectives", min_val=0)
    if np.any(d > sz):
        raise ValueError("defectives must satisfy 0 <= defectives <= size.")
    if p0 is None:
        pbar = float(d.mean() / sz)
    else:
        pbar = as_real_float(p0, "p0")
        if not 0.0 < pbar < 1.0:
            raise ValueError("p0 must satisfy 0 < p0 < 1.")
    s = float(np.sqrt(sz * pbar * (1.0 - pbar)))
    m = np.ones(d.size)
    lcl = max(0.0, sz * pbar - 3.0 * s) * m
    ucl = min(float(sz), sz * pbar + 3.0 * s) * m
    return ControlChart("np chart", d, sz * pbar * m, lcl, ucl)


def c_chart(counts, c0: float | None = None) -> ControlChart:
    """Count-of-nonconformities chart for constant inspection unit."""
    c = _as_1d_strict(counts, "counts", min_n=1, allow_nan=False)
    _check_integer_values(c, "counts", min_val=0)
    if c0 is None:
        cbar = float(c.mean())
    else:
        cbar = as_real_float(c0, "c0")
        if cbar <= 0.0:
            raise ValueError("c0 must be positive.")
    m = np.ones(c.size)
    half = 3.0 * np.sqrt(cbar)
    return ControlChart("c chart", c, cbar * m, max(0.0, cbar - half) * m, (cbar + half) * m)


def u_chart(counts, units, u0: float | None = None) -> ControlChart:
    """Nonconformities-per-unit chart for varying inspection ``units``."""
    c = _as_1d_strict(counts, "counts", min_n=1, allow_nan=False)
    _check_integer_values(c, "counts", min_val=0)
    n = _broadcast_1d(units, c.size, "units")
    if np.any(n <= 0.0):
        raise ValueError("units must be strictly positive.")
    if u0 is None:
        ubar = float(c.sum() / n.sum())
    else:
        ubar = as_real_float(u0, "u0")
        if ubar <= 0.0:
            raise ValueError("u0 must be positive.")
    s = np.sqrt(ubar / n)
    return ControlChart("u chart", c / n, ubar * np.ones(c.size), np.maximum(0.0, ubar - 3.0 * s), ubar + 3.0 * s)


def ewma(
    x,
    target: float | None = None,
    sigma: float | None = None,
    lam: float = 0.2,
    L: float = 3.0,
    asymptotic: bool = False,
) -> ControlChart:
    """EWMA chart ``z_i = lam * x_i + (1 - lam) * z_{i-1}`` with exact or steady-state limits."""
    lam_f = as_real_float(lam, "lam")
    if not 0.0 < lam_f <= 1.0:
        raise ValueError("lam must satisfy 0 < lam <= 1.")
    L_f = as_real_float(L, "L")
    if L_f <= 0.0:
        raise ValueError("L must be positive.")
    if not isinstance(asymptotic, (bool, np.bool_)):
        raise TypeError("asymptotic must be a boolean.")
    a = _as_1d_strict(x, "x", min_n=2, allow_nan=False)
    mu = float(a.mean()) if target is None else as_real_float(target, "target")
    if sigma is None:
        sig = float(np.abs(np.diff(a)).mean() / d2(2))
        if sig <= 0.0:
            raise ValueError("Estimated process sigma is zero; supply a positive sigma.")
    else:
        sig = _validate_positive_sigma(sigma, "sigma")
    z = np.empty(a.size, dtype=float)
    prev = mu
    for idx, v in enumerate(a):
        prev = lam_f * v + (1.0 - lam_f) * prev
        z[idx] = prev
    if asymptotic:
        w = np.full(a.size, L_f * sig * np.sqrt(lam_f / (2.0 - lam_f)), dtype=float)
    else:
        i = np.arange(1, a.size + 1, dtype=float)
        w = L_f * sig * np.sqrt(lam_f / (2.0 - lam_f) * (1.0 - (1.0 - lam_f) ** (2.0 * i)))
    return ControlChart(
        "EWMA chart",
        z,
        mu * np.ones(a.size),
        mu - w,
        mu + w,
        sig,
        {"lambda": lam_f, "L": L_f, "asymptotic": bool(asymptotic)},
    )


def cusum(
    x,
    target: float | None = None,
    sigma: float | None = None,
    k: float = 0.5,
    h: float = 5.0,
) -> ControlChart:
    """Tabular CUSUM with reference value ``k`` and decision interval ``h`` (in units of ``sigma``).

    ``points`` holds ``C+`` and ``extra['lower']`` holds ``C-``; ``out_of_control`` flags indices
    where either ``C+ > h * sigma`` or ``C- > h * sigma``.
    """
    k_f = as_real_float(k, "k")
    if k_f < 0.0:
        raise ValueError("k must be non-negative.")
    h_f = as_real_float(h, "h")
    if h_f <= 0.0:
        raise ValueError("h must be positive.")
    a = _as_1d_strict(x, "x", min_n=2, allow_nan=False)
    mu = float(a.mean()) if target is None else as_real_float(target, "target")
    if sigma is None:
        sig = float(np.abs(np.diff(a)).mean() / d2(2))
        if sig <= 0.0:
            raise ValueError("Estimated process sigma is zero; supply a positive sigma.")
    else:
        sig = _validate_positive_sigma(sigma, "sigma")
    cp, cm = np.zeros(a.size, dtype=float), np.zeros(a.size, dtype=float)
    hi = lo = 0.0
    for idx, v in enumerate(a):
        hi = max(0.0, hi + v - mu - k_f * sig)
        lo = max(0.0, lo + mu - k_f * sig - v)
        cp[idx], cm[idx] = hi, lo
    m = np.ones(a.size)
    chart = ControlChart(
        "CUSUM chart",
        cp,
        0.0 * m,
        -h_f * sig * m,
        h_f * sig * m,
        sig,
        {"lower": cm, "k": k_f, "h": h_f},
    )
    chart.extra["signals"] = chart.out_of_control
    return chart


def western_electric(points, center, sigma) -> list[tuple[int, str]]:
    """Western Electric rules: (1) 1 point beyond 3 sigma; (2) 2 of 3 beyond 2 sigma on one side;
    (3) 4 of 5 beyond 1 sigma on one side; (4) 8 in a row on one side of the center line.
    """
    x = as_1d(points, "points", min_n=1, allow_nan=False)
    c = _broadcast_1d(center, x.size, "center")
    s = _broadcast_1d(sigma, x.size, "sigma")
    if np.any(s <= 0.0):
        raise ValueError("sigma must be strictly positive.")
    z = (x - c) / s
    out: list[tuple[int, str]] = []
    for i in range(x.size):
        if abs(z[i]) > 3.0:
            out.append((i, "rule 1: beyond 3 sigma"))
        for side in (1, -1):
            if i >= 1 and np.sum(side * z[max(0, i - 2) : i + 1] > 2.0) >= 2 and side * z[i] > 2.0:
                out.append((i, "rule 2: 2 of 3 beyond 2 sigma"))
            if i >= 3 and np.sum(side * z[max(0, i - 4) : i + 1] > 1.0) >= 4 and side * z[i] > 1.0:
                out.append((i, "rule 3: 4 of 5 beyond 1 sigma"))
            if i >= 7 and np.all(side * z[i - 7 : i + 1] > 0.0):
                out.append((i, "rule 4: 8 in a row on one side"))
    return out


def arl_shewhart(shift: float, L: float = 3.0, n: int = 1) -> float:
    """Average run length of an X-bar chart for a mean shift of ``shift`` process sigmas."""
    sh = as_real_float(shift, "shift")
    L_f = as_real_float(L, "L")
    if L_f <= 0.0:
        raise ValueError("L must be positive.")
    n_i = as_int_param(n, "n", min_val=1)
    d = sh * np.sqrt(n_i)
    p = float(stats.norm.sf(L_f - d) + stats.norm.cdf(-L_f - d))
    return float(1.0 / p)


def arl_ewma(shift: float = 0.0, lam: float = 0.2, L: float = 3.0, m: int = 100) -> float:
    """Zero-state average run length of a steady-state EWMA chart via Nystrom Gauss-Legendre quadrature
    of the Lucas & Saccucci (1990) Fredholm integral equation.
    """
    sh = as_real_float(shift, "shift")
    lam_f = as_real_float(lam, "lam")
    if not 0.0 < lam_f <= 1.0:
        raise ValueError("lam must satisfy 0 < lam <= 1.")
    L_f = as_real_float(L, "L")
    if L_f <= 0.0:
        raise ValueError("L must be positive.")
    m_i = as_int_param(m, "m", min_val=10)
    if lam_f == 1.0:
        return arl_shewhart(sh, L=L_f, n=1)
    h = L_f * np.sqrt(lam_f / (2.0 - lam_f))
    t, w = special.roots_legendre(m_i)
    u = h * t
    wu = h * w
    arg = (u[None, :] - (1.0 - lam_f) * u[:, None]) / lam_f - sh
    K = (wu[None, :] / lam_f) * stats.norm.pdf(arg)
    sol = np.linalg.solve(np.eye(m_i) - K, np.ones(m_i))
    k0 = (wu / lam_f) * stats.norm.pdf(u / lam_f - sh)
    return float(1.0 + np.dot(k0, sol))


def _arl_cusum_one_sided(shift: float, k: float, h: float, m: int) -> float:
    t, w = special.roots_legendre(m)
    u = 0.5 * h * (t + 1.0)
    wu = 0.5 * h * w
    A = np.eye(m + 1)
    A[0, 0] -= stats.norm.cdf(k - shift)
    A[0, 1:] -= wu * stats.norm.pdf(u + k - shift)
    A[1:, 0] -= stats.norm.cdf(k - u - shift)
    arg = u[None, :] - u[:, None] + k - shift
    A[1:, 1:] -= wu[None, :] * stats.norm.pdf(arg)
    sol = np.linalg.solve(A, np.ones(m + 1))
    return float(sol[0])


def arl_cusum(
    shift: float = 0.0,
    k: float = 0.5,
    h: float = 5.0,
    two_sided: bool = True,
    m: int = 100,
) -> float:
    """Zero-state average run length of a tabular CUSUM chart via Nystrom Gauss-Legendre quadrature.

    For ``two_sided=True`` (zero head-start), one-sided ARLs are combined via
    ``1 / ARL = 1 / ARL^+ + 1 / ARL^-``.
    """
    sh = as_real_float(shift, "shift")
    k_f = as_real_float(k, "k")
    if k_f < 0.0:
        raise ValueError("k must be non-negative.")
    h_f = as_real_float(h, "h")
    if h_f <= 0.0:
        raise ValueError("h must be positive.")
    if not isinstance(two_sided, (bool, np.bool_)):
        raise TypeError("two_sided must be a boolean.")
    m_i = as_int_param(m, "m", min_val=10)
    arl_pos = _arl_cusum_one_sided(sh, k_f, h_f, m_i)
    if not two_sided:
        return arl_pos
    arl_neg = _arl_cusum_one_sided(-sh, k_f, h_f, m_i)
    return float(1.0 / (1.0 / arl_pos + 1.0 / arl_neg))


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
    pp_ci: tuple[float, float] = (float("nan"), float("nan"))
    ppk_ci: tuple[float, float] = (float("nan"), float("nan"))
    cpl: float = float("nan")
    cpu: float = float("nan")
    ppl: float = float("nan")
    ppu: float = float("nan")

    def summary(self) -> str:
        cp_line = (
            f"Cp  = {self.cp:.3f}  [{self.cp_ci[0]:.3f}, {self.cp_ci[1]:.3f}]\n"
            if not np.isnan(self.cp)
            else "Cp  = nan (one-sided specification)\n"
        )
        pp_part = (
            f"Pp  = {self.pp:.3f}  [{self.pp_ci[0]:.3f}, {self.pp_ci[1]:.3f}],  "
            if not np.isnan(self.pp) and not np.isnan(self.pp_ci[0])
            else f"Pp  = {self.pp:.3f},  "
        )
        ppk_part = (
            f"Ppk = {self.ppk:.3f}  [{self.ppk_ci[0]:.3f}, {self.ppk_ci[1]:.3f}]"
            if not np.isnan(self.ppk_ci[0])
            else f"Ppk = {self.ppk:.3f}"
        )
        return (
            f"n = {self.n}, mean = {self.mean:.5g}, sigma within = {self.sigma_within:.4g}, "
            f"overall = {self.sigma_overall:.4g}\n"
            + cp_line
            + f"Cpk = {self.cpk:.3f}  [{self.cpk_ci[0]:.3f}, {self.cpk_ci[1]:.3f}]\n"
            + pp_part
            + ppk_part
            + "\n"
            + f"expected nonconforming (overall sigma) = {self.ppm_expected:.1f} ppm"
        )

    def __str__(self) -> str:
        return self.summary()


CapabilityResult = Capability


def capability(
    x,
    lsl: float | None = None,
    usl: float | None = None,
    sigma_within: float | None = None,
    conf: float = 0.95,
    dof_within: float | None = None,
) -> Capability:
    """Process capability for two-sided or one-sided specification limits.

    ``Cp`` and ``Cpk`` use the within-subgroup standard deviation (default: span-2 moving range
    with Cryer & Ryan 1990 effective degrees of freedom ``0.62 * (n - 1)``), while ``Pp`` and ``Ppk``
    use the overall sample standard deviation ``s`` (``df = n - 1``). Confidence intervals use the
    chi-square pivot for ``Cp`` / ``Pp`` and Bissell's (1990) normal approximation for ``Cpk`` / ``Ppk``.
    """
    a = _as_1d_strict(x, "x", min_n=5, allow_nan=True)
    c_level = check_conf(conf)
    if lsl is None and usl is None:
        raise ValueError("Give at least one specification limit (lsl or usl).")
    lsl_f = None if lsl is None else as_real_float(lsl, "lsl")
    usl_f = None if usl is None else as_real_float(usl, "usl")
    if lsl_f is not None and usl_f is not None and not (lsl_f < usl_f):
        raise ValueError("Require lsl < usl.")

    n = int(a.size)
    mu = float(a.mean())
    s_all = float(a.std(ddof=1))
    if s_all <= 0.0:
        raise ValueError("Overall sample standard deviation must be positive.")

    if dof_within is not None:
        if isinstance(dof_within, (bool, np.bool_)):
            raise TypeError("dof_within must be a real number, not boolean.")
        if isinstance(dof_within, (float, int, np.floating, np.integer)) and math.isinf(float(dof_within)):
            if float(dof_within) <= 0.0:
                raise ValueError("dof_within must be positive.")
            nu_w = float("inf")
        else:
            nu_w = as_real_float(dof_within, "dof_within")
            if nu_w <= 0.0:
                raise ValueError("dof_within must be positive.")
    elif sigma_within is None:
        nu_w = 0.62 * (n - 1)
    else:
        nu_w = float(n - 1)

    if sigma_within is None:
        s_w = float(np.abs(np.diff(a)).mean() / d2(2))
        if s_w <= 0.0:
            raise ValueError("Within-subgroup moving-range standard deviation must be positive.")
    else:
        s_w = _validate_positive_sigma(sigma_within, "sigma_within")

    nan = float("nan")
    nu_all = float(n - 1)
    cpl = (mu - lsl_f) / (3.0 * s_w) if lsl_f is not None else nan
    cpu = (usl_f - mu) / (3.0 * s_w) if usl_f is not None else nan
    ppl = (mu - lsl_f) / (3.0 * s_all) if lsl_f is not None else nan
    ppu = (usl_f - mu) / (3.0 * s_all) if usl_f is not None else nan

    if lsl_f is not None and usl_f is not None:
        cp = (usl_f - lsl_f) / (6.0 * s_w)
        pp = (usl_f - lsl_f) / (6.0 * s_all)
        cpk = min(cpl, cpu)
        ppk = min(ppl, ppu)
    else:
        cp = nan
        pp = nan
        cpk = cpl if lsl_f is not None else cpu
        ppk = ppl if lsl_f is not None else ppu

    alpha = 1.0 - c_level
    z = float(stats.norm.ppf(1.0 - 0.5 * alpha))

    if np.isnan(cp):
        cp_ci = (nan, nan)
    elif math.isinf(nu_w):
        cp_ci = (cp, cp)
    else:
        cp_ci = (
            float(cp * np.sqrt(stats.chi2.ppf(0.5 * alpha, nu_w) / nu_w)),
            float(cp * np.sqrt(stats.chi2.ppf(1.0 - 0.5 * alpha, nu_w) / nu_w)),
        )

    if np.isnan(pp):
        pp_ci = (nan, nan)
    else:
        pp_ci = (
            float(pp * np.sqrt(stats.chi2.ppf(0.5 * alpha, nu_all) / nu_all)),
            float(pp * np.sqrt(stats.chi2.ppf(1.0 - 0.5 * alpha, nu_all) / nu_all)),
        )

    se_cpk = float(np.sqrt(1.0 / (9.0 * n) + (0.0 if math.isinf(nu_w) else cpk * cpk / (2.0 * nu_w))))
    cpk_ci = (float(cpk - z * se_cpk), float(cpk + z * se_cpk))

    se_ppk = float(np.sqrt(1.0 / (9.0 * n) + ppk * ppk / (2.0 * nu_all)))
    ppk_ci = (float(ppk - z * se_ppk), float(ppk + z * se_ppk))

    p_low = float(stats.norm.cdf((lsl_f - mu) / s_all)) if lsl_f is not None else 0.0
    p_high = float(stats.norm.sf((usl_f - mu) / s_all)) if usl_f is not None else 0.0
    ppm = 1e6 * (p_low + p_high)

    return Capability(
        n,
        mu,
        s_w,
        s_all,
        float(cp),
        float(cpk),
        float(pp),
        float(ppk),
        cp_ci,
        cpk_ci,
        float(ppm),
        pp_ci=pp_ci,
        ppk_ci=ppk_ci,
        cpl=float(cpl),
        cpu=float(cpu),
        ppl=float(ppl),
        ppu=float(ppu),
    )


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

    def summary(self) -> str:
        how = (
            f"Box-Cox transformation (lambda = {self.boxcox_lambda:.3f})"
            if self.method == "boxcox"
            else f"percentile method, fitted {self.distribution}"
        )
        return (
            f"non-normal capability ({how}), n = {self.n}\n"
            f"Pp = {self.pp:.3f}, Ppk = {self.ppk:.3f} (Ppl = {self.ppl:.3f}, Ppu = {self.ppu:.3f})\n"
            f"expected nonconforming {self.ppm_expected:.1f} ppm, observed {self.ppm_observed:.0f} ppm"
        )

    def __str__(self) -> str:
        return self.summary()


def capability_nonnormal(
    x,
    lsl: float | None = None,
    usl: float | None = None,
    dist: str = "auto",
    method: str = "percentile",
) -> NonNormalCapability:
    """Process performance for non-normal data. One or both specification limits may be given.

    ``method='percentile'`` (ISO 22514-2, Clements): fit a distribution (``dist`` = a scipy.stats name,
    or ``'auto'`` to choose the best of lognormal, Weibull, gamma, and normal by AIC) and replace the
    normal 6-sigma spread by its 0.135 % and 99.865 % quantiles, measured from the median.
    ``method='boxcox'``: transform positive data and limits with the maximum-likelihood Box-Cox lambda
    via ``scipy.special.boxcox`` (cancellation-free as ``lambda -> 0``) and compute normal indices on
    the transformed scale. Undefined one-sided indices are reported as ``nan``.
    """
    from .distributions import _POSITIVE_DISTS, _get_scipy_dist, fit_best

    a = _as_1d_strict(x, "x", min_n=10, allow_nan=True)
    if float(np.ptp(a)) == 0.0:
        raise ValueError("Cannot compute non-normal capability on constant (zero-variance) data.")
    if lsl is None and usl is None:
        raise ValueError("Give at least one specification limit.")
    lsl_f = None if lsl is None else as_real_float(lsl, "lsl")
    usl_f = None if usl is None else as_real_float(usl, "usl")
    if lsl_f is not None and usl_f is not None and not (lsl_f < usl_f):
        raise ValueError("Require lsl < usl.")

    nan = float("nan")
    below = a < lsl_f if lsl_f is not None else np.zeros(a.size, dtype=bool)
    above = a > usl_f if usl_f is not None else np.zeros(a.size, dtype=bool)
    observed = 1e6 * float(np.mean(below | above))

    if method == "percentile":
        if dist == "auto":
            best = fit_best(a, candidates=("lognorm", "weibull_min", "gamma", "norm"))[0]
            name, params = best.name, tuple(float(v) for v in best.params)
            d = _get_scipy_dist(name)
        else:
            d = _get_scipy_dist(dist)
            name = dist
            fit_vals = d.fit(a, floc=0) if dist in _POSITIVE_DISTS and a.min() > 0 else d.fit(a)
            params = tuple(float(v) for v in fit_vals)
        fd = d(*params)
        tail_p = stats.norm.cdf(-3.0)
        lo_q, med, hi_q = fd.ppf(tail_p), fd.ppf(0.5), fd.isf(tail_p)
        ppu = (usl_f - med) / (hi_q - med) if usl_f is not None else nan
        ppl = (med - lsl_f) / (med - lo_q) if lsl_f is not None else nan
        pp = (usl_f - lsl_f) / (hi_q - lo_q) if lsl_f is not None and usl_f is not None else nan
        tail = (fd.cdf(lsl_f) if lsl_f is not None else 0.0) + (fd.sf(usl_f) if usl_f is not None else 0.0)
        return NonNormalCapability(
            "percentile",
            a.size,
            name,
            params,
            float(pp),
            float(np.nanmin([ppl, ppu])),
            float(ppl),
            float(ppu),
            float(1e6 * tail),
            float(observed),
        )

    if method == "boxcox":
        if a.min() <= 0.0 or (lsl_f is not None and lsl_f <= 0.0) or (usl_f is not None and usl_f <= 0.0):
            raise ValueError("Box-Cox needs positive data and positive specification limits.")
        _, lam_raw = stats.boxcox(a)
        lam = float(lam_raw)
        t = special.boxcox(a, lam)
        mu = float(t.mean())
        sd = float(t.std(ddof=1))
        if sd <= 0.0:
            raise ValueError("Transformed sample standard deviation must be positive.")
        tl = float(special.boxcox(lsl_f, lam)) if lsl_f is not None else None
        tu = float(special.boxcox(usl_f, lam)) if usl_f is not None else None
        ppu = (tu - mu) / (3.0 * sd) if tu is not None else nan
        ppl = (mu - tl) / (3.0 * sd) if tl is not None else nan
        pp = (tu - tl) / (6.0 * sd) if tl is not None and tu is not None else nan
        tail = (stats.norm.cdf(tl, mu, sd) if tl is not None else 0.0) + (
            stats.norm.sf(tu, mu, sd) if tu is not None else 0.0
        )
        return NonNormalCapability(
            "boxcox",
            a.size,
            "normal (transformed)",
            (mu, sd),
            float(pp),
            float(np.nanmin([ppl, ppu])),
            float(ppl),
            float(ppu),
            float(1e6 * tail),
            float(observed),
            lam,
        )

    raise ValueError("method must be 'percentile' or 'boxcox'.")
