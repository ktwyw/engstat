"""Acceptance sampling: operating-characteristic (OC) curves, single attribute sampling plans designed
from producer's and consumer's risk, rectifying inspection (AOQ, AOQL, ATI), and variables plans
(k-method, one specification limit).

>>> from engstat import sampling
>>> plan = sampling.design_single(aql=0.01, ltpd=0.05, alpha=0.05, beta=0.10)
>>> (plan.n, plan.c)
(132, 3)
>>> round(plan.pa(0.05), 3) <= 0.10 and round(plan.pa(0.01), 3) >= 0.95
True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from ._common import _reject_bool_complex, as_int_param, as_real_float, check_alpha

__all__ = [
    "SamplingPlan",
    "VariablesPlan",
    "design_single",
    "design_variables",
    "oc_attributes",
]


def _as_prob(p, name: str = "p") -> np.ndarray:
    raw = np.asarray(p)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must satisfy 0 <= {name} <= 1.")
    return arr


def _validate_risks(aql: float, ltpd: float, alpha: float, beta: float) -> tuple[float, float, float, float]:
    aql_f = as_real_float(aql, "aql")
    ltpd_f = as_real_float(ltpd, "ltpd")
    if not 0.0 < aql_f < ltpd_f < 1.0:
        raise ValueError("Need 0 < aql < ltpd < 1.")
    alpha_f = check_alpha(alpha, "alpha")
    beta_f = check_alpha(beta, "beta")
    if not (1.0 - alpha_f > beta_f):
        raise ValueError("Require 1 - alpha > beta.")
    return aql_f, ltpd_f, alpha_f, beta_f


def oc_attributes(n: int, c: int, p, lot_size: int | None = None):
    """Probability of accepting a lot with fraction defective ``p`` when ``n`` items are inspected and the
    lot is accepted if at most ``c`` are defective. Uses the binomial model (large lots / process stream)
    or, with ``lot_size``, the exact hypergeometric model with half-up rounded defective count
    ``floor(p * lot_size + 0.5)``.
    """
    n_i = as_int_param(n, "n", min_val=1)
    c_i = as_int_param(c, "c", min_val=0)
    p_arr = _as_prob(p, "p")
    if lot_size is None:
        pa = stats.binom.cdf(c_i, n_i, p_arr)
    else:
        N = as_int_param(lot_size, "lot_size", min_val=n_i)
        defectives = np.floor(p_arr * N + 0.5).astype(int)
        pa = stats.hypergeom.cdf(c_i, N, defectives, n_i)
    return pa if np.ndim(pa) else float(pa)


@dataclass
class SamplingPlan:
    """Single sampling plan: inspect ``n`` items, accept the lot if at most ``c`` are defective."""

    n: int
    c: int
    lot_size: int | None = None

    def __post_init__(self) -> None:
        self.n = as_int_param(self.n, "n", min_val=1)
        self.c = as_int_param(self.c, "c", min_val=0)
        if self.lot_size is not None:
            self.lot_size = as_int_param(self.lot_size, "lot_size", min_val=self.n)

    def _resolve_lot_size(self, lot_size: int | None, caller: str) -> int:
        if lot_size is None:
            if self.lot_size is None:
                raise ValueError(f"{caller} needs the lot size.")
            return self.lot_size
        return as_int_param(lot_size, "lot_size", min_val=self.n)

    def pa(self, p):
        """Probability of acceptance at fraction defective ``p`` (the OC curve)."""
        return oc_attributes(self.n, self.c, p, self.lot_size)

    def aoq(self, p, lot_size: int | None = None, replace_defectives: bool = True):
        """Average outgoing quality under rectifying inspection (rejected lots are 100 % screened).

        When ``replace_defectives=True`` (default), found defectives are replaced by good items so
        ``AOQ = p * Pa * (N - n) / N``. When ``replace_defectives=False``, defectives are discarded
        without replacement so ``AOQ = p * Pa * (N - n) / (N * (1 - p) + p * Pa * (N - n))``.
        """
        if not isinstance(replace_defectives, (bool, np.bool_)):
            raise TypeError("replace_defectives must be a boolean.")
        N = self._resolve_lot_size(lot_size, "AOQ")
        p_arr = _as_prob(p, "p")
        oc_N = N if self.lot_size is not None else None
        pa = np.asarray(oc_attributes(self.n, self.c, p_arr, lot_size=oc_N), dtype=float)
        expected_out_def = p_arr * pa * (N - self.n)
        if replace_defectives:
            out = expected_out_def / N
        else:
            denom = N * (1.0 - p_arr) + expected_out_def
            out = np.where(expected_out_def == 0.0, 0.0, expected_out_def / np.where(denom == 0.0, 1.0, denom))
        return out if out.ndim else float(out)

    def ati(self, p, lot_size: int | None = None):
        """Average total inspection per lot under rectifying inspection: ``n + (1 - Pa) * (N - n)``."""
        N = self._resolve_lot_size(lot_size, "ATI")
        p_arr = _as_prob(p, "p")
        oc_N = N if self.lot_size is not None else None
        pa = np.asarray(oc_attributes(self.n, self.c, p_arr, lot_size=oc_N), dtype=float)
        out = self.n + (1.0 - pa) * (N - self.n)
        return out if out.ndim else float(out)

    def aoql(self, lot_size: int | None = None, replace_defectives: bool = True) -> tuple[float, float]:
        """Average outgoing quality limit (maximum AOQ) and the incoming fraction defective ``p`` where it occurs."""
        if not isinstance(replace_defectives, (bool, np.bool_)):
            raise TypeError("replace_defectives must be a boolean.")
        N = self._resolve_lot_size(lot_size, "AOQL")
        if self.lot_size is not None:
            p_grid = np.arange(N + 1, dtype=float) / N
            aoq_vals = np.asarray(self.aoq(p_grid, N, replace_defectives=replace_defectives), dtype=float)
            idx = int(np.argmax(aoq_vals))
            return float(aoq_vals[idx]), float(p_grid[idx])

        p_peak_est = min(1.0, (self.c + 1.0) / (self.n + 1.0))
        local_hi = min(1.0, max(6.0 * p_peak_est, 1e-4))
        grid = np.unique(
            np.concatenate(
                [
                    np.linspace(0.0, local_hi, 12001),
                    np.linspace(0.0, 1.0, 12001),
                ]
            )
        )
        aoq_vals = np.asarray(self.aoq(grid, N, replace_defectives=replace_defectives), dtype=float)
        idx = int(np.argmax(aoq_vals))
        lo = float(grid[max(idx - 2, 0)])
        hi = float(grid[min(idx + 2, grid.size - 1)])
        res = optimize.minimize_scalar(
            lambda q: -float(self.aoq(float(q), N, replace_defectives=replace_defectives)),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-13},
        )
        best_aoq = float(-res.fun)
        best_p = float(res.x)
        if float(aoq_vals[idx]) > best_aoq:
            return float(aoq_vals[idx]), float(grid[idx])
        return best_aoq, best_p

    def summary(self) -> str:
        lot_part = f" (lot_size = {self.lot_size})" if self.lot_size is not None else ""
        return f"single sampling plan: inspect n = {self.n}, accept if at most c = {self.c} defective{lot_part}"

    def __str__(self) -> str:
        return self.summary()


def design_single(
    aql: float,
    ltpd: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    max_n: int = 10000,
) -> SamplingPlan:
    """Smallest single sampling plan (binomial model) satisfying ``Pa(aql) >= 1 - alpha`` and ``Pa(ltpd) <= beta``."""
    aql_f, ltpd_f, alpha_f, beta_f = _validate_risks(aql, ltpd, alpha, beta)
    max_n_i = as_int_param(max_n, "max_n", min_val=1)
    for c in range(0, max_n_i):
        lo, hi = c + 1, max_n_i
        if stats.binom.cdf(c, hi, ltpd_f) > beta_f:
            break
        while lo < hi:
            mid = (lo + hi) // 2
            if stats.binom.cdf(c, mid, ltpd_f) <= beta_f:
                hi = mid
            else:
                lo = mid + 1
        if stats.binom.cdf(c, lo, aql_f) >= 1.0 - alpha_f:
            return SamplingPlan(int(lo), c)
    raise ValueError("No plan found within max_n; the requirements may be too strict.")


@dataclass
class VariablesPlan:
    """Variables sampling plan (k-method, one specification limit): measure ``n`` items and accept if
    ``(USL - mean) / s >= k`` (or ``(mean - LSL) / s >= k``); with ``sigma_known=True``, ``s`` is ``sigma``.
    """

    n: int
    k: float
    sigma_known: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.sigma_known, (bool, np.bool_)):
            raise TypeError("sigma_known must be a boolean.")
        self.sigma_known = bool(self.sigma_known)
        self.n = as_int_param(self.n, "n", min_val=1 if self.sigma_known else 2)
        self.k = as_real_float(self.k, "k")

    def pa(self, p):
        """Probability of acceptance at fraction nonconforming ``p`` under a normal process.

        Known sigma uses ``Phi((z_p - k) * sqrt(n))``; unknown sigma uses the exact noncentral t
        survival function without passing ``+/-inf`` at ``p = 0`` or ``p = 1``.
        """
        p_arr = _as_prob(p, "p")
        out = np.empty_like(p_arr, dtype=float)
        m0 = p_arr == 0.0
        m1 = p_arr == 1.0
        mid = ~(m0 | m1)
        out[m0] = 1.0
        out[m1] = 0.0
        if np.any(mid):
            zp = stats.norm.isf(p_arr[mid])
            sq = np.sqrt(self.n)
            if self.sigma_known:
                out[mid] = stats.norm.cdf((zp - self.k) * sq)
            else:
                out[mid] = stats.nct.sf(self.k * sq, self.n - 1, zp * sq)
        return out if out.ndim else float(out)

    def summary(self) -> str:
        sd = "known sigma" if self.sigma_known else "sample standard deviation"
        return f"variables plan ({sd}): measure n = {self.n}, accept if (limit distance)/sd >= k = {self.k:.4f}"

    def __str__(self) -> str:
        return self.summary()


def _nct_k_for_pa(n: int, zp: float, target_pa: float, k_seed: float) -> float:
    sq = float(np.sqrt(n))
    nc = zp * sq
    df = n - 1

    def f(kv: float) -> float:
        return float(stats.nct.sf(kv * sq, df, nc) - target_pa)

    lo_k, hi_k = k_seed - 2.0, k_seed + 2.0
    while f(lo_k) < 0.0:
        lo_k -= 4.0
    while f(hi_k) > 0.0:
        hi_k += 4.0
    return float(optimize.brentq(f, lo_k, hi_k, xtol=1e-14, rtol=1e-14, maxiter=200))


def design_variables(
    aql: float,
    ltpd: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    sigma_known: bool = False,
) -> VariablesPlan:
    """Variables plan (k-method, one specification limit) strictly satisfying both producer's and consumer's risks.

    ``Pa(aql) >= 1 - alpha`` and ``Pa(ltpd) <= beta`` hold strictly with minimal integer ``n``. For
    ``sigma_known=False``, Wallis' normal approximation seeds ``(n0, k0)`` and exact noncentral-t root
    finding determines the minimal integer ``n >= 2`` and critical distance ``k``.
    """
    if not isinstance(sigma_known, (bool, np.bool_)):
        raise TypeError("sigma_known must be a boolean.")
    aql_f, ltpd_f, alpha_f, beta_f = _validate_risks(aql, ltpd, alpha, beta)
    z1 = float(stats.norm.isf(aql_f))
    z2 = float(stats.norm.isf(ltpd_f))
    za = float(stats.norm.isf(alpha_f))
    zb = float(stats.norm.isf(beta_f))
    k0 = (z1 * zb + z2 * za) / (za + zb)

    if sigma_known:
        n_exact = ((za + zb) / (z1 - z2)) ** 2
        n_int = max(1, int(np.ceil(n_exact)))
        while True:
            sq = float(np.sqrt(n_int))
            k_lo = z2 + zb / sq
            k_hi = z1 - za / sq
            if k_lo <= k_hi:
                k_val = float(np.clip(k0, k_lo, k_hi))
                plan = VariablesPlan(n_int, k_val, True)
                if plan.pa(aql_f) >= 1.0 - alpha_f and plan.pa(ltpd_f) <= beta_f:
                    return plan
                k_mid = 0.5 * (k_lo + k_hi)
                plan_mid = VariablesPlan(n_int, k_mid, True)
                if plan_mid.pa(aql_f) >= 1.0 - alpha_f and plan_mid.pa(ltpd_f) <= beta_f:
                    return plan_mid
            n_int += 1

    n_wallis = ((za + zb) / (z1 - z2)) ** 2 * (1.0 + 0.5 * k0 * k0)

    def consumer_k(n_val: int) -> float:
        kc = _nct_k_for_pa(n_val, z2, beta_f, k0)
        sq = float(np.sqrt(n_val))
        while float(stats.nct.sf(kc * sq, n_val - 1, z2 * sq)) > beta_f:
            kc = float(np.nextafter(kc, np.inf))
        return kc

    def feasible(n_val: int) -> bool:
        kc = consumer_k(n_val)
        sq = float(np.sqrt(n_val))
        return float(stats.nct.sf(kc * sq, n_val - 1, z1 * sq)) >= 1.0 - alpha_f

    n_curr = max(2, int(np.floor(n_wallis)))
    while n_curr > 2 and feasible(n_curr - 1):
        n_curr -= 1
    while not feasible(n_curr):
        n_curr += 1

    k_lo = consumer_k(n_curr)
    k_hi = _nct_k_for_pa(n_curr, z1, 1.0 - alpha_f, k0)
    sq = float(np.sqrt(n_curr))
    while float(stats.nct.sf(k_hi * sq, n_curr - 1, z1 * sq)) < 1.0 - alpha_f:
        k_hi = float(np.nextafter(k_hi, -np.inf))

    k_mid = 0.5 * (k_lo + k_hi) if k_lo <= k_hi else k_lo
    plan = VariablesPlan(n_curr, k_mid, False)
    if plan.pa(aql_f) >= 1.0 - alpha_f and plan.pa(ltpd_f) <= beta_f:
        return plan
    return VariablesPlan(n_curr, k_lo, False)
