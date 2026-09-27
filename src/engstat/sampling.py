"""Acceptance sampling: operating-characteristic (OC) curves, single attribute sampling plans designed
from producer's and consumer's risk, rectifying inspection (AOQ, AOQL, ATI) and variables plans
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


def oc_attributes(n: int, c: int, p, lot_size: int | None = None):
    """Probability of accepting a lot with fraction defective ``p`` when ``n`` items are inspected and the
    lot is accepted if at most ``c`` are defective. Binomial model (large lots) or, with ``lot_size``,
    the exact hypergeometric model (the lot contains round(p * N) defectives)."""
    p = np.asarray(p, float)
    if lot_size is None:
        pa = stats.binom.cdf(c, n, p)
    else:
        if n > lot_size:
            raise ValueError("Sample size cannot exceed the lot size.")
        defectives = np.rint(p * lot_size).astype(int)
        pa = stats.hypergeom.cdf(c, lot_size, defectives, n)
    return pa if pa.ndim else float(pa)


@dataclass
class SamplingPlan:
    """Single sampling plan: inspect n items, accept the lot if at most c are defective."""

    n: int
    c: int
    lot_size: int | None = None

    def pa(self, p):
        """Probability of acceptance at fraction defective p (the OC curve)."""
        return oc_attributes(self.n, self.c, p, self.lot_size)

    def aoq(self, p, lot_size: int | None = None):
        """Average outgoing quality with rectifying inspection (rejected lots are 100 % inspected and
        defectives replaced): AOQ = p * Pa * (N - n) / N."""
        N = lot_size or self.lot_size
        if N is None:
            raise ValueError("AOQ needs the lot size.")
        p = np.asarray(p, float)
        return p * np.asarray(self.pa(p)) * (N - self.n) / N

    def ati(self, p, lot_size: int | None = None):
        """Average total inspection per lot with rectifying inspection: n + (1 - Pa)(N - n)."""
        N = lot_size or self.lot_size
        if N is None:
            raise ValueError("ATI needs the lot size.")
        return self.n + (1 - np.asarray(self.pa(p))) * (N - self.n)

    def aoql(self, lot_size: int | None = None) -> tuple[float, float]:
        """Average outgoing quality limit (the worst AOQ over all incoming quality levels) and the
        fraction defective at which it occurs."""
        N = lot_size or self.lot_size
        if N is None:
            raise ValueError("AOQL needs the lot size.")
        if self.lot_size is not None:                   # finite lot: the fraction defective can only be D/N
            p = np.arange(N + 1) / N
            aoq = self.aoq(p, N)
            i = int(np.argmax(aoq))
            return float(aoq[i]), float(p[i])
        grid = np.linspace(0.0, 1.0, 20001)            # binomial model: locate the peak first ...
        i = int(np.argmax(self.aoq(grid, N)))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        res = optimize.minimize_scalar(lambda q: -float(self.aoq(q, N)), bounds=(lo, hi), method="bounded",
                                       options={"xatol": 1e-12})          # ... then refine it
        return float(-res.fun), float(res.x)

    def __str__(self) -> str:
        return f"single sampling plan: inspect n = {self.n}, accept if at most c = {self.c} defective"


def design_single(aql: float, ltpd: float, alpha: float = 0.05, beta: float = 0.10, max_n: int = 10000) -> SamplingPlan:
    """Smallest single sampling plan (binomial model) with P(accept | aql) >= 1 - alpha (producer's risk)
    and P(accept | ltpd) <= beta (consumer's risk). For each acceptance number c the smallest n that
    protects the consumer is found; the first c for which that plan also protects the producer gives the
    smallest sample size overall."""
    if not 0 < aql < ltpd < 1:
        raise ValueError("Need 0 < aql < ltpd < 1.")
    for c in range(0, max_n):
        lo, hi = c + 1, max_n
        if stats.binom.cdf(c, hi, ltpd) > beta:
            break
        while lo < hi:                                   # smallest n with Pa(ltpd) <= beta (Pa falls with n)
            mid = (lo + hi) // 2
            if stats.binom.cdf(c, mid, ltpd) <= beta:
                hi = mid
            else:
                lo = mid + 1
        if stats.binom.cdf(c, lo, aql) >= 1 - alpha:
            return SamplingPlan(int(lo), c)
    raise ValueError("No plan found within max_n; the requirements may be too strict.")


@dataclass
class VariablesPlan:
    """Variables sampling plan, k-method, one specification limit: measure n items and accept the lot if
    (USL - mean) / s >= k (or (mean - LSL) / s >= k); with known sigma, s is replaced by sigma."""

    n: int
    k: float
    sigma_known: bool = False

    def pa(self, p):
        """Probability of acceptance at fraction nonconforming p (normal process). Known sigma:
        Phi((z_p - k) sqrt(n)); unknown sigma: exact, from the noncentral t distribution."""
        p = np.asarray(p, float)
        zp = stats.norm.isf(p)
        if self.sigma_known:
            out = stats.norm.cdf((zp - self.k) * np.sqrt(self.n))
        else:
            out = stats.nct.sf(self.k * np.sqrt(self.n), self.n - 1, zp * np.sqrt(self.n))
        return out if np.ndim(out) else float(out)

    def __str__(self) -> str:
        sd = "known sigma" if self.sigma_known else "sample standard deviation"
        return f"variables plan ({sd}): measure n = {self.n}, accept if (limit distance)/sd >= k = {self.k:.4f}"


def design_variables(aql: float, ltpd: float, alpha: float = 0.05, beta: float = 0.10,
                     sigma_known: bool = False) -> VariablesPlan:
    """Variables plan (k-method, one specification limit) meeting the producer's and consumer's risks.
    k = (z_aql z_beta + z_ltpd z_alpha)/(z_alpha + z_beta); n = ((z_alpha + z_beta)/(z_aql - z_ltpd))^2,
    multiplied by (1 + k^2/2) when sigma is estimated (Wallis' approximation), rounded up."""
    if not 0 < aql < ltpd < 1:
        raise ValueError("Need 0 < aql < ltpd < 1.")
    z1, z2 = stats.norm.isf(aql), stats.norm.isf(ltpd)
    za, zb = stats.norm.isf(alpha), stats.norm.isf(beta)
    k = (z1 * zb + z2 * za) / (za + zb)
    n = ((za + zb) / (z1 - z2)) ** 2 * (1 if sigma_known else 1 + k**2 / 2)
    return VariablesPlan(int(np.ceil(n)), float(k), sigma_known)
