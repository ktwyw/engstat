"""Measurement system analysis: crossed gauge R&R by the ANOVA method (AIAG MSA) and attribute agreement.

Data for crossed gauge R&R are arranged as ``data[part, operator, replicate]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import _reject_bool_complex, as_2d, as_int_param, as_real_float, check_conf, table

_NDC_INFINITE_SENTINEL = 1_000_000_000


@dataclass
class GaugeRR:
    anova_rows: list
    variance: dict
    interaction_pooled: bool
    tolerance: float | None
    sigma_mult: float = 6.0

    @property
    def sd(self) -> dict:
        return {k: float(np.sqrt(v)) for k, v in self.variance.items()}

    @property
    def study_var(self) -> dict:
        return {k: float(self.sigma_mult * np.sqrt(v)) for k, v in self.variance.items()}

    @property
    def percent_contribution(self) -> dict:
        tot = self.variance["total"]
        if tot <= 0.0:
            return {k: 0.0 for k in self.variance}
        return {k: float(100.0 * v / tot) for k, v in self.variance.items()}

    @property
    def percent_study_var(self) -> dict:
        tot = float(np.sqrt(self.variance["total"]))
        if tot <= 0.0:
            return {k: 0.0 for k in self.variance}
        return {k: float(100.0 * np.sqrt(v) / tot) for k, v in self.variance.items()}

    @property
    def percent_tolerance(self) -> dict | None:
        if self.tolerance is None:
            return None
        return {k: float(100.0 * self.sigma_mult * np.sqrt(v) / self.tolerance) for k, v in self.variance.items()}

    @property
    def ndc(self) -> int:
        """Number of distinct categories per AIAG MSA 4th ed.: ``max(1, floor(1.41 * sd_part / sd_grr))``."""
        sd_part = float(np.sqrt(self.variance["part"]))
        sd_grr = float(np.sqrt(self.variance["gauge R&R"]))
        if sd_part <= 0.0:
            return 1
        if sd_grr <= 0.0:
            return _NDC_INFINITE_SENTINEL
        return max(1, int(np.floor(1.41 * sd_part / sd_grr)))

    def verdict(self) -> str:
        pct = self.percent_study_var["gauge R&R"]
        if pct < 10.0:
            return "acceptable (< 10 % of study variation)"
        if pct < 30.0:
            return "marginal (10-30 %): may be acceptable depending on the application"
        return "unacceptable (> 30 %): improve the measurement system"

    def __str__(self) -> str:
        order = ["gauge R&R", "repeatability", "reproducibility", "operator", "operator x part", "part", "total"]
        tol = self.percent_tolerance
        rows = [
            (
                k,
                self.variance[k],
                self.percent_contribution[k],
                self.percent_study_var[k],
                tol[k] if tol else np.nan,
            )
            for k in order
            if k in self.variance
        ]
        return (
            table(["Source", "df", "SS", "MS", "F", "p"], self.anova_rows)
            + "\n\n"
            + table(["component", "variance", "% contribution", "% study var", "% tolerance"], rows)
            + f"\n\nndc = {self.ndc};  measurement system: {self.verdict()}"
        )


def _f_test(ms_num: float, df_num: int, ms_den: float, df_den: int) -> tuple[float, float]:
    if ms_den <= 0.0:
        if ms_num <= 0.0:
            return float("nan"), float("nan")
        return float("inf"), 0.0
    f_val = float(ms_num / ms_den)
    return f_val, float(stats.f.sf(f_val, df_num, df_den))


def gauge_rr(
    data,
    tolerance: float | None = None,
    pool_alpha: float = 0.25,
    sigma_mult: float = 6.0,
) -> GaugeRR:
    """Crossed gauge R&R by the two-way random-effects ANOVA method (AIAG MSA 4th ed.).

    The operator-by-part interaction is pooled into repeatability error when its p-value exceeds
    ``pool_alpha``; negative variance-component estimates are truncated at zero.
    """
    raw = np.asarray(data)
    _reject_bool_complex(raw, "data")
    y = np.asarray(raw, dtype=float)
    if y.ndim != 3 or y.shape[0] < 2 or y.shape[1] < 2 or y.shape[2] < 2:
        raise ValueError("data must have shape (parts >= 2, operators >= 2, replicates >= 2).")
    if not np.isfinite(y).all():
        raise ValueError("data must contain only finite numeric values.")

    pa = as_real_float(pool_alpha, "pool_alpha")
    if not 0.0 <= pa <= 1.0:
        raise ValueError("pool_alpha must satisfy 0 <= pool_alpha <= 1.")

    tol_f: float | None = None
    if tolerance is not None:
        tol_f = as_real_float(tolerance, "tolerance")
        if tol_f <= 0.0:
            raise ValueError("tolerance must be positive.")

    sm_f = as_real_float(sigma_mult, "sigma_mult")
    if sm_f <= 0.0:
        raise ValueError("sigma_mult must be positive.")

    p, o, r = y.shape
    grand = float(y.mean())
    ss_p = float(o * r * ((y.mean(axis=(1, 2)) - grand) ** 2).sum())
    ss_o = float(p * r * ((y.mean(axis=(0, 2)) - grand) ** 2).sum())
    cell = y.mean(axis=2)
    ss_po = max(0.0, float(r * ((cell - grand) ** 2).sum()) - ss_p - ss_o)
    ss_e = float(((y - cell[:, :, None]) ** 2).sum())

    df_p, df_o, df_po, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e

    if ms_e <= 0.0:
        if ms_po <= 0.0:
            f_po, p_po = float("nan"), 1.0
        else:
            f_po, p_po = float("inf"), 0.0
    else:
        f_po = float(ms_po / ms_e)
        p_po = float(stats.f.sf(f_po, df_po, df_e))

    pooled = bool(p_po > pa)
    if pooled:
        ms_e2 = (ss_po + ss_e) / (df_po + df_e)
        df_e2 = df_po + df_e
        f_p, p_p = _f_test(ms_p, df_p, ms_e2, df_e2)
        f_o, p_o = _f_test(ms_o, df_o, ms_e2, df_e2)
        rows = [
            ("Part", df_p, ss_p, ms_p, f_p, p_p),
            ("Operator", df_o, ss_o, ms_o, f_o, p_o),
            ("Repeatability", df_e2, ss_po + ss_e, ms_e2, np.nan, np.nan),
        ]
        var_rep = ms_e2
        var_op = max(0.0, (ms_o - ms_e2) / (p * r))
        var_po = 0.0
        var_part = max(0.0, (ms_p - ms_e2) / (o * r))
    else:
        f_p, p_p = _f_test(ms_p, df_p, ms_po, df_po)
        f_o, p_o = _f_test(ms_o, df_o, ms_po, df_po)
        rows = [
            ("Part", df_p, ss_p, ms_p, f_p, p_p),
            ("Operator", df_o, ss_o, ms_o, f_o, p_o),
            ("Operator x Part", df_po, ss_po, ms_po, f_po, p_po),
            ("Repeatability", df_e, ss_e, ms_e, np.nan, np.nan),
        ]
        var_rep = ms_e
        var_po = max(0.0, (ms_po - ms_e) / r)
        var_op = max(0.0, (ms_o - ms_po) / (p * r))
        var_part = max(0.0, (ms_p - ms_po) / (o * r))

    rows.append(("Total", p * o * r - 1, float(((y - grand) ** 2).sum()), np.nan, np.nan, np.nan))
    var: dict[str, float] = {"repeatability": float(var_rep), "operator": float(var_op)}
    if not pooled:
        var["operator x part"] = float(var_po)
    var["reproducibility"] = float(var_op + var_po)
    var["gauge R&R"] = float(var_rep + var_op + var_po)
    var["part"] = float(var_part)
    var["total"] = float(var["gauge R&R"] + var_part)
    return GaugeRR(rows, var, pooled, tol_f, sigma_mult=sm_f)


# ---------------------------------------------------------------------------- attribute agreement
def fleiss_kappa(counts) -> float:
    """Fleiss' kappa from a ``(subjects, categories)`` rating-count matrix.

    Returns ``nan`` when all ratings fall into a single category (100 % chance agreement).
    """
    t = as_2d(counts, "counts", min_rows=1, min_cols=1)
    if np.any(t < 0.0):
        raise ValueError("counts must be non-negative.")
    m_vec = t.sum(axis=1)
    if not np.allclose(m_vec, m_vec[0]) or m_vec[0] < 2.0:
        raise ValueError("Every subject needs the same number (>= 2) of ratings.")
    m = float(m_vec[0])
    p_j = t.sum(axis=0) / t.sum()
    p_i = np.sum(t * (t - 1.0), axis=1) / (m * (m - 1.0))
    p_bar = float(p_i.mean())
    p_e = float(np.sum(p_j**2))
    if 1.0 - p_e <= 1e-15:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two paired 1D sequences of categorical ratings.

    Returns ``nan`` when both raters use only the same single category (100 % chance agreement).
    """
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.size != arr_b.size or arr_a.size < 1:
        raise ValueError("a and b must be non-empty 1D sequences of equal length.")
    if (np.issubdtype(arr_a.dtype, np.number) and np.isnan(arr_a).any()) or (
        np.issubdtype(arr_b.dtype, np.number) and np.isnan(arr_b).any()
    ):
        raise ValueError("Ratings must not contain NaN.")
    if (arr_a.dtype == object and any(v is None for v in arr_a)) or (
        arr_b.dtype == object and any(v is None for v in arr_b)
    ):
        raise ValueError("Ratings must not contain None.")
    cats = np.unique(np.concatenate([arr_a, arr_b]))
    po = float(np.mean(arr_a == arr_b))
    pe = float(sum(np.mean(arr_a == c) * np.mean(arr_b == c) for c in cats))
    if 1.0 - pe <= 1e-15:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def _counts(labels_2d, cats):
    return np.stack([(labels_2d == c).sum(axis=1) for c in cats], axis=1)


def _pct_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float, float]:
    c_level = check_conf(conf)
    n_i = as_int_param(n, "n", min_val=1)
    k_i = as_int_param(k, "k", min_val=0)
    if k_i > n_i:
        raise ValueError(f"k cannot exceed n ({k_i} > {n_i}).")
    a = 1.0 - c_level
    lo = stats.beta.ppf(0.5 * a, k_i, n_i - k_i + 1) if k_i > 0 else 0.0
    hi = stats.beta.ppf(1.0 - 0.5 * a, k_i + 1, n_i - k_i) if k_i < n_i else 1.0
    return 100.0 * k_i / n_i, 100.0 * float(lo), 100.0 * float(hi)


@dataclass
class AttributeAgreement:
    appraisers: list
    within: list = field(default_factory=list)
    vs_standard: list = field(default_factory=list)
    between: tuple = ()
    all_vs_standard: tuple = ()

    def __str__(self) -> str:
        head = ["appraiser", "matched", "n", "%", "95% low", "95% high", "kappa"]
        lines = ["Within appraisers (all trials agree)", table(head, self.within, ".3g")]
        if self.vs_standard:
            lines += [
                "",
                "Each appraiser vs standard (all trials agree with the standard)",
                table(head, self.vs_standard, ".3g"),
            ]
        m, n, pct, lo, hi, k = self.between
        lines += [
            "",
            f"Between appraisers: {m}/{n} parts rated identically = {pct:.1f} % "
            f"[{lo:.1f}, {hi:.1f}], Fleiss kappa {k:.3f}",
        ]
        if self.all_vs_standard:
            m, n, pct, lo, hi = self.all_vs_standard
            lines += [f"All appraisers vs standard: {m}/{n} = {pct:.1f} % [{lo:.1f}, {hi:.1f}]"]
        return "\n".join(lines)


def attribute_agreement(ratings, standard=None, appraisers=None, conf: float = 0.95) -> AttributeAgreement:
    """Attribute agreement analysis (for example, pass/fail visual inspection).

    ``ratings`` has shape ``(parts, appraisers, trials)`` and holds category labels; ``standard``
    (optional) holds the 1D reference label for each part. Reports exact Clopper-Pearson confidence
    intervals and Fleiss / Cohen kappa coefficients within appraisers, against the standard, and
    between appraisers.
    """
    c_level = check_conf(conf)
    r = np.asarray(ratings, dtype=object)
    if r.ndim != 3 or r.shape[0] < 1 or r.shape[1] < 1 or r.shape[2] < 1:
        raise ValueError("ratings must have shape (parts >= 1, appraisers >= 1, trials >= 1).")
    if any(v is None for v in r.ravel()):
        raise ValueError("ratings must not contain None.")
    n_parts, n_app, n_tr = r.shape

    if appraisers is not None:
        names = list(appraisers)
        if len(names) != n_app:
            raise ValueError(f"appraisers must have length {n_app}, got {len(names)}.")
    else:
        names = [f"appraiser {i + 1}" for i in range(n_app)]

    std = None
    if standard is not None:
        std = np.asarray(standard, dtype=object)
        if std.ndim != 1 or std.size != n_parts:
            raise ValueError(f"standard must be a 1D sequence of length {n_parts}.")
        if any(v is None for v in std):
            raise ValueError("standard must not contain None.")

    cats = np.unique(np.concatenate([r.ravel().astype(str)] + ([std.astype(str)] if std is not None else [])))
    rs = r.astype(str)
    res = AttributeAgreement(names)
    for j, name in enumerate(names):
        own = rs[:, j, :]
        matched = int(np.sum(np.all(own == own[:, :1], axis=1)))
        kap = fleiss_kappa(_counts(own, cats)) if n_tr >= 2 else float("nan")
        res.within.append((name, matched, n_parts, *_pct_ci(matched, n_parts, c_level), kap))
        if std is not None:
            s = std.astype(str)
            ok = int(np.sum(np.all(own == s[:, None], axis=1)))
            kap_s = cohen_kappa(own.ravel(), np.repeat(s, n_tr))
            res.vs_standard.append((name, ok, n_parts, *_pct_ci(ok, n_parts, c_level), kap_s))

    flat = rs.reshape(n_parts, -1)
    matched = int(np.sum(np.all(flat == flat[:, :1], axis=1)))
    between_kappa = fleiss_kappa(_counts(flat, cats)) if (n_app * n_tr) >= 2 else float("nan")
    res.between = (matched, n_parts, *_pct_ci(matched, n_parts, c_level), between_kappa)
    if std is not None:
        ok = int(np.sum(np.all(flat == std.astype(str)[:, None], axis=1)))
        res.all_vs_standard = (ok, n_parts, *_pct_ci(ok, n_parts, c_level))
    return res
