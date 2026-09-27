"""Measurement system analysis: crossed gauge R&R by the ANOVA method (AIAG MSA).

Data are arranged as ``data[part, operator, replicate]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import table


@dataclass
class GaugeRR:
    anova_rows: list
    variance: dict
    interaction_pooled: bool
    tolerance: float | None

    @property
    def sd(self) -> dict:
        return {k: float(np.sqrt(v)) for k, v in self.variance.items()}

    @property
    def percent_contribution(self) -> dict:
        tot = self.variance["total"]
        return {k: 100 * v / tot for k, v in self.variance.items()}

    @property
    def percent_study_var(self) -> dict:
        tot = np.sqrt(self.variance["total"])
        return {k: 100 * np.sqrt(v) / tot for k, v in self.variance.items()}

    @property
    def percent_tolerance(self) -> dict | None:
        if not self.tolerance:
            return None
        return {k: 100 * 6 * np.sqrt(v) / self.tolerance for k, v in self.variance.items()}

    @property
    def ndc(self) -> int:
        """Number of distinct categories, 1.41 sd(part) / sd(gauge) (should be >= 5)."""
        return int(np.floor(1.41 * np.sqrt(self.variance["part"]) / np.sqrt(self.variance["gauge R&R"])))

    def verdict(self) -> str:
        pct = self.percent_study_var["gauge R&R"]
        if pct < 10:
            return "acceptable (< 10 % of study variation)"
        if pct < 30:
            return "marginal (10-30 %): may be acceptable depending on the application"
        return "unacceptable (> 30 %): improve the measurement system"

    def __str__(self) -> str:
        order = ["gauge R&R", "repeatability", "reproducibility", "operator", "operator x part", "part", "total"]
        tol = self.percent_tolerance
        rows = [(k, self.variance[k], self.percent_contribution[k], self.percent_study_var[k],
                 tol[k] if tol else np.nan) for k in order if k in self.variance]
        return (table(["Source", "df", "SS", "MS", "F", "p"], self.anova_rows) + "\n\n"
                + table(["component", "variance", "% contribution", "% study var", "% tolerance"], rows)
                + f"\n\nndc = {self.ndc};  measurement system: {self.verdict()}")


def gauge_rr(data, tolerance: float | None = None, pool_alpha: float = 0.25) -> GaugeRR:
    """Crossed gauge R&R. The operator x part interaction is pooled into error when its
    p-value exceeds ``pool_alpha`` (AIAG practice); negative variance estimates are set to zero."""
    y = np.asarray(data, dtype=float)
    if y.ndim != 3 or y.shape[2] < 2:
        raise ValueError("data must have shape (parts, operators, replicates) with >= 2 replicates.")
    p, o, r = y.shape
    grand = y.mean()
    ss_p = o * r * ((y.mean(axis=(1, 2)) - grand) ** 2).sum()
    ss_o = p * r * ((y.mean(axis=(0, 2)) - grand) ** 2).sum()
    cell = y.mean(axis=2)
    ss_po = r * ((cell - grand) ** 2).sum() - ss_p - ss_o
    ss_e = ((y - cell[:, :, None]) ** 2).sum()
    df_p, df_o, df_po, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e
    f_po = ms_po / ms_e
    p_po = float(stats.f.sf(f_po, df_po, df_e))
    pooled = p_po > pool_alpha
    if pooled:
        ms_e2 = (ss_po + ss_e) / (df_po + df_e)
        df_e2 = df_po + df_e
        rows = [("Part", df_p, ss_p, ms_p, ms_p / ms_e2, float(stats.f.sf(ms_p / ms_e2, df_p, df_e2))),
                ("Operator", df_o, ss_o, ms_o, ms_o / ms_e2, float(stats.f.sf(ms_o / ms_e2, df_o, df_e2))),
                ("Repeatability", df_e2, ss_po + ss_e, ms_e2, np.nan, np.nan)]
        var_rep = ms_e2
        var_op = max(0.0, (ms_o - ms_e2) / (p * r))
        var_po = 0.0
        var_part = max(0.0, (ms_p - ms_e2) / (o * r))
    else:
        rows = [("Part", df_p, ss_p, ms_p, ms_p / ms_po, float(stats.f.sf(ms_p / ms_po, df_p, df_po))),
                ("Operator", df_o, ss_o, ms_o, ms_o / ms_po, float(stats.f.sf(ms_o / ms_po, df_o, df_po))),
                ("Operator x Part", df_po, ss_po, ms_po, f_po, p_po),
                ("Repeatability", df_e, ss_e, ms_e, np.nan, np.nan)]
        var_rep = ms_e
        var_po = max(0.0, (ms_po - ms_e) / r)
        var_op = max(0.0, (ms_o - ms_po) / (p * r))
        var_part = max(0.0, (ms_p - ms_po) / (o * r))
    rows.append(("Total", p * o * r - 1, ((y - grand) ** 2).sum(), np.nan, np.nan, np.nan))
    var = {"repeatability": var_rep, "operator": var_op}
    if not pooled:
        var["operator x part"] = var_po
    var["reproducibility"] = var_op + var_po
    var["gauge R&R"] = var_rep + var_op + var_po
    var["part"] = var_part
    var["total"] = var["gauge R&R"] + var_part
    return GaugeRR(rows, var, pooled, tolerance)


# ---------------------------------------------------------------------------- attribute agreement
def fleiss_kappa(counts) -> float:
    """Fleiss' kappa from a (subjects x categories) table of how many raters chose each category
    (every subject rated by the same number of raters)."""
    t = np.asarray(counts, float)
    m = t.sum(axis=1)
    if not np.allclose(m, m[0]) or m[0] < 2:
        raise ValueError("Every subject needs the same number (>= 2) of ratings.")
    m = m[0]
    p_j = t.sum(axis=0) / t.sum()
    P_i = (np.sum(t * (t - 1), axis=1)) / (m * (m - 1))
    P_bar, P_e = P_i.mean(), np.sum(p_j**2)
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else 1.0


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two paired sets of categorical ratings."""
    a, b = np.asarray(a), np.asarray(b)
    cats = np.unique(np.concatenate([a, b]))
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def _counts(labels_2d, cats):
    return np.stack([(labels_2d == c).sum(axis=1) for c in cats], axis=1)


def _pct_ci(k, n, conf=0.95):
    a = 1 - conf
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return 100 * k / n, 100 * float(lo), 100 * float(hi)


@dataclass
class AttributeAgreement:
    appraisers: list
    within: list = field(default_factory=list)       # (appraiser, matched, n, %, low, high, kappa)
    vs_standard: list = field(default_factory=list)  # (appraiser, matched, n, %, low, high, kappa)
    between: tuple = ()                             # (matched, n, %, low, high, fleiss kappa)
    all_vs_standard: tuple = ()                     # (matched, n, %, low, high)

    def __str__(self) -> str:
        head = ["appraiser", "matched", "n", "%", "95% low", "95% high", "kappa"]
        lines = ["Within appraisers (all trials agree)", table(head, self.within, ".3g")]
        if self.vs_standard:
            lines += ["", "Each appraiser vs standard (all trials agree with the standard)",
                      table(head, self.vs_standard, ".3g")]
        m, n, pct, lo, hi, k = self.between
        lines += ["", f"Between appraisers: {m}/{n} parts rated identically = {pct:.1f} % "
                      f"[{lo:.1f}, {hi:.1f}], Fleiss kappa {k:.3f}"]
        if self.all_vs_standard:
            m, n, pct, lo, hi = self.all_vs_standard
            lines += [f"All appraisers vs standard: {m}/{n} = {pct:.1f} % [{lo:.1f}, {hi:.1f}]"]
        return "\n".join(lines)


def attribute_agreement(ratings, standard=None, appraisers=None, conf: float = 0.95) -> AttributeAgreement:
    """Attribute agreement analysis (e.g. pass/fail visual inspection).

    ``ratings`` has shape (parts, appraisers, trials) and holds category labels; ``standard`` (optional)
    the reference label of each part. Reports, with exact 95 % confidence intervals: agreement of each
    appraiser with themselves across trials (and Fleiss' kappa across trials), with the standard (all
    trials correct; Cohen's kappa of all their ratings against the standard), between appraisers (all
    ratings of a part identical; Fleiss' kappa over all ratings) and of everyone with the standard."""
    r = np.asarray(ratings, dtype=object)
    if r.ndim != 3 or r.shape[2] < 1:
        raise ValueError("ratings must have shape (parts, appraisers, trials).")
    n_parts, n_app, n_tr = r.shape
    names = list(appraisers) if appraisers is not None else [f"appraiser {i + 1}" for i in range(n_app)]
    std = None if standard is None else np.asarray(standard, dtype=object)
    cats = np.unique(np.concatenate([r.ravel().astype(str)] + ([std.astype(str)] if std is not None else [])))
    rs = r.astype(str)
    res = AttributeAgreement(names)
    for j, name in enumerate(names):
        own = rs[:, j, :]
        matched = int(np.sum(np.all(own == own[:, :1], axis=1)))
        kap = fleiss_kappa(_counts(own, cats)) if n_tr > 1 else float("nan")
        res.within.append((name, matched, n_parts, *_pct_ci(matched, n_parts, conf), kap))
        if std is not None:
            s = std.astype(str)
            ok = int(np.sum(np.all(own == s[:, None], axis=1)))
            kap_s = cohen_kappa(own.ravel(), np.repeat(s, n_tr))
            res.vs_standard.append((name, ok, n_parts, *_pct_ci(ok, n_parts, conf), kap_s))
    flat = rs.reshape(n_parts, -1)
    matched = int(np.sum(np.all(flat == flat[:, :1], axis=1)))
    res.between = (matched, n_parts, *_pct_ci(matched, n_parts, conf), fleiss_kappa(_counts(flat, cats)))
    if std is not None:
        ok = int(np.sum(np.all(flat == std.astype(str)[:, None], axis=1)))
        res.all_vs_standard = (ok, n_parts, *_pct_ci(ok, n_parts, conf))
    return res
