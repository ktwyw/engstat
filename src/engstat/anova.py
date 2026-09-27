"""Analysis of variance: one-way (with Tukey HSD) and two-way with interaction.

>>> from engstat import anova
>>> r = anova.one_way([20.1, 19.8, 20.4], [21.0, 21.3, 20.9], [19.5, 19.9, 19.6])
>>> round(r.f_stat, 2), round(r.p_value, 4)
(26.17, 0.0011)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import as_1d, table


@dataclass
class AnovaResult:
    """ANOVA table rows: (source, df, SS, MS, F, p)."""

    rows: list
    f_stat: float
    p_value: float
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return table(["Source", "df", "SS", "MS", "F", "p"], self.rows)


def one_way(*groups, labels=None) -> AnovaResult:
    """One-way ANOVA of k groups; ``extra`` holds group means and the Tukey HSD comparisons."""
    gs = [as_1d(g, min_n=1) for g in groups]
    if len(gs) < 2:
        raise ValueError("Need at least two groups.")
    labels = list(labels) if labels is not None else [f"G{i + 1}" for i in range(len(gs))]
    # Subtract a reference value first: sums of squares are unchanged, but data with many common
    # leading digits (e.g. 107.8681568, 107.8681465, ...) then lose far fewer significant figures.
    shift = float(np.median(np.concatenate(gs)))
    raw_means = [float(g.mean()) for g in gs]
    gs = [g - shift for g in gs]
    allv = np.concatenate(gs)
    grand = allv.mean()
    ss_b = sum(g.size * (g.mean() - grand) ** 2 for g in gs)
    ss_w = sum(((g - g.mean()) ** 2).sum() for g in gs)
    df_b, df_w = len(gs) - 1, allv.size - len(gs)
    ms_b, ms_w = ss_b / df_b, ss_w / df_w
    f = float(ms_b / ms_w)
    p = float(stats.f.sf(f, df_b, df_w))
    rows = [("Between groups", df_b, ss_b, ms_b, f, p), ("Within groups", df_w, ss_w, ms_w, np.nan, np.nan),
            ("Total", df_b + df_w, ss_b + ss_w, np.nan, np.nan, np.nan)]
    res = AnovaResult(rows, float(f), p)
    res.extra["means"] = dict(zip(labels, raw_means))
    if all(g.size >= 2 for g in gs):
        tk = stats.tukey_hsd(*gs)
        ci = tk.confidence_interval()
        pairs = []
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                pairs.append((labels[i], labels[j], gs[i].mean() - gs[j].mean(), ci.low[i, j], ci.high[i, j],
                              tk.pvalue[i, j]))
        res.extra["tukey"] = pairs
    return res


def tukey_table(result: AnovaResult) -> str:
    """Tukey HSD pairwise comparisons from :func:`one_way` as a table."""
    return table(["group", "vs", "difference", "95% low", "95% high", "p adj."], result.extra.get("tukey", []))


def two_way(y, a, b, names=("A", "B")) -> AnovaResult:
    """Two-way ANOVA with interaction for a BALANCED design with replicates.

    ``y`` are responses and ``a``, ``b`` the factor levels of each observation (any labels);
    ``names`` label the two factors in the table."""
    y = np.asarray(y, dtype=float).ravel()
    y = y - np.median(y)  # shift for numerical accuracy (sums of squares unchanged; see one_way)
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    la, lb = np.unique(a), np.unique(b)
    cells = {(i, j): y[(a == i) & (b == j)] for i in la for j in lb}
    reps = {v.size for v in cells.values()}
    if len(reps) != 1 or 0 in reps:
        raise ValueError("two_way needs a balanced design: the same number (>= 1) of runs in every cell.")
    r = reps.pop()
    grand = y.mean()
    ma = {i: y[a == i].mean() for i in la}
    mb = {j: y[b == j].mean() for j in lb}
    ss_a = lb.size * r * sum((ma[i] - grand) ** 2 for i in la)
    ss_b = la.size * r * sum((mb[j] - grand) ** 2 for j in lb)
    ss_cells = r * sum((cells[i, j].mean() - grand) ** 2 for i in la for j in lb)
    ss_ab = ss_cells - ss_a - ss_b
    ss_e = sum(((v - v.mean()) ** 2).sum() for v in cells.values())
    df_a, df_b, df_ab = la.size - 1, lb.size - 1, (la.size - 1) * (lb.size - 1)
    df_e = la.size * lb.size * (r - 1)
    if df_e == 0:
        raise ValueError("No replicates: the interaction cannot be separated from error.")
    ms_e = ss_e / df_e
    rows = []
    na, nb = names
    for name, ss, df in ((na, ss_a, df_a), (nb, ss_b, df_b), (f"{na} x {nb}", ss_ab, df_ab)):
        f = (ss / df) / ms_e
        rows.append((name, df, ss, ss / df, f, float(stats.f.sf(f, df, df_e))))
    rows += [("Error", df_e, ss_e, ms_e, np.nan, np.nan), ("Total", y.size - 1, ((y - grand) ** 2).sum(), np.nan,
                                                            np.nan, np.nan)]
    return AnovaResult(rows, rows[0][4], rows[0][5])
