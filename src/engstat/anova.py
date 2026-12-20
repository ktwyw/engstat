"""Analysis of variance: one-way (with Tukey-Kramer HSD) and two-way with interaction.

>>> from engstat import anova
>>> r = anova.one_way([20.1, 19.8, 20.4], [21.0, 21.3, 20.9], [19.5, 19.9, 19.6])
>>> round(r.f_stat, 2), round(r.p_value, 4)
(26.17, 0.0011)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import _reject_bool_complex, as_1d, check_conf, table

__all__ = [
    "AnovaResult",
    "one_way",
    "tukey_table",
    "two_way",
]


@dataclass
class AnovaResult:
    """ANOVA table rows: (source, df, SS, MS, F, p)."""

    rows: list
    f_stat: float
    p_value: float
    extra: dict = field(default_factory=dict)

    def summary(self) -> str:
        return table(["Source", "df", "SS", "MS", "F", "p"], self.rows)

    def __str__(self) -> str:
        return self.summary()


def _as_factor_1d(f, name: str, expected_len: int) -> np.ndarray:
    raw = np.asarray(f)
    _reject_bool_complex(raw, name)
    arr = raw.ravel()
    if arr.size != expected_len:
        raise ValueError(f"{name} must have the same length as y ({arr.size} != {expected_len}).")
    if np.issubdtype(arr.dtype, np.number):
        if not np.isfinite(arr.astype(float)).all():
            raise ValueError(f"{name} must not contain NaN or infinite values.")
    elif arr.dtype == object:
        for v in arr:
            if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                raise ValueError(f"{name} must not contain missing or non-finite factor labels.")
    return arr


def one_way(*groups, labels=None, conf: float = 0.95) -> AnovaResult:
    """One-way ANOVA of k groups; ``extra`` holds group means and Tukey-Kramer HSD comparisons."""
    if len(groups) < 2:
        raise ValueError("Need at least two groups.")
    gs_raw = [as_1d(g, f"group {i + 1}", min_n=1) for i, g in enumerate(groups)]
    k = len(gs_raw)
    if labels is None:
        labels_list = [f"G{i + 1}" for i in range(k)]
    else:
        labels_list = list(labels)
        if len(labels_list) != k:
            raise ValueError(f"labels length ({len(labels_list)}) must match number of groups ({k}).")
    c = check_conf(conf)

    total_n = sum(int(g.size) for g in gs_raw)
    if total_n <= k:
        raise ValueError("Total observations must exceed the number of groups (within-group df >= 1).")

    raw_means = []
    for g in gs_raw:
        g_med = float(np.median(g))
        raw_means.append(float(g_med + np.mean(g - g_med)))

    # Shift by the overall median and rescale by maximum absolute deviation for numerical stability.
    all_raw = np.concatenate(gs_raw)
    shift = float(np.median(all_raw))
    gs_shifted = [g - shift for g in gs_raw]
    all_shifted = np.concatenate(gs_shifted)
    scale = float(np.max(np.abs(all_shifted)))

    df_b = k - 1
    df_w = total_n - k

    if scale == 0.0:
        ss_b = 0.0
        ss_w = 0.0
        ms_b = 0.0
        ms_w = 0.0
        f_stat = 0.0
        p_val = 1.0
        u_means = [0.0] * k
        u_ms_w = 0.0
    else:
        u_gs = [g / scale for g in gs_shifted]
        u_all = np.concatenate(u_gs)
        u_grand = float(np.mean(u_all))
        u_means = [float(np.mean(ug)) for ug in u_gs]
        u_ss_b = float(sum(ug.size * (um - u_grand) ** 2 for ug, um in zip(u_gs, u_means)))
        u_ss_w = float(sum(np.sum((ug - um) ** 2) for ug, um in zip(u_gs, u_means)))
        u_ms_b = u_ss_b / df_b
        u_ms_w = u_ss_w / df_w
        if u_ms_w == 0.0:
            f_stat = float(np.inf) if u_ms_b > 0.0 else 0.0
            p_val = 0.0 if u_ms_b > 0.0 else 1.0
        else:
            f_stat = float(u_ms_b / u_ms_w)
            p_val = float(stats.f.sf(f_stat, df_b, df_w))
        with np.errstate(over="ignore", under="ignore"):
            ss_b = float((u_ss_b * scale) * scale)
            ss_w = float((u_ss_w * scale) * scale)
            ms_b = float((u_ms_b * scale) * scale)
            ms_w = float((u_ms_w * scale) * scale)

    rows = [
        ("Between groups", df_b, ss_b, ms_b, f_stat, p_val),
        ("Within groups", df_w, ss_w, ms_w, np.nan, np.nan),
        ("Total", df_b + df_w, ss_b + ss_w, np.nan, np.nan, np.nan),
    ]
    res = AnovaResult(rows, f_stat, p_val)
    res.extra["means"] = dict(zip(labels_list, raw_means))
    res.extra["conf"] = c

    # Tukey-Kramer HSD via studentized range distribution (valid for all group sizes n_i >= 1).
    q_crit = float(stats.studentized_range.ppf(c, k, df_w))
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            u_diff = u_means[i] - u_means[j]
            diff = float(scale * u_diff)
            if u_ms_w == 0.0 or scale == 0.0:
                p_adj = 1.0 if u_diff == 0.0 else 0.0
                pairs.append((labels_list[i], labels_list[j], diff, diff, diff, p_adj))
            else:
                u_se = float(np.sqrt(0.5 * u_ms_w * (1.0 / gs_raw[i].size + 1.0 / gs_raw[j].size)))
                q_stat = abs(u_diff) / u_se
                p_adj = float(stats.studentized_range.sf(q_stat, k, df_w))
                half = float(scale * (q_crit * u_se))
                pairs.append((labels_list[i], labels_list[j], diff, float(diff - half), float(diff + half), p_adj))
    res.extra["tukey"] = pairs
    return res


def tukey_table(result: AnovaResult) -> str:
    """Tukey-Kramer HSD pairwise comparisons from :func:`one_way` as a plain-text table."""
    pct = f"{result.extra.get('conf', 0.95):.0%}"
    return table(["group", "vs", "difference", f"{pct} low", f"{pct} high", "p adj."], result.extra.get("tukey", []))


def two_way(y, a, b, names=("A", "B")) -> AnovaResult:
    """Two-way ANOVA with interaction for a balanced design with replicates.

    ``y`` are responses and ``a``, ``b`` the factor levels of each observation (any labels);
    ``names`` label the two factors in the table.
    """
    y_arr = as_1d(y, "y", min_n=1, allow_nan=False)
    a_arr = _as_factor_1d(a, "a", y_arr.size)
    b_arr = _as_factor_1d(b, "b", y_arr.size)
    names_list = list(names)
    if len(names_list) != 2:
        raise ValueError("names must contain exactly two factor names.")
    na, nb = str(names_list[0]), str(names_list[1])

    la, lb = np.unique(a_arr), np.unique(b_arr)
    if la.size < 2 or lb.size < 2:
        raise ValueError("two_way requires at least 2 levels for each factor.")

    shift = float(np.median(y_arr))
    ys = y_arr - shift
    scale = float(np.max(np.abs(ys)))
    u = ys / scale if scale > 0.0 else np.zeros_like(ys)

    cells = {(i, j): u[(a_arr == i) & (b_arr == j)] for i in la for j in lb}
    reps = {v.size for v in cells.values()}
    if len(reps) != 1 or 0 in reps:
        raise ValueError("two_way needs a balanced design: the same number (>= 1) of runs in every cell.")
    r = reps.pop()

    df_a = int(la.size - 1)
    df_b = int(lb.size - 1)
    df_ab = df_a * df_b
    df_e = int(la.size * lb.size * (r - 1))
    if df_e == 0:
        raise ValueError("No replicates: the interaction cannot be separated from error.")

    grand = float(np.mean(u))
    ma = {i: float(np.mean(u[a_arr == i])) for i in la}
    mb = {j: float(np.mean(u[b_arr == j])) for j in lb}
    cell_means = {(i, j): float(np.mean(cells[i, j])) for i in la for j in lb}

    u_ss_a = float(lb.size * r * sum((ma[i] - grand) ** 2 for i in la))
    u_ss_b = float(la.size * r * sum((mb[j] - grand) ** 2 for j in lb))
    # Compute interaction SS directly from orthogonal cell contrasts to prevent cancellation.
    u_ss_ab = float(r * sum((cell_means[i, j] - ma[i] - mb[j] + grand) ** 2 for i in la for j in lb))
    u_ss_e = float(sum(np.sum((cells[i, j] - cell_means[i, j]) ** 2) for i in la for j in lb))
    u_ms_e = u_ss_e / df_e

    rows = []
    tests = {}
    ab_name = f"{na} x {nb}"
    for source_name, u_ss, df in ((na, u_ss_a, df_a), (nb, u_ss_b, df_b), (ab_name, u_ss_ab, df_ab)):
        u_ms = u_ss / df
        if u_ms_e == 0.0 or scale == 0.0:
            f_val = float(np.inf) if (scale > 0.0 and u_ms > 0.0) else 0.0
            p_val = 0.0 if (scale > 0.0 and u_ms > 0.0) else 1.0
        else:
            f_val = float(u_ms / u_ms_e)
            p_val = float(stats.f.sf(f_val, df, df_e))
        with np.errstate(over="ignore", under="ignore"):
            ss_val = float((u_ss * scale) * scale)
            ms_val = float((u_ms * scale) * scale)
        rows.append((source_name, df, ss_val, ms_val, f_val, p_val))
        tests[source_name] = (f_val, p_val)

    with np.errstate(over="ignore", under="ignore"):
        ss_e = float((u_ss_e * scale) * scale)
        ms_e = float((u_ms_e * scale) * scale)
        u_ss_tot = u_ss_a + u_ss_b + u_ss_ab + u_ss_e
        ss_tot = float((u_ss_tot * scale) * scale)

    rows.append(("Error", df_e, ss_e, ms_e, np.nan, np.nan))
    rows.append(("Total", int(y_arr.size - 1), ss_tot, np.nan, np.nan, np.nan))
    res = AnovaResult(rows, rows[0][4], rows[0][5])
    res.extra["tests"] = tests
    return res
