"""Plotting helpers for engineering statistics (requires matplotlib: ``pip install engstat[viz]``).

Every function accepts an optional ``ax`` (or ``fig`` for multi-panel diagnostics) and returns it,
delegating boxed four-spine publication styling and the Josey et al. (Nature 2024) diverging palette
to :mod:`engstat.plotting`.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator
except ImportError as exc:  # pragma: no cover
    raise ImportError("engstat.viz needs matplotlib: pip install 'engstat[viz]'") from exc

from scipy import stats

from . import plotting

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
BLUE = plotting.COLORS["cobalt"]
RED = plotting.COLORS["crimson"]
GREEN = plotting.COLORS["cerulean"]
ORANGE = plotting.COLORS["coral"]
PLUM = plotting.COLORS["plum"]
INK = plotting.COLORS["ink"]
MUTED = plotting.COLORS["muted"]

__all__ = [
    "BLUE",
    "GREEN",
    "INK",
    "MUTED",
    "OKABE_ITO",
    "ORANGE",
    "PLUM",
    "RED",
    "capability_plot",
    "control_chart",
    "effects_pareto",
    "half_normal_plot",
    "probability_plot",
    "regression_plot",
    "residual_plots",
    "use_style",
    "weibull_plot",
]


def use_style(kind: str = "paper") -> None:
    """Apply the flagship publication style: ``'paper'`` (journal / textbook) or ``'slides'`` (presentation)."""
    if kind not in ("paper", "slides"):
        raise ValueError("kind must be 'paper' or 'slides'.")
    plotting.use_style()
    if kind == "slides":
        plt.rcParams.update(
            {
                "font.size": 14.0,
                "axes.labelsize": 14.5,
                "axes.titlesize": 14.5,
                "xtick.labelsize": 13.0,
                "ytick.labelsize": 13.0,
                "legend.fontsize": 12.0,
                "lines.linewidth": 2.3,
                "figure.figsize": (8.0, 5.0),
            }
        )


def _ax(ax):
    return ax if ax is not None else plotting.figure(1, 1)[1]


def control_chart(chart, ax=None, rules: bool = True):
    """Plot a :class:`engstat.spc.ControlChart`, circling upper/lower out-of-control points and run-rule signals."""
    ax = _ax(ax)
    i = np.arange(1, chart.points.size + 1)
    is_cusum = "lower" in chart.extra
    main_label = "C+" if is_cusum else chart.name.split(" chart")[0]
    ax.plot(i, chart.points, "o-", color=BLUE, ms=4.2, lw=1.35, label=main_label)
    ax.step(i, chart.center, where="mid", color=INK, lw=1.0)
    ax.step(i, chart.ucl, where="mid", color=RED, ls="--", lw=1.15)
    ax.step(i, chart.lcl, where="mid", color=RED, ls="--", lw=1.15)

    if is_cusum:
        lower_pts = -np.asarray(chart.extra["lower"], dtype=float)
        ax.plot(i, lower_pts, "s-", color=GREEN, ms=3.5, lw=1.25, label="-C-")
        up_idx = np.where(chart.points > chart.ucl)[0]
        lo_idx = np.where(lower_pts < chart.lcl)[0]
        labeled = False
        if up_idx.size:
            ax.plot(up_idx + 1, chart.points[up_idx], "o", ms=9.5, mfc="none", mec=RED, mew=1.8, label="signal")
            labeled = True
        if lo_idx.size:
            ax.plot(
                lo_idx + 1,
                lower_pts[lo_idx],
                "o",
                ms=9.5,
                mfc="none",
                mec=RED,
                mew=1.8,
                label=None if labeled else "signal",
            )
    else:
        flagged = set(chart.out_of_control.tolist())
        if rules and chart.name.startswith(("X-bar", "Individuals")):
            flagged |= {k for k, _ in chart.rule_violations()}
        if flagged:
            f = np.array(sorted(flagged), dtype=int)
            ax.plot(f + 1, chart.points[f], "o", ms=9.5, mfc="none", mec=RED, mew=1.8, label="signal")

    ax.margins(y=0.15)
    ax.set_xlabel("Sample")
    ax.set_ylabel(chart.name.replace(" chart", ""))
    ax.set_title(f"{chart.name}  (CL = {chart.center[-1]:.4g}, UCL = {chart.ucl[-1]:.4g})")
    return ax


def probability_plot(x, dist: str = "norm", ax=None, params: tuple | None = None):
    """Probability plot with least-squares reference line."""
    from .distributions import probability_plot_data

    if isinstance(ax, (tuple, list)) and params is None:
        params = tuple(ax)
        ax = None
    ax = _ax(ax)
    osm, osr, (slope, intercept, r) = probability_plot_data(x, dist, params=params)
    ax.plot(osm, osr, "o", color=BLUE, ms=4.2)
    ax.plot(osm, slope * osm + intercept, color=RED, lw=1.4, label=f"r = {r:.4f}")
    ax.set_xlabel(f"Theoretical quantiles ({dist})")
    ax.set_ylabel("Ordered observations")
    ax.legend()
    return ax


def weibull_plot(times, failed=None, fit=None, ax=None):
    """Weibull probability paper: ``ln(t)`` vs ``ln(-ln(1 - F))`` with median ranks and fitted line."""
    from .reliability import adjusted_ranks, weibull_fit

    ax = _ax(ax)
    t = np.asarray(times, dtype=float)
    f = np.ones(t.size, bool) if failed is None else np.asarray(failed, bool)
    tf, F = adjusted_ranks(t, f)
    label = "Failures (adjusted ranks)" if (~f).any() else "Failures (median ranks)"
    ax.semilogx(tf, np.log(-np.log1p(-F)), "o", color=BLUE, ms=5.0, label=label)
    fit = fit or weibull_fit(t, f)
    t_lo = max(float(tf.min()) / 2.0, fit.b_life(1.0))
    t_hi = min(float(tf.max()) * 2.0, fit.b_life(99.0))
    if t_lo >= t_hi:
        t_lo, t_hi = fit.b_life(1.0), fit.b_life(99.0)
    tt = np.geomspace(t_lo, t_hi, 200)
    ax.semilogx(
        tt,
        fit.beta * np.log(tt / fit.eta),
        color=RED,
        lw=1.6,
        label=rf"$\hat{{\beta}} = {fit.beta:.2f},\ \hat{{\eta}} = {fit.eta:.4g}$",
    )
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.632, 0.8, 0.9, 0.99])
    ax.set_yticks(np.log(-np.log1p(-ticks)))
    ax.set_yticklabels([f"{100.0 * p:g}" for p in ticks])
    ax.set_ylim(np.log(-np.log1p(-0.005)), np.log(-np.log1p(-0.995)))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10))))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
    ax.set_xlabel("Time")
    ax.set_ylabel("Unreliability (%)")
    ax.legend()
    return ax


def effects_pareto(effects_result, ax=None, top: int | None = None):
    """Pareto chart of absolute factorial effects with Lenth's ME and SME thresholds."""
    ax = _ax(ax)
    items = sorted(effects_result.effects.items(), key=lambda kv: abs(kv[1]))
    if top:
        items = items[-top:]
    names = [k for k, _ in items]
    vals = np.array([abs(v) for _, v in items], dtype=float)
    colors = [RED if v > effects_result.me else BLUE for v in vals]
    ax.barh(names, vals, color=colors, height=0.72)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.axvline(effects_result.me, color=INK, ls="--", lw=1.1, label=f"ME = {effects_result.me:.3g}")
    ax.axvline(effects_result.sme, color=MUTED, ls=":", lw=1.2, label=f"SME = {effects_result.sme:.3g}")
    ax.set_xlabel("|Effect|")
    ax.legend(loc="lower right")
    return ax


def half_normal_plot(effects_result, ax=None, label_top: int = 5):
    """Half-normal probability plot of absolute effects; active terms depart from the inactive noise line."""
    ax = _ax(ax)
    items = sorted(effects_result.effects.items(), key=lambda kv: abs(kv[1]))
    vals = np.array([abs(v) for _, v in items], dtype=float)
    m = vals.size
    q = stats.halfnorm.ppf((np.arange(1, m + 1) - 0.5) / m)
    active = vals > effects_result.me
    if np.any(~active):
        ax.plot(q[~active], vals[~active], "o", color=BLUE, ms=4.8, label="Inactive")
    if np.any(active):
        ax.plot(q[active], vals[active], "s", color=RED, ms=5.2, label="Active (> ME)")
    small = ~active
    slope = float(np.sum(q[small] * vals[small]) / np.sum(q[small] ** 2)) if small.any() else effects_result.pse
    ax.plot([0.0, float(q.max())], [0.0, slope * float(q.max())], color=INK, lw=1.1, ls="--", label="Noise line")
    ax.margins(x=0.16, y=0.12)
    top_slice = list(zip(items, q, vals))[-label_top:]
    for idx, ((name, _), qi, vi) in enumerate(top_slice):
        dy = -8 if idx % 2 == 0 and idx < len(top_slice) - 1 else 4
        ax.annotate(
            name,
            (qi, vi),
            textcoords="offset points",
            xytext=(5, dy),
            fontsize=8.5,
            fontweight="bold" if vi > effects_result.me else "normal",
            color=INK,
        )
    ax.set_xlabel("Half-normal quantile")
    ax.set_ylabel("|Effect|")
    ax.legend(loc="upper left")
    return ax


def regression_plot(fit, x, ax=None, conf: float = 0.95, xlabel: str = "x", ylabel: str = "y"):
    """Observed data, fitted curve, confidence band (mean), and prediction band (new observation)."""
    ax = _ax(ax)
    x_arr = np.asarray(x, dtype=float)
    xx = np.linspace(float(x_arr.min()), float(x_arr.max()), 200)
    if getattr(fit, "has_intercept", True):
        Xn = np.column_stack([xx**k for k in range(fit.p)])
    else:
        Xn = np.column_stack([xx**k for k in range(1, fit.p + 1)])
    m, clo, chi = fit.predict(Xn, "confidence", conf)
    _, plo, phi = fit.predict(Xn, "prediction", conf)
    ax.fill_between(xx, plo, phi, color=plotting.COLORS["sky"], alpha=0.35, lw=0, label=f"{conf:.0%} prediction band")
    ax.fill_between(xx, clo, chi, color=BLUE, alpha=0.28, lw=0, label=f"{conf:.0%} confidence band")
    ax.plot(xx, m, color=BLUE, lw=1.7, label="Fitted model")
    ax.plot(x_arr, fit.y, "o", color=INK, ms=4.2, label="Observations")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def residual_plots(fit, fig=None):
    """Four-panel regression diagnostics: residuals vs fitted, normal Q-Q, scale-location, and leverage."""
    fig = fig if fig is not None else plt.figure(figsize=(7.6, 6.2), constrained_layout=True)
    axs = fig.subplots(2, 2)
    r = np.asarray(fit.standardized_residuals, dtype=float)
    ok_r = np.isfinite(r)

    axs[0, 0].plot(fit.fitted, fit.residuals, "o", color=BLUE, ms=4.2)
    axs[0, 0].axhline(0.0, color=INK, lw=0.9, ls="--")
    axs[0, 0].set(xlabel="Fitted value", ylabel="Residual")
    plotting.panel_label(axs[0, 0], "(a)", "Residuals vs fitted")

    r_fin = r[ok_r]
    if r_fin.size >= 2:
        (osm, osr), (s, b, _) = stats.probplot(r_fin)
        axs[0, 1].plot(osm, osr, "o", color=BLUE, ms=4.2)
        axs[0, 1].plot(osm, s * osm + b, color=RED, lw=1.3)
    elif r_fin.size == 1:
        axs[0, 1].plot([0.0], r_fin, "o", color=BLUE, ms=4.2)
    axs[0, 1].set(xlabel="Normal quantile", ylabel="Standardized residual")
    plotting.panel_label(axs[0, 1], "(b)", "Normal Q-Q")

    if np.any(ok_r):
        axs[1, 0].plot(fit.fitted[ok_r], np.sqrt(np.abs(r[ok_r])), "o", color=BLUE, ms=4.2)
    axs[1, 0].set(xlabel="Fitted value", ylabel=r"$\sqrt{|\mathrm{Std.\ residual}|}$")
    plotting.panel_label(axs[1, 0], "(c)", "Scale-location")

    cd = np.asarray(fit.cooks_distance, dtype=float)
    ok_d = ok_r & np.isfinite(cd)
    if np.any(ok_d):
        cd_ok = cd[ok_d]
        cd_max = max(float(np.max(cd_ok)), 1e-12)
        axs[1, 1].scatter(fit.leverage[ok_d], r[ok_d], s=22 + 360 * cd_ok / cd_max, color=BLUE, alpha=0.72)
    axs[1, 1].axhline(0.0, color=INK, lw=0.9, ls="--")
    axs[1, 1].set(xlabel="Leverage", ylabel="Standardized residual")
    plotting.panel_label(axs[1, 1], "(d)", "Leverage (area = Cook's D)")

    if not fig.get_constrained_layout():
        fig.tight_layout()
    return fig


def capability_plot(x, lsl: float, usl: float, ax=None, bins: int | str = "auto"):
    """Histogram with within/overall normal densities and horizontally offset specification-limit annotations."""
    from .spc import capability

    ax = _ax(ax)
    x_arr = np.asarray(x, dtype=float)
    cap = capability(x_arr, lsl, usl)
    ax.hist(x_arr, bins=bins, density=True, color=plotting.COLORS["sky"], alpha=0.65, edgecolor=BLUE, lw=0.8)
    lo, hi = min(float(lsl), float(x_arr.min())), max(float(usl), float(x_arr.max()))
    span = max(hi - lo, 1e-12)
    x_min, x_max = lo - 0.16 * span, hi + 0.42 * span
    xx = np.linspace(x_min, x_max, 320)
    y_overall = stats.norm.pdf(xx, cap.mean, cap.sigma_overall)
    y_within = stats.norm.pdf(xx, cap.mean, cap.sigma_within)
    ax.plot(xx, y_overall, color=INK, lw=1.6, label="Overall")
    ax.plot(xx, y_within, color=GREEN, lw=1.6, ls="--", label="Within")
    ymax = max(ax.get_ylim()[1], float(y_overall.max()), float(y_within.max())) * 1.16
    ax.set_ylim(0.0, ymax)
    ax.set_xlim(x_min, x_max)

    ax.axvline(lsl, color=RED, lw=1.5)
    ax.annotate(
        "LSL",
        xy=(lsl, ymax),
        xytext=(5, -6),
        textcoords="offset points",
        color=RED,
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=8.8,
    )
    ax.axvline(usl, color=RED, lw=1.5)
    ax.annotate(
        "USL",
        xy=(usl, ymax),
        xytext=(-5, -6),
        textcoords="offset points",
        color=RED,
        ha="right",
        va="top",
        fontweight="bold",
        fontsize=8.8,
    )

    ax.set_title(rf"$C_p = {cap.cp:.2f},\ C_{{pk}} = {cap.cpk:.2f},\ P_{{pk}} = {cap.ppk:.2f}$")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper right")
    return ax
