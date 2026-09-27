"""Plotting helpers (requires matplotlib: ``pip install engstat[viz]``).

Every function takes an optional ``ax`` and returns it, so plots compose into your own figures.
Colours follow the colour-blind-safe Okabe-Ito palette.
"""

from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover
    raise ImportError("engstat.viz needs matplotlib: pip install 'engstat[viz]'") from exc

from scipy import stats

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
BLUE, RED, GREEN, ORANGE = OKABE_ITO[:4]


def use_style(kind: str = "paper") -> None:
    """Apply a clean style: 'paper' (journal figures, serif-free, small) or 'slides' (large text)."""
    base = {"axes.prop_cycle": plt.cycler(color=OKABE_ITO), "axes.spines.top": False,
            "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300,
            "savefig.bbox": "tight", "legend.frameon": False}
    size = {"paper": {"font.size": 9, "figure.figsize": (3.5, 2.6), "lines.linewidth": 1.4},
            "slides": {"font.size": 15, "figure.figsize": (8, 5), "lines.linewidth": 2.4}}[kind]
    plt.rcParams.update({**base, **size})


def _ax(ax):
    return ax if ax is not None else plt.subplots()[1]


def control_chart(chart, ax=None, rules: bool = True):
    """Plot a :class:`engstat.spc.ControlChart`, marking out-of-control points and rule violations."""
    ax = _ax(ax)
    i = np.arange(1, chart.points.size + 1)
    ax.plot(i, chart.points, "o-", color=BLUE, ms=4, lw=1, label=chart.name.split(" chart")[0])
    ax.step(i, chart.center, where="mid", color="k", lw=1)
    ax.step(i, chart.ucl, where="mid", color=RED, ls="--", lw=1)
    ax.step(i, chart.lcl, where="mid", color=RED, ls="--", lw=1)
    if "lower" in chart.extra:  # CUSUM: show C- as negative values
        ax.plot(i, -chart.extra["lower"], "s-", color=GREEN, ms=3, lw=1, label="C-")
    flagged = set(chart.out_of_control.tolist())
    if rules and "lower" not in chart.extra and chart.name.startswith(("X-bar", "Individuals")):
        flagged |= {k for k, _ in chart.rule_violations()}
    if flagged:
        f = np.array(sorted(flagged))
        ax.plot(f + 1, chart.points[f], "o", ms=9, mfc="none", mec=RED, mew=1.8, label="signal")
    ax.set_xlabel("sample")
    ax.set_ylabel(chart.name.replace(" chart", ""))
    ax.set_title(f"{chart.name}  (CL {np.mean(chart.center):.6g}, UCL {np.mean(chart.ucl):.6g})", fontsize="medium")
    return ax


def probability_plot(x, dist: str = "norm", ax=None):
    """Probability plot with fitted line; straight points mean the distribution fits."""
    from .distributions import probability_plot_data

    ax = _ax(ax)
    osm, osr, (slope, intercept, r) = probability_plot_data(x, dist)
    ax.plot(osm, osr, "o", color=BLUE, ms=4)
    ax.plot(osm, slope * osm + intercept, color=RED, lw=1.2, label=f"r = {r:.4f}")
    ax.set_xlabel(f"theoretical quantiles ({dist})")
    ax.set_ylabel("ordered data")
    ax.legend()
    return ax


def weibull_plot(times, failed=None, fit=None, ax=None):
    """Weibull probability paper: ln(t) vs ln(-ln(1 - F)) with median ranks and fitted line."""
    from matplotlib.ticker import FuncFormatter

    from .reliability import adjusted_ranks, weibull_fit

    ax = _ax(ax)
    t = np.asarray(times, dtype=float)
    f = np.ones(t.size, bool) if failed is None else np.asarray(failed, bool)
    tf, F = adjusted_ranks(t, f)
    label = "failures (adjusted median ranks)" if (~f).any() else "failures (median ranks)"
    ax.semilogx(tf, np.log(-np.log(1 - F)), "o", color=BLUE, ms=5, label=label)
    fit = fit or weibull_fit(t, f)
    tt = np.geomspace(tf.min() / 2, tf.max() * 2, 100)
    ax.semilogx(tt, np.log(-np.log(fit.reliability(tt))), color=RED,
                label=f"beta = {fit.beta:.2f}, eta = {fit.eta:.4g}")
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.632, 0.8, 0.9, 0.99])
    ax.set_yticks(np.log(-np.log(1 - ticks)))
    ax.set_yticklabels([f"{100 * p:g}" for p in ticks])
    ax.set_ylim(np.log(-np.log(1 - 0.005)), np.log(-np.log(1 - 0.995)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
    ax.set_xlabel("time")
    ax.set_ylabel("unreliability (%)")
    ax.legend(fontsize="small")
    return ax


def effects_pareto(effects_result, ax=None, top: int | None = None):
    """Pareto chart of absolute effects with Lenth's ME and SME lines."""
    ax = _ax(ax)
    items = sorted(effects_result.effects.items(), key=lambda kv: abs(kv[1]))
    if top:
        items = items[-top:]
    names = [k for k, _ in items]
    vals = np.array([abs(v) for _, v in items])
    colors = [RED if v > effects_result.me else BLUE for v in vals]
    ax.barh(names, vals, color=colors)
    ax.axvline(effects_result.me, color="k", ls="--", lw=1, label=f"ME = {effects_result.me:.3g}")
    ax.axvline(effects_result.sme, color="k", ls=":", lw=1, label=f"SME = {effects_result.sme:.3g}")
    ax.set_xlabel("|effect|")
    ax.legend(fontsize="small")
    return ax


def half_normal_plot(effects_result, ax=None, label_top: int = 5):
    """Half-normal plot of effects: active effects fall off the line through the small ones."""
    ax = _ax(ax)
    items = sorted(effects_result.effects.items(), key=lambda kv: abs(kv[1]))
    vals = np.array([abs(v) for _, v in items])
    m = vals.size
    q = stats.halfnorm.ppf((np.arange(1, m + 1) - 0.5) / m)
    ax.plot(q, vals, "o", color=BLUE)
    small = vals <= effects_result.me  # inactive effects define the noise line (through the origin)
    slope = np.sum(q[small] * vals[small]) / np.sum(q[small] ** 2) if small.any() else effects_result.pse
    ax.plot([0, q.max()], [0, slope * q.max()], color="k", lw=1, ls="--", label="line through inactive effects")
    for (name, _), qi, vi in list(zip(items, q, vals))[-label_top:]:
        ax.annotate(name, (qi, vi), textcoords="offset points", xytext=(5, 0), fontsize="small")
    ax.set_xlabel("half-normal quantile")
    ax.set_ylabel("|effect|")
    ax.legend(fontsize="small")
    return ax


def regression_plot(fit, x, ax=None, conf: float = 0.95, xlabel: str = "x", ylabel: str = "y"):
    """Data, fitted line, confidence band (mean) and prediction band (new observation) for a
    straight-line or polynomial fit from :mod:`engstat.regression`."""
    ax = _ax(ax)
    x = np.asarray(x, dtype=float)
    xx = np.linspace(x.min(), x.max(), 200)
    deg = fit.p - 1
    Xn = np.column_stack([xx**k for k in range(deg + 1)])
    m, clo, chi = fit.predict(Xn, "confidence", conf)
    _, plo, phi = fit.predict(Xn, "prediction", conf)
    ax.fill_between(xx, plo, phi, color=BLUE, alpha=0.12, lw=0, label=f"{conf:.0%} prediction band")
    ax.fill_between(xx, clo, chi, color=BLUE, alpha=0.3, lw=0, label=f"{conf:.0%} confidence band")
    ax.plot(xx, m, color=BLUE, lw=1.5, label="fit")
    ax.plot(x, fit.y, "o", color="k", ms=4, label="data")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize="small")
    return ax


def residual_plots(fit, fig=None):
    """Four-panel residual diagnostics: vs fitted, normal Q-Q, scale-location, leverage/Cook's."""
    fig = fig or plt.figure(figsize=(8, 6))
    axs = fig.subplots(2, 2)
    r = fit.standardized_residuals
    axs[0, 0].plot(fit.fitted, fit.residuals, "o", color=BLUE, ms=4)
    axs[0, 0].axhline(0, color="k", lw=0.8)
    axs[0, 0].set(xlabel="fitted value", ylabel="residual", title="Residuals vs fitted")
    (osm, osr), (s, b, _) = stats.probplot(r)
    axs[0, 1].plot(osm, osr, "o", color=BLUE, ms=4)
    axs[0, 1].plot(osm, s * osm + b, color=RED, lw=1)
    axs[0, 1].set(xlabel="normal quantile", ylabel="std. residual", title="Normal Q-Q")
    axs[1, 0].plot(fit.fitted, np.sqrt(np.abs(r)), "o", color=BLUE, ms=4)
    axs[1, 0].set(xlabel="fitted value", ylabel="sqrt|std. residual|", title="Scale-location")
    cd = fit.cooks_distance
    axs[1, 1].scatter(fit.leverage, r, s=20 + 400 * cd / max(cd.max(), 1e-12), color=BLUE, alpha=0.7)
    axs[1, 1].axhline(0, color="k", lw=0.8)
    axs[1, 1].set(xlabel="leverage", ylabel="std. residual", title="Leverage (size = Cook's D)")
    fig.tight_layout()
    return fig


def capability_plot(x, lsl: float, usl: float, ax=None, bins: int | str = "auto"):
    """Histogram with fitted normal curve and specification limits, annotated with Cp/Cpk."""
    from .spc import capability

    ax = _ax(ax)
    x = np.asarray(x, dtype=float)
    cap = capability(x, lsl, usl)
    ax.hist(x, bins=bins, density=True, color=BLUE, alpha=0.5, edgecolor="white")
    lo, hi = min(lsl, x.min()), max(usl, x.max())
    pad = 0.15 * (hi - lo)
    xx = np.linspace(lo - pad, hi + pad, 300)
    ax.plot(xx, stats.norm.pdf(xx, cap.mean, cap.sigma_overall), color="k", lw=1.2, label="overall")
    ax.plot(xx, stats.norm.pdf(xx, cap.mean, cap.sigma_within), color=GREEN, lw=1.2, ls="--", label="within")
    for v, nm in ((lsl, "LSL"), (usl, "USL")):
        ax.axvline(v, color=RED, lw=1.5)
        ax.annotate(nm, (v, ax.get_ylim()[1] * 0.95), color=RED, ha="center", fontsize="small")
    ax.set_title(f"Cp = {cap.cp:.2f}, Cpk = {cap.cpk:.2f}, Ppk = {cap.ppk:.2f}", fontsize="medium")
    ax.set_xlabel("measurement")
    ax.legend(fontsize="small")
    return ax
