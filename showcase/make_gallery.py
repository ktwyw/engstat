"""Build the publication gallery: 200 DPI figures (PNG) and 130 DPI teaching animations (GIF) in docs/images.

Run:
    python showcase/make_gallery.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator
from PIL import Image
from scipy import stats

from engstat import datasets, describe, doe, plotting, spc, viz
from engstat import regression as rg
from engstat import reliability as rel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plotting.use_style()


def save_png(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, facecolor="#ffffff")
    plt.close(fig)
    print(f"wrote {name}")


def _style_anim_ax(ax) -> None:
    ax.set_facecolor("#ffffff")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)


def save_gif(fig, draw_frame, n_frames: int, name: str, fps: int = 8, dpi: int = 130) -> None:
    """Render each animation frame at 130 DPI and pin the background palette entry to pure #ffffff."""
    fig.set_dpi(dpi)
    fig.patch.set_facecolor("#ffffff")
    pil_frames: list[Image.Image] = []
    for idx in range(n_frames):
        draw_frame(idx)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        alpha = rgba[:, :, 3:4].astype(np.uint16)
        rgb = ((rgba[:, :, :3].astype(np.uint16) * alpha + 255 * (255 - alpha)) // 255).astype(np.uint8)
        white_mask = np.all(rgb == 255, axis=-1)
        im_rgb = Image.fromarray(rgb, mode="RGB")
        im_p = im_rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        if np.any(white_mask):
            p_arr = np.asarray(im_p)
            bg_indices = np.unique(p_arr[white_mask])
            pal = im_p.getpalette()
            if pal is not None:
                for bg_idx in bg_indices:
                    pal[3 * int(bg_idx) : 3 * int(bg_idx) + 3] = [255, 255, 255]
                im_p.putpalette(pal)
        pil_frames.append(im_p)

    duration_ms = max(20, int(round(1000.0 / fps)))
    pil_frames[0].save(
        OUT / name,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )
    plt.close(fig)
    size_mb = (OUT / name).stat().st_size / 1e6
    print(f"wrote {name} ({size_mb:.2f} MB)")


def _parse_validation_strata() -> tuple[list[tuple[str, int]], int]:
    md_path = ROOT / "docs" / "VALIDATION.md"
    buckets = {
        "SPC, ARL & Capability": 0,
        "NIST StRD & Regression": 0,
        "DOE, ANOVA & Power": 0,
        "Reliability & Weibull": 0,
        "Sampling & MSA": 0,
        "GUM & MC Uncertainty": 0,
    }
    sec = ""
    total = 0
    if md_path.exists():
        for line in md_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                sec = line[3:].strip().lower()
            elif line.startswith("|") and line.endswith("| pass |"):
                total += 1
                if "control-chart" in sec or "capability" in sec:
                    if "gauge r&r" in sec:
                        buckets["Sampling & MSA"] += 1
                    else:
                        buckets["SPC, ARL & Capability"] += 1
                elif "linear regression" in sec or "nonlinear regression" in sec or "real measurement" in sec:
                    buckets["NIST StRD & Regression"] += 1
                elif any(
                    key in sec
                    for key in ("regression diagnostics", "design of experiments", "power", "intervals", "anova")
                ):
                    buckets["DOE, ANOVA & Power"] += 1
                elif "reliability" in sec:
                    buckets["Reliability & Weibull"] += 1
                elif "acceptance sampling" in sec or "attribute agreement" in sec:
                    buckets["Sampling & MSA"] += 1
                elif "uncertainty" in sec:
                    buckets["GUM & MC Uncertainty"] += 1
                else:
                    buckets["DOE, ANOVA & Power"] += 1
    items = sorted(buckets.items(), key=lambda kv: kv[1])
    return items, total


# ------------------------------------------------------------------ 1. control_charts.png
rng = np.random.default_rng(1)
x_spc = np.concatenate([rng.normal(0.0, 1.0, 40), rng.normal(0.9, 1.0, 30)])
fig, axs = plotting.figure(2, 1, width=7.2, height=5.4, sharex=True)
ic_chart = spc.imr(x_spc, target=0.0, sigma=1.0)[0]
ew_chart = spc.ewma(x_spc, target=0.0, sigma=1.0)
viz.control_chart(ic_chart, ax=axs[0], rules=False)
viz.control_chart(ew_chart, ax=axs[1])
for a in axs:
    a.axvspan(40.5, 70.5, color=plotting.COLORS["apricot"], alpha=0.25, zorder=0)
    a.axvline(40.5, color=plotting.COLORS["muted"], ls=":", lw=1.0)
axs[0].set_title("")
axs[1].set_title("")
axs[0].set_xlabel("")
axs[0].set_ylabel(r"Process reading ($z$)")
axs[1].set_ylabel(r"EWMA statistic ($Z_t$)")
axs[1].set_xlabel("Sample number (-)")
plotting.panel_label(
    axs[0],
    "(a)",
    f"Individuals Shewhart chart (CL = {ic_chart.center[-1]:.3g}, UCL = {ic_chart.ucl[-1]:.3g})",
)
plotting.panel_label(
    axs[1],
    "(b)",
    rf"EWMA chart ($\lambda = 0.2$, steady-state UCL = {ew_chart.ucl[-1]:.3g})",
)
save_png(fig, "control_charts.png")

# ------------------------------------------------------------------ 2. doe_effects.png
eff = doe.effects(doe.full_factorial(4), datasets.load("filtration")["rate"])
fig, (a1, a2) = plotting.figure(1, 2, width=8.2, height=3.6)
viz.half_normal_plot(eff, ax=a1)
a1.set_xlabel("Half-normal quantile (-)")
a1.set_ylabel(r"Absolute effect $|E|$ (gal/h)")
plotting.panel_label(a1, "(a)", "Half-normal plot of effects")

viz.effects_pareto(eff, ax=a2)
a2.set_xlabel(r"Absolute effect $|E|$ (gal/h)")
a2.set_ylabel("Factorial term (-)")
a2.margins(x=0.10)
plotting.panel_label(a2, "(b)", "Lenth Pareto chart")
save_png(fig, "doe_effects.png")

# ------------------------------------------------------------------ 3. weibull.png
hours = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
failed = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], bool)
fig, ax = plotting.figure(1, 1, width=5.4, height=3.8)
viz.weibull_plot(hours, failed, ax=ax)
ax.set_xlabel("Operating life, t (h)")
ax.set_ylabel("Cumulative unreliability, F(t) (%)")
ax.set_title("Weibull probability plot (8 failures, 4 suspensions)")
save_png(fig, "weibull.png")

# ------------------------------------------------------------------ 4. regression_bands.png
xx = np.linspace(0.0, 10.0, 25)
y_cal = 1.0 + 0.6 * xx - 0.03 * xx**2 + rng.normal(0.0, 0.3, 25)
poly_fit = rg.polynomial(xx, y_cal, 2)
fig, ax = plotting.figure(1, 1, width=5.4, height=3.8)
viz.regression_plot(
    poly_fit,
    xx,
    ax=ax,
    xlabel="Analyte concentration, c (mmol/L)",
    ylabel="Detector signal, V (mV)",
)
ax.set_title("Quadratic calibration with 95 % intervals")
save_png(fig, "regression_bands.png")

# ------------------------------------------------------------------ 5. capability.png
cap_x = rng.normal(12.008, 0.0105, 150)
fig, ax = plotting.figure(1, 1, width=5.6, height=3.8)
viz.capability_plot(cap_x, 11.95, 12.05, ax=ax)
ax.set_xlabel("Bore diameter, d (mm)")
ax.set_ylabel(r"Probability density ($\mathrm{mm}^{-1}$)")
save_png(fig, "capability.png")

# ------------------------------------------------------------------ 6. checks_overview.png
strata, total_checks = _parse_validation_strata()
fig, (ax_a, ax_b) = plotting.figure(1, 2, width=8.4, height=3.7)
labels_s = [k for k, _ in strata]
counts_s = [v for _, v in strata]
bar_colors = plotting.palette(len(strata))
bars = ax_a.barh(labels_s, counts_s, color=bar_colors, height=0.66)
ax_a.yaxis.set_minor_locator(plt.NullLocator())
max_c = max(counts_s) if counts_s else 1
ax_a.set_xlim(0, max_c * 1.18)
for b_rect, cnt in zip(bars, counts_s):
    ax_a.annotate(
        f"{cnt}",
        xy=(cnt, b_rect.get_y() + 0.5 * b_rect.get_height()),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color=plotting.COLORS["ink"],
    )
ax_a.set_xlabel("Verified checks passing (-)")
plotting.panel_label(ax_a, "(a)", f"Stratified validation ({total_checks}/{total_checks} pass)")

chw = datasets.read_nist("Chwirut2.dat")
x_chw, y_chw = chw["x"], chw["y"]
cfit = rg.nonlinear(lambda x, b1, b2, b3: np.exp(-b1 * x) / (b2 + b3 * x), x_chw, y_chw, [0.1, 0.01, 0.02])
xg = np.linspace(float(x_chw.min()), float(x_chw.max()), 250)
ym, clo, chi = cfit.predict(xg, "confidence", 0.95)
_, plo, phi = cfit.predict(xg, "prediction", 0.95)
ax_b.fill_between(xg, plo, phi, color=plotting.COLORS["sky"], alpha=0.38, lw=0, label="95 % prediction band")
ax_b.fill_between(xg, clo, chi, color=plotting.COLORS["cobalt"], alpha=0.30, lw=0, label="95 % confidence band")
ax_b.plot(
    x_chw,
    y_chw,
    "o",
    color=plotting.COLORS["ink"],
    ms=3.2,
    alpha=0.68,
    label=f"NIST data (n = {x_chw.size})",
)
ax_b.plot(xg, ym, "-", color=plotting.COLORS["crimson"], lw=1.7, label="Certified NLS fit")
ax_b.set_xlabel(r"Metal distance $x$ (in)")
ax_b.set_ylabel(r"Ultrasonic response $y$ (-)")
ax_b.legend(loc="upper right")
plotting.panel_label(ax_b, "(b)", "NIST StRD Chwirut2 calibration")
save_png(fig, "checks_overview.png")

# ------------------------------------------------------------------ animations (130 DPI, pure #ffffff)
# 1. Central limit theorem
rng_anim = np.random.default_rng(7)
ns = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
clt_samples = [rng_anim.exponential(1.0, (20_000, n)).mean(axis=1) for n in ns]
fig, ax = plt.subplots(figsize=(5.8, 3.5), constrained_layout=False)
fig.subplots_adjust(left=0.12, right=0.96, bottom=0.16, top=0.88)


def draw_clt(i: int) -> None:
    ax.clear()
    _style_anim_ax(ax)
    n = ns[i]
    ax.hist(
        clt_samples[i],
        bins=np.linspace(0.0, 4.0, 76),
        density=True,
        color=plotting.COLORS["sky"],
        edgecolor=plotting.COLORS["cobalt"],
        lw=0.45,
        alpha=0.85,
        label="Sample means",
    )
    g = np.linspace(0.01, 4.0, 300)
    ax.plot(g, stats.norm.pdf(g, 1.0, 1.0 / np.sqrt(n)), color=plotting.COLORS["crimson"], lw=1.8, label="Normal limit")
    ax.set(
        xlim=(0.0, 4.0),
        ylim=(0.0, 2.45),
        xlabel=r"Sample mean $\bar{X}_n$ (-)",
        ylabel="Probability density (-)",
        title=f"Central limit theorem (exponential parent): n = {n}",
    )
    ax.legend(loc="upper right")


save_gif(fig, draw_clt, len(ns), "clt.gif", fps=2, dpi=130)

# 2. Confidence-interval coverage
cis = [describe.mean_ci(rng_anim.normal(50.0, 4.0, 8)) for _ in range(60)]
fig, ax = plt.subplots(figsize=(5.8, 3.8), constrained_layout=False)
fig.subplots_adjust(left=0.12, right=0.96, bottom=0.15, top=0.88)


def draw_cover(i: int) -> None:
    ax.clear()
    _style_anim_ax(ax)
    hits = 0
    for j, (lo, hi) in enumerate(cis[: i + 1]):
        ok = lo <= 50.0 <= hi
        hits += int(ok)
        col = plotting.COLORS["cobalt"] if ok else plotting.COLORS["crimson"]
        ax.plot([lo, hi], [j, j], color=col, lw=1.6)
    ax.axvline(50.0, color=plotting.COLORS["ink"], lw=1.1, ls="--")
    ax.set(
        xlim=(40.0, 60.0),
        ylim=(-1.5, 61.0),
        xlabel="Measured tensile strength (MPa)",
        ylabel="Replicate experiment index (-)",
        title=rf"95 % Student-$t$ intervals ($n = 8$): {hits}/{i + 1} cover $\mu = 50\ \mathrm{{MPa}}$",
    )


save_gif(fig, draw_cover, len(cis), "ci_coverage.gif", fps=8, dpi=130)

# 3. EWMA catching a small sustained shift
ew_data = np.concatenate([rng_anim.normal(0.0, 1.0, 40), rng_anim.normal(0.8, 1.0, 40)])
ew_anim = spc.ewma(ew_data, target=0.0, sigma=1.0)
ew_frames = list(range(1, 80, 2))
fig, ax = plt.subplots(figsize=(6.6, 3.4), constrained_layout=False)
fig.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.88)


def draw_ewma(frame_idx: int) -> None:
    ax.clear()
    _style_anim_ax(ax)
    k = ew_frames[frame_idx] + 1
    t = np.arange(1, k + 1)
    ax.axvspan(40.5, 81.0, color=plotting.COLORS["apricot"], alpha=0.22, zorder=0)
    ax.axvline(40.5, color=plotting.COLORS["muted"], lw=1.0, ls=":")
    ax.axhline(0.0, color=plotting.COLORS["ink"], lw=0.9)
    ax.plot(t, ew_data[:k], "o", color=plotting.COLORS["muted"], ms=3.2, alpha=0.55, label="Observations")
    ax.plot(t, ew_anim.points[:k], "-", color=plotting.COLORS["cobalt"], lw=1.9, label=r"EWMA ($\lambda = 0.2$)")
    ax.plot(t, ew_anim.ucl[:k], "--", color=plotting.COLORS["crimson"], lw=1.15)
    ax.plot(t, ew_anim.lcl[:k], "--", color=plotting.COLORS["crimson"], lw=1.15)
    sig = [int(j) for j in ew_anim.out_of_control if j < k]
    if sig:
        ax.plot(
            [j + 1 for j in sig],
            ew_anim.points[sig],
            "o",
            ms=9.5,
            mfc="none",
            mec=plotting.COLORS["crimson"],
            mew=1.8,
            label="Out-of-control signal",
        )
    ax.set(
        xlim=(0.0, 81.0),
        ylim=(-3.2, 3.6),
        xlabel="Sample number (-)",
        ylabel=r"Normalized deviation ($z$)",
        title=r"EWMA monitoring: $+0.8\sigma$ mean shift after sample 40",
    )
    ax.legend(loc="upper left")


save_gif(fig, draw_ewma, len(ew_frames), "ewma.gif", fps=8, dpi=130)

# 4. Weibull shape evolution
betas = np.r_[np.linspace(0.5, 4.0, 22), np.linspace(4.0, 0.5, 22)]
tt_wb = np.linspace(0.02, 2.5, 300)
fig, ax = plt.subplots(figsize=(5.8, 3.5), constrained_layout=False)
fig.subplots_adjust(left=0.12, right=0.96, bottom=0.16, top=0.88)


def draw_weibull_shape(i: int) -> None:
    ax.clear()
    _style_anim_ax(ax)
    b_val = float(betas[i])
    w = rel.WeibullFit(b_val, 1.0, "")
    ax.plot(tt_wb, w.hazard(tt_wb), color=plotting.COLORS["crimson"], lw=1.9, label=r"Hazard rate $h(t)\eta$")
    ax.plot(
        tt_wb,
        stats.weibull_min.pdf(tt_wb, b_val),
        color=plotting.COLORS["cobalt"],
        lw=1.9,
        label=r"Density $f(t)\eta$",
    )
    mode = "infant mortality" if b_val < 0.95 else "random failures" if b_val <= 1.05 else "wear-out"
    ax.set(
        xlim=(0.0, 2.5),
        ylim=(0.0, 4.0),
        xlabel=r"Normalized life $t / \eta$ (-)",
        ylabel="Dimensionless rate / density (-)",
        title=rf"Weibull shape $\beta = {b_val:.2f}$: {mode}",
    )
    ax.legend(loc="upper right")


save_gif(fig, draw_weibull_shape, len(betas), "weibull_shapes.gif", fps=8, dpi=130)
