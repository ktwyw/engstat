"""Build the README gallery: publication figures (PNG) and teaching animations (GIF) in docs/images.

Run:  python showcase/make_gallery.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from scipy import stats  # noqa: E402

from engstat import datasets, describe, doe, spc, viz  # noqa: E402
from engstat import reliability as rel

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
viz.use_style("paper")
plt.rcParams.update({"font.size": 10, "figure.dpi": 100})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ static figures
rng = np.random.default_rng(1)
x = np.concatenate([rng.normal(0, 1, 40), rng.normal(0.9, 1, 30)])
fig, axs = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True)
viz.control_chart(spc.imr(x, target=0, sigma=1)[0], ax=axs[0], rules=False)
viz.control_chart(spc.ewma(x, target=0, sigma=1), ax=axs[1])
for a in axs:
    a.axvspan(40.5, 70.5, color="gray", alpha=0.12)
axs[0].set_xlabel("")
save(fig, "control_charts.png")

eff = doe.effects(doe.full_factorial(4), datasets.load("filtration")["rate"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
viz.half_normal_plot(eff, ax=a1)
viz.effects_pareto(eff, ax=a2)
save(fig, "doe_effects.png")

h = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
f = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], bool)
fig, ax = plt.subplots(figsize=(5, 3.8))
viz.weibull_plot(h, f, ax=ax)
ax.set_xlabel("hours")
save(fig, "weibull.png")

xx = np.linspace(0, 10, 25)
from engstat import regression as rg  # noqa: E402

fit = rg.polynomial(xx, 1 + 0.6 * xx - 0.03 * xx**2 + rng.normal(0, 0.3, 25), 2)
fig, ax = plt.subplots(figsize=(5, 3.8))
viz.regression_plot(fit, xx, ax=ax)
save(fig, "regression_bands.png")

cap_x = rng.normal(12.008, 0.0105, 150)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
viz.capability_plot(cap_x, 11.95, 12.05, ax=ax)
save(fig, "capability.png")

# ------------------------------------------------------------------ animations
def gif(anim, name, fps=8):
    anim.save(OUT / name, writer=PillowWriter(fps=fps), dpi=70)
    plt.close(anim._fig)
    print("wrote", name, f"({(OUT / name).stat().st_size / 1e6:.2f} MB)")


# 1. central limit theorem
fig, ax = plt.subplots(figsize=(6, 3.6))
ns = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]


def clt(i):
    ax.clear()
    n = ns[i]
    m = rng.exponential(1, (20000, n)).mean(1)
    ax.hist(m, bins=np.linspace(0, 4, 80), density=True, color=viz.BLUE, alpha=0.7)
    g = np.linspace(0.01, 4, 300)
    ax.plot(g, stats.norm.pdf(g, 1, 1 / np.sqrt(n)), color=viz.RED, lw=2)
    ax.set(xlim=(0, 4), ylim=(0, 2.4), xlabel="average of n exponential values",
           title=f"Central limit theorem: n = {n}")


gif(FuncAnimation(fig, clt, frames=len(ns)), "clt.gif", fps=2)

# 2. confidence-interval coverage
fig, ax = plt.subplots(figsize=(6, 4))
cis = [describe.mean_ci(rng.normal(50, 4, 8)) for _ in range(60)]


def cover(i):
    ax.clear()
    hits = 0
    for j, (lo, hi) in enumerate(cis[: i + 1]):
        ok = lo <= 50 <= hi
        hits += ok
        ax.plot([lo, hi], [j, j], color=viz.BLUE if ok else viz.RED, lw=1.5)
    ax.axvline(50, color="k")
    ax.set(xlim=(40, 60), ylim=(-1, 61), xlabel="value", ylabel="experiment",
           title=f"95 % confidence intervals: {hits}/{i + 1} contain the true mean")


gif(FuncAnimation(fig, cover, frames=len(cis)), "ci_coverage.gif", fps=8)

# 3. EWMA catching a small shift
data = np.concatenate([rng.normal(0, 1, 40), rng.normal(0.8, 1, 40)])
ew = spc.ewma(data, target=0, sigma=1)
fig, ax = plt.subplots(figsize=(7, 3.4))


def ewma_frame(i):
    ax.clear()
    k = i + 1
    t = np.arange(1, k + 1)
    ax.plot(t, data[:k], ".", color="gray", alpha=0.6, label="observations")
    ax.plot(t, ew.points[:k], "-", color=viz.BLUE, lw=2, label="EWMA")
    ax.plot(t, ew.ucl[:k], "--", color=viz.RED, lw=1)
    ax.plot(t, ew.lcl[:k], "--", color=viz.RED, lw=1)
    sig = [j for j in ew.out_of_control if j < k]
    if sig:
        ax.plot(sig[0] + 1, ew.points[sig[0]], "o", ms=12, mfc="none", mec=viz.RED, mew=2, label="signal")
    ax.axvline(40.5, color="k", lw=0.8, ls=":")
    ax.set(xlim=(0, 81), ylim=(-3, 3.5), xlabel="sample", title="EWMA chart: +0.8 sigma shift after sample 40")
    ax.legend(loc="upper left", fontsize="small")


gif(FuncAnimation(fig, ewma_frame, frames=range(0, 80, 2)), "ewma.gif", fps=8)

# 4. Weibull shapes
fig, ax = plt.subplots(figsize=(6, 3.6))
betas = np.r_[np.linspace(0.5, 4, 22), np.linspace(4, 0.5, 22)]
tt = np.linspace(0.01, 2.5, 300)


def wb(i):
    ax.clear()
    w = rel.WeibullFit(betas[i], 1.0, "")
    ax.plot(tt, w.hazard(tt), color=viz.RED, lw=2, label="hazard rate")
    ax.plot(tt, stats.weibull_min.pdf(tt, betas[i]), color=viz.BLUE, lw=2, label="pdf")
    mode = "infant mortality" if betas[i] < 0.95 else "random" if betas[i] < 1.05 else "wear-out"
    ax.set(ylim=(0, 4), xlabel="t / eta", title=f"Weibull beta = {betas[i]:.2f}: {mode}")
    ax.legend()


gif(FuncAnimation(fig, wb, frames=len(betas)), "weibull_shapes.gif", fps=8)
