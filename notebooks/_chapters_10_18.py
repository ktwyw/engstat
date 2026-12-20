"""Chapter cell definitions for engstat (Chapters 10 through 18)."""

from __future__ import annotations

from _exercises import EXERCISES
from _helpers import code, md

CHAPTERS_10_18: dict[str, list] = {}

# ========================================================================================
# 10_design_of_experiments
CHAPTERS_10_18['10_design_of_experiments'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/10_design_of_experiments.ipynb)

# 10 · Designing Experiments: Factorials and Response Surfaces

**Prerequisites:** Chapters 07 (Linear Regression) and 09 (Analysis of Variance)  ·  **Estimated Study Time:** 75–90 minutes

Suppose you are tuning a chemical reactor or an injection-moulding machine with four adjustable knobs — temperature, pressure, additive concentration, and stirring speed — to get the highest possible production rate. A natural shop-floor habit is to turn one knob at a time while holding the other three frozen at baseline values, pick the best setting for knob one, and then move on to knob two.

Turning one knob at a time breaks down whenever two settings *interact*. If higher temperature boosts filtration rate only when stirring speed is also high, scanning temperature while stirring speed is stuck at its low setting misses the diagonal ridge where both knobs work together. Just as important, one-knob-at-a-time runs use test budget inefficiently because each run informs only a single comparison. By testing all corners of an experimental box (a *two-level factorial design*), every single run sits on either the low face or the high face of *every* factor simultaneously: all 16 runs help measure temperature, all 16 help measure pressure, and all 16 reveal whether pairs of knobs reinforce or cancel each other. When seven or more candidate settings need quick screening, testing a balanced fraction of the corners separates active knobs from background noise, and adding star and center points around a promising region maps curved peaks and ridges in physical units.

### Learning Objectives
- **Conceptual & Statistical:** Explain why testing all corners of a box outperforms turning one knob at a time when factors interact, trace how fractional corner designs trade high-order interactions for run-count savings, and interpret curved response surfaces around an operating peak or saddle.
- **Algorithmic:** Build two-level main-effect and interaction columns, compute Lenth's two-step median noise ruler for single-run corner experiments, and locate the peak of a quadratic surface via matrix linear algebra in NumPy and SciPy.
- **Verification:** Confirm manual effect estimates and Lenth cutoffs against `doe.effects` on Montgomery's $2^4$ filtration experiment, check aliasing and fold-over de-aliasing through $\mathbf{X}^{\mathsf{T}}\mathbf{X}$, and verify optimal reactor settings against `doe.response_surface`."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from engstat import datasets, doe, regression as rg, viz

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Coded Factor Coordinates and Balanced Corner Comparisons\n'
            '\n'
            'Process variables carry different physical units and ranges — degrees Celsius, bar, or revolutions per minute. To put every knob on an equal footing, we rescale each physical variable $\\xi_j \\in [\\xi_{j,\\min}, \\xi_{j,\\max}]$ onto dimensionless *coded coordinates* $x_j \\in [-1, +1]$. In the formula below, the numerator $\\xi_j - \\xi_{j,0}$ measures how far a setting sits from the midpoint $\\xi_{j,0} = \\frac{1}{2}(\\xi_{j,\\min} + \\xi_{j,\\max})$ of the tested window, and the denominator $\\Delta \\xi_j = \\frac{1}{2}(\\xi_{j,\\max} - \\xi_{j,\\min})$ divides by the half-span so the low setting maps to ${-1}$ and the high setting maps to $+1$:\n'
            '\n'
            '$$\n'
            'x_j = \\frac{\\xi_j - \\xi_{j,0}}{\\Delta \\xi_j}, \\qquad j = 1, \\dots, k.\n'
            '$$\n'
            '\n'
            'In a full $2^k$ factorial design with $N = 2^k$ corner runs, every main effect and multi-factor interaction is represented by a sign column $\\mathbf{c}\\mathstrut_J$ of ${-1}$ and $+1$ entries, where interaction columns are formed by multiplying their parent factor columns element by element. Because every pair of distinct columns contains an equal number of matching and opposite signs, the columns are mutually perpendicular, satisfying $\\mathbf{c}\\mathstrut_I^{\\mathsf{T}}\\mathbf{c}\\mathstrut_J = 0$ for $I \\ne J$ and $\\mathbf{c}\\mathstrut_J^{\\mathsf{T}}\\mathbf{c}\\mathstrut_J = N$.\n'
            '\n'
            'The *factorial effect* $E_J$ is the average response at the high level $x_J = +1$ minus the average response at the low level $x_J = -1$. In the equation below, the dot product $\\mathbf{c}\\mathstrut_J^{\\mathsf{T}}\\mathbf{y}$ adds the $N/2$ high-side runs and subtracts the $N/2$ low-side runs; multiplying by $2$ and dividing by total run count $N$ averages all $N/2$ high runs against all $N/2$ low runs. Because $x_J$ steps across $2$ coded units from ${-1}$ to $+1$, the least-squares regression slope $\\hat \\beta_J$ per single coded unit is half of $E_J$, and pooling all $N$ runs shrinks the effect variance in proportion to $1/N$:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'E_J &= \\bar{y}_{J,+} - \\bar{y}_{J,-} = \\frac{2}{N}\\,\\mathbf{c}_J^{\\mathsf{T}}\\mathbf{y}, \\\\\n'
            '\\hat{\\beta}_J &= \\frac{1}{2}\\,E_J, \\qquad \\mathrm{Var}(E_J) = \\frac{4\\sigma^2}{N}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            "### Judging Active Effects Without Replicates: Lenth's Noise Ruler\n"
            '\n'
            'Running all $N = 2^k$ corners once estimates $m = 2^k - 1$ main effects and interactions, leaving zero leftover degrees of freedom to estimate measurement scatter $\\sigma$ from repeat runs. Fortunately, in most engineering systems only a few knobs and two-way interactions drive the response (*effect sparsity*), while the remaining high-order contrasts behave like zero-mean Gaussian noise $\\mathcal{N}(0, \\tau^2)$.\n'
            '\n'
            'Lenth (1989) estimates that background noise $\\tau$ directly from the $m$ computed effects in two median steps so genuinely large effects do not inflate the noise ruler. For a zero-mean normal variable with standard deviation $\\tau$, the median absolute value equals $0.6745 \\tau \\approx \\tau / 1.5$, so multiplying the median of $\\lvert E_j \\rvert$ by $1.5$ gives a preliminary noise estimate $s_0$. A second step trims away any clearly active contrasts exceeding $2.5 s_0$ and recomputes $1.5$ times the median of the remaining quiet contrasts to form the *pseudo standard error* $\\mathrm{PSE}$:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            's_0 &= 1.5\\,\\mathrm{median}_{1 \\le j \\le m} \\lvert E_j \\rvert, \\\\\n'
            '\\mathrm{PSE} &= 1.5\\,\\mathrm{median}\\bigl\\{\\lvert E_j \\rvert :\n'
            '\\lvert E_j \\rvert < 2.5\\,s_0\\bigr\\}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'To decide whether an observed effect stands safely above random noise at significance level $\\alpha$, we multiply $\\mathrm{PSE}$ by a Student $t$ cutoff with $\\nu_L = m / 3$ approximate degrees of freedom. The *margin of error* $\\mathrm{ME}$ tests a single contrast on its own, whereas the *simultaneous margin of error* $\\mathrm{SME}$ shifts the tail quantile $\\gamma$ outward as the number of tested contrasts $m$ grows, keeping false alarms under control when scanning all $m$ effects at once:\n'
            '\n'
            '$$\n'
            '\\mathrm{ME} = t_{1 - \\alpha/2, \\nu_L}\\,\\mathrm{PSE}, \\qquad\n'
            '\\mathrm{SME} = t_{\\gamma, \\nu_L}\\,\\mathrm{PSE}, \\qquad\n'
            '\\gamma = \\frac{1 + (1 - \\alpha)^{1/m}}{2}.\n'
            '$$\n'
            '\n'
            '### Fractional Corner Screening and Curved Response Surfaces\n'
            '\n'
            'Testing seven candidate knobs at every corner would require $2^7 = 128$ runs. A $2^{k-p}$ *fractional factorial* cuts the run count by $2^p$ by assigning $p$ added factors to interaction columns of the first $k - p$ base factors. That shortcut ties certain effects together into identical sign columns (*aliasing*), summarized by defining relations $I = W_1 = \\dots$ whose shortest word length is the design *resolution*:\n'
            '- **Resolution III** designs separate main effects from one another, but tangle main effects with two-factor interactions.\n'
            '- **Resolution IV** designs keep every main effect clear of two-factor interactions, while tangling pairs of two-factor interactions with each other.\n'
            '- **Resolution V** designs estimate all main effects and all two-factor interactions cleanly.\n'
            '\n'
            'Once screening narrows attention to two or three key knobs near an operating peak, straight planes can no longer follow surface curvature. Adding $2k$ star (axial) runs outside the box faces at coded distance $\\alpha_{\\mathrm{ax}} = (2^k)^{1/4}$ together with $n_c$ repeat runs at the center $(0, \\dots, 0)$ creates a rotatable *Central Composite Design* (Box & Hunter, 1957). Collecting the fitted linear slopes into vector $\\mathbf{b}$ and arranging the pure quadratic terms $\\hat \\beta_{ii}$ on the diagonal and half the cross-product slopes $\\frac{1}{2}\\hat \\beta_{ij}$ off the diagonal of a symmetric matrix $\\mathbf{B}$ writes the fitted second-order surface as\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\hat{y}(\\mathbf{x}) &= \\hat{\\beta}_0 + \\mathbf{x}^{\\mathsf{T}}\\mathbf{b}\n'
            '{}+ \\mathbf{x}^{\\mathsf{T}}\\mathbf{B}\\mathbf{x}, \\\\\n'
            'B_{ii} &= \\hat{\\beta}_{ii}, \\qquad\n'
            'B_{ij} = \\frac{1}{2}\\hat{\\beta}_{ij} \\quad (i \\ne j).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'To find where the fitted surface levels out, we set the slope vector $\\nabla \\hat{y}(\\mathbf{x}\\mathstrut_s) = \\mathbf{b} + 2\\mathbf{B}\\mathbf{x}\\mathstrut_s$ equal to zero. Solving that linear system divides the negative gradient ${-\\mathbf{b}}$ by twice the curvature matrix $\\mathbf{B}$ to locate the *stationary point* $\\mathbf{x}\\mathstrut_s$ and its predicted height $\\hat y_s$:\n'
            '\n'
            '$$\n'
            '\\mathbf{x}_s = -\\frac{1}{2}\\mathbf{B}^{-1}\\mathbf{b}, \\qquad\n'
            '\\hat{y}_s = \\hat{\\beta}_0 + \\frac{1}{2}\\mathbf{x}_s^{\\mathsf{T}}\\mathbf{b}.\n'
            '$$\n'
            '\n'
            'The eigenvalues $\\lambda_1, \\dots, \\lambda_k$ of $\\mathbf{B}$ measure curvature along the principal axes of the surface: all $\\lambda_j < 0$ indicates a true peak (maximum), all $\\lambda_j > 0$ indicates a bowl (minimum), mixed signs indicate a saddle point, and an eigenvalue near zero signals a flat ridge where multiple combinations of settings deliver nearly identical performance.\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $\\xi_j, x_j$ | Natural process setting and coded coordinate in $[-1, +1]$ | physical, dimensionless |\n'
            '| $E_J, \\hat \\beta_J$ | Low-to-high factorial effect and coded regression slope $E_J / 2$ | response units |\n'
            '| $s_0, \\mathrm{PSE}$ | Initial median scale and Lenth two-step pseudo standard error | response units |\n'
            '| $\\mathrm{ME}, \\mathrm{SME}$ | Individual and simultaneous Lenth decision cutoffs | response units |\n'
            '| $\\mathbf{b}, \\mathbf{B}, \\mathbf{x}\\mathstrut_s$ | Linear slope vector, symmetric curvature matrix, stationary point | response, coded |\n'
            '| $\\lambda_j$ | Eigenvalues of $\\mathbf{B}$ classifying peaks, bowls, saddles, or ridges | response units |'
        ),
    md(
            '## Inside the Algorithm: Step by Step in Plain Python\n'
            '\n'
            "Before calling `engstat.doe`, let us build the 15 main-effect and interaction columns and Lenth's two-step noise ruler directly in NumPy on Montgomery's single-replicate $2^4$ chemical filtration-rate experiment with $N = 16$ corner runs and $m = 15$ contrasts. Notice a small numerical hygiene trick in Step 2: subtracting the median response from $\\mathbf{y}$ before taking dot products $\\mathbf{c}\\mathstrut_J^{\\mathsf{T}}\\mathbf{y}$ does not change any contrast (because every column $\\mathbf{c}\\mathstrut_J$ has eight $+1$ and eight ${-1}$ entries that sum to zero), yet it prevents floating-point rounding loss when responses sit atop a large baseline offset.\n"
            '\n'
            '> **Common Pitfalls and Watch-Outs:**\n'
            '> - **Always Fit Quadratic Surfaces in Coded $[-1, +1]$ Units:** Fitting $\\beta_0 + \\beta_1 T + \\beta_{11} T^2$ directly in raw units such as Kelvin where $T \\in [433, 453]$ K makes the $T$ and $T^2$ columns almost parallel, causing severe numerical ill-conditioning. Fit in coded coordinates first and convert the optimal coordinates back to physical units afterward (`doe.response_surface` handles this automatically).\n'
            '> - **Scanning 15 Effects at Once Inflates False Alarms:** Checking 15 contrasts one by one against the individual threshold $\\mathrm{ME}$ gives pure noise several chances to cross the bar. Inspect both $\\mathrm{ME}$ and the stricter simultaneous threshold $\\mathrm{SME}$ together with a half-normal probability plot.\n'
            '> - **Aliased Columns Cannot Be Untangled by Math Alone:** In an 8-run Resolution-III screening design where column $B$ equals column $AD$, the data only measure the combined sum $E_B + E_{AD}$. No regression package can separate two identical columns without running follow-up experiments such as a sign-flipped fold-over block.'
        ),
    code(r'''import itertools

# Step 1: Load Montgomery's 16-run 2^4 filtration dataset and build the (-1, +1) corner matrix
y_filt = datasets.load("filtration")["rate"]
D4 = doe.full_factorial(4)
N_runs = D4.shape[0]
factor_letters = list("ABCD")

# Step 2: Center y by its median, then form all 15 main-effect and interaction contrasts
y_centered = y_filt - np.median(y_filt)
manual_effects = {}
for order in range(1, 5):
    for combo in itertools.combinations(range(4), order):
        label = "".join(factor_letters[i] for i in combo)
        col = np.prod(D4[:, combo], axis=1)
        manual_effects[label] = float(2.0 * (col @ y_centered) / (col @ col))

# Step 3: Compute Lenth's two-step trimmed median noise estimate (PSE)
abs_e = np.abs(np.array(list(manual_effects.values())))
s0 = float(1.5 * np.median(abs_e))
pse_manual = float(1.5 * np.median(abs_e[abs_e < 2.5 * s0]))

# Step 4: Scale PSE by Student t quantiles for individual (ME) and simultaneous (SME) cutoffs
m_contrasts = len(manual_effects)
nu_lenth = m_contrasts / 3.0
me_manual = float(stats.t.isf(0.05 / 2.0, nu_lenth) * pse_manual)
gamma_sidak = 0.5 * (1.0 + (1.0 - 0.05) ** (1.0 / m_contrasts))
sme_manual = float(stats.t.ppf(gamma_sidak, nu_lenth) * pse_manual)

# Step 5: Verify machine-precision agreement with engstat.doe.effects
lib_eff = doe.effects(D4, y_filt, names=factor_letters, alpha=0.05)
max_diff = max(abs(manual_effects[k] - lib_eff.effects[k]) for k in manual_effects)

heading("Verification: From-Scratch Lenth Algorithm vs. engstat.doe.effects")
print(f"Max contrast discrepancy across 15 terms : {max_diff:.3e} L/h")
print(f"Manual PSE = {pse_manual:.6f}  |  engstat PSE = {lib_eff.pse:.6f}")
print(f"Manual ME  = {me_manual:.6f}  |  engstat ME  = {lib_eff.me:.6f}")
print(f"Manual SME = {sme_manual:.6f}  |  engstat SME = {lib_eff.sme:.6f}")

assert max_diff < 1e-12, f"Expected machine-precision contrast match, got {max_diff}"
assert np.isclose(pse_manual, lib_eff.pse, rtol=1e-12, atol=0.0)
assert np.isclose(me_manual, lib_eff.me, rtol=1e-12, atol=0.0)
assert np.isclose(sme_manual, lib_eff.sme, rtol=1e-12, atol=0.0)'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: Why One-Knob-at-a-Time Misses a Diagonal Ridge, and Reactor Optimization

First, consider a smooth two-factor yield surface $f(x_1, x_2) = 70 + 4x_1 + 3x_2 + 4x_1 x_2 - 3x_1^2 - 3x_2^2$ where factors $x_1$ and $x_2$ have a strong positive interaction $+4x_1 x_2$. Suppose an engineer starts at the low corner $(x_1, x_2) = (-1, -1)$ and scans $x_1$ across $\{-1, 0, +1\}$ while holding $x_2 = -1$ fixed. At $x_2 = -1$, the interaction term ${-4x_1}$ cancels the linear $+4x_1$ slope completely, tricking the scan into stopping at $x_1 = 0$ and then stalling at $(0, 0)$ — well below the true peak out along the upper-right diagonal ridge.

Second, we optimize a noisy chemical reactor over temperature $T \in [160, 180]$ $^\circ\mathrm{C}$ and residence time $t \in [60, 90]$ min using a 13-run rotatable Central Composite Design comprising 4 box corners, 4 axial star runs at $\alpha_{\mathrm{ax}} = \sqrt{2}$, and 5 center replicates."""),
    code(r'''def true_ridge_surface(x1, x2):
    return 70.0 + 4.0 * x1 + 3.0 * x2 + 4.0 * x1 * x2 - 3.0 * x1**2 - 3.0 * x2**2


grid_1d = np.array([-1.0, 0.0, 1.0])
best_x1 = float(grid_1d[np.argmax(true_ridge_surface(grid_1d, -1.0))])
best_x2 = float(grid_1d[np.argmax(true_ridge_surface(best_x1, grid_1d))])
ofat_yield = float(true_ridge_surface(best_x1, best_x2))

X_demo = doe.central_composite(2, center=3)
rs_demo = doe.response_surface(X_demo, true_ridge_surface(X_demo[:, 0], X_demo[:, 1]))

# Noisy 13-run rotatable CCD for chemical reactor yield (%)
X_ccd = doe.central_composite(2, center=5)
T_lo, T_hi = 160.0, 180.0  # degC
t_lo, t_hi = 60.0, 90.0    # min
rng_reactor = np.random.default_rng(8)
y_reactor = (
    78.0
    + 2.1 * X_ccd[:, 0]
    + 1.4 * X_ccd[:, 1]
    - 2.6 * X_ccd[:, 0] ** 2
    - 1.9 * X_ccd[:, 1] ** 2
    - 0.9 * X_ccd[:, 0] * X_ccd[:, 1]
    + rng_reactor.normal(0.0, 0.4, len(X_ccd))
)
rs_reactor = doe.response_surface(X_ccd, y_reactor)
T_opt, t_opt = doe.to_natural(rs_reactor.stationary_point, [T_lo, t_lo], [T_hi, t_hi])

x_star = rs_reactor.stationary_point
X_confirm = np.array([[1.0, x_star[0], x_star[1], x_star[0] ** 2, x_star[1] ** 2, x_star[0] * x_star[1]]])
pred_mean, pred_lo, pred_hi = rs_reactor.fit.predict(X_confirm, "prediction")

heading("Case Study 1: OFAT Suboptimality and Reactor Canonical Analysis")
print(f"OFAT terminal point ({best_x1:+.1f}, {best_x2:+.1f}) -> yield = {ofat_yield:.2f} %")
print(f"True quadratic optimum {rs_demo.stationary_point.round(3)} -> yield = {rs_demo.stationary_value:.2f} %")
print(f"Reactor eigenvalues : {rs_reactor.eigenvalues.round(4)} ({rs_reactor.nature})")
print(f"Reactor optimum     : T = {T_opt:.2f} degC, t = {t_opt:.2f} min (coded {x_star.round(3)})")
print(f"Predicted max yield : {rs_reactor.stationary_value:.2f} %  (95 % PI [{pred_lo[0]:.2f}, {pred_hi[0]:.2f}] %)")

assert np.isclose(rs_demo.stationary_value - ofat_yield, 6.15, atol=1e-10)
assert rs_reactor.nature == "maximum" and np.all(rs_reactor.eigenvalues < 0.0)
assert 160.0 < T_opt < 180.0 and 60.0 < t_opt < 90.0

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)

g_coded = np.linspace(-2.2, 2.2, 140)
G1, G2 = np.meshgrid(g_coded, g_coded)
cs1 = ax1.contourf(G1, G2, true_ridge_surface(G1, G2), levels=14, cmap=plotting.JOSEY_CMAP, alpha=0.88)
fig.colorbar(cs1, ax=ax1, label="Process yield (%)")
ax1.plot([-1.0, 0.0, 1.0], [-1.0, -1.0, -1.0], "o-", color=plotting.COLORS["ink"], mfc="white", label="OFAT scan 1")
ax1.plot([best_x1] * 3, [-1.0, 0.0, 1.0], "s--", color=plotting.COLORS["cobalt"], mfc="white", label="OFAT scan 2")
ax1.plot(
    rs_demo.stationary_point[0],
    rs_demo.stationary_point[1],
    "*",
    color=plotting.COLORS["carmine"],
    mec="white",
    mew=0.6,
    ms=11,
    label="Stationary max",
)
ax1.set(xlabel=r"Coded factor $x_1$ (-)", ylabel=r"Coded factor $x_2$ (-)")
ax1.legend(loc="lower right")
plotting.panel_label(ax1, "(a)", "OFAT vs. interactive ridge")

g_rsm = np.linspace(-1.6, 1.6, 140)
U1, U2 = np.meshgrid(g_rsm, g_rsm)
Z_rsm = rs_reactor.predict(np.column_stack([U1.ravel(), U2.ravel()])).reshape(U1.shape)
T_grid = doe.to_natural(U1, T_lo, T_hi)
t_grid = doe.to_natural(U2, t_lo, t_hi)
cs2 = ax2.contourf(T_grid, t_grid, Z_rsm, levels=14, cmap=plotting.JOSEY_CMAP, alpha=0.88)
fig.colorbar(cs2, ax=ax2, label="Predicted yield (%)")
ax2.plot(
    doe.to_natural(X_ccd[:, 0], T_lo, T_hi),
    doe.to_natural(X_ccd[:, 1], t_lo, t_hi),
    "o",
    color=plotting.COLORS["ink"],
    mfc="white",
    ms=4.8,
    label="CCD runs",
)
ax2.plot(T_opt, t_opt, "*", color=plotting.COLORS["carmine"], mec="white", mew=0.6, ms=11, label="RSM optimum")
ax2.set(xlabel=r"Reactor temperature $T$ ($^\circ$C)", ylabel=r"Residence time $t$ (min)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Rotatable CCD reactor surface")
plt.show()'''),
    md(r"""**How to Read Figure 10.1:** Panel `(a)` maps the exact analytical yield surface $f(x_1, x_2)$ across coded space: the open circles and squares follow two sequential one-knob-at-a-time scans starting from $(-1, -1)$ that get trapped at $(0, 0)$ with 70.0 % yield because they never step diagonally, whereas the carmine star locates the true ridge peak at $(1.80, 1.70)$ reaching 76.15 % yield (outside the initial $[-1, +1]^2$ box, where follow-up confirmation runs would be scheduled). Panel `(b)` plots the fitted quadratic response contours from the 13-run Central Composite Design (open circles) converted back to degrees Celsius and minutes; both eigenvalues of $\mathbf{B}$ are negative, confirming a well-defined interior maximum (carmine star) at $T = 173.4$ $^\circ\mathrm{C}$ and $t = 79.7$ min.

### Case Study 2: Finding the Active Knobs in a 16-Run Filtration Experiment

In Montgomery's (2017, Example 6.2) pilot-plant filtration study, four process factors — temperature $A$, pressure $B$, formaldehyde concentration $C$, and stirring rate $D$ — are tested once at each of the $2^4 = 16$ corners to maximize filtration rate in gal/h. We use Lenth's cutoffs to separate active effects from noise, refit a simplified regression model keeping only the active terms, and pick the best operating corner."""),
    code(r'''eff_filt = doe.effects(D4, y_filt, names=list("ABCD"), alpha=0.05)
active_terms = eff_filt.significant()

cols_all = doe.interaction_columns(D4, names=list("ABCD"))
X_red = np.column_stack([cols_all[k] for k in active_terms])
fit_red = rg.ols(X_red, y_filt, active_terms)

corners_acd = [(a, c, d) for a in (-1.0, 1.0) for c in (-1.0, 1.0) for d in (-1.0, 1.0)]
best_acd = max(
    corners_acd,
    key=lambda r: float(fit_red.predict([[1.0, r[0], r[1], r[2], r[0] * r[1], r[0] * r[2]]])[0]),
)
best_rate = float(
    fit_red.predict([[1.0, best_acd[0], best_acd[1], best_acd[2], best_acd[0] * best_acd[1], best_acd[0] * best_acd[2]]])[0]
)

heading("Case Study 2: Montgomery 2^4 Filtration Analysis")
print(eff_filt)
print(f"\nActive terms (|E| > ME): {active_terms}  (Factor B pressure is inactive)")
print(fit_red.summary())
print(f"\nOptimal coded corner (A, C, D) = {best_acd} -> predicted rate = {best_rate:.2f} gal/h")

assert active_terms == ["A", "C", "D", "AC", "AD"]
assert best_acd == (1.0, -1.0, 1.0) and best_rate > 95.0

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
viz.half_normal_plot(eff_filt, ax=ax1)
ax1.set_ylabel("Absolute effect |E| (gal/h)")
plotting.panel_label(ax1, "(a)", "Daniel half-normal plot")

viz.effects_pareto(eff_filt, ax=ax2)
ax2.set_xlabel("Absolute effect |E| (gal/h)")
plotting.panel_label(ax2, "(b)", "Lenth Pareto chart")
plt.show()'''),
    md(r"""**How to Read Figure 10.2:** Panel `(a)` plots the 15 sorted absolute effect sizes against theoretical half-normal quantiles: the 10 inactive contrasts (cobalt circles, including pressure $B$ and every interaction involving $B$ terms) fall neatly along the dashed noise line through zero, while the 5 real effects $A, C, D, AC, AD$ (crimson squares) break sharply above the line. Panel `(b)` ranks the same absolute effects in gal/h against Lenth's individual threshold $\mathrm{ME}$ (dashed vertical line) and simultaneous threshold $\mathrm{SME}$ (dotted vertical line). Because temperature interacts negatively with concentration (where $AC < 0$ holds) and positively with stirring speed (where $AD > 0$ holds), running at high temperature $A = +1$, low concentration $C = -1$, and high stirring speed $D = +1$ pushes filtration rate above 97 gal/h, while pressure $B$ can be set at its cheaper level without hurting throughput.

### Case Study 3: Screening Seven Injection-Moulding Factors in Eight Runs

An injection-moulding team needs to check seven candidate machine settings for part shrinkage (%): mould temperature $A$, hold pressure $B$, hold time $C$, cooling time $D = AB$, melt temperature $E = AC$, screw speed $F = BC$, and gate size $G = ABC$. Using a $2^{7-4}\mathstrut_{\mathrm{III}}$ fractional array tests all seven knobs in just $N = 8$ runs, with the trade-off that each main effect shares its sign column with three two-factor interactions (for instance, column $B$ matches column $AD$ identically). Adding a second 8-run *fold-over* block with all signs flipped untangles every main effect cleanly from every two-factor interaction."""),
    code(r'''mould_names = [
    "mould temp",
    "hold pressure",
    "hold time",
    "cool time",
    "melt temp",
    "screw speed",
    "gate size",
]
generators_7_4 = {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"}
D_frac = doe.fractional_factorial(7, generators_7_4)

# Verify exact orthogonality of main-effect columns and Resolution-III aliasing B = AD
gram_main = D_frac.T @ D_frac
alias_B_AD = float(D_frac[:, 1] @ (D_frac[:, 0] * D_frac[:, 3]))

rng_mould = np.random.default_rng(11)
shrink_pct = (
    1.50
    - 0.20 * D_frac[:, 1]
    - 0.12 * D_frac[:, 2]
    + 0.05 * D_frac[:, 4]
    + rng_mould.normal(0.0, 0.015, D_frac.shape[0])
)
eff_mould = doe.effects(D_frac, shrink_pct, names=list("ABCDEFG"), alpha=0.05)
main_mould = {k: eff_mould.effects[k] for k in "ABCDEFG"}

# Full sign-reversed fold-over block (16 total runs) de-aliases all 7 main effects from 2FIs
D_fold = np.vstack([D_frac, -D_frac])
two_fi_cols = [
    D_fold[:, i] * D_fold[:, j]
    for i, j in itertools.combinations(range(7), 2)
]
cross_gram_max = float(np.max(np.abs(D_fold.T @ np.column_stack(two_fi_cols))))

heading("Case Study 3: Saturated 2^(7-4) Injection-Moulding Screening")
for k, val in sorted(main_mould.items(), key=lambda kv: -abs(kv[1])):
    idx = "ABCDEFG".index(k)
    print(f"  {k} ({mould_names[idx]:<14}): {val:+.4f} % shrinkage")
print(f"\nInner product <B, AD> in 8-run fraction        : {alias_B_AD:.1f} (complete aliasing)")
print(f"Max |<main, 2FI>| after 16-run sign fold-over : {cross_gram_max:.1f} (Resolution IV decoupling)")

assert np.allclose(gram_main, 8.0 * np.eye(7))
assert alias_B_AD == 8.0 and cross_gram_max == 0.0'''),
    md(
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'Experimental design works sequentially rather than burning the entire test budget up front: screen many candidate knobs cheaply with a fractional corner array, run a sign-flipped fold-over block if two-way interactions need untangling, and add star and center runs only for the two or three surviving factors that actually control process physics.\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: Why does a coded regression slope equal half the factorial effect $E_J / 2$ in a two-level corner design?</strong></summary>\n'
            '\n'
            'In coded units, moving a factor from its low corner at ${-1}$ to its high corner at $+1$ covers a horizontal span of $\\Delta x = (+1) - (-1) = 2$ coded units. Because the factorial effect $E_J = \\bar y_{J,+} - \\bar y_{J,-}$ measures the full response jump across those $2$ units, the slope per single coded unit in $\\hat{y} = \\hat \\beta_0 + \\sum_J \\hat \\beta_J x_J$ is $\\hat \\beta_J = E_J / 2$.\n'
            '</details>\n'
            '\n'
            '<details><summary><strong>Self-Check Question 2: If a fitted quadratic surface predicts a stationary peak far outside the tested star distance with $\\lVert \\mathbf{x}\\mathstrut_s \\rVert > \\alpha_{\\mathrm{ax}}$, why should you avoid claiming those coordinates directly as the new operating point?</strong></summary>\n'
            '\n'
            'A quadratic polynomial is only a local curved approximation over the window where data were collected. Extrapolating squared terms far outside $\\lVert \\mathbf{x} \\rVert \\le \\alpha_{\\mathrm{ax}}$ confuses real physical ridges with artificial parabola bending. Instead, step outward along the direction of steepest ascent and run a small confirmation experiment around the new operating window.\n'
            '</details>\n\n'
            '> **Where to Go Next in Volume II (`engstat-advanced`):** When high-throughput screening tests dozens of candidate formulations or multi-lot production shifts batch baselines across sites, continue to [Vol. II Ch. 12 · FDR Screening](https://ktwyw.github.io/engstat-advanced/notebooks/fdr-and-conformal-prediction) and [Vol. II Ch. 15 · Multi-Lot Partial Pooling and Mandel–Paule Consensus](https://ktwyw.github.io/engstat-advanced/notebooks/hierarchical-and-discrepancy).'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['10_design_of_experiments'], 1))),
    md(r"""## References

1. **Box, G. E. P., & Hunter, J. S.** (1957). Multi-factor experimental designs for exploring response surfaces. *The Annals of Mathematical Statistics*, **28**(1), 195–241. https://doi.org/10.1214/aoms/1177707047
2. **Box, G. E. P., Hunter, J. S., & Hunter, W. G.** (2005). *Statistics for Experimenters: Design, Innovation, and Discovery* (2nd ed.). Wiley. ISBN 978-0-471-71813-0.
3. **Daniel, C.** (1959). Use of half-normal plots in interpreting factorial two-level experiments. *Technometrics*, **1**(4), 311–341. https://doi.org/10.1080/00401706.1959.10489866
4. **Lenth, R. V.** (1989). Quick and easy analysis of unreplicated factorials. *Technometrics*, **31**(4), 469–473. https://doi.org/10.1080/00401706.1989.10488595
5. **Montgomery, D. C.** (2017). *Design and Analysis of Experiments* (9th ed.). Wiley. ISBN 978-1-119-11347-8."""),
]

# ========================================================================================
# 11_spc_and_capability
CHAPTERS_10_18['11_spc_and_capability'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/11_spc_and_capability.ipynb)

# 11 · Control Charts and Process Capability

**Prerequisites:** Chapters 01–03 (Descriptive Statistics, Probability Distributions, Intervals)  ·  **Estimated Study Time:** 75–90 minutes

On a manufacturing floor, engineers ask two very different questions that are easy to mix up: *"Is my machine drifting over time?"* and *"Do my parts fit inside the customer's drawing tolerances?"*

A **control chart** answers the first question. Its limits come strictly from the machine's own short-term baseline scatter, not from the engineering drawing: its job is to leave everyday background jitter alone (preventing operators from constantly chasing noise) while ringing an alarm when tool wear, a temperature shift, or a bad raw-material batch pushes the process off baseline. **Process capability** — measured by indices $C_p$ and $C_{pk}$ — answers the second question by comparing a *stable* machine's part distribution against external customer specification limits $\mathrm{LSL}$ and $\mathrm{USL}$. A lathe can stay rock-steady inside its control limits and still cut scrap if its natural spread is wider than the drawing tolerance; conversely, quoting a $C_{pk}$ number on an unstable, drifting machine is meaningless because next hour's parts will not sit where this hour's parts sat.

We also examine why classic single-point $3\sigma$ Shewhart charts catch large sudden spikes right away yet take dozens of samples to notice a gentle sustained drift of $0.5\sigma$ to $1.0\sigma$, whereas *memory charts* — Exponentially Weighted Moving Average (EWMA) and Cumulative Sum (CUSUM) — carry a running memory of recent parts to catch gentle drifts more than four times faster.

### Learning Objectives
- **Conceptual & Statistical:** Distinguish time-stability monitoring (Shewhart, EWMA, CUSUM, and daily defect-fraction $p$ charts) from customer-tolerance capability indices $C_p, C_{pk}, P_p, P_{pk}$, and interpret Average Run Length (ARL) alongside capability confidence intervals.
- **Algorithmic:** Compute exact normal range-unbiasing factors $d_2(n)$ by numerical integration, run the step-by-step EWMA recursion with early-sample limits, and build $C_{pk}$ confidence intervals that properly account for correlated moving ranges.
- **Verification:** Check numerical chart constants, Phase I/II control alarms, theoretical shift-detection run lengths (`spc.arl_ewma`, `spc.arl_cusum`), and capability intervals against `engstat.spc`."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import special, stats
from engstat import hypothesis as ht, spc, viz

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Short-Term Subgroups, Range Unbiasing, and Shewhart $3\\sigma$ Limits\n'
            '\n'
            'Suppose an operator pulls a small subgroup of $n$ consecutive parts (say $n = 5$ shafts cut back-to-back) every half hour. Within those few seconds, tool wear and room temperature barely move, so the subgroup range $R = X_{(n)} - X_{(1)}$ reflects pure short-term machine repeatability $\\sigma$. However, larger subgroups naturally span wider extremes: the average range of 5 standard-normal numbers is larger than the average range of 2.\n'
            '\n'
            'For a standard normal cumulative curve $\\Phi(z)$, all $n$ parts fall below level $z$ with probability $\\Phi(z)^n$ and all $n$ fall above $z$ with probability $(1 - \\Phi(z))^n$, leaving $1 - \\Phi(z)^n - (1 - \\Phi(z))^n$ as the probability that the subgroup range straddles $z$. Integrating that straddle probability across all $z$ gives the exact expected standardized range $d_2(n) = \\mathbb{E}[R / \\sigma]$:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'd_2(n) &= \\int_{-\\infty}^{\\infty} \\Bigl[1 - \\Phi(z)^n\n'
            '{}- \\bigl(1 - \\Phi(z)\\bigr)^n\\Bigr]\\,\\mathrm{d}z.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            "Dividing the average subgroup range $\\bar{R}$ by $d_2(n)$ gives an unbiased short-term spread estimate $\\hat \\sigma_w = \\bar{R} / d_2(n)$. Because averaging $n$ parts shrinks the standard error of a subgroup mean $\\bar{X}$ to $\\sigma / \\sqrt{n}$, the $3\\sigma$ Shewhart $\\bar{X}$ limits sit at $\\pm 3\\hat \\sigma_w / \\sqrt{n}$ around the grand average $\\bar{\\bar{X}}$, while the $R$ chart limits use the range's own relative standard deviation $d_3(n)/d_2(n)$ around $\\bar{R}$ (clamped at zero below so a range limit is never negative):\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\mathrm{UCL}_{\\bar{X}}, \\mathrm{LCL}_{\\bar{X}}\n'
            '&= \\bar{\\bar{X}} \\pm \\frac{3\\,\\bar{R}}{d_2(n)\\sqrt{n}}\n'
            '= \\bar{\\bar{X}} \\pm A_2(n)\\,\\bar{R}, \\\\\n'
            '\\mathrm{LCL}_{R} &= \\max\\!\\bigl(0, 1 - 3\\,d_3(n)/d_2(n)\\bigr)\\bar{R} = D_3(n)\\,\\bar{R}, \\\\\n'
            '\\mathrm{UCL}_{R} &= \\bigl(1 + 3\\,d_3(n)/d_2(n)\\bigr)\\bar{R} = D_4(n)\\,\\bar{R}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Because a Shewhart chart judges each subgroup in isolation, a steady mean shift of $\\delta$ standard deviations where $\\mu = \\mu_0 + \\delta\\sigma$ triggers an alarm on any single subgroup with probability $p(\\delta) = 1 - \\Phi(3 - \\delta\\sqrt{n}) + \\Phi(-3 - \\delta\\sqrt{n})$. Waiting for an independent coin flip of probability $p(\\delta)$ takes an *Average Run Length* of $\\mathrm{ARL}(\\delta) = 1 / p(\\delta)$ subgroups — giving $1 / 0.0027 \\approx 370.4$ subgroups between false alarms when $\\delta = 0$, but over 81 observations to catch a modest $0.75\\sigma$ shift when parts are measured one at a time with $n = 1$.\n'
            '\n'
            '### Charts with Memory: EWMA and Tabular CUSUM\n'
            '\n'
            "To catch gradual drifts without drowning in false alarms, memory charts blend sequential readings over time. Roberts' (1959) *Exponentially Weighted Moving Average* (EWMA) updates a smoothed value $z_i = \\lambda x_i + (1 - \\lambda)z_{i-1}$ starting from target $z_0 = \\mu_0$, placing weight $\\lambda \\in (0, 1]$ (typically 0.2) on the newest part and $1 - \\lambda$ on the accumulated history.\n"
            '\n'
            'In the control-limit formula below, $\\lambda / (2 - \\lambda)$ measures how much exponential averaging narrows the long-run variance relative to $\\sigma^2$, while the bracket $[1 - (1 - \\lambda)^{2i}]$ accounts for sample index $i$ right after start-up when $z_i$ is still anchored near the deterministic starting value $z_0 = \\mu_0$:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\mathrm{UCL}_i, \\mathrm{LCL}_i\n'
            '&= \\mu_0 \\pm L\\,\\sigma\\sqrt{\\frac{\\lambda}{2 - \\lambda}\n'
            '\\Bigl[1 - (1 - \\lambda)^{2i}\\Bigr]}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            "Page's (1954) two-sided *Cumulative Sum* (CUSUM) keeps two running tallies — $C_i^+$ for upward drifts and $C_i^{-}$ for downward drifts. Each new reading adds its distance past a reference deadband $k\\sigma$ (commonly half the target shift, $k = 0.5$ in standard units), resetting to zero whenever the running tally tries to dip below zero, and sounding an alarm as soon as either tally exceeds decision threshold $H = h\\sigma$ (typically $h = 5$ units):\n"
            '\n'
            '$$\n'
            'C_i^+ = \\max\\bigl(0, C_{i-1}^+ + x_i - \\mu_0 - k\\sigma\\bigr), \\qquad\n'
            'C_i^- = \\max\\bigl(0, C_{i-1}^- + \\mu_0 - k\\sigma - x_i\\bigr).\n'
            '$$\n'
            '\n'
            '### Capability Ratios and Small-Sample Uncertainty\n'
            '\n'
            "Once a control chart confirms that the process mean and spread are stable, we compare the process against customer specification limits $\\mathrm{LSL} < \\mathrm{USL}$. *Potential capability* $\\hat C_p$ divides the drawing tolerance width $\\mathrm{USL} - \\mathrm{LSL}$ in the numerator by the machine's short-term $6\\hat \\sigma_w$ width in the denominator, telling us how well the machine could fit if perfectly centered. *Centered capability* $\\hat C_{pk}$ takes whichever specification wall sits closer to the actual sample mean $\\bar{x}$ and divides that one-sided clearance by $3\\hat \\sigma_w$ (while $P_p$ and $P_{pk}$ replace short-term $\\hat \\sigma_w$ with overall sample standard deviation $s$ across all parts).\n"
            '\n'
            "Because $\\bar{x}$ and $\\hat \\sigma_w$ are estimated from a finite sample of $N$ parts, $\\hat C_{pk}$ has sampling uncertainty approximated by Bissell's (1990) standard error formula below, where $1/(9N)$ comes from uncertainty in the sample mean $\\bar{x}$ and $\\hat C_{pk}^2 / (2\\nu_w)$ comes from uncertainty in the spread estimate $\\hat \\sigma_w$ with $\\nu_w$ effective degrees of freedom:\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\hat{C}_p &= \\frac{\\mathrm{USL} - \\mathrm{LSL}}{6\\hat{\\sigma}_w}, \\qquad\n'
            '\\mathrm{SE}(\\hat{C}_{pk}) \\approx \\sqrt{\\frac{1}{9N} + \\frac{\\hat{C}_{pk}^2}{2\\nu_w}}, \\\\\n'
            '\\hat{C}_{pk} &= \\min\\!\\left(\\frac{\\mathrm{USL} - \\bar{x}}{3\\hat{\\sigma}_w},\n'
            '\\frac{\\bar{x} - \\mathrm{LSL}}{3\\hat{\\sigma}_w}\\right).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'When short-term spread $\\hat \\sigma_w = \\overline{\\mathrm{MR}} / d_2(2)$ is estimated from $N - 1$ overlapping two-point moving ranges $\\lvert x_i - x_{i-1} \\rvert$ on individual parts, adjacent ranges share $x_{i-1}$ and carry less independent information than $s$, reducing the effective degrees of freedom to $\\nu_w \\approx 0.62(N - 1)$ (Cryer & Ryan, 1990).\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $d_2(n), d_3(n)$ | Mean and standard deviation of normal subgroup range $R / \\sigma$ | dimensionless |\n'
            '| $\\lambda, L$ | EWMA newest-point weight and control-limit width multiplier | dimensionless |\n'
            '| $k, h$ | CUSUM deadband allowance and alarm threshold (in $\\sigma$ units) | dimensionless |\n'
            '| $\\mathrm{ARL}(\\delta)$ | Average samples until alarm under a steady shift of $\\delta\\sigma$ | samples / subgroups |\n'
            '| $C_p, C_{pk}, P_{pk}$ | Potential short-term, centered short-term, and centered overall capability | dimensionless |\n'
            '| $\\nu_w$ | Effective degrees of freedom of $\\hat \\sigma_w^2$, equal to $0.62(N-1)$ for span-2 MR | dimensionless |'
        ),
    md(
            '## Inside the Algorithm: Step by Step in Plain Python\n'
            '\n'
            "Instead of copying rounded three-digit constants from printed tables, `engstat.spc` integrates $d_2(n)$ directly with 64-point Gauss–Legendre quadrature using log-space normal probabilities (`scipy.special.log_ndtr`) so extreme tails never underflow. Below we compute $d_2(5)$ from the integral, run the step-by-step EWMA loop with curved start-up limits, and build Bissell's 95 % confidence interval for $\\hat C_{pk}$, checking every number against `engstat.spc`.\n"
            '\n'
            '> **Common Pitfalls and Watch-Outs:**\n'
            '> - **Never Draw Customer $\\mathrm{LSL}$ / $\\mathrm{USL}$ Lines on an $\\bar{X}$ Chart:** Subgroup averages of $n = 5$ parts have spread $\\sigma / \\sqrt{5}$, more than twice as narrow as individual parts. Individual parts can easily spill past $\\mathrm{LSL}$ and $\\mathrm{USL}$ while every subgroup average $\\bar{X}$ still looks comfortably inside the drawing limits.\n'
            "> - **Correlated Moving Ranges Widen $C_{pk}$ Uncertainty:** Plugging $\\nu = N - 1$ instead of $\\nu_w = 0.62(N - 1)$ into Bissell's standard error when $\\hat \\sigma_w$ comes from moving ranges understates the confidence-interval width by roughly 20 to 25 %.\n"
            '> - **Use Exact Start-Up EWMA Limits:** Using flat long-run limits $\\mu_0 \\pm L\\sigma\\sqrt{\\lambda/(2-\\lambda)}$ on the first few observations makes the early gate artificially wide and delays detection of setup errors right after a changeover.'
        ),
    code(r'''# Step 1: Integrate d2(5) with 64-node Gauss-Legendre quadrature over z in [-9, 9]
nodes, weights = special.roots_legendre(64)
a_lim, b_lim = -9.0, 9.0
z_q = 0.5 * (b_lim - a_lim) * nodes + 0.5 * (b_lim + a_lim)
w_q = 0.5 * (b_lim - a_lim) * weights
integrand = -np.expm1(5.0 * special.log_ndtr(z_q)) - np.exp(5.0 * special.log_ndtr(-z_q))
d2_5_manual = float(np.dot(w_q, integrand))

# Step 2: Run the EWMA smoothing loop and compute exact step-dependent control limits
rng_alg = np.random.default_rng(14)
x_stream = rng_alg.normal(20.0, 0.5, 30)
lam_val, L_val, mu0_val, sig_val = 0.2, 3.0, 20.0, 0.5
z_manual = np.empty_like(x_stream)
prev_z = mu0_val
for idx, xv in enumerate(x_stream):
    prev_z = lam_val * xv + (1.0 - lam_val) * prev_z
    z_manual[idx] = prev_z
idx_vec = np.arange(1, x_stream.size + 1, dtype=float)
half_ewma = L_val * sig_val * np.sqrt((lam_val / (2.0 - lam_val)) * (1.0 - (1.0 - lam_val) ** (2.0 * idx_vec)))
ew_lib = spc.ewma(x_stream, target=mu0_val, sigma=sig_val, lam=lam_val, L=L_val)

# Step 3: Estimate short-term spread from span-2 moving ranges and build Bissell's 95 % Cpk CI
mr_bar = float(np.mean(np.abs(np.diff(x_stream))))
sw_manual = mr_bar / spc.d2(2)
lsl_v, usl_v = 18.0, 22.0
cpk_manual = min(usl_v - float(x_stream.mean()), float(x_stream.mean()) - lsl_v) / (3.0 * sw_manual)
nu_w_manual = 0.62 * (x_stream.size - 1)
se_cpk_manual = float(np.sqrt(1.0 / (9.0 * x_stream.size) + cpk_manual**2 / (2.0 * nu_w_manual)))
z975 = float(stats.norm.ppf(0.975))
ci_manual = (cpk_manual - z975 * se_cpk_manual, cpk_manual + z975 * se_cpk_manual)
cap_lib = spc.capability(x_stream, lsl_v, usl_v)

# Step 4: Verify exact match against engstat.spc helpers
heading("Verification: From-Scratch Quadrature, EWMA & Capability vs. engstat.spc")
print(f"d2(5) quadrature = {d2_5_manual:.12f}  |  spc.d2(5) = {spc.d2(5):.12f}")
print(f"Max EWMA trajectory/UCL error : {max(np.max(np.abs(z_manual - ew_lib.points)), np.max(np.abs(mu0_val + half_ewma - ew_lib.ucl))):.3e}")
print(f"Manual Cpk 95 % CI [{ci_manual[0]:.6f}, {ci_manual[1]:.6f}]  |  spc [{cap_lib.cpk_ci[0]:.6f}, {cap_lib.cpk_ci[1]:.6f}]")

assert np.isclose(d2_5_manual, spc.d2(5), rtol=1e-11, atol=0.0)
assert np.allclose(z_manual, ew_lib.points, rtol=1e-14, atol=1e-14)
assert np.allclose(mu0_val + half_ewma, ew_lib.ucl, rtol=1e-14, atol=1e-14)
assert np.allclose(ci_manual, cap_lib.cpk_ci, rtol=1e-12, atol=1e-12)'''),
    md(
            '## Engineering Case Studies and Visualization\n'
            '\n'
            '### Case Study 1: How Fast Each Chart Catches a Drift, and How Sample Size Affects $\\hat C_{pk}$\n'
            '\n'
            'Before choosing a chart or deciding how many parts to measure in a capability qualification run, we compare the exact Average Run Length of individual and $n = 5$ Shewhart charts against EWMA with $\\lambda = 0.2, L = 3.0$ and tabular CUSUM with $k = 0.5, h = 5.0$ across steady mean shifts from $0$ to $2.5\\sigma$. Alongside it, we plot the 95 % uncertainty band around a true capability of $C_{pk} = 1.33$ from $N = 20$ up to 300 parts.'
        ),
    code(r'''shifts = np.linspace(0.0, 2.5, 45)
arl_sh1 = np.array([spc.arl_shewhart(s, n=1) for s in shifts])
arl_sh5 = np.array([spc.arl_shewhart(s, n=5) for s in shifts])
arl_ew = np.array([spc.arl_ewma(s, lam=0.2, L=3.0) for s in shifts])
arl_cu = np.array([spc.arl_cusum(s, k=0.5, h=5.0) for s in shifts])

n_grid = np.arange(20, 305, 5, dtype=float)
true_cpk = 1.33
z_crit = float(stats.norm.ppf(0.975))
se_mr = np.sqrt(1.0 / (9.0 * n_grid) + true_cpk**2 / (2.0 * 0.62 * (n_grid - 1.0)))
se_overall = np.sqrt(1.0 / (9.0 * n_grid) + true_cpk**2 / (2.0 * (n_grid - 1.0)))

heading("Case Study 1: Zero-State ARL at Selected Shifts and Cpk Uncertainty")
for sh in (0.0, 0.5, 0.75, 1.0, 2.0):
    print(
        f"Shift {sh:4.2f} sigma | Shewhart(n=1) {spc.arl_shewhart(sh, n=1):6.1f} | "
        f"EWMA(0.2,3) {spc.arl_ewma(sh, lam=0.2, L=3.0):6.1f} | "
        f"CUSUM(0.5,5) {spc.arl_cusum(sh, k=0.5, h=5.0):6.1f}"
    )

assert spc.arl_ewma(0.75, lam=0.2, L=3.0) < 0.30 * spc.arl_shewhart(0.75, n=1)
assert spc.arl_cusum(0.75, k=0.5, h=5.0) < 0.30 * spc.arl_shewhart(0.75, n=1)

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
ax1.semilogy(shifts, arl_sh1, color=plotting.COLORS["ink"], lw=1.6, label="Shewhart (n = 1)")
ax1.semilogy(shifts, arl_ew, color=plotting.COLORS["cobalt"], lw=1.7, label=r"EWMA ($\lambda=0.2, L=3$)")
ax1.semilogy(shifts, arl_cu, "--", color=plotting.COLORS["crimson"], lw=1.7, label="CUSUM (k = 0.5, h = 5)")
ax1.semilogy(shifts, arl_sh5, "-.", color=plotting.COLORS["cerulean"], lw=1.6, label="Shewhart (n = 5)")
ax1.set(xlabel=r"Sustained mean shift $\delta / \sigma$ (-)", ylabel="Zero-state ARL (observations)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Shift-detection run lengths")

ax2.fill_between(
    n_grid,
    true_cpk - z_crit * se_mr,
    true_cpk + z_crit * se_mr,
    color=plotting.COLORS["coral"],
    alpha=0.28,
    label="95 % band (MR within)",
)
ax2.fill_between(
    n_grid,
    true_cpk - z_crit * se_overall,
    true_cpk + z_crit * se_overall,
    color=plotting.COLORS["cobalt"],
    alpha=0.28,
    label="95 % band (overall s)",
)
ax2.axhline(true_cpk, color=plotting.COLORS["ink"], lw=1.3, label=r"True $C_{pk} = 1.33$")
ax2.axhline(1.00, color=plotting.COLORS["crimson"], ls=":", lw=1.1, label="Gate 1.00")
ax2.set(xlabel="Sample size N (parts)", ylabel=r"Estimated capability $\hat{C}_{pk}$ (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Sampling uncertainty of Cpk")
plt.show()'''),
    md(r"""**How to Read Figure 11.1:** Panel `(a)` plots the theoretical Average Run Length (`spc.arl_shewhart`, `spc.arl_ewma`, `spc.arl_cusum`) on a logarithmic vertical scale: at zero shift, all four schemes go roughly 370 to 560 samples between false alarms, yet at a gentle $0.75\sigma$ shift an individuals Shewhart chart waits 81.2 parts on average before signaling whereas EWMA (18.8 parts) and CUSUM (17.0 parts) catch the drift more than four times faster. Panel `(b)` shows the analytical 95 % confidence band around a true capability of $C_{pk} = 1.33$: at $N = 30$ parts, random sampling jitter spans roughly $[0.85, 1.81]$ (wider in coral when spread comes from moving ranges than in cobalt from overall $s$ values), explaining why small capability samples routinely misjudge good production lines.

### Case Study 2: Shaft-Turning $\bar{X}$ and $R$ Diagnosis and Liquid-Filling Drift Detection

First, we inspect 25 baseline subgroups of $n = 5$ turned steel shafts (target 25.000 mm and $\sigma = 0.004$ mm) where gradual cutting-insert wear adds a $+0.004$ to $+0.010$ mm ramp after subgroup 20 without changing short-term repeatability. Second, we monitor 80 individual bottle-filling volumes (target 500.0 mL and $\sigma = 2.0$ mL) when a valve offset shifts the mean by $+1.5$ mL (equal to $0.75\sigma$ offset) starting at bottle 41."""),
    code(r'''rng_shaft = np.random.default_rng(21)
shaft_data = rng_shaft.normal(25.000, 0.004, (25, 5))  # mm
shaft_data[20:] += np.linspace(0.004, 0.010, 5)[:, None]
xc_shaft, rc_shaft = spc.xbar_r(shaft_data)
we_signals = xc_shaft.rule_violations()

rng_fill = np.random.default_rng(4)
target_ml, sigma_ml = 500.0, 2.0
fill_vol = np.concatenate([
    rng_fill.normal(target_ml, sigma_ml, 40),
    rng_fill.normal(target_ml + 0.75 * sigma_ml, sigma_ml, 40),
])
ic_fill, _ = spc.imr(fill_vol, target=target_ml, sigma=sigma_ml)
ew_fill = spc.ewma(fill_vol, target=target_ml, sigma=sigma_ml, lam=0.2, L=3.0)
cu_fill = spc.cusum(fill_vol, target=target_ml, sigma=sigma_ml, k=0.5, h=5.0)

first_ew = int(next(i for i in ew_fill.out_of_control if i >= 40)) + 1
first_cu = int(next(i for i in cu_fill.out_of_control if i >= 40)) + 1
post_ic = [int(i) + 1 for i in ic_fill.out_of_control if i >= 40]

heading("Case Study 2: Shaft Phase I X-bar/R and Filling-Line Drift Detection")
print(f"Shaft sigma_hat = Rbar / d2(5) = {xc_shaft.sigma * 1000.0:.2f} um; R-chart OOC: {rc_shaft.out_of_control.tolist()}")
for idx_s, rule_txt in we_signals:
    print(f"  Shaft subgroup {idx_s + 1:2d}: {rule_txt}")
print(f"\nFilling shift (+1.5 mL at sample 41):")
print(f"  Individuals 3-sigma post-shift alarms : {post_ic if post_ic else 'none in samples 41..80'}")
print(f"  EWMA (lambda=0.2, L=3.0) first alarm  : sample {first_ew} ({first_ew - 40} samples after shift)")
print(f"  CUSUM (k=0.5, h=5.0) first alarm      : sample {first_cu} ({first_cu - 40} samples after shift)")

assert len(rc_shaft.out_of_control) == 0 and len(xc_shaft.out_of_control) >= 2
assert len(post_ic) == 0 and (first_ew - 40) <= 25 and (first_cu - 40) <= 25

fig, axs = plotting.figure(2, 2, width=7.8, height=5.8)
viz.control_chart(xc_shaft, ax=axs[0, 0])
axs[0, 0].set_title("")
axs[0, 0].ticklabel_format(axis="y", useOffset=False)
axs[0, 0].set(xlabel="Subgroup number (-)", ylabel=r"Subgroup mean $\bar{X}$ (mm)")
plotting.panel_label(axs[0, 0], "(a)", "Shaft X-bar chart (tool wear)")

viz.control_chart(rc_shaft, ax=axs[0, 1])
axs[0, 1].set_title("")
axs[0, 1].set(xlabel="Subgroup number (-)", ylabel="Subgroup range R (mm)")
plotting.panel_label(axs[0, 1], "(b)", "Shaft R chart (stable spread)")

viz.control_chart(ew_fill, ax=axs[1, 0])
axs[1, 0].set_title("")
axs[1, 0].axvline(40.5, color=plotting.COLORS["muted"], ls=":", lw=1.2)
axs[1, 0].set(xlabel="Observation index (-)", ylabel="EWMA volume (mL)")
plotting.panel_label(axs[1, 0], "(c)", r"Filling-line EWMA ($0.75\sigma$ shift)")

viz.control_chart(cu_fill, ax=axs[1, 1])
axs[1, 1].set_title("")
axs[1, 1].axvline(40.5, color=plotting.COLORS["muted"], ls=":", lw=1.2)
axs[1, 1].set(xlabel="Observation index (-)", ylabel="Cumulative sum (mL)")
axs[1, 1].legend(loc="upper left")
plotting.panel_label(axs[1, 1], "(d)", "Filling-line tabular CUSUM")
plt.show()'''),
    md(r"""**How to Read Figure 11.2:** Always read the $R$ chart in `(b)` before the $\bar{X}$ chart in `(a)`: subgroup ranges stay calmly inside $[\mathrm{LCL}\mathstrut_R, \mathrm{UCL}\mathstrut_R]$ across all 25 subgroups, confirming that spindle repeatability has not degraded and that the upward alarm points at the end of `(a)` come purely from mean drift due to insert wear (which must be corrected and omitted before locking ongoing control limits). Panels `(c)` and `(d)` track the bottle-filling stream across the dotted shift line at bottle 40.5: whereas a single-point $3\sigma$ chart misses the $+1.5$ mL shift across all 40 post-shift bottles, both EWMA in `(c)` (with curved start-up limits) and the upper/lower CUSUM tallies $C_i^+$ and ${-C_i^-}$ in `(d)` climb steadily past their alarm lines within 21 to 22 bottles.

### Case Study 3: Daily Defect-Fraction $p$ Chart and Bore Capability Qualification

Finally, we monitor 20 days of printed-circuit-board (PCB) final inspection where daily production volume varies between $n_i = 375$ and 460 boards (`spc.p_chart`), and check whether $N = 100$ precision-bored housings (drawing tolerance $12.00 \pm 0.05$ mm) prove a contractual capability of $C_{pk} \ge 1.33$ with 95 % confidence after testing that the diameter distribution is Gaussian."""),
    code(r'''n_pcb = np.array([420, 385, 450, 398, 412, 460, 375, 440, 405, 430, 390, 415, 455, 380, 425, 410, 445, 400, 435, 420])
d_pcb = np.array([12, 9, 14, 10, 11, 13, 8, 12, 25, 11, 10, 12, 13, 9, 11, 10, 14, 11, 12, 10])
pc_pcb = spc.p_chart(d_pcb, n_pcb)

rng_bore = np.random.default_rng(9)
bore_mm = rng_bore.normal(12.008, 0.0105, 100)
norm_checks = ht.normality(bore_mm)
cap_bore = spc.capability(bore_mm, lsl=11.95, usl=12.05)

heading("Case Study 3: Variable-Sample PCB p Chart and Bore Capability Gate")
print(f"PCB pooled fraction nonconforming p-bar = {pc_pcb.center[0]:.4f}; OOC days: {(pc_pcb.out_of_control + 1).tolist()}")
for test_name, res_n in norm_checks.items():
    print(f"Normality ({test_name:<16}): stat = {res_n.statistic:.4f}, p = {res_n.p_value:.4f}")
print(f"\n{cap_bore}")
verdict_gate = "DEMONSTRATED" if cap_bore.cpk_ci[0] >= 1.33 else "NOT DEMONSTRATED (lower 95 % bound < 1.33)"
print(f"Contractual Cpk >= 1.33 decision: {verdict_gate} (centring at 12.000 mm raises potential to Cp = {cap_bore.cp:.2f})")

assert pc_pcb.out_of_control.tolist() == [8]
assert all(r.p_value > 0.05 for r in norm_checks.values())
assert cap_bore.cp > 1.40 and cap_bore.cpk_ci[0] < 1.33

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
viz.control_chart(pc_pcb, ax=ax1)
ax1.set_title("")
ax1.set(xlabel="Production day (-)", ylabel="Fraction nonconforming (-)")
plotting.panel_label(ax1, "(a)", "Variable-limit PCB p chart")

viz.capability_plot(bore_mm, 11.95, 12.05, ax=ax2)
ax2.set_title("")
ax2.set(xlabel="Bore diameter (mm)", ylabel="Probability density (1/mm)")
plotting.panel_label(ax2, "(b)", "Precision bore capability")
plt.show()'''),
    md(
            "**How to Read Figure 11.3:** Panel `(a)` plots each day's defective PCB fraction $\\hat p_i = d_i / n_i$ against staircase $\\pm 3\\sqrt{\\bar{p}(1-\\bar{p})/n_i}$ binomial limits that narrow on high-volume days and widen on low-volume days, cleanly flagging the Day 9 solder-reflow spike where $\\hat p_9 = 0.0617 > \\mathrm{UCL}\\mathstrut_9 = 0.0528$ occurs. Panel `(b)` compares the $N = 100$ bore diameter histogram in mm with short-term (dashed cerulean) and overall (solid dark) bell curves inside $\\mathrm{LSL} = 11.95$ mm and $\\mathrm{USL} = 12.05$ mm: although the machine's spread is tight enough for potential capability $\\hat C_p = 1.45$, an $+8$ $\\mu\\mathrm{m}$ mean offset toward $\\mathrm{USL}$ pulls $\\hat C_{pk}$ down to $1.22$ so its lower 95 % confidence bound misses $1.33$ until the boring bar is recentered at 12.000 mm.\n"
            '\n'
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'Control charts and capability indices work in strict sequence: first prove the process is stable over time on a control chart, next check whether the stable distribution follows a bell curve (or needs the skewed methods of Chapter 17), and finally compare the lower confidence bound of $C_{pk}$ against the contractual target.\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: When $P_{pk}$ comes out noticeably smaller than $C_{pk}$ on the same production dataset, what physical behavior on the shop floor does that gap reveal?</strong></summary>\n'
            '\n'
            'Both indices measure distance from $\\bar{x}$ to the nearer specification wall, but $C_{pk}$ divides by short-term within-subgroup scatter $\\hat \\sigma_w$ whereas $P_{pk}$ divides by overall pooled standard deviation $s$. A large ratio $\\hat C_{pk} / \\hat P_{pk} = s / \\hat \\sigma_w > 1$ means the machine cuts tightly from one part to the next, yet its average wanders over hours or shifts (from thermal warm-up, tool wear, or batch-to-batch raw material changes).\n'
            '</details>\n'
            '\n'
            '<details><summary><strong>Self-Check Question 2: Why do the upper and lower control limits on a $p$ chart step inward on days when more boards $n_i$ are inspected?</strong></summary>\n'
            '\n'
            'The binomial standard error of a sample proportion $\\hat p_i = d_i / n_i$ equals $\\sqrt{\\bar{p}(1 - \\bar{p})/n_i}$, which shrinks as $1 / \\sqrt{n_i}$. Inspecting a larger daily batch pins down the true defect rate more tightly, pulling the $\\pm 3\\sigma_i$ noise band closer to the centerline $\\bar{p}$.\n'
            '</details>\n\n'
            '> **Where to Go Next in Volume II (`engstat-advanced`):** Continuous chemical reactors and inline multi-sensor rigs violate the independent, single-number assumption of univariate charts: temperatures carry time-to-time autocorrelation, coupled sensor arrays drift along multivariate directions, and rheometers record entire profiles per batch. Continue to [Vol. II Ch. 01 · Autocorrelated SPC](https://ktwyw.github.io/engstat-advanced/notebooks/autocorrelated-spc), [Vol. II Ch. 02 · Multivariate SPC](https://ktwyw.github.io/engstat-advanced/notebooks/multivariate-spc), [Vol. II Ch. 03 · PCA Sensor Fault Isolation](https://ktwyw.github.io/engstat-advanced/notebooks/pca-fault-diagnosis), and [Vol. II Ch. 04 · Functional Profile Monitoring](https://ktwyw.github.io/engstat-advanced/notebooks/profiles-and-changepoints).'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['11_spc_and_capability'], 1))),
    md(r"""## References

1. **Bissell, A. F.** (1990). How reliable is your capability index? *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, **39**(3), 331–340. https://doi.org/10.2307/2347385
2. **Cryer, J. D., & Ryan, T. P.** (1990). The estimation of sigma for an X chart: $\overline{\mathrm{MR}}/d_2$ or $S/c_4$? *Journal of Quality Technology*, **22**(3), 187–192. https://doi.org/10.1080/00224065.1990.11979238
3. **Lucas, J. M., & Saccucci, M. S.** (1990). Exponentially weighted moving average control schemes: Properties and enhancements. *Technometrics*, **32**(1), 1–12. https://doi.org/10.1080/00401706.1990.10484583
4. **Page, E. S.** (1954). Continuous inspection schemes. *Biometrika*, **41**(1/2), 100–115. https://doi.org/10.1093/biomet/41.1-2.100
5. **Roberts, S. W.** (1959). Control chart tests based on geometric moving averages. *Technometrics*, **1**(3), 239–250. https://doi.org/10.1080/00401706.1959.10489860"""),
]

# ========================================================================================
# 12_measurement_systems
CHAPTERS_10_18['12_measurement_systems'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/12_measurement_systems.ipynb)

# 12 · Gauge R&R: Separating Part Scatter from Instrument Noise

**Prerequisites:** Chapters 09 (Analysis of Variance) and 11 (Control Charts and Process Capability)  ·  **Estimated Study Time:** 60 minutes

Suppose three technicians each measure the same 10 ground steel pins two or three times in randomized order using a handheld digital micrometer, and the 60 or 90 recorded numbers vary. Before trusting that micrometer to sort production parts or feed an SPC chart, we need to split the observed spread into three physical pieces: how much comes from *real diameter differences* from pin to pin, how much comes from *instrument repeatability* when the same person re-measures the exact same pin, and how much comes from *operator reproducibility* when one technician squeezes the micrometer thimble or aligns the anvil slightly differently than another.

Every measurement views the manufacturing process through an instrument and a human procedure. Because independent part variation and gauge noise add as variances via $\sigma_{\mathrm{total}}^2 = \sigma_{\mathrm{part}}^2 + \sigma_{\mathrm{GRR}}^2$, a noisy gauge inflates observed spread, makes a capable machine look incapable, falsely scraps good parts sitting just inside a specification limit, and allows out-of-tolerance parts to slip past final inspection. A crossed *Gauge Repeatability and Reproducibility (Gauge R&R)* study uses two-way analysis of variance (ANOVA) to untangle these variance components and verify whether the measurement system is sharp enough for the job.

### Learning Objectives
- **Conceptual & Statistical:** Split total measurement variance into real part-to-part scatter, equipment repeatability, and operator reproducibility, and link percent Gauge R&R, percent of tolerance, and distinct categories $\mathrm{ndc}$ to false-reject and defect-escape rates.
- **Algorithmic:** Compute two-way ANOVA mean squares on a `(parts, operators, replicates)` study array, pool weak part-by-operator interactions when $p_{PO} > 0.25$, and extract non-negative variance components in plain NumPy and SciPy.
- **Verification:** Match manual variance shares and $\mathrm{ndc}$ to machine precision against `msa.gauge_rr`, and cross-check exact false-reject and defect-escape integrals against 200,000-part Monte Carlo simulation."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, stats
from engstat import msa, spc

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Splitting Reading Scatter with a Crossed Two-Way Model\n'
            '\n'
            'In a crossed study, $p$ representative parts from production are measured by $o$ operators, with each operator measuring each part $r$ times in blinded random order across $p \\times o \\times r$ total readings. Each recorded reading $Y_{ijk}$ on part $i$, operator $j$, and repeat trial $k$ is the sum of the overall average $\\mu$ plus four independent zero-mean random shifts — true part deviation $P_i \\sim \\mathcal{N}(0, \\sigma_P^2)$, steady operator offset $O_j \\sim \\mathcal{N}(0, \\sigma_O^2)$, part-by-operator interaction $\\mathit{PO}\\mathstrut_{ij} \\sim \\mathcal{N}(0, \\sigma_{PO}^2)$ (present if certain tapered or out-of-round parts are trickier for certain operators to seat), and single-trial gauge repeatability noise $\\varepsilon_{ijk} \\sim \\mathcal{N}(0, \\sigma_E^2)$:\n'
            '\n'
            '$$\n'
            'Y_{ijk} = \\mu + P_i + O_j + \\mathit{PO}_{ij} + \\varepsilon_{ijk}.\n'
            '$$\n'
            '\n'
            'Two-way ANOVA computes four mean squares: $\\mathrm{MS}\\mathstrut_E$ from spread across the $r$ repeat tries inside each part–operator cell, $\\mathrm{MS}\\mathstrut_{PO}$ from how operator differences change from part to part, $\\mathrm{MS}\\mathstrut_O$ from differences among the $o$ operator averages (each averaging $p r$ readings), and $\\mathrm{MS}\\mathstrut_P$ from differences among the $p$ part averages (each averaging $o r$ readings). Because averaging across $r$, $p r$, or $o r$ readings magnifies shared group shifts relative to single-reading noise $\\sigma_E^2$, the expected mean squares form a clean ladder:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\mathbb{E}[\\mathrm{MS}_E] &= \\sigma_E^2, \\qquad\n'
            '\\mathbb{E}[\\mathrm{MS}_{PO}] = \\sigma_E^2 + r\\sigma_{PO}^2, \\\\\n'
            '\\mathbb{E}[\\mathrm{MS}_O] &= \\sigma_E^2 + r\\sigma_{PO}^2 + pr\\sigma_O^2, \\qquad\n'
            '\\mathbb{E}[\\mathrm{MS}_P] = \\sigma_E^2 + r\\sigma_{PO}^2 + or\\sigma_P^2.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Stepping up that ladder lets us solve for each variance component by subtraction: for example, $(\\mathrm{MS}\\mathstrut_P - \\mathrm{MS}\\mathstrut_{PO}) / (o r)$ cancels $\\sigma_E^2 + r\\sigma_{PO}^2$ and divides out sample multiplier $o r$ to isolate $\\hat \\sigma_P^2$ (clamped at zero if random noise makes a difference slightly negative). Following standard automotive metrology practice (AIAG MSA, 2010), if the interaction $F$ ratio $F_{PO} = \\mathrm{MS}\\mathstrut_{PO} / \\mathrm{MS}\\mathstrut_E$ has $p$ value $p_{PO} > 0.25$, there is no real part-by-operator interaction, so we pool $\\mathrm{SS}\\mathstrut_{PO}$ and $\\mathrm{SS}\\mathstrut_E$ together into a sharper repeatability estimate $\\mathrm{MS}\\mathstrut_{E,\\mathrm{pool}} = (\\mathrm{SS}\\mathstrut_{PO} + \\mathrm{SS}\\mathstrut_E)/(\\nu_{PO} + \\nu_E)$ and set $\\hat \\sigma_{PO}^2 = 0$.\n'
            '\n'
            '### Three Rulers for Gauge Adequacy and Distinct Categories $\\mathrm{ndc}$\n'
            '\n'
            'Adding equipment repeatability $\\hat \\sigma_{\\mathrm{repeat}}^2 = \\hat \\sigma_E^2$ and human/fixture reproducibility $\\hat \\sigma_{\\mathrm{reprod}}^2 = \\hat \\sigma_O^2 + \\hat \\sigma_{PO}^2$ gives total measurement variance $\\hat \\sigma_{\\mathrm{GRR}}^2 = \\hat \\sigma_{\\mathrm{repeat}}^2 + \\hat \\sigma_{\\mathrm{reprod}}^2$, which combines with real part variance $\\hat \\sigma_P^2$ to form total study variance $\\hat \\sigma_{\\mathrm{total}}^2 = \\hat \\sigma_P^2 + \\hat \\sigma_{\\mathrm{GRR}}^2$.\n'
            '\n'
            'Engineers judge each component $c$ against three distinct denominators, plus a resolution count:\n'
            '1. **Percent Contribution** divides component variance $\\hat \\sigma_c^2$ by total variance $\\hat \\sigma_{\\mathrm{total}}^2$ so all variance shares add cleanly to 100 %.\n'
            '2. **Percent Study Variation** divides standard deviation $\\hat \\sigma_c$ by $\\hat \\sigma_{\\mathrm{total}}$ so the ratio sits in linear physical units (such as millimeters) rather than squared millimeters.\n'
            "3. **Percent of Tolerance** compares the component's $6\\hat \\sigma_c$ spread in the numerator against the customer's drawing window $\\mathrm{USL} - \\mathrm{LSL}$ in the denominator, governing whether the gauge can safely sort parts at final inspection.\n"
            '4. **Number of Distinct Categories** $\\mathrm{ndc}$ scales the signal-to-noise ratio $\\hat \\sigma_P / \\hat \\sigma_{\\mathrm{GRR}}$ by $\\sqrt{2} \\approx 1.41$ and rounds down to count how many non-overlapping confidence buckets the gauge can tell apart across the production stream:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\% \\text{Contribution}_c &= 100\\,\\frac{\\hat{\\sigma}_c^2}{\\hat{\\sigma}_{\\mathrm{total}}^2},\n'
            '\\qquad \\% \\text{Study Var}_c = 100\\,\\frac{\\hat{\\sigma}_c}{\\hat{\\sigma}_{\\mathrm{total}}}, \\\\\n'
            '\\% \\text{Tolerance}_c &= 100\\,\\frac{6\\hat{\\sigma}_c}{\\mathrm{USL} - \\mathrm{LSL}}, \\\\\n'
            '\\mathrm{ndc} &= \\max\\!\\left(1,\n'
            '\\left\\lfloor 1.41\\,\\frac{\\hat{\\sigma}_P}{\\hat{\\sigma}_{\\mathrm{GRR}}} \\right\\rfloor\\right).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Under AIAG guidelines, Gauge R&R below 10 % of study variation (or tolerance) with $\\mathrm{ndc} \\ge 5$ indicates a capable gauge; 10 % to 30 % is acceptable only when risk and replacement cost justify it; and above 30 % requires fixing the instrument or fixture before trusting the data.\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $p, o, r$ | Number of parts, operators, and repeat trials per part–operator pair | counts |\n'
            '| $\\sigma_E^2, \\sigma_O^2, \\sigma_{PO}^2$ | Repeatability, operator offset, and part-by-operator interaction variances | $(\\text{unit})^2$ |\n'
            '| $\\sigma_{\\mathrm{GRR}}, \\sigma_P$ | Combined gauge R&R and true part-to-part standard deviations | physical unit |\n'
            '| $\\mathrm{SV}\\mathstrut_c, \\mathrm{PT}\\mathstrut_c$ | Percent study variation and percent of tolerance for component $c$ | percent |\n'
            '| $\\mathrm{ndc}$ | Number of distinct part categories resolved by the gauge | categories |'
        ),
    md(
            '## Inside the Algorithm: Step by Step in Plain Python\n'
            '\n'
            'Let us write out the crossed two-way ANOVA Gauge R&R calculation directly in NumPy — computing group averages, sums of squares, the $p_{PO} > 0.25$ interaction pooling check, and a quick range cross-check $\\bar{R}/d_2(2)$ — and verify that both pooled and unpooled datasets match `msa.gauge_rr` to machine precision.\n'
            '\n'
            '> **Common Pitfalls and Watch-Outs:**\n'
            '> - **Check Your 3D Array Axis Order `(parts, operators, replicates)`:** `msa.gauge_rr` expects axis `0` to be parts, axis `1` to be operators, and axis `2` to be repeat trials. Accidentally passing `(operators, parts, replicates)` is still a valid 3D array, silently swapping real part variance $\\hat \\sigma_P^2$ with operator bias $\\hat \\sigma_O^2$ and ruining $\\mathrm{ndc}$.\n'
            '> - **Standard Deviations Do Not Add to 100 %:** A gauge with 30 % Study Variation accounts for $0.30^2 = 9$ % of total variance (`% Contribution`), leaving $\\sqrt{1 - 0.09} = 95.4$ % Study Variation for the parts since $30^2 + 95.4^2 = 100^2$. Never expect `% Study Var` rows to sum linearly to 100 %.\n'
            '> - **Why Pool at $\\alpha_{\\mathrm{pool}} = 0.25$ Instead of 0.05:** With 10 parts and 3 operators, the interaction test has only $(10-1)(3-1) = 18$ degrees of freedom. Using a cautious 0.25 cutoff avoids throwing away a real fixture-by-operator interaction too easily.'
        ),
    code(r'''def manual_crossed_grr(y: np.ndarray, pool_alpha: float = 0.25) -> dict:
    # Step 1: Compute grand mean, part means, operator means, and part-by-operator cell means
    p_n, o_n, r_n = y.shape
    grand = float(y.mean())
    part_means = y.mean(axis=(1, 2))
    op_means = y.mean(axis=(0, 2))
    cell_means = y.mean(axis=2)

    # Step 2: Form ANOVA sums of squares and mean squares for Parts, Operators, Interaction, and Error
    ss_p = float(o_n * r_n * np.sum((part_means - grand) ** 2))
    ss_o = float(p_n * r_n * np.sum((op_means - grand) ** 2))
    ss_po = max(0.0, float(r_n * np.sum((cell_means - grand) ** 2)) - ss_p - ss_o)
    ss_e = float(np.sum((y - cell_means[:, :, None]) ** 2))

    df_p, df_o, df_po, df_e = p_n - 1, o_n - 1, (p_n - 1) * (o_n - 1), p_n * o_n * (r_n - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e
    p_po = float(stats.f.sf(ms_po / ms_e, df_po, df_e))

    # Step 3: Pool interaction into repeatability when p_po > 0.25; otherwise keep separate
    if p_po > pool_alpha:
        ms_rep = (ss_po + ss_e) / (df_po + df_e)
        v_rep, v_po = ms_rep, 0.0
        v_op = max(0.0, (ms_o - ms_rep) / (p_n * r_n))
        v_part = max(0.0, (ms_p - ms_rep) / (o_n * r_n))
        pooled = True
    else:
        v_rep = ms_e
        v_po = max(0.0, (ms_po - ms_e) / r_n)
        v_op = max(0.0, (ms_o - ms_po) / (p_n * r_n))
        v_part = max(0.0, (ms_p - ms_po) / (o_n * r_n))
        pooled = False

    # Step 4: Combine repeatability and reproducibility into total GRR and compute ndc
    v_grr = v_rep + v_op + v_po
    ndc = max(1, int(np.floor(1.41 * np.sqrt(v_part) / np.sqrt(v_grr))))
    return {"pooled": pooled, "repeatability": v_rep, "reproducibility": v_op + v_po, "grr": v_grr, "part": v_part, "ndc": ndc}


# Step 5: Test both a pooled dataset (no interaction) and an unpooled dataset (strong interaction)
rng_grr = np.random.default_rng(12)
parts_10 = rng_grr.normal(10.0, 0.30, 10)
Y_pooled = parts_10[:, None, None] + rng_grr.normal(0.0, 0.01, (1, 3, 1)) + rng_grr.normal(0.0, 0.02, (10, 3, 2))
Y_interact = Y_pooled + rng_grr.normal(0.0, 0.035, (10, 3, 1))

man_p, lib_p = manual_crossed_grr(Y_pooled), msa.gauge_rr(Y_pooled)
man_i, lib_i = manual_crossed_grr(Y_interact), msa.gauge_rr(Y_interact)
rbar_est = float(np.ptp(Y_pooled, axis=2).mean() / spc.d2(2))

heading("Verification: From-Scratch Crossed ANOVA vs. engstat.msa.gauge_rr")
print(f"Pooled dataset   (interaction_pooled={lib_p.interaction_pooled}): manual GRR var = {man_p['grr']:.8f}, lib = {lib_p.variance['gauge R&R']:.8f}")
print(f"Unpooled dataset (interaction_pooled={lib_i.interaction_pooled}): manual GRR var = {man_i['grr']:.8f}, lib = {lib_i.variance['gauge R&R']:.8f}")
print(f"Repeatability SD (true 0.0200): range method = {rbar_est:.4f}, ANOVA = {lib_p.sd['repeatability']:.4f}")

assert man_p["pooled"] is True and lib_p.interaction_pooled is True
assert man_i["pooled"] is False and lib_i.interaction_pooled is False
assert np.isclose(man_p["grr"], lib_p.variance["gauge R&R"], rtol=1e-12, atol=0.0)
assert np.isclose(man_i["grr"], lib_i.variance["gauge R&R"], rtol=1e-12, atol=0.0)
assert man_p["ndc"] == lib_p.ndc and man_i["ndc"] == lib_i.ndc'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: How Gauge Noise Creates False Scrap and Defect Escapes

To see what `% Study Var` means in dollars and safety risk, suppose a grinder produces true shaft diameters $X \sim \mathcal{N}(10.00, 0.10^2)$ mm sorted against $\mathrm{LSL} = 9.75$ mm and $\mathrm{USL} = 10.25$ mm (with 1.24 % truly out-of-spec shafts). When final inspection reads $Y = X + E$ with unbiased gauge noise $E \sim \mathcal{N}(0, \sigma_{\mathrm{GRR}}^2)$, shafts sitting near 9.75 or 10.25 mm can get pushed onto the wrong side of the line. Below we integrate the exact probabilities of *false rejects* (good shafts scrapped) and *defect escapes* (out-of-spec shafts shipped) and check them against 200,000 simulated shafts."""),
    code(r'''mu_p, sig_p, lsl_m, usl_m = 10.00, 0.10, 9.75, 10.25


def exact_misclassification(sig_g: float) -> tuple[float, float]:
    def false_reject_integrand(x):
        p_meas_out = stats.norm.cdf(lsl_m, loc=x, scale=sig_g) + stats.norm.sf(usl_m, loc=x, scale=sig_g)
        return p_meas_out * stats.norm.pdf(x, loc=mu_p, scale=sig_p)

    def false_accept_integrand(x):
        p_meas_in = stats.norm.cdf(usl_m, loc=x, scale=sig_g) - stats.norm.cdf(lsl_m, loc=x, scale=sig_g)
        return p_meas_in * stats.norm.pdf(x, loc=mu_p, scale=sig_p)

    fr, _ = integrate.quad(false_reject_integrand, lsl_m, usl_m, epsabs=1e-11)
    fa_lo, _ = integrate.quad(false_accept_integrand, mu_p - 8.0 * sig_p, lsl_m, epsabs=1e-11)
    fa_hi, _ = integrate.quad(false_accept_integrand, usl_m, mu_p + 8.0 * sig_p, epsabs=1e-11)
    return float(fr), float(fa_lo + fa_hi)


rng_mis = np.random.default_rng(120)
x_true_mc = rng_mis.normal(mu_p, sig_p, 200_000)

heading("Case Study 1: Gauge Error vs. Inspection Misclassification Rates")
print(f"{'sigma_GRR (mm)':>14} {'% Study Var':>13} {'Obs SD (mm)':>13} {'False Reject':>14} {'Defect Escape':>15}")
for g_sd in (0.005, 0.020, 0.040, 0.080):
    fr_ex, fa_ex = exact_misclassification(g_sd)
    pct_sv = 100.0 * g_sd / np.hypot(sig_p, g_sd)
    obs_sd = np.hypot(sig_p, g_sd)
    print(f"{g_sd:14.3f} {pct_sv:12.1f}% {obs_sd:13.4f} {100.0 * fr_ex:13.2f}% {100.0 * fa_ex:14.2f}%")

# Cross-check exact quadrature against 200,000-draw Monte Carlo at sigma_GRR = 0.05 mm
y_mc_05 = x_true_mc + rng_mis.normal(0.0, 0.05, x_true_mc.size)
good_mc = (x_true_mc >= lsl_m) & (x_true_mc <= usl_m)
acc_mc = (y_mc_05 >= lsl_m) & (y_mc_05 <= usl_m)
fr_ex_05, fa_ex_05 = exact_misclassification(0.05)
assert abs(float(np.mean(good_mc & ~acc_mc)) - fr_ex_05) < 1.5e-3
assert abs(float(np.mean(~good_mc & acc_mc)) - fa_ex_05) < 1.0e-3

g_grid = np.linspace(0.002, 0.10, 50)
pct_sv_grid = 100.0 * g_grid / np.hypot(sig_p, g_grid)
rates = np.array([exact_misclassification(g) for g in g_grid])

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
ax1.plot(pct_sv_grid, 100.0 * rates[:, 0], color=plotting.COLORS["cobalt"], lw=1.7, label="False rejects (good rejected)")
ax1.plot(pct_sv_grid, 100.0 * rates[:, 1], "--", color=plotting.COLORS["crimson"], lw=1.7, label="Defect escapes (bad accepted)")
ax1.axvline(10.0, color=plotting.COLORS["cerulean"], ls=":", lw=1.2, label="AIAG 10 % / 30 %")
ax1.axvline(30.0, color=plotting.COLORS["cerulean"], ls=":", lw=1.2)
ax1.set(xlabel="Gauge R&R (% of study variation)", ylabel="Total lot fraction (% of parts)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Misclassification vs. %GRR")

sub_idx = np.arange(0, 3500)
xt, ym = x_true_mc[sub_idx], y_mc_05[sub_idx]
g_sub, a_sub = good_mc[sub_idx], acc_mc[sub_idx]
ax2.scatter(xt[g_sub & a_sub], ym[g_sub & a_sub], s=7, color=plotting.COLORS["sky"], alpha=0.45, label="Correct decision")
ax2.scatter(xt[~g_sub & ~a_sub], ym[~g_sub & ~a_sub], s=9, color=plotting.COLORS["muted"], alpha=0.65)
ax2.scatter(xt[g_sub & ~a_sub], ym[g_sub & ~a_sub], s=14, color=plotting.COLORS["cobalt"], label="False reject")
ax2.scatter(xt[~g_sub & a_sub], ym[~g_sub & a_sub], s=18, marker="^", color=plotting.COLORS["crimson"], label="Defect escape")
for lim_v in (lsl_m, usl_m):
    ax2.axvline(lim_v, color=plotting.COLORS["ink"], ls="--", lw=0.9)
    ax2.axhline(lim_v, color=plotting.COLORS["ink"], ls="--", lw=0.9)
ax2.set(xlabel="True part diameter X (mm)", ylabel="Measured reading Y (mm)", ylim=(9.46, 10.50))
ax2.legend(loc="lower right")
plotting.panel_label(ax2, "(b)", "Decision quadrants (45 % GRR)")
plt.show()'''),
    md(r"""**How to Read Figure 12.1:** Panel `(a)` plots the exact lot percentages of false rejects (solid cobalt) and defect escapes (dashed crimson) as Gauge R&R rises from 2 % to 71 % of study variation: inside the AIAG $< 10$ % green zone both error rates stay negligible, whereas past the 30 % line false scrap climbs rapidly and nearly half of the 1.24 % genuinely bad shafts slip past inspection. Panel `(b)` scatters 3500 simulated shafts at $\sigma_{\mathrm{GRR}} = 0.05$ mm (corresponding to 44.7 % study variation) against the true vertical and measured horizontal specification walls: cobalt circles sit vertically inside $[\mathrm{LSL}, \mathrm{USL}]$ yet measure outside (good parts scrapped), while crimson triangles sit outside the true vertical walls yet measure inside (bad parts shipped).

### Case Study 2: Qualifying a Handheld Digital Micrometer Across 10 Pins, 3 Operators, and 3 Trials

Three technicians measure 10 ground steel pins (mean 5.00 mm and part-to-part $\sigma_P = 0.03$ mm) three times each in random order to qualify a handheld digital micrometer against a drawing tolerance width of $\mathrm{USL} - \mathrm{LSL} = 0.20$ mm."""),
    code(r'''rng_mic = np.random.default_rng(18)
pin_true = rng_mic.normal(5.00, 0.03, 10)  # mm
op_offset = np.array([0.000, 0.004, -0.003])  # mm systematic operator technique bias
Y_mic = pin_true[:, None, None] + op_offset[None, :, None] + rng_mic.normal(0.0, 0.0035, (10, 3, 3))

grr_mic = msa.gauge_rr(Y_mic, tolerance=0.20)

heading("Case Study 2: 10 x 3 x 3 Digital Micrometer Gauge R&R")
print(grr_mic)
print(f"Interaction pooled into repeatability (p > 0.25): {grr_mic.interaction_pooled}")

assert grr_mic.percent_study_var["gauge R&R"] < 30.0
assert grr_mic.percent_tolerance["gauge R&R"] < 20.0
assert grr_mic.ndc >= 5

comps = ["gauge R&R", "repeatability", "reproducibility", "part"]
labels_c = ["Gauge R&R", "Repeat.", "Reprod.", "Part"]
x_pos = np.arange(len(comps))
bar_w = 0.26

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
ax1.bar(x_pos - bar_w, [grr_mic.percent_contribution[c] for c in comps], bar_w, color=plotting.COLORS["cobalt"], label="% Contribution")
ax1.bar(x_pos, [grr_mic.percent_study_var[c] for c in comps], bar_w, color=plotting.COLORS["coral"], label="% Study var")
ax1.bar(x_pos + bar_w, [grr_mic.percent_tolerance[c] for c in comps], bar_w, color=plotting.COLORS["cerulean"], label="% Tolerance")
ax1.axhline(10.0, color=plotting.COLORS["ink"], ls=":", lw=1.0)
ax1.axhline(30.0, color=plotting.COLORS["crimson"], ls="--", lw=1.0)
ax1.set_xticks(x_pos, labels_c)
ax1.set_ylabel("Percentage (%)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Variance & tolerance breakdown")

part_ids = np.arange(1, 11)
op_colors = (plotting.COLORS["cobalt"], plotting.COLORS["crimson"], plotting.COLORS["cerulean"])
for op_idx, col_op in enumerate(op_colors):
    cell_m = Y_mic[:, op_idx, :].mean(axis=1)
    cell_lo = cell_m - Y_mic[:, op_idx, :].min(axis=1)
    cell_hi = Y_mic[:, op_idx, :].max(axis=1) - cell_m
    ax2.errorbar(
        part_ids + (op_idx - 1) * 0.12,
        cell_m,
        yerr=[cell_lo, cell_hi],
        fmt="o-",
        ms=4.2,
        lw=1.3,
        capsize=2.2,
        color=col_op,
        label=f"Operator {op_idx + 1}",
    )
ax2.set(xlabel="Part index (-)", ylabel="Micrometer reading (mm)")
ax2.legend(loc="lower right")
plotting.panel_label(ax2, "(b)", "Part-by-operator profiles")
plt.show()'''),
    md(
            "**How to Read Figure 12.2:** Panel `(a)` places the three percentage rulers side by side for total Gauge R&R, repeatability, reproducibility, and real part-to-part differences against the 10 % (dotted) and 30 % (dashed) reference lines: real pin-to-pin variation accounts for over 98 % of variance, while $6\\hat \\sigma_{\\mathrm{GRR}}$ takes up 13.2 % of the 0.20 mm tolerance window and resolves $\\mathrm{ndc} = 12$ distinct categories. Panel `(b)` plots each technician's three-trial average and min-to-max repeat bar across all 10 pins: the three curves track cleanly in parallel (confirming no pin-by-operator interaction), while the steady vertical gap between Operator 2 (crimson) and Operator 3 (cerulean) shows that standardizing ratchet-stop clamping force will trim reproducibility error even further.\n"
            '\n'
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'Gauge R&R evaluates an instrument against two separate jobs: `% Study Variation` and $\\mathrm{ndc}$ tell us whether the gauge can track real process shifts on a control chart, whereas `% of Tolerance` tells us whether the gauge can sort good parts from bad parts against $[\\mathrm{LSL}, \\mathrm{USL}]$.\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: Why can a very accurate micrometer suddenly look terrible — reporting Gauge R&R over 40 % of study variation and $\\mathrm{ndc} = 2$ — if an engineer grabs 10 consecutive parts off a CNC lathe instead of sampling across several shifts?</strong></summary>\n'
            '\n'
            "Ten consecutive parts cut seconds apart are nearly identical, making the study's part-to-part spread $\\hat \\sigma_P$ artificially tiny. Because `% Study Var` divides $\\hat \\sigma_{\\mathrm{GRR}}$ by $\\sqrt{\\hat \\sigma_P^2 + \\hat \\sigma_{\\mathrm{GRR}}^2}$ and $\\mathrm{ndc} = \\lfloor 1.41 \\hat \\sigma_P / \\hat \\sigma_{\\mathrm{GRR}} \\rfloor$, shrinking $\\hat \\sigma_P$ makes `% Study Var` spike and collapses $\\mathrm{ndc}$, even though the micrometer's actual millimeter precision $\\hat \\sigma_{\\mathrm{GRR}}$ and `% of Tolerance` did not worsen at all.\n"
            '</details>\n'
            '\n'
            "<details><summary><strong>Self-Check Question 2: Why can't you use a crossed Gauge R&R layout for weld pull-out strength or burst-pressure testing, and what study design replaces it?</strong></summary>\n"
            '\n'
            'Destructive tests break the specimen on the very first pull, so no operator can re-measure the exact same physical part a second time. Instead, a *nested* Gauge R&R design assigns matched specimens cut from homogeneous material batches to single operators, estimating batch-to-batch and within-operator variance at the price of giving up a separate part-by-operator interaction term.\n'
            '</details>'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['12_measurement_systems'], 1))),
    md(r"""## References

1. **AIAG** (2010). *Measurement Systems Analysis (MSA) Reference Manual* (4th ed.). Automotive Industry Action Group, Southfield, MI.
2. **Montgomery, D. C.** (2019). *Introduction to Statistical Quality Control* (8th ed.). Wiley. ISBN 978-1-119-39930-8.
3. **NIST/SEMATECH** (2012). *e-Handbook of Statistical Methods* (Section 2.4: Gauge R&R Studies). National Institute of Standards and Technology. https://doi.org/10.18434/M32189
4. **Satterthwaite, F. E.** (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*, **2**(6), 110–114. https://doi.org/10.2307/3002019"""),
]

# ========================================================================================
# 13_reliability
CHAPTERS_10_18['13_reliability'] = [
    md(
            '[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/13_reliability.ipynb)\n'
            '\n'
            '# 13 · Reliability and Lifetimes with Unfailed Survivors\n'
            '\n'
            '**Prerequisites:** Chapters 02 (Probability Distributions) and 03 (Confidence Intervals)  ·  **Estimated Study Time:** 65–75 minutes\n'
            '\n'
            'Suppose 12 roller bearings run on an endurance test rig for up to 3500 hours. Eight bearings fail by raceway spalling at recorded hours, while four bearings have *not* failed yet — two were pulled off undamaged for metallurgical inspection at 2200 and 2400 hours, one at 3100 hours, and the last is still spinning smoothly when the test rig has to be shut down at 3500 hours. How long can we promise customers that 90 % of these bearings will survive (their $B_{10}$ life)?\n'
            '\n'
            'Those four unfailed survivors are *right-censored* observations (often called *suspensions*): we do not know their exact failure hour, only that each bearing lasted *longer* than its recorded stop time. Handling those four survivors wrong ruins the lifetime estimate in either direction: deleting the four survivors throws away your longest-running hardware and makes $B_{10}$ life look artificially short, whereas typing their stop times in as if all four failed right when pulled also understates true life and distorts the failure-rate slope. Right-censored likelihood and Kaplan–Meier survival curves credit every failed unit at its exact failure hour and every survivor for lasting past its stop hour. Along the way, the fitted Weibull shape parameter $\\beta$ tells us *why* parts are failing physically:\n'
            '- $\\beta < 1$ **(Infant mortality):** Early manufacturing or assembly defects fail quickly, while surviving units experience a *falling* failure rate with age (where factory burn-in helps).\n'
            '- $\\beta = 1$ **(Random shocks):** Constant failure rate — an old unfailed unit is no more and no less likely to fail in the next hour than a brand-new spare (exponential lifetimes).\n'
            '- $\\beta > 1$ **(Mechanical wear-out):** Fatigue, corrosion, or spalling damages parts progressively, driving an *increasing* failure rate that justifies scheduled replacement before $B_{10}$ life.\n'
            '\n'
            '### Learning Objectives\n'
            '- **Conceptual & Statistical:** Interpret Weibull shape $\\beta$ and characteristic life $\\eta$ physically, explain why discarding or mislabeling right-censored survivors biases $B_{10}$ life, and build assumption-free Kaplan–Meier survival curves and zero-failure test plans.\n'
            '- **Algorithmic:** Solve the overflow-safe 1D right-censored Weibull maximum-likelihood equation, propagate log-parameter uncertainty into a positive 95 % confidence interval for $B_{10}$, and step through the Kaplan–Meier survival product in NumPy and SciPy.\n'
            '- **Verification:** Match censored Weibull estimates, $B_{10}$ confidence intervals (`b_life_ci`), rank-regression fits, Kaplan–Meier curves, and exponential MTBF bounds (`mtbf_ci`) against `engstat.reliability`.'
        ),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special, stats
from engstat import reliability as rel, viz

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Weibull Survival, Instantaneous Failure Rate, and $B_p$ Life\n'
            '\n'
            'A positive component lifetime $T > 0$ follows a two-parameter Weibull distribution (Weibull, 1951) governed by a dimensionless shape slope $\\beta > 0$ and a *characteristic life* $\\eta > 0$ (the operating time at which $1 - e^{-1} \\approx 63.2$ % of the population has failed).\n'
            '\n'
            'Three formulas link $(\\beta, \\eta)$ directly to engineering maintenance decisions. First, *reliability* $R(t) = P(T > t)$ gives the fraction of parts still surviving at age $t$. Second, the *hazard rate* $h(t) = f(t)/R(t)$ measures the instantaneous failure rate per hour *among units still alive at age* $t$ (falling with $t$ when $\\beta < 1$ holds, flat at $1/\\eta$ when $\\beta = 1$ holds, and climbing with $t$ when $\\beta > 1$ holds). Third, setting cumulative failure $1 - R(B_p) = p / 100$ and solving for time gives the $B_p$ *life* — the hours by which $p$ % of units fail (such as $B_{10}$ for 10 % failure):\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'R(t) &= \\exp\\!\\left[-\\left(\\frac{t}{\\eta}\\right)^\\beta\\right], \\qquad\n'
            'h(t) = \\frac{\\beta}{\\eta}\\left(\\frac{t}{\\eta}\\right)^{\\beta - 1}, \\\\\n'
            'B_p &= \\eta\\,\\bigl[-\\ln(1 - p/100)\\bigr]^{1/\\beta}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            '### Right-Censored Maximum Likelihood Without Floating-Point Overflow\n'
            '\n'
            'In a life test of $n$ units, each unit $i$ ends with a recorded operating time $t_i$ and a status flag $\\delta_i$ (equal to 1 if unit $i$ failed at $t_i$, or 0 if unit $i$ was still running unfailed at $t_i$ stop time). Each of the $r = \\sum_{i=1}^n \\delta_i$ failed units contributes its probability density $f(t_i) = h(t_i) R(t_i)$ to the joint likelihood, whereas each unfailed survivor contributes its survival probability $P(T_i > t_i) = R(t_i)$. Taking the natural logarithm adds those contributions into the right-censored log-likelihood — notice that only the $r$ actual failures enter the first three terms, whereas *all* $n$ operating times (failures and survivors alike) enter the final accumulated-exposure sum:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\ell(\\beta, \\eta) &= r\\ln\\beta - r\\beta\\ln\\eta\n'
            '{}+ (\\beta - 1)\\sum_{i=1}^n \\delta_i \\ln t_i\n'
            '{}- \\sum_{i=1}^n \\left(\\frac{t_i}{\\eta}\\right)^\\beta.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Computing $t_i^\\beta$ directly in raw hours around $t_i \\approx 3500$ h overflows double-precision arithmetic if a root-finder probes $\\beta > 80$. Dividing every time by the longest observed run $t_{\\max}$ via shifted log-times $u_i = \\ln(t_i / t_{\\max}) \\le 0$ keeps $e^{\\beta u_i} \\in (0, 1]$ safe for every $\\beta > 0$. Solving $\\partial \\ell / \\partial \\eta = 0$ analytically gives $\\hat{\\eta}(\\beta) = t_{\\max}\\bigl(\\frac{1}{r}\\sum_{i=1}^n e^{\\beta u_i}\\bigr)^{1/\\beta}$, reducing the fit to a single strictly decreasing root equation $g(\\beta) = 0$ where the average log-age of the $r$ failures balances the exposure-weighted log-age of all $n$ units:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'g(\\beta) &= \\frac{1}{\\beta} + \\frac{1}{r}\\sum_{i : \\delta_i = 1} u_i\n'
            '{}- \\frac{\\sum_{i=1}^n u_i e^{\\beta u_i}}{\\sum_{i=1}^n e^{\\beta u_i}} = 0.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Once $(\\hat{\\beta}, \\hat{\\eta})$ are found, evaluating the $2 \\times 2$ curvature (second-derivative) matrix of ${-\\ell}$ with respect to $(\\ln\\beta, \\ln\\eta)$ and inverting it gives the uncertainty covariance matrix $\\boldsymbol{\\Sigma}\\mathstrut_{\\log}$, which propagates linearly onto $\\ln B_p = \\ln\\eta + \\frac{1}{\\beta}\\ln[-\\ln(1 - p/100)]$ and exponentiates back into strictly positive confidence bounds for $B_p$.\n'
            '\n'
            '### Assumption-Free Kaplan–Meier Survival and Zero-Failure Test Hours\n'
            '\n'
            "When we monitor a field fleet without wanting to assume a Weibull shape in advance, Kaplan & Meier (1958) estimate survival step by step at each distinct observed failure time $t_{(1)} < \\dots < t_{(m)}$. Just before time $t_{(j)}$, $n_j$ units are still running and under active observation (*at risk* with $t_i \\ge t_{(j)}$ hours), and $d_j$ of them fail at $t_{(j)}$, leaving conditional survival fraction $1 - d_j / n_j$ across that step. Multiplying those step survival fractions up to age $t$ gives $\\hat{S}(t)$, while Greenwood's sum adds the binomial step variances as risk-set count $n_j$ thins out over time:\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\hat{S}(t) &= \\prod_{j : t_{(j)} \\le t} \\left(1 - \\frac{d_j}{n_j}\\right), \\\\\n'
            '\\widehat{\\mathrm{Var}}\\bigl[\\ln\\hat{S}(t)\\bigr]\n'
            '&= \\sum_{j : t_{(j)} \\le t} \\frac{d_j}{n_j(n_j - d_j)}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Finally, for electronic or random-shock hardware known to have a constant failure rate with $\\beta = 1$ and Mean Time Between Failures $\\mathrm{MTBF} = \\theta$ that accumulates $T = \\sum_{i=1}^n t_i$ total unit-hours with $r$ failures in a fixed-time test, the exact one-sided $100C$ % lower confidence bound on MTBF is $\\theta_L = 2T / \\chi^2_{C, 2r+2}$. In the common qualification case of *zero failures* where $r = 0$ and $\\chi^2_{C, 2} = -2\\ln(1 - C)$ apply, proving $\\theta \\ge \\theta_0$ at confidence $C$ requires accumulating $T \\ge -\\theta_0 \\ln(1 - C)$ total unit-hours.\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $\\beta, \\eta$ | Weibull shape slope and 63.2 % characteristic life | dimensionless, time |\n'
            '| $B_p$ | Operating age by which $p$ % of units fail (90 % survive at $B_{10}$ life) | h or years |\n'
            '| $\\delta_i, r$ | Failure flag (1 failed, 0 right-censored survivor) and total failures | count |\n'
            '| $\\hat{S}(t), n_j, d_j$ | Kaplan–Meier survival estimate, units at risk, and failures at $t_{(j)}$ | dimensionless, counts |\n'
            '| $T, \\theta$ | Total accumulated unit-hours and exponential MTBF | unit-hours, h |'
        ),
    md(
            '## Inside the Algorithm: Step by Step in Plain Python\n'
            '\n'
            'Below we fit the 12-bearing dataset (comprising 8 spalling failures and 4 unfailed survivors) from scratch in Python — solving the overflow-safe 1D equation $g(\\beta) = 0$ with `brentq`, computing the $2 \\times 2$ log-parameter covariance matrix to build a 95 % confidence interval for $B_{10}$, and stepping through the Kaplan–Meier product — before verifying exact agreement with `engstat.reliability`.\n'
            '\n'
            '> **Common Pitfalls and Watch-Outs:**\n'
            '> - **Divide by $t_{\\max}$ Before Raising Times to Power $\\beta$:** Forming $t_i^\\beta$ directly on 3500-hour data overflows 64-bit floating-point numbers during root bracketing; working with $u_i = \\ln(t_i / t_{\\max}) \\le 0$ keeps every exponential bounded between 0 and 1.\n'
            '> - **Build Confidence Intervals on $\\ln B_{10}$, Not Raw $B_{10}$:** With only 8 failures, a symmetric interval $\\hat B_{10} \\pm 1.96 \\mathrm{SE}(\\hat B_{10})$ can dip below zero hours. Computing the interval on $\\ln \\hat B_{10}$ and taking $\\exp(\\cdot)$ guarantees positive physical hours and much better small-sample accuracy.\n'
            "> - **Plain Median Ranks Need Adjustment When Survivors Leave Early:** Bénard's simple plotting ranks $F_i = (i - 0.3)/(n + 0.4)$ assume all $n$ parts failed. When an unfailed bearing is removed at 2200 h before another bearing fails at 2400 h, Johnson's (1964) adjusted rank increments must step over the missing survivor (`rel.adjusted_ranks`)."
        ),
    code(r'''hours_brg = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
failed_brg = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=bool)

# Step 1: Normalize operating hours by tmax so u_i = ln(t_i / tmax) <= 0 cannot overflow
tmax = float(hours_brg.max())
u_vec = np.log(hours_brg / tmax)
r_fail = int(failed_brg.sum())
uf_bar = float(u_vec[failed_brg].mean())


# Step 2: Solve the 1D profile score equation g(beta) = 0 and recover characteristic life eta
def score_beta(b: float) -> float:
    w = np.exp(b * u_vec)
    return 1.0 / b + uf_bar - float(np.dot(u_vec, w) / np.sum(w))


beta_manual = float(optimize.brentq(score_beta, 0.2, 20.0, xtol=1e-14, rtol=1e-14))
w_opt = np.exp(beta_manual * u_vec)
s0_opt = float(np.sum(w_opt))
log_s0_r = float(np.log(s0_opt / r_fail))
eta_manual = float(tmax * np.exp(log_s0_r / beta_manual))

# Step 3: Invert the 2x2 log-parameter curvature matrix to get a positive 95 % CI for B10 life
p_w = w_opt / s0_opt
bv = beta_manual * u_vec - log_s0_r
i11 = r_fail * (1.0 + float(np.dot(bv * bv, p_w)))
i12 = -r_fail * beta_manual * float(np.dot(bv, p_w))
i22 = r_fail * beta_manual**2
cov_log_manual = np.array([[i22, -i12], [-i12, i11]]) / (i11 * i22 - i12**2)

c10 = float(np.log(-np.log1p(-0.10)))
b10_manual = float(eta_manual * np.exp(c10 / beta_manual))
grad_b10 = np.array([-c10 / beta_manual, 1.0])
se_log_b10 = float(np.sqrt(grad_b10 @ cov_log_manual @ grad_b10))
z975 = float(stats.norm.ppf(0.975))
b10_ci_manual = (b10_manual * np.exp(-z975 * se_log_b10), b10_manual * np.exp(z975 * se_log_b10))

mle_lib = rel.weibull_fit(hours_brg, failed_brg, method="mle")

# Step 4: Multiply conditional survival steps (1 - d_j / n_j) for the Kaplan-Meier curve
km_lib = rel.kaplan_meier(hours_brg, failed_brg)
s_km, km_manual = 1.0, []
for t_u in np.unique(hours_brg[failed_brg]):
    n_risk = int(np.sum(hours_brg >= t_u))
    d_cnt = int(np.sum((hours_brg == t_u) & failed_brg))
    s_km *= 1.0 - d_cnt / n_risk
    km_manual.append(s_km)

# Step 5: Verify machine-precision agreement with engstat.reliability
heading("Verification: Censored Weibull MLE & Kaplan-Meier vs. engstat.reliability")
print(f"Manual (beta, eta) = ({beta_manual:.8f}, {eta_manual:.4f} h) | lib = ({mle_lib.beta:.8f}, {mle_lib.eta:.4f} h)")
print(f"Manual B10 95 % CI = [{b10_ci_manual[0]:.2f}, {b10_ci_manual[1]:.2f}] h | lib = [{mle_lib.b_life_ci(10)[0]:.2f}, {mle_lib.b_life_ci(10)[1]:.2f}] h")
print(f"Max Kaplan-Meier survival discrepancy : {np.max(np.abs(np.array(km_manual) - km_lib.survival)):.3e}")

assert np.isclose(beta_manual, mle_lib.beta, rtol=1e-12, atol=0.0)
assert np.isclose(eta_manual, mle_lib.eta, rtol=1e-12, atol=0.0)
assert np.allclose(b10_ci_manual, mle_lib.b_life_ci(10), rtol=1e-12, atol=0.0)
assert np.allclose(km_manual, km_lib.survival, rtol=1e-14, atol=0.0)'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: Physical Failure-Rate Shapes and the Bias from Throwing Out Survivors

First, we plot the three physical failure-rate regimes for infant mortality at $\beta = 0.5$, random shocks at $\beta = 1.0$, and wear-out at $\beta = 3.0$. Alongside them, we simulate 400 separate 20-unit endurance tests stopped at 800 hours (drawn from a wear-out population with $\beta = 2.0$, $\eta = 1000$ h, and true $B_{10} = 324.6$ h) to see how badly throwing away the unfailed 800-hour survivors biases the estimated $B_{10}$ life."""),
    code(r'''rng_sim = np.random.default_rng(13)
true_b10 = float(1000.0 * (-np.log(0.90)) ** 0.5)
b10_censored_mle, b10_failures_only = [], []
for _ in range(400):
    lifetimes = rng_sim.weibull(2.0, 20) * 1000.0
    t_obs = np.minimum(lifetimes, 800.0)
    f_obs = lifetimes < 800.0
    if int(f_obs.sum()) < 3:
        continue
    b10_censored_mle.append(rel.weibull_fit(t_obs, f_obs).b_life(10))
    b10_failures_only.append(rel.weibull_fit(t_obs[f_obs]).b_life(10))

med_ok = float(np.median(b10_censored_mle))
med_bad = float(np.median(b10_failures_only))

heading("Case Study 1: Monte Carlo Verification of Right-Censoring Bias (400 Tests)")
print(f"True population B10 life             : {true_b10:.1f} h")
print(f"Right-censored MLE median B10        : {med_ok:.1f} h (bias {med_ok - true_b10:+.1f} h)")
print(f"Failures-only fit median B10 (wrong) : {med_bad:.1f} h (bias {med_bad - true_b10:+.1f} h)")

assert abs(med_ok - true_b10) < 20.0
assert true_b10 - med_bad > 50.0

t_norm = np.linspace(0.02, 2.6, 260)
fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
for b_val, col_b, lbl_b in (
    (0.5, plotting.COLORS["cobalt"], r"$\beta = 0.5$ (infant)"),
    (1.0, plotting.COLORS["cerulean"], r"$\beta = 1.0$ (random)"),
    (3.0, plotting.COLORS["crimson"], r"$\beta = 3.0$ (wear-out)"),
):
    wf = rel.WeibullFit(b_val, 1.0, "exact")
    ax1.plot(t_norm, wf.hazard(t_norm), color=col_b, lw=1.7, label=lbl_b)
ax1.set(ylim=(0.0, 4.8), xlabel=r"Normalized age $t / \eta$ (-)", ylabel=r"Dimensionless hazard $\eta\,h(t)$ (-)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Weibull hazard-rate regimes")

bins_b10 = np.linspace(120.0, 560.0, 26)
ax2.hist(b10_failures_only, bins=bins_b10, density=True, color=plotting.COLORS["coral"], alpha=0.60, edgecolor=plotting.COLORS["crimson"], lw=0.7, label="Failures only (biased)")
ax2.hist(b10_censored_mle, bins=bins_b10, density=True, color=plotting.COLORS["sky"], alpha=0.62, edgecolor=plotting.COLORS["cobalt"], lw=0.7, label="Censored MLE")
ax2.axvline(true_b10, color=plotting.COLORS["ink"], ls="--", lw=1.4, label=f"True B10 = {true_b10:.0f} h")
ax2.set(xlabel=r"Estimated $B_{10}$ life (h)", ylabel="Probability density (1/h)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Bias from discarding suspensions")
plt.show()'''),
    md(
            '**How to Read Figure 13.1:** Panel `(a)` plots the dimensionless instantaneous failure rate $\\eta h(t) = \\beta (t/\\eta)^{\\beta-1}$ against normalized age $t/\\eta$, contrasting early burn-in decay at $\\beta = 0.5$ (cobalt), age-independent random shocks at $\\beta = 1.0$ (cerulean), and accelerating mechanical wear-out at $\\beta = 3.0$ (crimson). Panel `(b)` compares the 400-test histograms of estimated $\\hat B_{10}$ life when tests stop at 800 hours: throwing out the unfailed 800-hour survivors shifts the coral histogram roughly 60 hours too low (264 h median vs. true 325 h dashed line), whereas right-censored MLE (sky blue) stays centered right on the true $B_{10}$ life.\n'
            '\n'
            '### Case Study 2: Bearing $B_{10}$ Life, Field Pump Survival, and Zero-Failure Qualification\n'
            '\n'
            'We now finish our 12-bearing analysis (comparing censored MLE against adjusted-rank regression and the two naive survivor mistakes), track 3-year survival across 60 centrifugal pumps installed at staggered dates in field service via Kaplan–Meier, and compute how many unit-hours a zero-failure bench test must run to demonstrate $\\mathrm{MTBF} \\ge 5000$ h.'
        ),
    code(r'''rr_brg = rel.weibull_fit(hours_brg, failed_brg, method="rank_regression")
b10_mle = mle_lib.b_life(10)
b10_lo, b10_hi = mle_lib.b_life_ci(10, conf=0.95)
b10_drop = rel.weibull_fit(hours_brg[failed_brg]).b_life(10)
b10_as_fail = rel.weibull_fit(hours_brg).b_life(10)

# Staggered-entry field fleet of 60 centrifugal pumps (years in service)
rng_pump = np.random.default_rng(20)
pump_life = rng_pump.weibull(1.6, 60) * 5.0
pump_window = rng_pump.uniform(0.5, 6.0, 60)
t_pump = np.minimum(pump_life, pump_window)
f_pump = pump_life <= pump_window
km_pump = rel.kaplan_meier(t_pump, f_pump)
w_pump = rel.weibull_fit(t_pump, f_pump)
idx_3y = int(np.searchsorted(km_pump.time, 3.0, side="right") - 1)

# Exponential time-terminated MTBF and zero-failure demonstration test
# Note: two-sided conf=0.80 places 10 % in each tail, so mtbf_lo80 is the exact one-sided 90 % lower MTBF bound
mtbf_est, (mtbf_lo80, mtbf_hi80) = rel.mtbf_ci(12_000.0, failures=3, conf=0.80, time_terminated=True)
_, (zero_lo90, _) = rel.mtbf_ci(5000.0 * (-np.log(1.0 - 0.90)), failures=0, conf=0.90)

heading("Case Study 2: Bearing Life, Pump Fleet Survival & MTBF Demonstration")
print(mle_lib)
print(f"  B10 95 % delta-method CI          : [{b10_lo:.0f}, {b10_hi:.0f}] h")
print(f"  Johnson-Bénard rank regression    : beta = {rr_brg.beta:.3f}, eta = {rr_brg.eta:.0f} h, B10 = {rr_brg.b_life(10):.0f} h")
print(f"  Suspensions discarded / as failed : B10 = {b10_drop:.0f} h / {b10_as_fail:.0f} h (vs. {b10_mle:.0f} h censored MLE)")
print(f"\nPump fleet ({int(f_pump.sum())} failures, {int((~f_pump).sum())} running): KM S(3 yr) = {km_pump.survival[idx_3y]:.3f} [{km_pump.lower[idx_3y]:.3f}, {km_pump.upper[idx_3y]:.3f}], Weibull = {w_pump.reliability(3.0):.3f}")
print(f"Exponential test (3 failures in 12,000 h): MTBF = {mtbf_est:.0f} h, 90 % lower bound = {mtbf_lo80:.0f} h")
for conf_d in (0.80, 0.90, 0.95):
    req_h = -5000.0 * np.log(1.0 - conf_d)
    print(f"  Zero-failure demo for MTBF >= 5000 h at {conf_d:.0%} confidence: {req_h:,.0f} unit-hours")

assert mle_lib.beta > 2.5 and b10_lo < b10_mle < b10_hi
assert b10_drop < b10_mle and np.isclose(zero_lo90, 5000.0, rtol=1e-12)

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.5)
viz.weibull_plot(hours_brg, failed_brg, fit=mle_lib, ax=ax1)
ax1.set_xlabel("Operating time to failure (h)")
plotting.panel_label(ax1, "(a)", "Bearing Weibull plot (censored)")

t_step = np.r_[0.0, km_pump.time]
s_step = np.r_[1.0, km_pump.survival]
ax2.step(t_step, s_step, where="post", color=plotting.COLORS["cobalt"], lw=1.7, label="Kaplan-Meier")
ax2.fill_between(
    t_step,
    np.r_[1.0, km_pump.lower],
    np.r_[1.0, km_pump.upper],
    step="post",
    color=plotting.COLORS["sky"],
    alpha=0.45,
    label="95 % Greenwood CI",
)
t_grid_p = np.linspace(0.0, float(t_pump.max()), 200)
ax2.plot(t_grid_p, w_pump.reliability(t_grid_p), "--", color=plotting.COLORS["crimson"], lw=1.6, label="Weibull MLE")
ax2.plot(
    t_pump[~f_pump],
    np.interp(t_pump[~f_pump], t_step, s_step),
    "|",
    color=plotting.COLORS["ink"],
    ms=7.5,
    mew=1.1,
    label="Right-censored",
)
ax2.set(xlabel="Service time (years)", ylabel="Survival probability S(t) (-)", ylim=(0.0, 1.04))
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Field pump survival curve")
plt.show()'''),
    md(
            "**How to Read Figure 13.2:** Panel `(a)` places the 8 failed bearings on Weibull probability scales (using Johnson's adjusted plotting positions to credit the 4 unfailed bearings) alongside the right-censored maximum-likelihood line: the steep slope $\\hat{\\beta} = 3.36 > 1$ confirms fatigue spalling wear-out with $\\hat B_{10} = 1499$ h, whereas discarding survivors understates $B_{10}$ by nearly 100 hours down to 1402 h. Panel `(b)` tracks the 60-pump field fleet in service years: the cobalt Kaplan–Meier staircase steps downward only at observed pump failures while vertical black ticks mark active unfailed pumps leaving the risk set at their current service age, closely matching the smooth dashed crimson Weibull curve inside the shaded 95 % Greenwood band.\n"
            '\n'
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'Reliability analysis separates *diagnosing the failure physics* (reading $\\hat{\\beta}$ and checking linearity on a Weibull probability plot) from *setting safe warranty and overhaul intervals* (using the lower confidence bound on $B_{10}$ or $S(t)$ rather than the bare point estimate).\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: Why does preventive scheduled replacement waste money — or even make breakdowns *worse* — when a Weibull study shows $\\hat{\\beta} \\le 1$?</strong></summary>\n'
            '\n'
            'At $\\beta = 1$, the failure rate $h(t) = 1/\\eta$ is completely flat with age: a veteran component still running after 3000 hours has the exact same chance of failing in the next hour as a brand-new spare pulled out of a box. Worse yet, when $\\beta < 1$ (infant mortality), surviving field units have already outlived early manufacturing defects and carry a *lower* failure rate than fresh spares, so swapping them out on a calendar schedule actively causes more breakdowns.\n'
            '</details>\n'
            '\n'
            '<details><summary><strong>Self-Check Question 2: A zero-failure exponential qualification plan requires 11,513 total unit-hours to prove $\\mathrm{MTBF} \\ge 5000$ h at 90 % confidence. Under what physical condition is testing 23 units for 501 hours NOT equivalent to testing 5 units for 2303 hours?</strong></summary>\n'
            '\n'
            'Trading more test units $n$ for shorter test hours $t$ at constant $T = n t$ assumes a memoryless constant failure rate with $\\beta = 1$. If the hardware actually fails by mechanical wear-out with $\\beta \\approx 3$ around 2000 hours, running 23 units for only 501 hours stops the test before fatigue damage ever wakes up, passing a wear-out design that will fail early in customer hands.\n'
            '</details>\n\n'
            '> **Where to Go Next in Volume II (`engstat-advanced`):** When failures are only discovered between periodic inspections, accelerated by elevated temperature or voltage, tracked via continuous wear paths, repaired repeatedly in a fleet, or qualified with zero failures under wear-out shapes where $\\beta > 1$ holds, continue to [Vol. II Ch. 05 · Interval Censoring and Competing Risks](https://ktwyw.github.io/engstat-advanced/notebooks/interval-censoring-competing-risks), [Vol. II Ch. 06 · Accelerated Life Testing](https://ktwyw.github.io/engstat-advanced/notebooks/accelerated-life-testing), [Vol. II Ch. 07 · Degradation and RUL](https://ktwyw.github.io/engstat-advanced/notebooks/degradation-and-rul), [Vol. II Ch. 08 · Repairable Systems](https://ktwyw.github.io/engstat-advanced/notebooks/repairable-systems), and [Vol. II Ch. 13 · Bayesian Inference and Zero-Failure Weibayes](https://ktwyw.github.io/engstat-advanced/notebooks/bayesian-reliability).'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['13_reliability'], 1))),
    md(r"""## References

1. **Bénard, A., & Bos-Levenbach, E. C.** (1953). Het uitzetten van waarnemingen op waarschijnlijkheidspapier. *Statistica Neerlandica*, **7**(3), 163–173. https://doi.org/10.1111/j.1467-9574.1953.tb00821.x
2. **Johnson, L. G.** (1964). *The Statistical Treatment of Fatigue Experiments*. Elsevier, Amsterdam.
3. **Kaplan, E. L., & Meier, P.** (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, **53**(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452
4. **Meeker, W. Q., Escobar, L. A., & Pascual, F. G.** (2022). *Statistical Methods for Reliability Data* (2nd ed.). Wiley. ISBN 978-1-118-11545-9.
5. **Weibull, W.** (1951). A statistical distribution function of wide applicability. *Journal of Applied Mechanics*, **18**(3), 293–297. https://doi.org/10.1115/1.4010337"""),
]

# ========================================================================================
# 14_measurement_uncertainty
CHAPTERS_10_18['14_measurement_uncertainty'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/14_measurement_uncertainty.ipynb)

# 14 · Propagating Measurement Uncertainty Through Formulas

**Prerequisites:** Chapters 02 (Probability Distributions) and 03 (Confidence Intervals)  ·  **Estimated Study Time:** 60–75 minutes

Suppose you determine the density of a machined metal cylinder from its mass $m$, diameter $d$, and height $h$ through $\rho = 4m / (\pi d^2 h)$. Your lab balance has repeatability scatter across six weighings, and your caliper has both a digital resolution limit and a calibration tolerance. How uncertain is the final density $\rho$, and if you have budget to upgrade one instrument, why does a 1 % uncertainty in diameter $d$ hurt *twice as much* in standard uncertainty (and *four times as much* in variance) as an equal 1 % uncertainty in mass $m$ or height $h$?

The answer sits right in the exponent of $d^2$: changing mass by 1 % nudges $\rho$ by 1 %, whereas changing diameter by 1 % nudges $\rho$ by 2 % because diameter enters squared. The international *Guide to the Expression of Uncertainty in Measurement* (JCGM 100:2008, universally called the *GUM*) turns this local-slope intuition into a transparent uncertainty budget that combines statistical repeat-reading errors (*Type A*) with calibration-certificate bounds (*Type B*) — including extra error when two dimensions share the same caliper. And when an input uncertainty is wide enough that the physical formula bends noticeably across the error bar (such as electrical power $P = V^2 / R$ or orifice flow rate $Q \propto \sqrt{\Delta P}$ at low pressure drop), JCGM 101 Monte Carlo propagation pushes random draws directly through the exact formula to catch mean shifts and skewed error bars that flat tangent lines miss.

### Learning Objectives
- **Conceptual & Statistical:** Build GUM uncertainty budgets combining repeat-reading (*Type A*), calibration-bound (*Type B*), and correlated inputs, interpret variance percentage shares to guide instrument upgrades, and spot strongly curved formulas that need a Monte Carlo check.
- **Algorithmic:** Compute finite-difference sensitivity slopes $c_i = \partial f / \partial x_i$, combine correlated uncertainties via matrix multiplication, evaluate effective degrees of freedom for 95 % expanded uncertainty $\pm U$, and find shortest 95 % Monte Carlo intervals in NumPy and SciPy.
- **Verification:** Match numerical slopes against exact calculus derivatives on $\rho = 4m/(\pi d^2 h)$, verify uncertainty budgets against `uncertainty.propagate`, and confirm shortest 95 % Monte Carlo intervals against `uncertainty.monte_carlo`."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from engstat import uncertainty as unc

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(r"""## Physical Principles and Statistical Formulation

### Slope Propagation and Correlated Inputs (The GUM Rule)

Let an output quantity $Y = f(X_1, \dots, X_m)$ depend smoothly on $m$ measured inputs estimated at $\mathbf{x} = (x_1, \dots, x_m)^{\mathsf{T}}$ with standard uncertainties $\mathbf{u} = (u(x_1), \dots, u(x_m))^{\mathsf{T}}$. Approximating $f$ locally by its tangent plane around $\mathbf{x}$ multiplies each input's wiggle $u(x_i)$ by its *sensitivity slope* $c_i = \partial f / \partial x_i \rvert_{\mathbf{x}}$ to convert input units into output units.

When all $m$ instruments are independent, output variances add as a sum of squares $\sum_{i=1}^m c_i^2 u^2(x_i)$. If two inputs share a common systematic error (for instance, measuring both cylinder diameter $d$ and height $h$ with the same caliper), their correlation $r_{ij} \in [-1, +1]$ adds pairwise cross-terms $2 c_i c_j r_{ij} u(x_i) u(x_j)$, written compactly with correlation matrix $\mathbf{R} = [r_{ij}]$ as (JCGM 100:2008, Clause 5.2):

$$
\begin{aligned}
u_c^2(y) &= \sum_{i=1}^m c_i^2 u^2(x_i)
{}+ 2\sum_{i=1}^{m-1}\sum_{j=i+1}^m c_i c_j r_{ij}\,u(x_i)\,u(x_j) \\
&= (\mathbf{c} \odot \mathbf{u})^{\mathsf{T}}\,\mathbf{R}\,(\mathbf{c} \odot \mathbf{u}).
\end{aligned}
$$

Notice what this slope rule says immediately for cylinder density $\rho = 4m/(\pi d^2 h)$: the fractional slopes are $c_m (m / \rho) = +1$, $c_h (h / \rho) = -1$, and $c_d (d / \rho) = -2$, so $(u_c(\rho)/\rho)^2 = (u_m/m)^2 + 4(u_d/d)^2 + (u_h/h)^2$ for independent instruments — explaining why relative uncertainty in diameter $d$ enters squared variance with weight 4.

### Combining Type A and Type B Uncertainties into a 95 % Expanded Interval

The GUM puts every input uncertainty onto a common one-standard-deviation footing before combining them:
- **Type A (from repeat readings):** Averaging $n_i$ independent repeat readings with sample standard deviation $s_i$ gives standard uncertainty $u(x_i) = s_i / \sqrt{n_i}$ with $\nu_i = n_i - 1$ degrees of freedom.
- **Type B (from tolerances, resolution, or certificates):** A quantity bounded uniformly inside $\pm a_i$ (such as a digital readout rounded to half-step $a_i$ units) has variance $a_i^2 / 3$ and standard uncertainty $u(x_i) = a_i / \sqrt{3}$ (or $a_i / \sqrt{6}$ for a triangular distribution peaked at the center), treated as having $\nu_i = \infty$ degrees of freedom when the bounds are well-established.

To report a 95 % *expanded uncertainty* $\pm U = \pm k u_c(y)$ when some inputs come from small sample counts $n_i$, we need an effective degrees of freedom $\nu_{\mathrm{eff}}$ to look up the Student $t$ coverage multiplier $k$. In the Welch–Satterthwaite formula below, the numerator $u_c^4(y)$ is the square of total combined variance, and the denominator weights each input's fourth-power uncertainty contribution $\lvert c_i u(x_i) \rvert^4$ inversely by its degrees of freedom $\nu_i$ (so well-known $\nu_i = \infty$ certificates drop out of the denominator while small-sample Type A inputs pull $\nu_{\mathrm{eff}}$ down toward $\nu_i$ values):

$$
\begin{aligned}
\nu_{\mathrm{eff}} &= \frac{u_c^4(y)}
{\sum_{i=1}^m \lvert c_i u(x_i) \rvert^4 / \nu_i}, \\
k &= t_{(1+p)/2, \nu_{\mathrm{eff}}}.
\end{aligned}
$$

### When Formulas Bend: JCGM 101 Monte Carlo Propagation

A flat tangent line misses how a curved formula bends upward or downward across wide input scatter: keeping the second-order Taylor curvature term reveals an average output shift $\mathbb{E}[Y] - f(\mathbf{x}) \approx \frac{1}{2}\sum_{i=1}^m (\partial^2 f / \partial x_i^2) u^2(x_i)$ plus skewness in the output tails.

Instead of stopping at derivatives, JCGM 101:2008 draws $M$ random input vectors $\mathbf{X}^{(1)}, \dots, \mathbf{X}^{(M)}$ directly from each input's probability distribution (typically $M \ge 200{,}000$ draws), evaluates the exact physical formula $Y^{(r)} = f(\mathbf{X}^{(r)})$ on every draw, and sorts the resulting outputs $Y_{(1)} \le \dots \le Y_{(M)}$. Sliding a window of $m_p = \lfloor p M + 0.5 \rfloor$ points across the sorted array locates the *shortest* $100p$ % coverage interval enclosing the highest-density region of outcomes:

$$
[y_{\mathrm{low}}, y_{\mathrm{high}}] = \bigl[Y_{(j^{\ast})}, Y_{(j^{\ast} + m_p)}\bigr], \qquad
j^{\ast} = \arg\min_{1 \le j \le M - m_p} \bigl(Y_{(j + m_p)} - Y_{(j)}\bigr).
$$

| Symbol | Meaning | Units |
| :--- | :--- | :--- |
| $x_i, u(x_i), \nu_i$ | Input estimate, standard uncertainty, and degrees of freedom | input unit, input unit, - |
| $c_i, u_i(y)$ | Local slope $\partial f/\partial x_i$ and output contribution $\lvert c_i \rvert u(x_i)$ | $y/x_i$, output unit |
| $\mathbf{R} = [r_{ij}]$ | Input correlation matrix with $r_{ii} = 1$ and $\lvert r_{ij} \rvert \le 1$ | dimensionless |
| $u_c(y), \nu_{\mathrm{eff}}$ | Combined standard uncertainty and effective degrees of freedom | output unit, dimensionless |
| $k, U$ | Coverage multiplier and expanded uncertainty $k u_c(y)$ | dimensionless, output unit |"""),
    md(r"""## Inside the Algorithm: Step by Step in Plain Python

When computing numerical derivatives $(f(x_i + h_i) - f(x_i - h_i))/(2h_i)$ for an arbitrary Python function, picking step size $h_i$ too large introduces curve-bending error $O(h_i^2)$ while picking $h_i$ too tiny loses digits when subtracting two nearly identical floating-point numbers $O(\varepsilon_{\mathrm{mach}} / h_i)$; balancing those two errors places the sweet spot at the cube root of machine precision, $h_i = \varepsilon_{\mathrm{mach}}^{1/3} \max(\lvert x_i \rvert, u_i) \approx 6.06 \times 10^{-6}\max(\lvert x_i \rvert, u_i)$. Below we build both central-difference GUM propagation and JCGM 101 shortest-window sorting from scratch and check them against `engstat.uncertainty`.

> **Common Pitfalls and Watch-Outs:**
> - **Sharing One Caliper Across $d$ and $h$ Adds Extra Uncertainty:** In $\rho = 4m/(\pi d^2 h)$, both slopes $c_d < 0$ and $c_h < 0$ are negative (a caliper that reads slightly high makes both diameter and height too big, pushing density down twice). Because $c_d c_h > 0$, positive calibration correlation $r_{dh} > 0$ makes $2 c_d c_h r_{dh} u_d u_h > 0$, *increasing* $u_c(\rho)$ by more than 25 % compared with using two independently calibrated instruments.
> - **Zero Slope at a Peak or Valley Tricks Linear Propagation:** For $y = x^2$ evaluated at $x = 0$, the local slope $c_x = 2x = 0$ vanishes, causing linear propagation to report $u_c(y) = 0$ even when $x$ is noisy (`unc.propagate` warns automatically). Always run `unc.monte_carlo` near stationary points or sharp nonlinearities.
> - **Use the Shortest 95 % Window on Skewed Outputs:** On an asymmetric distribution like $P = V^2 / R$, equal-tailed 2.5 % and 97.5 % cutoffs waste width in the long upper tail while slicing out higher-probability values near zero; JCGM 101's shortest 95 % window hugs the peak density region cleanly."""),
    code(r'''eps_cbrt = float(np.finfo(float).eps ** (1.0 / 3.0))


def density_cyl(m, d, h):
    return 4.0 * m / (np.pi * d**2 * h)


# Step 1: Assemble Type A mass standard error (n = 6 weighings) and Type B caliper uncertainties
m_readings = np.array([48.3021, 48.3035, 48.3018, 48.3029, 48.3041, 48.3025])  # g
vals_cyl = {"m": float(m_readings.mean()), "d": 1.9985, "h": 1.9870}
u_cal = float(np.hypot(0.001 / np.sqrt(3.0), 0.0010))
uncs_cyl = {"m": float(m_readings.std(ddof=1) / np.sqrt(6.0)), "d": u_cal, "h": u_cal}
dofs_cyl = {"m": 5.0, "d": np.inf, "h": np.inf}

# Step 2: Evaluate central-difference sensitivity slopes c_i at optimal cube-root step size
names_c = list(vals_cyl)
x_vec = np.array([vals_cyl[k] for k in names_c])
u_vec = np.array([uncs_cyl[k] for k in names_c])
nu_vec = np.array([dofs_cyl[k] for k in names_c])
y0 = density_cyl(**vals_cyl)

c_vec = np.empty(3)
for idx in range(3):
    step = eps_cbrt * max(abs(x_vec[idx]), u_vec[idx])
    xp, xm = x_vec.copy(), x_vec.copy()
    xp[idx] += step
    xm[idx] -= step
    c_vec[idx] = (density_cyl(*xp) - density_cyl(*xm)) / (xp[idx] - xm[idx])

# Step 3: Compare numerical slopes to exact calculus derivatives and compute u_c, nu_eff, and k
c_exact = np.array([y0 / vals_cyl["m"], -2.0 * y0 / vals_cyl["d"], -y0 / vals_cyl["h"]])
cu_vec = c_vec * u_vec
var_u = float(np.sum(cu_vec**2))
uc_manual = float(np.sqrt(var_u))
nu_eff_manual = float(var_u**2 / ((cu_vec[0] ** 4) / nu_vec[0]))
k_manual = float(stats.t.ppf(0.975, nu_eff_manual))

gum_lib = unc.propagate(density_cyl, vals_cyl, uncs_cyl, dof={"m": 5})

# Step 4: Slide an m_p = floor(0.95 * M + 0.5) window across sorted draws for shortest 95 % MC interval
mc_lib = unc.monte_carlo(
    lambda V, R: V**2 / R,
    {"V": unc.normal(10.0, 3.0), "R": unc.normal(5.0, 0.05)},
    n=200_000,
    seed=42,
)
s_sorted = np.sort(mc_lib.samples)
span_m = int(np.floor(0.95 * s_sorted.size + 0.5))
j_best = int(np.argmin(s_sorted[span_m:] - s_sorted[: s_sorted.size - span_m]))
short_manual = (float(s_sorted[j_best]), float(s_sorted[j_best + span_m]))

# Step 5: Verify machine-precision agreement with engstat.uncertainty
heading("Verification: From-Scratch GUM & JCGM 101 Shortest Interval vs. engstat.uncertainty")
print(f"Max finite-diff vs analytical sensitivity error : {np.max(np.abs(c_vec - c_exact)):.3e}")
print(f"Manual (u_c, k, U) = ({uc_manual:.6f}, {k_manual:.4f}, {k_manual * uc_manual:.6f}) g/cm^3")
print(f"engstat(u_c, k, U) = ({gum_lib.u:.6f}, {gum_lib.k:.4f}, {gum_lib.U:.6f}) g/cm^3")
print(f"Shortest 95 % interval manual {short_manual} vs lib {mc_lib.interval}")

assert np.allclose(c_vec, c_exact, rtol=1e-10, atol=0.0)
assert np.isclose(uc_manual, gum_lib.u, rtol=1e-12, atol=0.0)
assert np.isclose(k_manual * uc_manual, gum_lib.U, rtol=1e-12, atol=0.0)
assert short_manual == mc_lib.interval'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: Curved Power Dissipation $P = V^2 / R$ and the Cylinder Density Budget

First, we audit resistor power $P = V^2 / R$ (at $V = 10.0$ V and $R = 5.00 \pm 0.05$ $\Omega$ nominal) as voltage noise $u(V)/V$ grows from 1 % to 30 %, showing that linear slope propagation agrees closely at 1 % to 5 % noise while missing the upward curvature shift $\mathbb{E}[P] - P_0 \approx u^2(V)/R$ and skewed upper tail at 15 % to 30 % noise. Second, we compare the cylinder density variance budget when $d$ and $h$ are measured with two independent calipers (with $r_{dh} = 0$ correlation) versus one shared calibrated caliper (with $r_{dh} = 0.75$ correlation)."""),
    code(r'''heading("Case Study 1A: Electrical Power P = V^2 / R Nonlinearity Audit")
print(f"{'u(V)/V':>8} {'GUM u(P) (W)':>14} {'MC u(P) (W)':>13} {'MC mean - P0 (W)':>18} {'u(V)^2 / R (W)':>16}")
for rel_v in (0.01, 0.05, 0.15, 0.30):
    uv = rel_v * 10.0
    g_p = unc.propagate(lambda V, R: V**2 / R, {"V": 10.0, "R": 5.0}, {"V": uv, "R": 0.05})
    m_p = unc.monte_carlo(lambda V, R: V**2 / R, {"V": unc.normal(10.0, uv), "R": unc.normal(5.0, 0.05)}, n=300_000, seed=7)
    print(f"{rel_v:8.0%} {g_p.u:14.4f} {m_p.u:13.4f} {m_p.mean - g_p.value:18.4f} {uv**2 / 5.0:16.4f}")

# Compare uncorrelated vs shared-caliper correlated density budget (r_dh = 0.75)
R_shared = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.75], [0.0, 0.75, 1.0]])
gum_corr = unc.propagate(density_cyl, vals_cyl, uncs_cyl, correlation=R_shared)

heading("Case Study 1B: Cylindrical Specimen Density GUM Budget (Independent Calipers)")
print(gum_lib)
print(f"\nReported density (independent calipers): rho = {gum_lib.value:.4f} +/- {gum_lib.U:.4f} g/cm^3 (k = {gum_lib.k:.2f}, 95 %)")
print(f"Combined u_c with shared caliper (r_dh = 0.75): {gum_corr.u:.5f} g/cm^3 (vs. {gum_lib.u:.5f} g/cm^3 independent)")

assert gum_lib.percent["d"] > 75.0
assert gum_corr.u > 1.20 * gum_lib.u

gum_p30 = unc.propagate(lambda V, R: V**2 / R, {"V": 10.0, "R": 5.0}, {"V": 3.0, "R": 0.05})
fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)

p_grid = np.linspace(0.0, 58.0, 350)
ax1.hist(mc_lib.samples, bins=160, range=(0.0, 58.0), density=True, color=plotting.COLORS["sky"], alpha=0.68, edgecolor=plotting.COLORS["cobalt"], lw=0.3, label="JCGM 101 MC")
ax1.plot(p_grid, stats.norm.pdf(p_grid, gum_p30.value, gum_p30.u), color=plotting.COLORS["crimson"], lw=1.6, label="First-order GUM")
for bnd in mc_lib.interval:
    ax1.axvline(bnd, color=plotting.COLORS["cobalt"], ls="--", lw=1.1)
ax1.set(xlabel="Dissipated power P (W)", ylabel="Probability density (1/W)", xlim=(0.0, 56.0))
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Power distribution (30 % u(V)/V)")

inputs_lbl = ["Mass m", "Diameter d", "Height h"]
x_b = np.arange(3)
w_b = 0.34
u_ind_shares = [gum_lib.percent[k] for k in ("m", "d", "h")]
u_cor_shares = [gum_corr.percent[k] for k in ("m", "d", "h")]
ax2.bar(x_b - w_b / 2, u_ind_shares, w_b, color=plotting.COLORS["cobalt"], label=r"Independent ($r_{dh}=0$)")
ax2.bar(x_b + w_b / 2, u_cor_shares, w_b, color=plotting.COLORS["coral"], label=r"Shared caliper ($r_{dh}=0.75$)")
ax2.set_xticks(x_b, inputs_lbl)
ax2.set(ylabel="Share of combined variance (%)", ylim=(0.0, 105.0))
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Density variance shares")
plt.show()'''),
    md(r"""**How to Read Figure 14.1:** Panel `(a)` compares the true JCGM 101 Monte Carlo histogram of $P = V^2 / R$ in watts at 30 % voltage uncertainty against the symmetric crimson GUM bell curve: because $V^2$ bends upward, positive voltage swings boost power much more than negative voltage swings lower it, shifting the true average up by $u^2(V)/R = +1.80$ W, stretching the upper tail past 50 W, and keeping power strictly non-negative (unlike the left tail of the crimson bell curve). Panel `(b)` plots each input's share of total density variance: diameter $d$ drives roughly 80 % of the total variance while mass $m$ contributes less than 0.1 %, and using one shared caliper across $d$ and $h$ raises total combined uncertainty $u_c(\rho)$ by over 25 %.

### Case Study 2: Orifice-Plate Water Flow Rate at Low Pressure Drop

An orifice flow meter computes volumetric water flow $Q = C_d A \sqrt{2 \Delta P / \rho}$ (converted to L/min) at a low differential pressure drop $\Delta P = 250.0 \pm 50.0$ Pa (20 % relative uncertainty), with discharge coefficient $C_d = 0.61 \pm 0.01$, throat area $A = (7.85 \pm 0.02) \times 10^{-5}$ $\mathrm{m^2}$, and water density $\rho = 998.0 \pm 0.5$ $\mathrm{kg/m^3}$. Because $\sqrt{\Delta P}$ bends *downward* (concave) toward zero, we compare linear slope propagation against a one-million-trial Monte Carlo check."""),
    code(r'''vals_flow = {"Cd": 0.61, "A": 7.85e-5, "dP": 250.0, "rho": 998.0}
uncs_flow = {"Cd": 0.01, "A": 0.02e-5, "dP": 50.0, "rho": 0.5}


def orifice_flow(Cd, A, dP, rho):
    return Cd * A * np.sqrt(2.0 * np.maximum(dP, 0.0) / rho) * 1000.0 * 60.0  # L/min


gum_flow = unc.propagate(orifice_flow, vals_flow, uncs_flow)
mc_flow = unc.monte_carlo(
    orifice_flow,
    {
        "Cd": unc.normal(0.61, 0.01),
        "A": unc.normal(7.85e-5, 0.02e-5),
        "dP": unc.normal(250.0, 50.0),
        "rho": unc.normal(998.0, 0.5),
    },
    n=1_000_000,
    seed=14,
)

gum_ci_flow = (gum_flow.value - gum_flow.U, gum_flow.value + gum_flow.U)

heading("Case Study 2: Orifice Flow Meter — First-Order GUM vs. JCGM 101 Monte Carlo")
print(gum_flow)
print(f"\n{mc_flow}")
print(f"GUM symmetric 95 % interval     : [{gum_ci_flow[0]:.4f}, {gum_ci_flow[1]:.4f}] L/min")
print(f"JCGM 101 shortest 95 % interval : [{mc_flow.interval[0]:.4f}, {mc_flow.interval[1]:.4f}] L/min")

# Concave square-root Jensen inequality: E[sqrt(dP)] < sqrt(E[dP])
assert mc_flow.mean < gum_flow.value
assert mc_flow.interval[0] < gum_ci_flow[0]

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
q_grid = np.linspace(1.10, 2.85, 350)
ax1.hist(mc_flow.samples, bins=180, range=(1.10, 2.85), density=True, color=plotting.COLORS["sky"], alpha=0.68, edgecolor=plotting.COLORS["cobalt"], lw=0.3, label="JCGM 101 MC")
ax1.plot(q_grid, stats.norm.pdf(q_grid, gum_flow.value, gum_flow.u), color=plotting.COLORS["crimson"], lw=1.6, label="GUM normal")
for bnd in mc_flow.interval:
    ax1.axvline(bnd, color=plotting.COLORS["cobalt"], ls="--", lw=1.1)
for bnd in gum_ci_flow:
    ax1.axvline(bnd, color=plotting.COLORS["crimson"], ls=":", lw=1.1)
ax1.set(xlabel="Volumetric flow rate Q (L/min)", ylabel="Probability density (min/L)", xlim=(1.10, 2.85))
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Orifice flow output density")

dp_grid = np.linspace(20.0, 480.0, 240)
q_exact_dp = orifice_flow(0.61, 7.85e-5, dp_grid, 998.0)
q_tangent_dp = gum_flow.value + gum_flow.sensitivity["dP"] * (dp_grid - 250.0)
ax2.plot(dp_grid, q_exact_dp, color=plotting.COLORS["cobalt"], lw=1.8, label=r"Exact $Q(\Delta P) \propto \sqrt{\Delta P}$")
ax2.plot(dp_grid, q_tangent_dp, "--", color=plotting.COLORS["crimson"], lw=1.5, label="GUM tangent at 250 Pa")
ax2.axvspan(250.0 - 2.0 * 50.0, 250.0 + 2.0 * 50.0, color=plotting.COLORS["peach"], alpha=0.55, label=r"$\Delta P \pm 2u(\Delta P)$")
ax2.set(xlabel=r"Differential pressure $\Delta P$ (Pa)", ylabel="Flow rate Q (L/min)")
ax2.legend(loc="lower right")
plotting.panel_label(ax2, "(b)", "Concave transfer nonlinearity")
plt.show()'''),
    md(
            '**How to Read Figure 14.2:** Panel `(a)` compares the million-trial Monte Carlo flow-rate histogram in L/min against the crimson GUM bell curve: downward curvature stretches the low-flow tail and compresses the high-flow tail, pulling both the average flow rate and the shortest 95 % coverage bounds (dashed cobalt lines) slightly below the symmetric GUM bounds (dotted crimson lines). Panel `(b)` shows why geometrically across the shaded $\\Delta P \\pm 2u(\\Delta P)$ input window from 150 to 350 Pa: because $Q \\propto \\sqrt{\\Delta P}$ bends downward everywhere, the dashed crimson tangent line at 250 Pa sits *above* the true cobalt curve on both sides, overpredicting flow whenever pressure fluctuates up or down.\n'
            '\n'
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'An uncertainty budget is first and foremost an engineering prioritization map: variance percentage shares $\\lvert c_i u(x_i) \\rvert^2 / u_c^2(y)$ tell you immediately which sensor dominates total uncertainty and which upgrades would be wasted money.\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: In our cylinder density budget (roughly 80 % of variance from diameter $d$, 20 % from height $h$, and 0.01 % from mass $m$ readings), how much would combined density uncertainty $u_c(\\rho)$ shrink if you bought a lab balance ten times more accurate?</strong></summary>\n'
            '\n'
            'Cutting a 0.01 % variance contributor all the way to zero changes $u_c(\\rho)$ by $\\sqrt{1 - 0.0001} \\approx 0.99995$ — an invisible 0.005 % difference. Because uncertainties add in quadrature (like sides of a right triangle), spending money on a minor contributor leaves the hypotenuse unchanged; only measuring diameter $d$ with a micrometer instead of a caliper meaningfully shrinks $u_c(\\rho)$.\n'
            '</details>\n'
            '\n'
            '<details><summary><strong>Self-Check Question 2: Suppose an input mean $\\bar x_1$ comes from only $n_1 = 4$ repeat measurements with $\\nu_1 = 3$ degrees of freedom. Which input distribution should you assign in `unc.monte_carlo` so small-sample uncertainty in $s_1$ is not ignored?</strong></summary>\n'
            '\n'
            'Following JCGM 101:2008 Clause 6.4.9, assign a scaled Student $t$ distribution `unc.student_t(mean, s1 / np.sqrt(n1), dof=n1 - 1)` rather than `unc.normal`. Its heavier tails carry the exact finite-sample spread uncertainty that the Student $t$ coverage factor $k$ represents in a linear GUM budget.\n'
            '</details>\n\n'
            '> **Where to Go Next in Volume II (`engstat-advanced`):** When safety depends on rare $10^{-6}$ structural limit-state exceedances where brute-force Monte Carlo needs billions of evaluations — or when inverse physical models exhibit parameter non-identifiability and systematic model discrepancy — continue to [Vol. II Ch. 11 · Structural Limit States (FORM, SORM, and Importance Sampling)](https://ktwyw.github.io/engstat-advanced/notebooks/structural-reliability-form) and [Vol. II Chs. 14–15 · Bayesian Calibration and Model Discrepancy](https://ktwyw.github.io/engstat-advanced/notebooks/mcmc-physical-calibration).'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['14_measurement_uncertainty'], 1))),
    md(r"""## References

1. **JCGM 100:2008** (2008). *Evaluation of measurement data — Guide to the expression of uncertainty in measurement (GUM)*. Joint Committee for Guides in Metrology. https://doi.org/10.59161/JCGM100-2008E
2. **JCGM 101:2008** (2008). *Evaluation of measurement data — Supplement 1 to the "Guide to the expression of uncertainty in measurement" — Propagation of distributions using a Monte Carlo method*. Joint Committee for Guides in Metrology. https://doi.org/10.59161/JCGM101-2008E
3. **NIST/SEMATECH** (2012). *e-Handbook of Statistical Methods* (Section 2.5: Propagation of Error Considerations). National Institute of Standards and Technology. https://doi.org/10.18434/M32189
4. **Satterthwaite, F. E.** (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*, **2**(6), 110–114. https://doi.org/10.2307/3002019"""),
]

# ========================================================================================
# 15_messy_data_to_decision
CHAPTERS_10_18['15_messy_data_to_decision'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/15_messy_data_to_decision.ipynb)

# 15 · Putting It Together: From Messy Lab Sheet to Engineering Decision

**Prerequisites:** Chapters 00, 01, 03, 09, and 11  ·  **Estimated Study Time:** 60–75 minutes

A structural steel fabricator buys EN 10025 S355 bar stock (minimum required yield strength $\mathrm{LSL} = 355$ MPa) from three competing steel mills and compiles incoming mill-test certificates into a single CSV spreadsheet (`tensile_tests_messy.csv`) to decide which mills are safe to qualify for a long-term supply contract. When you open the raw CSV file, you find what real industrial spreadsheets actually look like: ten inconsistent spellings of the three supplier names (`"Supplier A"`, `"supplier_a"`, `" A "`), U.S. customary `ksi` rows mixed right into the same column as metric `MPa` rows, exact copy-paste duplicate rows, blank missing values, and a `3901 MPa` entry where someone slipped a decimal point by a factor of ten.

Running `.mean()` and `.std()` on the uncleaned spreadsheet produces nonsense that completely inverts the supplier ranking — while opening Excel and typing over cells by hand destroys your quality-audit trail. In this capstone walk-through, we leave the raw CSV untouched on disk, build a step-by-step Python cleaning script that logs every row edit, catch extreme typos with a typo-resistant median rule *after* converting units, verify bell-curve normality, and answer the physical safety question that actually matters for structural steel: not whether a supplier's *average* bar exceeds 355 MPa, but whether at least 99 % of *individual* bars exceed 355 MPa with 95 % confidence.

### Learning Objectives
- **Conceptual & Statistical:** Structure an auditable code-based data-cleaning sequence (deduplicate, standardize labels and physical units, handle missing rows, then screen typos), explain why ordinary $z$ scores hide tenfold typos that median/MAD scores catch immediately, and contrast batch-mean confidence bounds against individual-part tolerance bounds.
- **Algorithmic:** Implement scaled Median Absolute Deviation $\mathrm{MAD}$ outlier scores and exact noncentral $t$ one-sided normal tolerance factors $k_1(n, p, 1-\alpha)$ in plain NumPy, SciPy, and pandas.
- **Verification:** Confirm exact noncentral $t$ tolerance bounds against `describe.tolerance_interval`, test cleaned supplier cohorts with Shapiro–Wilk normality checks, and compare cleaned estimates against the known underlying mill parameters."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from engstat import anova, datasets, describe, hypothesis as ht, spc

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Why Ordinary $z$ Scores Miss Giant Typos, and How Median/MAD Fixes It\n'
            '\n'
            "Suppose 28 steel bars sit around 382 MPa and a 29th row is mistyped as `3901 MPa`. That single tenfold typo yanks the ordinary average $\\bar{x}$ up past 500 MPa and blows up the sample standard deviation $s$ to over 650 MPa. When you compute the typo's ordinary $z$ score $(x_i - \\bar{x})/s$, the inflated denominator $s$ divides out the numerator — mathematically, no single point in a sample of size $n$ can *ever* have an ordinary $z$ score as large as $\\sqrt{n}$ (here $\\sqrt{29} \\approx 5.39$, no matter whether the typo is `3901` or `39,000,000`).\n"
            '\n'
            "Replacing the mean and standard deviation with the sample median $\\tilde{x} = \\mathrm{median}(x)$ and the *Median Absolute Deviation* $\\mathrm{MAD}$ stops outliers from inflating the ruler. In the equations below, $\\mathrm{MAD}(x)$ takes the median distance from $\\tilde{x}$ (so up to half the column could be corrupted without blowing up the scale); dividing by the standard normal quartile $\\Phi^{-1}(3/4) \\approx 0.6745$ (equivalent to multiplying by 1.4826) puts $\\hat \\sigma_{\\mathrm{MAD}}$ in the exact same units as $\\sigma$ on clean Gaussian data; and the robust score $z_{\\mathrm{rob}, i}$ divides each observation's distance from the median by $\\hat \\sigma_{\\mathrm{MAD}}$:\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\mathrm{MAD}(x) &= \\mathrm{median}_{1 \\le i \\le n}\\,\\lvert x_i - \\tilde{x} \\rvert, \\\\\n'
            '\\hat{\\sigma}_{\\mathrm{MAD}} &= \\frac{\\mathrm{MAD}(x)}{\\Phi^{-1}(3/4)}\n'
            '\\approx 1.4826\\,\\mathrm{MAD}(x), \\\\\n'
            'z_{\\mathrm{rob}, i} &= \\frac{x_i - \\tilde{x}}{\\hat{\\sigma}_{\\mathrm{MAD}}}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'Order of operations matters just as much as the formula: we must convert every `ksi` certificate to `MPa` (`1 ksi = 6.894757 MPa`) *before* computing $z_{\\mathrm{rob}, i}$ within each supplier, otherwise valid 54 ksi (372 MPa) certificates look like catastrophic 54 MPa failures.\n'
            '\n'
            '### Average Strength vs. Individual Bars: Confidence Bounds vs. Tolerance Bounds\n'
            '\n'
            "When structural bars carry building loads against a minimum yield specification $\\mathrm{LSL} = 355$ MPa, an overloaded column fails at its *weakest individual bar*, not at the supplier's batch average $\\mu$. Look at how differently sample size $n$ enters a one-sided $100(1-\\alpha)$ % lower confidence bound for the *mean*, denoted $L_{\\mathrm{mean}, 1-\\alpha}$, versus a one-sided $(p, 1-\\alpha)$ lower normal *tolerance bound*, denoted $L_{p, 1-\\alpha}$, guaranteeing that at least fraction $p$ of individual bars exceed the bound with confidence $1 - \\alpha$:\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'L_{\\mathrm{mean}, 1-\\alpha} &= \\bar{x} - \\frac{t_{1-\\alpha, n-1}}{\\sqrt{n}}\\,s, \\\\\n'
            'L_{p, 1-\\alpha} &= \\bar{x} - k_1(n, p, 1-\\alpha)\\,s, \\qquad\n'
            'k_1(n, p, 1-\\alpha) = \\frac{1}{\\sqrt{n}}\\,t^{\\prime}_{1-\\alpha}\\bigl(n - 1, z_p\\sqrt{n}\\bigr).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'In $L_{\\mathrm{mean}, 1-\\alpha}$, $s$ is divided by $\\sqrt{n}$: testing more bars shrinks the margin toward zero so $L_{\\mathrm{mean}} \\to \\mu$, completely ignoring bar-to-bar scatter $\\sigma$. By contrast, in $L_{p, 1-\\alpha} = \\bar{x} - k_1 s$, the factor $k_1(n, p, 1-\\alpha)$ comes from the $(1-\\alpha)$ quantile $t^{\\prime}\\mathstrut_{1-\\alpha}$ of the noncentral Student $t$ distribution (Odeh & Owen, 1980) shifted by noncentrality $z_p\\sqrt{n}$ (where $z_p = \\Phi^{-1}(p) = 2.326$ for $p = 0.99$ coverage). Even if $n \\to \\infty$, $k_1$ settles down to $z_{0.99} = 2.326$ rather than zero, penalizing wide bar-to-bar scatter $\\sigma$ plus adding an extra finite-sample safety margin because both $\\bar{x}$ and $s$ are estimated from only $n$ bars.\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $\\tilde{x}, \\hat \\sigma_{\\mathrm{MAD}}$ | Sample median and Gaussian-consistent MAD spread estimate | MPa |\n'
            '| $z_{\\mathrm{rob}, i}$ | Typo-resistant deviation score $(x_i - \\tilde{x}) / \\hat \\sigma_{\\mathrm{MAD}}$ | dimensionless |\n'
            '| $\\mathrm{LSL}$ | EN 10025 S355 minimum specified yield strength of 355 | MPa |\n'
            '| $p, 1 - \\alpha$ | Individual-bar coverage target 0.99 and confidence level 0.95 | dimensionless |\n'
            '| $k_1(n, p, 1-\\alpha)$ | Exact noncentral $t$ one-sided normal tolerance multiplier | dimensionless |\n'
            '| $L_{p, 1-\\alpha}$ | One-sided lower tolerance bound $\\bar{x} - k_1 s$ | MPa |'
        ),
    md(r"""## Inside the Algorithm: Step by Step in Plain Python

Below we place the ordinary $z$ score next to `robust_mad_z` on a 29-bar sample containing a `3901 MPa` decimal-point slip, and compute the exact noncentral $t$ one-sided 99 %/95 % tolerance factor $k_1$ via `scipy.stats.nct.ppf`, checking agreement with `describe.tolerance_factor` and `describe.tolerance_interval`.

> **Common Pitfalls and Watch-Outs:**
> - **Convert Units Before Screening Outliers:** Deduplicating rows, standardizing vendor names, and converting `ksi` to `MPa` are deterministic physical rules that must run *before* statistical outlier screening.
> - **Log and Exclude Suspected Typos — Never Guess a Replacement Value:** Although `3901` looks like `390.1` missing a decimal point, silently dividing by 10 invents an unverified legal test certificate (the lab notebook might actually read `380.1` or `391.0`). Exclude `TS-008` in code with an explicit audit-log entry and request a verified copy of the mill certificate.
> - **A High Mean Confidence Bound Does Not Protect Structural Safety:** As Supplier C will demonstrate shortly, a mill with $\mu = 368$ MPa and $\sigma = 9$ MPa has a 95 % lower bound on its *mean* comfortably above 355 MPa while shipping roughly 7 % under-strength bars."""),
    code(r'''# Step 1: Write the Gaussian-consistent Median Absolute Deviation (MAD) z-score helper
def robust_mad_z(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    med = float(np.median(x_arr))
    mad_consistent = float(np.median(np.abs(x_arr - med)) / stats.norm.ppf(0.75))
    return (x_arr - med) / mad_consistent


# Step 2: Contrast ordinary z-score self-masking against robust_mad_z on a 10x decimal-point typo
demo_bar = np.r_[np.linspace(370.0, 395.0, 28), 3901.0]
classical_z_max = float((demo_bar[-1] - demo_bar.mean()) / demo_bar.std(ddof=1))
robust_z_max = float(robust_mad_z(demo_bar)[-1])

# Step 3: Compute the exact noncentral-t one-sided 99 % / 95 % tolerance factor k1 for n = 28
n_demo = 28
delta_nc = float(stats.norm.ppf(0.99) * np.sqrt(n_demo))
k1_manual = float(stats.nct.ppf(0.95, df=n_demo - 1, nc=delta_nc) / np.sqrt(n_demo))
k1_lib = describe.tolerance_factor(n_demo, 0.99, 0.95, sides=1)

# Step 4: Form the lower 99 % / 95 % tolerance bound and verify against engstat.describe
clean_sub = demo_bar[:-1]
ti_low_manual = float(clean_sub.mean() - k1_manual * clean_sub.std(ddof=1))
ti_low_lib, _ = describe.tolerance_interval(clean_sub, 0.99, 0.95, kind="lower")

heading("Verification: Robust MAD Screening & Noncentral-t Tolerance Factor")
print(f"10x decimal-error classical z-score : {classical_z_max:6.2f} (bounded below sqrt(n) = {np.sqrt(29):.2f})")
print(f"10x decimal-error robust MAD score  : {robust_z_max:6.1f} (unmasked)")
print(f"Manual k1(28, 0.99, 0.95) = {k1_manual:.10f}  |  engstat = {k1_lib:.10f}")
print(f"Manual lower bound        = {ti_low_manual:.6f} MPa  |  engstat = {ti_low_lib:.6f} MPa")

assert classical_z_max < np.sqrt(demo_bar.size) and robust_z_max > 250.0
assert np.isclose(k1_manual, k1_lib, rtol=1e-12, atol=0.0)
assert np.isclose(ti_low_manual, ti_low_lib, rtol=1e-12, atol=0.0)'''),
    md(r"""## Engineering Case Study: S355 Steel Bar Supplier Qualification

### Step 1: Auditing the Raw CSV, Running the Logged Cleaning Script, and Checking Normality

We read `tensile_tests_messy.csv` without modifying the raw file, run a five-step cleaning sequence that records every row action into `audit_log`, and check that each cleaned supplier sample follows a Gaussian distribution (`ht.normality`) before applying normal tolerance factors."""),
    code(r'''csv_path = datasets.path("tensile_tests_messy.csv")
with open(csv_path, encoding="utf-8") as fh:
    header_comments = "".join(fh.readlines()[:3]).strip()

raw_df = pd.read_csv(csv_path, comment="#")

# Deterministic auditable QA/QC cleaning pipeline
work_df = raw_df.copy()
audit_log: list[str] = []

n0 = len(work_df)
work_df = work_df.drop_duplicates().copy()
audit_log.append(f"Removed {n0 - len(work_df)} exact duplicate row(s)")

work_df["supplier"] = work_df["supplier"].str.strip().str.upper().str.replace("SUPPLIER ", "", regex=False)
audit_log.append(f"Normalized 10 raw vendor strings -> {sorted(work_df['supplier'].unique())}")

ksi_mask = work_df["unit"].str.strip().str.lower() == "ksi"
work_df.loc[ksi_mask, "yield_strength"] = work_df.loc[ksi_mask, "yield_strength"] * 6.894757
work_df["original_unit"] = np.where(ksi_mask, "ksi->MPa", "MPa")
work_df.loc[ksi_mask, "unit"] = "MPa"
audit_log.append(f"Converted {int(ksi_mask.sum())} customary ksi certificates to MPa (1 ksi = 6.894757 MPa)")

n1 = len(work_df)
work_df = work_df.dropna(subset=["yield_strength"]).copy()
audit_log.append(f"Removed {n1 - len(work_df)} certificate row(s) with missing yield_strength")

work_df["robust_z"] = work_df.groupby("supplier")["yield_strength"].transform(
    lambda s: robust_mad_z(s.to_numpy())
)
outlier_mask = work_df["robust_z"].abs() > 5.0
flagged_ids = ", ".join(work_df.loc[outlier_mask, "specimen_id"].tolist())
audit_log.append(
    f"Excluded {int(outlier_mask.sum())} probable decimal-shift error ({flagged_ids}: "
    f"{float(work_df.loc[outlier_mask, 'yield_strength'].iloc[0]):.0f} MPa, |z_rob| > 5); original mill certificate requested"
)

clean_df = work_df.loc[~outlier_mask].drop(columns=["robust_z", "original_unit"]).copy()
groups_abc = {s: clean_df.loc[clean_df["supplier"] == s, "yield_strength"].to_numpy() for s in ("A", "B", "C")}

heading("Step 1: Raw Audit, Logged QA/QC Pipeline & Normality Verification")
print(header_comments)
print(f"\nRaw rows: {len(raw_df)} | Raw supplier strings ({raw_df['supplier'].nunique()}): {sorted(raw_df['supplier'].unique())}")
for step_i, msg in enumerate(audit_log, 1):
    print(f"  {step_i}. {msg}")
print(f"Cleaned dataset size: {len(clean_df)} validated MPa certificates")
for s_lbl, arr_s in groups_abc.items():
    sw_res = ht.normality(arr_s)["shapiro-wilk"]
    print(f"  Supplier {s_lbl} (n = {arr_s.size:2d}): mean = {arr_s.mean():.2f} MPa, sd = {arr_s.std(ddof=1):.2f} MPa, Shapiro-Wilk p = {sw_res.p_value:.3f}")

assert len(raw_df) == 92 and len(clean_df) == 87
assert flagged_ids == "TS-008"
assert all(ht.normality(arr)["shapiro-wilk"].p_value > 0.05 for arr in groups_abc.values())

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
for s_idx, (s_lbl, col_s) in enumerate(zip(("A", "B", "C"), (plotting.COLORS["cobalt"], plotting.COLORS["cerulean"], plotting.COLORS["coral"]))):
    sub_w = work_df.loc[work_df["supplier"] == s_lbl]
    is_conv = sub_w["original_unit"] == "ksi->MPa"
    ax1.semilogy(
        np.full(np.sum(~is_conv), s_idx) + np.linspace(-0.14, 0.14, int(np.sum(~is_conv))),
        np.maximum(sub_w.loc[~is_conv, "robust_z"].abs(), 0.04),
        "o",
        color=col_s,
        ms=4.5,
        alpha=0.8,
        label=f"Supplier {s_lbl} (MPa)" if s_idx == 0 else f"Supplier {s_lbl}",
    )
    if np.any(is_conv):
        ax1.semilogy(
            np.full(np.sum(is_conv), s_idx) + np.linspace(-0.12, 0.12, int(np.sum(is_conv))),
            np.maximum(sub_w.loc[is_conv, "robust_z"].abs(), 0.04),
            "s",
            color=plotting.COLORS["plum"],
            ms=4.8,
            label="Converted ksi->MPa",
        )
ax1.axhline(5.0, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label=r"$|z_{\mathrm{rob}}| = 5$ gate")
out_row = work_df.loc[outlier_mask].iloc[0]
ax1.annotate(
    f"{out_row['specimen_id']}\n(3901 MPa)",
    xy=(0.0, abs(float(out_row["robust_z"]))),
    xytext=(0.18, 95.0),
    arrowprops={"arrowstyle": "->", "color": plotting.COLORS["crimson"], "lw": 1.0},
    fontsize=8.2,
    color=plotting.COLORS["crimson"],
    fontweight="bold",
)
ax1.set_xticks([0, 1, 2], ["Supplier A", "Supplier B", "Supplier C"])
ax1.set(ylabel=r"Robust MAD score $|z_{\mathrm{rob}}|$ (-)", ylim=(0.02, 1500.0))
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Post-conversion outlier audit")

for s_lbl, col_s, mk in zip(("A", "B", "C"), (plotting.COLORS["cobalt"], plotting.COLORS["cerulean"], plotting.COLORS["crimson"]), ("o", "s", "^")):
    (osm, osr), (slp, icp, _) = stats.probplot(groups_abc[s_lbl], dist="norm")
    ax2.plot(osm, osr, mk, color=col_s, ms=4.0, alpha=0.85, label=f"Supplier {s_lbl}")
    ax2.plot(osm, slp * osm + icp, "-", color=col_s, lw=1.2)
ax2.axhline(355.0, color=plotting.COLORS["ink"], ls="--", lw=1.0, label="S355 LSL (355 MPa)")
ax2.set(xlabel="Standard normal quantile (-)", ylabel="Cleaned yield strength (MPa)", ylim=(343.0, 424.0))
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Cleaned supplier normal Q-Q")
plt.show()'''),
    md(r"""**How to Read Figure 15.1:** Panel `(a)` plots each row's robust MAD score $\lvert z_{\mathrm{rob}} \rvert$ on a logarithmic axis *after* converting `ksi` rows to `MPa`: Supplier C's 10 converted `ksi` certificates (plum squares) land right inside Supplier C's native `MPa` cluster below $\lvert z_{\mathrm{rob}} \rvert < 2.5$, while specimen `TS-008` (`3901 MPa`) towers two orders of magnitude above the dashed $\lvert z_{\mathrm{rob}} \rvert = 5$ gate. Panel `(b)` plots the 87 cleaned yield strengths on normal Q-Q axes against the 355 MPa S355 lower limit: all three mills follow clean straight lines (confirming bell-curve behavior), and one Supplier C bar already sits visibly below 355 MPa.

### Step 2: Comparing Mills and Making the 99 %/95 % Engineering Acceptance Decision

Next, we compare the three mill averages via one-way ANOVA and Tukey–Kramer intervals, place each supplier's 95 % lower confidence bound for the *mean* side by side with its 99 %/95 % lower *tolerance* bound for individual bars against $\mathrm{LSL} = 355.0$ MPa, and check how close our cleaned numbers come to the true synthetic generating parameters $\mu_A = 382, \sigma_A = 8$, $\mu_B = 391, \sigma_B = 7$, and $\mu_C = 368, \sigma_C = 9$ MPa."""),
    code(r'''lsl_s355 = 355.0
anova_res = anova.one_way(groups_abc["A"], groups_abc["B"], groups_abc["C"], labels=["A", "B", "C"])

truth_params = {"A": (382.0, 8.0), "B": (391.0, 7.0), "C": (368.0, 9.0)}
naive_df = raw_df.dropna(subset=["yield_strength"]).assign(
    supplier=raw_df["supplier"].str.strip().str.upper().str[-1]
)

summary_rows = []
for s_lbl in ("A", "B", "C"):
    arr = groups_abc[s_lbl]
    n_s = arr.size
    mean_s, sd_s = float(arr.mean()), float(arr.std(ddof=1))
    mean_lcb95 = float(mean_s - stats.t.ppf(0.95, n_s - 1) * sd_s / np.sqrt(n_s))
    tol_low, _ = describe.tolerance_interval(arr, 0.99, 0.95, kind="lower")
    cap_s = spc.capability(arr, lsl=lsl_s355)
    frac_below = 100.0 * float(stats.norm.cdf((lsl_s355 - mean_s) / sd_s))
    naive_mean = float(naive_df.loc[naive_df["supplier"] == s_lbl, "yield_strength"].mean())
    summary_rows.append((s_lbl, n_s, mean_s, sd_s, mean_lcb95, float(tol_low), cap_s.ppk, frac_below, naive_mean))

heading("Step 2: One-Way ANOVA, Tukey Pairwise Contrasts & 99 %/95 % Tolerance Decisions")
print(anova_res)
print(f"\n{anova.tukey_table(anova_res)}\n")
print(f"{'Supp':<5} {'n':>3} {'Clean Mean':>11} {'Naive Mean':>11} {'True Mean':>10} {'95% Mean LCB':>13} {'99%/95% Tol':>12} {'Ppl':>6} {'Est <355':>9}  Verdict")
for s_lbl, n_s, ms, sds, mlcb, tlow, ppl_v, fbel, nmean in summary_rows:
    verd = "QUALIFIED" if tlow >= lsl_s355 else "REJECTED"
    if s_lbl == "A" and tlow >= lsl_s355 and (tlow - lsl_s355) < 2.0:
        verd = "BORDERLINE (monitor)"
    print(f"{s_lbl:<5} {n_s:3d} {ms:11.1f} {nmean:11.1f} {truth_params[s_lbl][0]:10.1f} {mlcb:13.1f} {tlow:12.1f} {ppl_v:6.2f} {fbel:8.2f}%  {verd}")

tol_map = {r[0]: r[5] for r in summary_rows}
mean_lcb_map = {r[0]: r[4] for r in summary_rows}
assert tol_map["B"] > 370.0 and tol_map["A"] >= lsl_s355 and tol_map["C"] < lsl_s355
assert mean_lcb_map["C"] > lsl_s355  # Mean LCB exceeds 355 MPa even though individual bars fail

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
rng_jit = np.random.default_rng(15)
bp = ax1.boxplot(
    [groups_abc["A"], groups_abc["B"], groups_abc["C"]],
    positions=[1, 2, 3],
    widths=0.44,
    patch_artist=True,
    showfliers=False,
)
box_cols = (plotting.COLORS["sky"], plotting.COLORS["ice"], plotting.COLORS["peach"])
edge_cols = (plotting.COLORS["cobalt"], plotting.COLORS["cerulean"], plotting.COLORS["crimson"])
for patch, fc, ec in zip(bp["boxes"], box_cols, edge_cols):
    patch.set(facecolor=fc, edgecolor=ec, linewidth=1.2)
for med_line in bp["medians"]:
    med_line.set(color=plotting.COLORS["ink"], linewidth=1.5)
for pos_i, (s_lbl, ec) in enumerate(zip(("A", "B", "C"), edge_cols), 1):
    vals_s = groups_abc[s_lbl]
    ax1.scatter(pos_i + rng_jit.uniform(-0.11, 0.11, vals_s.size), vals_s, s=16, color=ec, alpha=0.80, zorder=3)
ax1.axhline(lsl_s355, color=plotting.COLORS["crimson"], ls="--", lw=1.3, label="S355 LSL (355 MPa)")
ax1.set_xticks([1, 2, 3], ["Supplier A", "Supplier B", "Supplier C"])
ax1.set_ylabel("Cleaned yield strength (MPa)")
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "Supplier strength distributions")

x_idx = np.arange(3)
means_v = [r[2] for r in summary_rows]
mlcb_v = [r[4] for r in summary_rows]
tlow_v = [r[5] for r in summary_rows]
ax2.errorbar(
    x_idx - 0.12,
    means_v,
    yerr=[np.array(means_v) - np.array(mlcb_v), np.zeros(3)],
    fmt="o",
    color=plotting.COLORS["cobalt"],
    ms=5.5,
    lw=1.6,
    capsize=3.5,
    label="Mean & 95 % LCB (mean)",
)
ax2.errorbar(
    x_idx + 0.12,
    means_v,
    yerr=[np.array(means_v) - np.array(tlow_v), np.zeros(3)],
    fmt="s",
    color=plotting.COLORS["crimson"],
    ms=5.5,
    lw=1.6,
    capsize=3.5,
    label="Mean & 99 %/95 % tolerance LCB",
)
ax2.axhline(lsl_s355, color=plotting.COLORS["ink"], ls="--", lw=1.2, label="S355 LSL (355 MPa)")
ax2.set_xticks(x_idx, ["Supplier A", "Supplier B", "Supplier C"])
ax2.set_ylabel("Yield strength bound (MPa)")
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Mean LCB vs. 99 %/95 % tolerance")
plt.show()'''),
    md(r"""**How to Read Figure 15.2:** Panel `(a)` overlays boxplots and individual cleaned mill-certificate strengths against the dashed 355 MPa S355 lower limit. Panel `(b)` places each mill's 95 % lower confidence bound for the *mean* (cobalt circles and short downward bars) next to its 99 %/95 % lower *tolerance* bound for individual bars (crimson squares and long downward bars): Supplier B clears 355 MPa with more than 16 MPa to spare (qualified as primary vendor), Supplier A clears 355 MPa by less than 1 MPa (borderline — approve only with ongoing incoming control charts), and Supplier C fails individual-bar safety with $L_{0.99, 0.95} \approx 341$ MPa and roughly 5.2 % under-strength bars *even though* its cobalt mean bound sits 12 MPa above 355 MPa. Notice too that without cleaning, the raw means (495 MPa for A from `3901` and 261 MPa for C from unconverted `ksi`) would have misled the decision completely.

## Conceptual Exploration and Self-Check Questions

Defensible engineering data analysis rests on two habits: *traceable code provenance* (never overwrite raw lab files; log every transformation in script) and *matching the statistical interval to the physical failure mode* (individual-part tolerance bounds for weakest-link components versus mean confidence bounds for blended totals).

<details><summary><strong>Self-Check Question 1: Describe an engineering purchasing problem where a lower confidence bound on the batch MEAN $\mu$ actually IS the right decision number instead of an individual-unit tolerance bound.</strong></summary>

A bound on the batch mean $\mu$ is the right tool whenever physical value depends on the *sum* across hundreds of items mixed or consumed together — for example, total grams of copper $500 \mu$ smelted from 500 blended ore sacks, or total heating value of a pulverized coal shipment — rather than a single structural bar buckling under load.
</details>

<details><summary><strong>Self-Check Question 2: Why did we compute `robust_mad_z` separately inside each supplier (`groupby("supplier")`) instead of pooling all 88 rows together into one big MAD calculation?</strong></summary>

Supplier B runs 23 MPa stronger on average than Supplier C (391 vs. 368 MPa). Pooling all three mills together mixes genuine mill-to-mill offsets into $\mathrm{MAD}$, widening the noise ruler and dulling sensitivity to within-mill anomalies. Grouping by homogeneous supplier after unit conversion measures each certificate against its own mill's scatter.
</details>"""),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['15_messy_data_to_decision'], 1))),
    md(r"""## References

1. **Grubbs, F. E.** (1969). Procedures for detecting outlying observations in samples. *Technometrics*, **11**(1), 1–21. https://doi.org/10.1080/00401706.1969.10490657
2. **Krishnamoorthy, K., & Mathew, T.** (2009). *Statistical Tolerance Regions: Theory, Applications, and Computation*. Wiley. https://doi.org/10.1002/9780470473900
3. **Odeh, R. E., & Owen, D. B.** (1980). *Tables for Normal Tolerance Limits, Sampling Plans, and Screening*. Marcel Dekker. ISBN 978-0-8247-6944-4.
4. **Tukey, J. W.** (1949). Comparing individual means in the analysis of variance. *Biometrics*, **5**(2), 99–114. https://doi.org/10.2307/3001913"""),
]

# ========================================================================================
# 16_acceptance_sampling
CHAPTERS_10_18['16_acceptance_sampling'] = [
    md(
            '[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/16_acceptance_sampling.ipynb)\n'
            '\n'
            '# 16 · Lot Acceptance Sampling Plans\n'
            '\n'
            '**Prerequisites:** Chapters 02 (Distributions), 03 (Noncentral $t$ Tolerance Factors), and 05 (Hypothesis Testing Risks)  ·  **Estimated Study Time:** 60–75 minutes\n'
            '\n'
            'When a pallet of $N = 5000$ high-strength M8 bolts arrives at an assembly plant, testing every single bolt is often too expensive, too slow, or destructive (such as tensile pull-to-fracture testing), yet sending uninspected pallets straight to the line risks field failures. *Lot acceptance sampling* pulls a random sample of $n$ items and accepts or rejects the whole lot according to an explicit risk contract mapped by its *Operating Characteristic (OC) curve*.\n'
            '\n'
            'Every sampling plan balances two competing risks:\n'
            "- **Producer's risk** $\\alpha$: The probability that random sampling bad luck rejects a *good* shipment sitting at the agreed Acceptable Quality Limit $\\mathrm{AQL}$ (say 1.0 % defective).\n"
            "- **Consumer's risk** $\\beta$: The probability that random sampling good luck accepts a *degraded* shipment sitting at the Lot Tolerance Percent Defective $\\mathrm{LTPD}$ (say 5.0 % defective).\n"
            '\n'
            'Many buyers instinctively write "sample $n$ parts, accept only on zero defects" with $c = 0$ into purchase orders, assuming zero tolerance is tougher and safer. As the OC curve reveals immediately, a $c = 0$ plan has no flat protective shoulder near zero: once $n$ is sized large enough to block 5 %-defective lots at $n = 45$, a single unlucky defect rejects more than one out of every three *good* 1 %-defective lots, punishing capable suppliers and choking supply chains. Allowing $c > 0$ with a larger sample (or measuring continuous bolt strength in MPa instead of simple pass/fail counting) builds a steep S-shaped shoulder that protects buyer and supplier simultaneously.\n'
            '\n'
            '### Learning Objectives\n'
            "- **Conceptual & Statistical:** Balance producer's risk $(\\mathrm{AQL}, \\alpha)$ against consumer's risk $(\\mathrm{LTPD}, \\beta)$ on finite-lot hypergeometric and large-lot binomial OC curves, explain why $c = 0$ plans punish good suppliers, evaluate rectifying screening metrics $\\mathrm{AOQ}, \\mathrm{AOQL}, \\mathrm{ATI}$, and contrast pass/fail attribute plans with continuous $k$ method variables plans.\n"
            '- **Algorithmic:** Find minimal-sample attribute plans $(n, c)$ by integer binary search and solve exact noncentral $t$ continuous variables plans $(n, k)$ in NumPy and SciPy.\n'
            '- **Verification:** Match optimal $(n, c)$ and $(n, k)$ designs, finite-lot hypergeometric probabilities, worst-case outgoing quality $\\mathrm{AOQL}$, and 20,000-shipment Monte Carlo acceptance rates against `engstat.sampling`.'
        ),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from engstat import sampling

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Pass/Fail Operating Characteristic (OC) Curves and Two-Point Contracts\n'
            '\n'
            'Under a single pass/fail (*attribute*) sampling plan $(n, c)$, an inspector pulls $n$ items at random without replacement from a finite lot of $N$ items containing $D = \\lfloor p N + 0.5 \\rfloor$ defectives and accepts the lot if the sample contains $X \\le c$ defective items.\n'
            '\n'
            'In the exact finite-lot formula below, the denominator $\\binom{N}{n}$ counts all equally likely ways to grab $n$ items out of $N$, while the numerator $\\binom{D}{d}\\binom{N - D}{n - d}$ counts samples containing $d$ bad items and $n - d$ good items; summing from $d = 0$ up to $c$ gives the hypergeometric acceptance probability $P_{a,\\mathrm{hyp}}(p)$. Whenever the lot is at least ten times larger than the sample with $N \\ge 10n$, pulling $n$ items barely changes the remaining pool, and $P_{a,\\mathrm{hyp}}(p)$ simplifies to the binomial sum $P_{a,\\mathrm{bin}}(p)$:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'P_{a,\\mathrm{hyp}}(p) &= \\sum_{d=0}^c\n'
            '\\frac{\\binom{D}{d}\\binom{N - D}{n - d}}{\\binom{N}{n}}, \\\\\n'
            'P_{a,\\mathrm{bin}}(p) &= \\sum_{d=0}^c \\binom{n}{d} p^d (1 - p)^{n - d}.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'A two-point purchasing contract specifies four numbers $(\\mathrm{AQL}, \\mathrm{LTPD}, \\alpha, \\beta)$ and chooses the smallest sample size $n$ and matching cutoff $c$ whose OC curve passes above the supplier-protection anchor at $\\mathrm{AQL}$ and below the buyer-protection anchor at $\\mathrm{LTPD}$:\n'
            '\n'
            '$$\n'
            'P_a(\\mathrm{AQL}) \\ge 1 - \\alpha, \\qquad P_a(\\mathrm{LTPD}) \\le \\beta.\n'
            '$$\n'
            '\n'
            '### What Happens When Rejected Lots Are 100 % Screened: AOQ, AOQL, and ATI\n'
            '\n'
            'In *rectifying inspection*, accepted lots go to assembly (after replacing any bad items found in the sample of $n$ items), whereas rejected lots are 100 % screened so every defective item in a rejected lot is caught and replaced with a good one. Thus a rejected lot leaves 0 outgoing defects, while an accepted lot (occurring with probability $P_a(p)$ overall) leaves an average of $p(N - n)$ uninspected bad items diluted across the full lot size $N$.\n'
            '\n'
            'Dividing expected surviving defects $p P_a(p)(N - n)$ by lot size $N$ gives the *Average Outgoing Quality* $\\mathrm{AOQ}(p)$, whose peak across all possible incoming defect rates $p$ is the *Average Outgoing Quality Limit* $\\mathrm{AOQL}$ — a worst-case ceiling guaranteed regardless of how badly a supplier slips. Meanwhile, *Average Total Inspection* $\\mathrm{ATI}(p)$ adds the initial sample of $n$ items to the remaining $(N - n)$ items screened whenever a lot is rejected (which occurs with probability $1 - P_a(p)$ overall):\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\mathrm{AOQ}(p) &= p\\,P_a(p)\\,\\frac{N - n}{N}, \\qquad\n'
            '\\mathrm{AOQL} = \\max_{0 \\le p \\le 1} \\mathrm{AOQ}(p), \\\\\n'
            '\\mathrm{ATI}(p) &= n + \\bigl[1 - P_a(p)\\bigr]\\,(N - n).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            '### Saving Sample Size with Continuous Measurements (Variables Sampling)\n'
            '\n'
            'Counting pass/fail attributes throws away how *close* each part came to failing. When a Gaussian characteristic $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$ (such as bolt tensile strength in MPa) is measured on a continuous scale against a lower specification limit $\\mathrm{LSL}$, the true lot fraction defective is $p = \\Phi((\\mathrm{LSL} - \\mu)/\\sigma)$, meaning the lot mean sits $z_p = \\Phi^{-1}(1 - p) = (\\mu - \\mathrm{LSL})/\\sigma$ standard deviations above $\\mathrm{LSL}$.\n'
            '\n'
            "A *variables sampling plan* $(n, k)$ measures $n$ items and accepts the lot whenever the sample mean sits at least $k$ sample standard deviations above $\\mathrm{LSL}$, $(\\bar{X} - \\mathrm{LSL})/S \\ge k$. Multiplying both sides by $\\sqrt{n}$ recognizes $\\sqrt{n}(\\bar{X} - \\mathrm{LSL})/S$ as a noncentral Student $t$ variable $T^{\\prime}\\mathstrut_{n-1}(z_p\\sqrt{n})$ with $n - 1$ degrees of freedom (simplifying to a normal formula $\\Phi((z_p - k)\\sqrt{n})$ if $\\sigma$ were already known exactly). In Wallis' (1947) sample-size formula $n_W$ below, the first squared ratio sets the known $\\sigma$ sample size from the risk gap $z_{\\mathrm{AQL}} - z_{\\mathrm{LTPD}}$, while the multiplier $(1 + k_0^2 / 2)$ shows the extra sample size needed because $S$ has to be estimated alongside $\\bar{X}$:\n"
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'P_{a,\\text{unknown }\\sigma}(p)\n'
            '&= P\\!\\left(T^{\\prime}_{n - 1}\\bigl(z_p\\sqrt{n}\\bigr) \\ge k\\sqrt{n}\\right), \\\\\n'
            'P_{a,\\text{known }\\sigma}(p) &= \\Phi\\bigl((z_p - k)\\sqrt{n}\\bigr), \\\\\n'
            'n_W &\\approx \\left(\\frac{z_\\alpha + z_\\beta}\n'
            '{z_{\\mathrm{AQL}} - z_{\\mathrm{LTPD}}}\\right)^2\n'
            '\\left(1 + \\frac{k_0^2}{2}\\right).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $N, n, c$ | Lot size, sample size, and maximum allowed defects in sample | items |\n'
            '| $\\mathrm{AQL}, \\mathrm{LTPD}$ | Acceptable quality limit and lot tolerance fraction defective | fraction or percent |\n'
            "| $\\alpha, \\beta$ | Producer's risk at $\\mathrm{AQL}$ and consumer's risk at $\\mathrm{LTPD}$ | probability |\n"
            '| $\\mathrm{AOQ}(p), \\mathrm{AOQL}$ | Average outgoing defect rate after screening and its worst-case peak | fraction or percent |\n'
            '| $\\mathrm{ATI}(p)$ | Average total items inspected per lot including screened rejections | items / lot |\n'
            '| $k$ | Minimum required $(\\bar{X} - \\mathrm{LSL})/S$ margin in variables sampling | dimensionless |'
        ),
    md(r"""## Inside the Algorithm: Step by Step in Plain Python

At any trial cutoff $c = 0, 1, 2, \dots$, acceptance probability $P_a(\mathrm{LTPD}; n, c)$ drops monotonically as sample size $n$ increases, so binary search instantly finds the smallest integer $n_c$ that satisfies consumer protection $P_a(\mathrm{LTPD}; n_c, c) \le \beta$. Checking $c = 0, 1, 2, \dots$ in ascending order and stopping at the first $c$ whose $n_c$ *also* satisfies producer protection $P_a(\mathrm{AQL}; n_c, c) \ge 1 - \alpha$ guarantees the globally smallest sample size $n$. Below we code both this integer lattice search and the exact noncentral $t$ solver for $(n, k)$ variables plans, verifying exact agreement with `engstat.sampling`.

> **Common Pitfalls and Watch-Outs:**
> - **The $c = 0$ Zero-Defect Trap:** For $c = 0$, $P_a(p) = (1 - p)^n$ plunges downward right from $p = 0$ with slope ${-n}$ and no flat shoulder. Sizing a $c = 0$ plan to protect the buyer at $\mathrm{LTPD}$ forces good suppliers at $\mathrm{AQL}$ to suffer huge false-rejection rates.
> - **Use Hypergeometric Probabilities When $n / N > 0.10$:** When you sample more than 10 % of a small lot (say $n = 132$ out of $N = 200$ castings), sampling without replacement sharpens the OC curve noticeably relative to binomial formulas (`lot_size=200`).
> - **Variables Sampling Assumes Bell-Curve Tails:** Inferring 1 % tail defect rates from $(\bar{X} - \mathrm{LSL})/S \ge k$ relies heavily on Gaussian tail shape; never apply a normal variables plan to skewed surface roughness or trace-impurity lots without verifying normality first."""),
    code(r'''aql_t, ltpd_t, alpha_t, beta_t = 0.01, 0.05, 0.05, 0.10

# Step 1: Binary-search the smallest n protecting the consumer at each c = 0, 1, 2, ... until producer risk <= alpha
plan_manual = None
for c_try in range(25):
    lo_n, hi_n = c_try + 1, 5000
    while lo_n < hi_n:
        mid_n = (lo_n + hi_n) // 2
        if stats.binom.cdf(c_try, mid_n, ltpd_t) <= beta_t:
            hi_n = mid_n
        else:
            lo_n = mid_n + 1
    if stats.binom.cdf(c_try, lo_n, aql_t) >= 1.0 - alpha_t:
        plan_manual = (lo_n, c_try)
        break

plan_lib = sampling.design_single(aql_t, ltpd_t, alpha=alpha_t, beta=beta_t)

# Step 2: Solve exact noncentral-t acceptance equations for an unknown-sigma variables plan (n, k)
z1, z2 = float(stats.norm.isf(aql_t)), float(stats.norm.isf(ltpd_t))
za, zb = float(stats.norm.isf(alpha_t)), float(stats.norm.isf(beta_t))
k0_seed = (z1 * zb + z2 * za) / (za + zb)

def solve_nct_k(n_val: int, zp: float, target_pa: float) -> float:
    sq = float(np.sqrt(n_val))
    lo_k, hi_k = k0_seed - 2.0, k0_seed + 2.0
    while stats.nct.sf(lo_k * sq, n_val - 1, zp * sq) < target_pa:
        lo_k -= 4.0
    while stats.nct.sf(hi_k * sq, n_val - 1, zp * sq) > target_pa:
        hi_k += 4.0
    return float(
        optimize.brentq(
            lambda kv: stats.nct.sf(kv * sq, n_val - 1, zp * sq) - target_pa,
            lo_k,
            hi_k,
            xtol=1e-14,
            rtol=1e-14,
        )
    )


vp_manual = None
for n_try in range(4, 200):
    sq_n = float(np.sqrt(n_try))
    k_cons = solve_nct_k(n_try, z2, beta_t)
    if float(stats.nct.sf(k_cons * sq_n, n_try - 1, z1 * sq_n)) >= 1.0 - alpha_t:
        k_prod = solve_nct_k(n_try, z1, 1.0 - alpha_t)
        vp_manual = (n_try, 0.5 * (k_cons + k_prod))
        break

vp_lib = sampling.design_variables(aql_t, ltpd_t, alpha=alpha_t, beta=beta_t, sigma_known=False)

# Step 3: Verify exact match with engstat.sampling.design_single and design_variables
heading("Verification: Discrete Attribute & Noncentral-t Variables Design vs. engstat.sampling")
print(f"Manual attribute plan (n, c) = {plan_manual}  |  engstat = ({plan_lib.n}, {plan_lib.c})")
print(f"Manual variables plan (n, k) = ({vp_manual[0]}, {vp_manual[1]:.8f})  |  engstat = ({vp_lib.n}, {vp_lib.k:.8f})")

assert plan_manual == (plan_lib.n, plan_lib.c) == (132, 3)
assert vp_manual[0] == vp_lib.n and np.isclose(vp_manual[1], vp_lib.k, rtol=1e-11, atol=0.0)
assert vp_lib.pa(aql_t) >= 1.0 - alpha_t and vp_lib.pa(ltpd_t) <= beta_t'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: Receiving $N = 5000$ M8 Structural Bolts and Why $c = 0$ Punishes Good Suppliers

For incoming pallets of $N = 5000$ M8 structural bolts under contract targets $\mathrm{AQL} = 1.0$ % with $\alpha = 0.05$ and $\mathrm{LTPD} = 5.0$ % with $\beta = 0.10$, we first show how scaling sample size across $(50, 1)$, $(100, 2)$, and $(200, 4)$ sharpens OC discrimination. Next, we compare the optimal attribute plan $(n = 132, c = 3)$ and continuous variables plan $(n = 55, k = 1.95)$ directly against the buyer-matched zero-defect plan $(n = 45, c = 0)$."""),
    code(r'''n0_zero = next(n for n in range(1, 500) if sampling.oc_attributes(n, 0, ltpd_t) <= beta_t)
zero_plan = sampling.SamplingPlan(n0_zero, 0)
hyp_aql = float(sampling.oc_attributes(plan_lib.n, plan_lib.c, aql_t, lot_size=5000))
hyp_ltpd = float(sampling.oc_attributes(plan_lib.n, plan_lib.c, ltpd_t, lot_size=5000))

heading("Case Study 1: M8 Bolt Contract Plan (132, 3) vs. Zero-Defect Plan (45, 0)")
print(f"Contract plan (n = {plan_lib.n}, c = {plan_lib.c}):")
print(f"  Binomial Pa(1 %) = {plan_lib.pa(0.01):.4f} (producer risk {1 - plan_lib.pa(0.01):.4f}) | Hypergeom(N=5000) = {hyp_aql:.4f}")
print(f"  Binomial Pa(5 %) = {plan_lib.pa(0.05):.4f} (consumer risk {plan_lib.pa(0.05):.4f})     | Hypergeom(N=5000) = {hyp_ltpd:.4f}")
print(f"Zero-defect plan (n = {zero_plan.n}, c = 0) matched at Pa(5 %) = {zero_plan.pa(0.05):.4f}:")
print(f"  Producer risk at AQL (1 % defective) jumps to {1 - zero_plan.pa(0.01):.1%} (rejecting > 1 in 3 good lots)")

assert zero_plan.n == 45 and (1.0 - zero_plan.pa(0.01)) > 0.35
assert abs(hyp_aql - plan_lib.pa(0.01)) < 0.003

p_vec = np.linspace(0.0, 0.10, 350)
fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
for (n_s, c_s), col_s in zip(((50, 1), (100, 2), (200, 4)), (plotting.COLORS["cerulean"], plotting.COLORS["cobalt"], plotting.COLORS["indigo"])):
    ax1.plot(100.0 * p_vec, sampling.oc_attributes(n_s, c_s, p_vec), color=col_s, lw=1.65, label=f"n = {n_s}, c = {c_s}")
ax1.step([0.0, 3.0, 3.0, 10.0], [1.0, 1.0, 0.0, 0.0], ":", where="post", color=plotting.COLORS["ink"], lw=1.2, label="Ideal 3 % step")
ax1.set(xlabel="Lot fraction defective p (%)", ylabel="Acceptance probability Pa (-)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Sample-size OC discrimination")

ax2.plot(100.0 * p_vec, plan_lib.pa(p_vec), color=plotting.COLORS["cobalt"], lw=1.75, label="Attributes (n=132, c=3)")
ax2.plot(100.0 * p_vec, zero_plan.pa(p_vec), "--", color=plotting.COLORS["crimson"], lw=1.65, label="Zero-defect (n=45, c=0)")
ax2.plot(100.0 * p_vec, vp_lib.pa(p_vec), "-.", color=plotting.COLORS["cerulean"], lw=1.65, label=f"Variables (n={vp_lib.n}, k={vp_lib.k:.2f})")
ax2.plot([1.0, 5.0], [0.95, 0.10], "o", color=plotting.COLORS["ink"], ms=5.2, label="Contract targets")
ax2.set(xlabel="Lot fraction defective p (%)", ylabel="Acceptance probability Pa (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Contract vs. c = 0 & variables")
plt.show()'''),
    md(r"""**How to Read Figure 16.1:** Panel `(a)` compares three plans sharing the same $c / n = 2$ % sample allowance: quadrupling $n$ from 50 to 200 bends the S-curve steeper toward the ideal vertical step at 3 %. Panel `(b)` compares our contract attribute plan $(132, 3)$, the continuous variables plan $(55, 1.95)$, and the zero-defect plan $(45, 0)$ against the two black contract anchor circles (95 % acceptance at 1 % defective, 10 % acceptance at 5 % defective): both $(132, 3)$ and $(55, 1.95)$ hit both anchors cleanly, whereas the dashed crimson $c = 0$ curve sags immediately from $p = 0$, rejecting 36.4 % of good 1 %-defective supplier lots.

### Case Study 2: Rectifying Screening Workload and Continuous Bolt Tensile Testing

When rejected 5000-bolt pallets undergo 100 % screening under $(n = 132, c = 3)$, we evaluate the outgoing quality ceiling $\mathrm{AOQL}$ and the inspection workload $\mathrm{ATI}$. Then, for destructive bolt tensile pull testing against $\mathrm{LSL} = 800.0$ MPa with $\sigma = 20.0$ MPa, we see how measuring continuous MPa values cuts destructive sample size from 132 bolts down to 55 bolts under unknown $\sigma$ or 19 bolts under known $\sigma$, confirmed across 20,000 simulated shipments."""),
    code(r'''rect_plan = sampling.SamplingPlan(plan_lib.n, plan_lib.c, lot_size=5000)
aoql_val, p_worst = rect_plan.aoql()

vp_known = sampling.design_variables(aql_t, ltpd_t, alpha=alpha_t, beta=beta_t, sigma_known=True)
rng_var = np.random.default_rng(16)
lsl_bolt, sig_bolt = 800.0, 20.0  # MPa
mc_pa = {}
for q_def in (aql_t, ltpd_t):
    mu_lot = lsl_bolt + float(stats.norm.isf(q_def)) * sig_bolt
    samples_2d = rng_var.normal(mu_lot, sig_bolt, (20_000, vp_lib.n))
    stat_k = (samples_2d.mean(axis=1) - lsl_bolt) / samples_2d.std(axis=1, ddof=1)
    mc_pa[q_def] = float(np.mean(stat_k >= vp_lib.k))

heading("Case Study 2: Rectifying Inspection Guarantee and Variables Sampling Verification")
print(f"Rectifying (n = 132, c = 3, N = 5000): AOQL = {100.0 * aoql_val:.3f} % at incoming p* = {100.0 * p_worst:.2f} %")
print(f"  ATI at AQL (1.0 %) = {rect_plan.ati(0.01):.0f} bolts/lot | ATI at LTPD (5.0 %) = {rect_plan.ati(0.05):.0f} bolts/lot")
print(f"Variables plan (known sigma)   : n = {vp_known.n:2d}, k = {vp_known.k:.4f}")
print(f"Variables plan (unknown sigma) : n = {vp_lib.n:2d}, k = {vp_lib.k:.4f} (2.4x smaller sample than n = 132 attributes)")
print(f"  20,000-lot MC Pa(1 %) = {mc_pa[0.01]:.4f} (exact {vp_lib.pa(0.01):.4f}) | MC Pa(5 %) = {mc_pa[0.05]:.4f} (exact {vp_lib.pa(0.05):.4f})")

assert aoql_val < 0.015 and rect_plan.ati(0.05) > 4500.0
assert vp_known.n < vp_lib.n < plan_lib.n
assert abs(mc_pa[0.01] - vp_lib.pa(0.01)) < 0.006 and abs(mc_pa[0.05] - vp_lib.pa(0.05)) < 0.006

p_rect = np.linspace(0.0, 0.08, 320)
fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
ax1.plot(100.0 * p_rect, 100.0 * rect_plan.aoq(p_rect), color=plotting.COLORS["cobalt"], lw=1.75, label="AOQ(p)")
ax1.axhline(100.0 * aoql_val, color=plotting.COLORS["crimson"], ls="--", lw=1.25, label=f"AOQL = {100.0 * aoql_val:.2f} %")
ax1.plot(100.0 * p_worst, 100.0 * aoql_val, "o", color=plotting.COLORS["crimson"], ms=5.2)
ax1.set(xlabel="Incoming fraction defective p (%)", ylabel="Average outgoing quality AOQ (%)", ylim=(-0.04, 1.65))
ax1.legend(loc="center right")
plotting.panel_label(ax1, "(a)", "Rectifying outgoing quality")

ax2.plot(100.0 * p_rect, rect_plan.ati(p_rect), color=plotting.COLORS["carmine"], lw=1.75, label="Expected ATI(p)")
ax2.axhline(plan_lib.n, color=plotting.COLORS["ink"], ls=":", lw=1.1, label=f"Sample minimum n = {plan_lib.n}")
ax2.axhline(5000.0, color=plotting.COLORS["muted"], ls="--", lw=1.0, label="Full screening N = 5000")
ax2.set(xlabel="Incoming fraction defective p (%)", ylabel="Average total inspection (bolts/lot)")
ax2.legend(loc="center right")
plotting.panel_label(ax2, "(b)", "Rectifying inspection workload")
plt.show()'''),
    md(r"""**How to Read Figure 16.2:** Panel `(a)` plots Average Outgoing Quality (%) after 100 % screening of rejected 5000-bolt lots: outgoing defects stay low when incoming lots are already clean (left side) *and* when incoming lots are so bad that almost every pallet gets rejected and 100 % sorted (right side), peaking in between at $\mathrm{AOQL} = 1.43$ % when incoming lots sit at $p^{\ast} = 2.20$ % defective. Panel `(b)` shows who pays the sorting bill via Average Total Inspection: at 1.0 % defective, an average of 336 bolts per pallet are inspected, whereas slipping to 5.0 % defective forces $> 4530$ out of every 5000 bolts to be hand-sorted.

## Conceptual Exploration and Self-Check Questions

Acceptance sampling is a loading-dock safety net, not a replacement for upstream process control (Chapter 11): sampling blocks bad shipments and creates strong economic pressure through lot rejections, while low-ppm excellence still has to be built into the manufacturing process itself.

<details><summary><strong>Self-Check Question 1: Suppose your supplier starts shipping M8 bolts in double-sized pallets of $N = 10{,}000$ instead of $N = 5000$, while you keep the exact same $(n = 132, c = 3)$ plan. Does your consumer protection at 5 % defective get noticeably worse?</strong></summary>

No. Once lot size $N$ exceeds roughly $10 n$ (here $N \ge 1320$ bolts), the OC curve depends almost entirely on the *absolute* sample size $n = 132$, not on the sampling fraction $n / N$ of the pallet. Both $N = 5000$ and $N = 10{,}000$ sit right on the binomial curve with $P_a(0.05) \approx 0.098$.
</details>

<details><summary><strong>Self-Check Question 2: Why does having to estimate sample standard deviation $S$ raise the continuous variables sample size from $n = 19$ bolts under known $\sigma$ up to $n = 55$ bolts under unknown $\sigma$ for the exact same contract risks?</strong></summary>

In the acceptance rule $\bar{X} - k S \ge \mathrm{LSL}$, random sample-to-sample jitter in $S$ gets multiplied by $k \approx 1.95$. By Wallis' variance formula $\mathrm{Var}(\bar{X} - k S) \approx \frac{\sigma^2}{n}(1 + k^2 / 2)$, noise in $S$ inflates total decision variance by $1 + 1.95^2 / 2 \approx 2.90\times$, closely matching the exact sample-size jump $55 / 19 = 2.89\times$.
</details>

> **Where to Go Next in Volume II (`engstat-advanced`):** Fixed-sample lot plans commit to inspecting all $n$ items even when the very first ten items are spotless or clearly defective, and they ignore historical supplier track records. To integrate prior lot quality or stop item-by-item as soon as a risk boundary is crossed, continue to [Vol. II Ch. 13 · Bayesian Qualification](https://ktwyw.github.io/engstat-advanced/notebooks/bayesian-reliability) and [Vol. II Ch. 16 · Sequential Testing (Wald SPRT)](https://ktwyw.github.io/engstat-advanced/notebooks/sequential-testing-sprt)."""),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['16_acceptance_sampling'], 1))),
    md(r"""## References

1. **ISO 2859-1:1999** (1999). *Sampling procedures for inspection by attributes — Part 1: Sampling schemes indexed by acceptance quality limit (AQL) for lot-by-lot inspection*. International Organization for Standardization, Geneva.
2. **ISO 3951-1:2022** (2022). *Sampling procedures for inspection by variables — Part 1: Specification for single sampling plans indexed by acceptance quality limit (AQL) for lot-by-lot inspection for a single quality characteristic and a single AQL*. International Organization for Standardization, Geneva.
3. **Odeh, R. E., & Owen, D. B.** (1980). *Tables for Normal Tolerance Limits, Sampling Plans, and Screening*. Marcel Dekker. ISBN 978-0-8247-6944-4.
4. **Schilling, E. G., & Neubauer, D. V.** (2017). *Acceptance Sampling in Quality Control* (3rd ed.). Chapman & Hall/CRC. https://doi.org/10.4324/9781315120744
5. **Wallis, W. A.** (1947). Use of variables in acceptance inspection for percent defective. In C. Eisenhart, M. W. Hastay, & W. A. Wallis (Eds.), *Selected Techniques of Statistical Analysis* (Ch. 1, pp. 3–93). McGraw-Hill."""),
]

# ========================================================================================
# 17_non_normal_capability
CHAPTERS_10_18['17_non_normal_capability'] = [
    md(
            '[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/17_non_normal_capability.ipynb)\n'
            '\n'
            '# 17 · Process Capability When Data Are Skewed\n'
            '\n'
            '**Prerequisites:** Chapters 02 (Distribution Fitting), 04 (Bootstrap Inference), and 11 (Control Charts and Process Capability)  ·  **Estimated Study Time:** 60 minutes\n'
            '\n'
            'Many shop-floor and analytical measurements have a hard physical wall at zero and a one-sided upper specification limit $\\mathrm{USL}$: turned surface roughness $R_a > 0$, shaft runout, flatness error, cleanroom particle count, or trace metallic impurity. On a healthy machine, most parts cluster smoothly near a low baseline around $R_a \\approx 0.60$ $\\mu\\mathrm{m}$ while occasional chip chatter or insert wear stretches a long right-hand tail toward $\\mathrm{USL} = 1.60$ $\\mu\\mathrm{m}$.\n'
            '\n'
            'What goes wrong if someone plugs right-skewed roughness numbers straight into the standard bell-curve formula $\\hat P_{pu} = (\\mathrm{USL} - \\bar{x}) / (3s)$? Fitting a symmetric bell curve to lopsided positive data makes two opposite mistakes at once: on the left, $\\bar{x} - 3s$ often extends below zero to predict physically impossible *negative* surface roughness, while on the right, the bell curve drops off far too fast and understates actual out-of-spec parts past $\\mathrm{USL}$ by factors of 20 to 60.\n'
            '\n'
            'Two practical remedies fix that distortion without forcing symmetry onto the raw data:\n'
            "1. **Percentile matching on the physical scale (ISO 22514-2):** Fit a skewed physical curve (such as lognormal, Weibull, or gamma) directly in micrometers and replace $\\mu$ and $\\mu + 3\\sigma$ with the curve's 50 % median and 99.865 % upper tail percentile.\n"
            '2. **Box–Cox power transformation:** Apply a continuous power or logarithm transform $y^{(\\lambda)}(x)$ to *both* the positive measurements and $\\mathrm{USL}$ so the transformed data follow a symmetric bell curve, accompanied by bootstrap resampling to gauge finite-sample uncertainty.\n'
            '\n'
            '### Learning Objectives\n'
            '- **Conceptual & Statistical:** Show why applying symmetric Gaussian $C_{pk}$ / $P_{pk}$ formulas to right-skewed measurements severely understates defective ppm, and formulate ISO 22514-2 percentile ratios alongside Box–Cox power transformations.\n'
            '- **Algorithmic:** Compute two-parameter lognormal percentile capability ratios, maximize the cancellation-safe Box–Cox log-likelihood (`scipy.special.boxcox`), and build 1000-resample bootstrap confidence intervals in NumPy and SciPy.\n'
            '- **Verification:** Match both ISO 22514-2 percentile and Box–Cox capability calculations against `spc.capability_nonnormal`, and benchmark predicted defect ppm against a known lognormal generating process.'
        ),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special, stats
from engstat import distributions as dist, spc

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(
            '## Physical Principles and Statistical Formulation\n'
            '\n'
            '### Replacing $\\mu \\pm 3\\sigma$ with Real Tail Percentiles (ISO 22514-2)\n'
            '\n'
            'Why do standard capability formulas divide by $6\\sigma$ and $3\\sigma$? On a Gaussian bell curve, $\\mu - 3\\sigma$ sits at cumulative probability $\\Phi(-3) \\approx 0.00135$ (0.135 %), the center sits at the median 0.50 (50 %), and $\\mu + 3\\sigma$ sits at $\\Phi(+3) \\approx 0.99865$ (99.865 %), enclosing 99.73 % of parts.\n'
            '\n'
            'ISO 22514-2:2017 (building on Clements, 1989) keeps those exact tail probabilities for any fitted continuous distribution $F_\\theta$ by reading off its 0.135 % quantile $x_{0.00135}$, median $x_{0.50}$, and 99.865 % quantile $x_{0.99865}$. In the ratios below, the numerators measure available drawing clearance from the process median $x_{0.50}$ to $\\mathrm{USL}$ or $\\mathrm{LSL}$, while the denominators measure the actual physical length of the upper tail $x_{0.99865} - x_{0.50}$ or lower tail $x_{0.50} - x_{0.00135}$ — reducing back to ordinary $P_p$ and $P_{pk}$ whenever $F_\\theta$ happens to be normal:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            'P_p &= \\frac{\\mathrm{USL} - \\mathrm{LSL}}{x_{0.99865} - x_{0.00135}}, \\\\\n'
            'P_{pu} &= \\frac{\\mathrm{USL} - x_{0.50}}{x_{0.99865} - x_{0.50}}, \\qquad\n'
            'P_{pl} = \\frac{x_{0.50} - \\mathrm{LSL}}{x_{0.50} - x_{0.00135}}, \\qquad\n'
            'P_{pk} = \\min(P_{pl}, P_{pu}).\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'For a two-parameter lognormal distribution where $\\ln X \\sim \\mathcal{N}(\\ln m, s_{\\ln}^2)$ has physical median $m$ and log-spread $s_{\\ln}$, the 99.865 % quantile is simply $x_{0.99865} = m e^{3 s_{\\ln}}$, giving $P_{pu} = (\\mathrm{USL} - m) / (m e^{3 s_{\\ln}} - m)$.\n'
            '\n'
            '### Bending Skewed Data onto a Bell Curve: The Box–Cox Transformation\n'
            '\n'
            'Instead of measuring ratios on the skewed raw scale, Box & Cox (1964) apply a smooth family of power transformations indexed by exponent $\\lambda$ to strictly positive data $x_i > 0$. Subtracting $1$ and dividing by $\\lambda$ makes the formula connect smoothly to the natural logarithm $\\ln x$ right at $\\lambda = 0$:\n'
            '\n'
            '$$\n'
            'y^{(\\lambda)}(x) = \\begin{cases}\n'
            '\\dfrac{x^\\lambda - 1}{\\lambda}, & \\lambda \\ne 0, \\\\[8pt]\n'
            '\\ln x, & \\lambda = 0.\n'
            '\\end{cases}\n'
            '$$\n'
            '\n'
            'How do we choose $\\lambda$ objectively from $n$ measurements? If we only minimized the variance of $y_i^{(\\lambda)}$, picking an extreme exponent could shrink all transformed numbers near zero artificially. Transforming probability densities from $y^{(\\lambda)}$ back to the original physical $x$ scale multiplies by the derivative $\\mathrm{d}y^{(\\lambda)}/\\mathrm{d}x = x^{\\lambda - 1}$ on each data point. Taking logs produces the Box–Cox *profile log-likelihood* $\\ell_p(\\lambda)$ below, where the first term rewards exponents $\\lambda$ that make the transformed residuals tight and Gaussian, while the second Jacobian sum $(\\lambda - 1)\\sum \\ln x_i$ keeps every trial exponent honest on the original physical scale:\n'
            '\n'
            '$$\n'
            '\\begin{aligned}\n'
            '\\ell_p(\\lambda) &= -\\frac{n}{2}\\ln\\!\\left[\\frac{1}{n}\\sum_{i=1}^n\n'
            '\\bigl(y_i^{(\\lambda)} - \\bar{y}^{(\\lambda)}\\bigr)^2\\right]\n'
            '{}+ (\\lambda - 1)\\sum_{i=1}^n \\ln x_i.\n'
            '\\end{aligned}\n'
            '$$\n'
            '\n'
            'At the maximum-likelihood exponent $\\hat{\\lambda} = \\arg\\max_\\lambda \\ell_p(\\lambda)$, we transform the specification limit $y^{(\\hat{\\lambda})}(\\mathrm{USL})$ alongside the data and compute standard normal capability $\\hat P_{pu,\\mathrm{BC}} = [y^{(\\hat{\\lambda})}(\\mathrm{USL}) - \\bar{y}^{(\\hat{\\lambda})}] / (3 s_y)$.\n'
            '\n'
            '| Symbol | Meaning | Units |\n'
            '| :--- | :--- | :--- |\n'
            '| $R_a, \\mathrm{USL}$ | Turned surface roughness and upper drawing specification limit | $\\mu\\mathrm{m}$ |\n'
            '| $x_{0.00135}, x_{0.50}, x_{0.99865}$ | Fitted 0.135 %, median (50 %), and 99.865 % quantiles | $\\mu\\mathrm{m}$ |\n'
            '| $m, s_{\\ln}$ | Lognormal physical median and log-scale standard deviation | $\\mu\\mathrm{m}$, dimensionless |\n'
            '| $\\lambda, y^{(\\lambda)}$ | Box–Cox power exponent and transformed Gaussian reading | dimensionless, $(\\mu\\mathrm{m})^\\lambda$ |\n'
            '| $P_{pu}$ | Upper process performance index (percentile or Box–Cox scale) | dimensionless |'
        ),
    md(r"""## Inside the Algorithm: Step by Step in Plain Python

Let us draw $n = 150$ turned-shaft roughness readings $R_a$ in micrometers from a known lognormal machining process (with true median $m_{\mathrm{true}} = 0.60$ $\mu\mathrm{m}$, log-spread $s_{\ln,\mathrm{true}} = 0.35$, and upper limit $\mathrm{USL} = 1.60$ $\mu\mathrm{m}$ specified), implement both the ISO 22514-2 lognormal percentile index and Box–Cox profile log-likelihood optimization in plain Python, and check exact agreement with `spc.capability_nonnormal`.

> **Common Pitfalls and Watch-Outs:**
> - **Use `scipy.special.boxcox` Near $\lambda \approx 0$:** Computing `(x**lam - 1.0) / lam` naively loses floating-point precision when $\lambda$ sits close to zero (which happens whenever data are nearly lognormal, since $\lambda = 0$ corresponds to $\ln x$ exactly). `scipy.special.boxcox` uses `expm1(lam * log(x)) / lam` so $\lambda \to 0$ stays completely smooth.
> - **Tail-Shape Sensitivity Beyond 99.7 %:** Predicting parts-per-million past $\mathrm{USL}$ from 150 shafts extrapolates into a far tail containing zero or one observed data point. Always inspect a probability plot (`probplot`) and report a bootstrap confidence interval rather than quoting a bare three-digit ppm number.
> - **Strictly Positive Numbers Required:** Both two-parameter lognormal fits and Box–Cox transforms require $x_i > 0$ (and $\mathrm{LSL} > 0$ whenever a lower specification limit exists)."""),
    code(r'''# Step 1: Simulate n = 150 right-skewed turned-shaft roughness readings (Ra in um)
rng_ra = np.random.default_rng(17)
true_law = stats.lognorm(s=0.35, scale=0.60)  # median 0.60 um
ra_um = true_law.rvs(150, random_state=rng_ra)
usl_um = 1.60
true_ppm = float(1e6 * true_law.sf(usl_um))
true_ppu = float((usl_um - 0.60) / (0.60 * np.exp(3.0 * 0.35) - 0.60))

# Step 2: Fit 2-parameter lognormal MLE on log(Ra) and evaluate ISO 22514-2 percentile Ppu
log_ra = np.log(ra_um)
m_hat = float(np.exp(log_ra.mean()))
s_hat = float(log_ra.std(ddof=0))
z_3 = float(stats.norm.isf(stats.norm.cdf(-3.0)))  # = 3.0
q99865_manual = float(m_hat * np.exp(z_3 * s_hat))
ppu_ln_manual = (usl_um - m_hat) / (q99865_manual - m_hat)
ppm_ln_manual = float(1e6 * stats.lognorm.sf(usl_um, s=s_hat, scale=m_hat))

lib_ln = spc.capability_nonnormal(ra_um, usl=usl_um, dist="lognorm", method="percentile")

# Step 3: Maximize the Box-Cox profile log-likelihood using cancellation-safe special.boxcox
def neg_boxcox_profile_llf(lam: float) -> float:
    y_t = special.boxcox(ra_um, lam)
    var_mle = float(np.mean((y_t - y_t.mean()) ** 2))
    return 0.5 * ra_um.size * np.log(var_mle) - (lam - 1.0) * float(np.sum(log_ra))


opt_bc = optimize.minimize_scalar(neg_boxcox_profile_llf, bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-12})
lam_manual = float(opt_bc.x)
y_bc = special.boxcox(ra_um, lam_manual)
usl_bc = float(special.boxcox(usl_um, lam_manual))
ppu_bc_manual = float((usl_bc - y_bc.mean()) / (3.0 * y_bc.std(ddof=1)))

lib_bc = spc.capability_nonnormal(ra_um, usl=usl_um, method="boxcox")

# Step 4: Verify exact match against engstat.spc.capability_nonnormal
heading("Verification: From-Scratch ISO 22514-2 & Box-Cox vs. spc.capability_nonnormal")
print(f"Lognormal Ppu manual = {ppu_ln_manual:.8f}  |  engstat = {lib_ln.ppu:.8f}")
print(f"Box-Cox lambda manual = {lam_manual:.8f} |  engstat = {lib_bc.boxcox_lambda:.8f}")
print(f"Box-Cox Ppu manual    = {ppu_bc_manual:.8f}  |  engstat = {lib_bc.ppu:.8f}")

assert np.isclose(ppu_ln_manual, lib_ln.ppu, rtol=1e-10, atol=0.0)
assert np.isclose(ppm_ln_manual, lib_ln.ppm_expected, rtol=1e-9, atol=0.0)
assert np.isclose(lam_manual, lib_bc.boxcox_lambda, rtol=1e-6, atol=1e-7)
assert np.isclose(ppu_bc_manual, lib_bc.ppu, rtol=1e-6, atol=1e-7)'''),
    md(
            '## Engineering Case Studies and Visualization\n'
            '\n'
            '### Case Study 1: Why Bell-Curve $P_{pu}$ Misses $58\\times$ the Real Roughness Defects\n'
            '\n'
            'Below we compare the naive bell-curve estimate $\\hat P_{pu,\\mathrm{norm}} = (\\mathrm{USL} - \\bar{x})/(3s)$ and its predicted out-of-spec ppm against AIC-selected `spc.capability_nonnormal` (percentile method) and Box–Cox transformation on our 150 turned steel shafts.'
        ),
    code(r'''ppu_norm = float((usl_um - ra_um.mean()) / (3.0 * ra_um.std(ddof=1)))
ppm_norm = float(1e6 * stats.norm.sf(usl_um, loc=ra_um.mean(), scale=ra_um.std(ddof=1)))
pct_auto = spc.capability_nonnormal(ra_um, usl=usl_um, dist="auto", method="percentile")

heading("Case Study 1: Turned Shaft Roughness Ra <= 1.60 um (n = 150)")
print(f"Sample summary: mean = {ra_um.mean():.3f} um, median = {np.median(ra_um):.3f} um, skewness = {stats.skew(ra_um):.2f}")
print(f"Ground-truth generating law : Ppu = {true_ppu:.3f}, nonconforming = {true_ppm:.0f} ppm")
print(f"Naive Gaussian assumption   : Ppu = {ppu_norm:.3f}, predicted     = {ppm_norm:.1f} ppm (underpredicted by {true_ppm / ppm_norm:.0f}x)")
print(f"\n{pct_auto}")
print(f"\n{lib_bc}")

assert ppm_norm < 0.05 * true_ppm  # Normal tail underpredicts defects by > 20x (here ~58x)
assert pct_auto.distribution == "lognorm"
assert abs(lib_bc.boxcox_lambda) < 0.25  # Near-zero lambda confirms logarithmic scale

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
r_grid = np.linspace(0.05, 3.10, 340)
fitted_dist = getattr(stats, pct_auto.distribution)(*pct_auto.params)
ax1.hist(ra_um, bins=22, density=True, color=plotting.COLORS["sky"], alpha=0.65, edgecolor=plotting.COLORS["cobalt"], lw=0.7, label="Observed Ra")
ax1.plot(r_grid, fitted_dist.pdf(r_grid), color=plotting.COLORS["cobalt"], lw=1.75, label="Fitted lognormal")
ax1.plot(r_grid, stats.norm.pdf(r_grid, ra_um.mean(), ra_um.std(ddof=1)), "--", color=plotting.COLORS["muted"], lw=1.4, label="Naive normal fit")
ax1.axvline(usl_um, color=plotting.COLORS["crimson"], lw=1.6, label=r"USL = $1.60\ \mu\mathrm{m}$")
ax1.axvline(fitted_dist.isf(stats.norm.cdf(-3.0)), color=plotting.COLORS["coral"], ls=":", lw=1.3, label=r"$x_{99.865}$ quantile")
ax1.set(xlabel=r"Surface roughness $R_a$ ($\mu\mathrm{m}$)", ylabel=r"Probability density ($\mu\mathrm{m}^{-1}$)", xlim=(0.05, 3.10), ylim=(0.0, 2.45))
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Skewed roughness & tail models")

(osm_n, osr_n), (slp_n, icp_n, _) = stats.probplot(ra_um, dist="norm")
ax2.plot(osm_n, osr_n, "o", color=plotting.COLORS["cobalt"], ms=4.2, alpha=0.85, label="Ordered Ra")
ax2.plot(osm_n, slp_n * osm_n + icp_n, "--", color=plotting.COLORS["crimson"], lw=1.4, label="Normal reference")
ax2.axhline(usl_um, color=plotting.COLORS["ink"], ls=":", lw=1.0, label=r"USL = $1.60\ \mu\mathrm{m}$")
ax2.set(xlabel="Standard normal quantile (-)", ylabel=r"Observed roughness $R_a$ ($\mu\mathrm{m}$)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Normal Q-Q curvature diagnostic")
plt.show()'''),
    md(
            "**How to Read Figure 17.1:** Panel `(a)` overlays the 150-shaft surface-roughness histogram with the fitted lognormal curve (solid cobalt) and the naive bell curve (dashed gray): the bell curve plunges to near zero before reaching the crimson $\\mathrm{USL} = 1.60$ $\\mu\\mathrm{m}$ wall (predicting just 43.4 ppm defective and falsely reporting $\\hat P_{pu} = 1.31$ capability), whereas the lognormal curve's 99.865 % quantile (dotted coral line) extends past $\\mathrm{USL}$, uncovering the real $\\sim 2500$ ppm defect rate and $\\hat P_{pu} = 0.84$. Panel `(b)` shows the unmistakable banana-shaped upward bend on a normal Q-Q plot that warns you immediately not to use Gaussian capability formulas.\n"
            '\n'
            '### Case Study 2: Checking the Fitted Skewed Curve and Bootstrapping $\\hat P_{pu}$\n'
            '\n'
            'Before signing off on an ISO 22514-2 percentile index, we compare candidate skewed distributions via AIC (`dist.fit_best`), verify that the points straighten out on a lognormal Q-Q plot, and run $B = 1000$ bootstrap resamples to put an honest 95 % confidence interval on $\\hat P_{pu}$.'
        ),
    code(r'''aic_ranking = dist.fit_best(ra_um, candidates=("lognorm", "gamma", "weibull_min", "norm"))

boot_rng = np.random.default_rng(170)
boot_ppu = np.array([
    spc.capability_nonnormal(
        boot_rng.choice(ra_um, size=ra_um.size, replace=True),
        usl=usl_um,
        dist=pct_auto.distribution,
    ).ppu
    for _ in range(1000)
])
ci_boot = tuple(float(v) for v in np.percentile(boot_ppu, [2.5, 97.5]))

heading("Case Study 2: Candidate AIC Ranking & 1000-Resample Bootstrap Interval")
print(dist.comparison_table(aic_ranking))
print(f"\nISO 22514-2 Ppu ({pct_auto.distribution}) = {pct_auto.ppu:.3f}, 95 % bootstrap CI [{ci_boot[0]:.3f}, {ci_boot[1]:.3f}]")
print(f"True generating population Ppu = {true_ppu:.3f} (enclosed inside 95 % bootstrap CI)")

assert aic_ranking[0].name == "lognorm" and aic_ranking[-1].name == "norm"
assert ci_boot[0] <= true_ppu <= ci_boot[1]

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
(osm_ln, osr_ln), _ = stats.probplot(ra_um, dist=fitted_dist)
ax1.plot(osm_ln, osr_ln, "o", color=plotting.COLORS["cobalt"], ms=4.2, alpha=0.85, label="Observed vs. lognormal")
ax1.plot([osm_ln.min(), osm_ln.max()], [osm_ln.min(), osm_ln.max()], "--", color=plotting.COLORS["crimson"], lw=1.3, label="1:1 identity line")
ax1.set(xlabel=r"Theoretical lognormal quantile ($\mu\mathrm{m}$)", ylabel=r"Observed roughness $R_a$ ($\mu\mathrm{m}$)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Lognormal Q-Q fit verification")

ax2.hist(boot_ppu, bins=26, density=True, color=plotting.COLORS["sky"], alpha=0.68, edgecolor=plotting.COLORS["cobalt"], lw=0.7, label="Bootstrap resamples")
ax2.axvline(pct_auto.ppu, color=plotting.COLORS["cobalt"], lw=1.6, label=f"Estimate = {pct_auto.ppu:.2f}")
ax2.axvline(true_ppu, color=plotting.COLORS["ink"], ls="-.", lw=1.4, label=f"True Ppu = {true_ppu:.2f}")
for bnd_i, bnd_v in enumerate(ci_boot):
    ax2.axvline(bnd_v, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="95 % bootstrap CI" if bnd_i == 0 else None)
ax2.set(xlabel=r"ISO 22514-2 upper performance $\hat{P}_{pu}$ (-)", ylabel="Probability density (-)", xlim=(0.54, 1.42))
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Bootstrap uncertainty of Ppu")
plt.show()'''),
    md(
            '**How to Read Figure 17.2:** Panel `(a)` plots the ordered roughness measurements directly against theoretical quantiles of the fitted lognormal curve along the dashed 1:1 line, confirming that the skewed upper tail fits without systematic bending. Panel `(b)` shows the 1000-resample bootstrap histogram of $\\hat P_{pu}$: the 95 % confidence interval $[0.69, 1.05]$ captures the true population value $P_{pu} = 0.90$ and sits completely below 1.33, giving clear evidence that the lathe needs a slower feed rate or larger tool-nose radius to meet the 1.60 $\\mu\\mathrm{m}$ drawing limit reliably.\n'
            '\n'
            '## Conceptual Exploration and Self-Check Questions\n'
            '\n'
            'Whenever you report a non-normal capability number on an engineering drawing review, always state *which method* was used (ISO 22514-2 percentile ratio vs. Box–Cox transform), *which distribution* was fitted, and its *bootstrap confidence interval*.\n'
            '\n'
            '<details><summary><strong>Self-Check Question 1: Even when Box–Cox picks $\\hat{\\lambda} = 0$ (an exact natural logarithm) on lognormal data, why does Box–Cox $\\hat P_{pu}$ differ slightly from ISO 22514-2 lognormal percentile $\\hat P_{pu}$ whenever capability is above or below 1.00?</strong></summary>\n'
            '\n'
            'At $\\lambda = 0$, Box–Cox computes the distance ratio on the *logarithmic* scale, $(\\ln\\mathrm{USL} - \\ln m)/(3 s_{\\ln})$, whereas ISO 22514-2 computes the ratio on the *physical micrometer* scale, $(\\mathrm{USL} - m)/(m e^{3 s_{\\ln}} - m)$. Both formulas agree at $P_{pu} = 1.00$ (where $\\mathrm{USL} = m e^{3 s_{\\ln}}$ holds) and imply the exact same defect ppm, but away from 1.00 the curved exponential map bends the physical-unit ratio relative to the log-unit ratio.\n'
            '</details>\n'
            '\n'
            '<details><summary><strong>Self-Check Question 2: Suppose a histogram looks lopsided or double-peaked because parts from two CNC spindles with different tool offsets were dumped into the same tote bin. Should you apply Box–Cox or fit a lognormal curve?</strong></summary>\n'
            '\n'
            'Neither. Mixing two distinct machines or mould cavities violates the single-stable-distribution assumption behind all capability indices. Separate the data by spindle first, align the two spindle offsets using control charts (Chapter 11), and only then evaluate capability.\n'
            '</details>\n\n'
            '> **Where to Go Next in Volume II (`engstat-advanced`):** When skewed or non-Gaussian quality metrics also exhibit batch-to-batch autocorrelation, multi-sensor coupling, or full functional curve tolerances across shear rate or wavelength, continue to [Vol. II Ch. 01 · Autocorrelated SPC](https://ktwyw.github.io/engstat-advanced/notebooks/autocorrelated-spc), [Vol. II Ch. 02 · Multivariate SPC](https://ktwyw.github.io/engstat-advanced/notebooks/multivariate-spc), [Vol. II Ch. 03 · PCA Sensor Fault Isolation](https://ktwyw.github.io/engstat-advanced/notebooks/pca-fault-diagnosis), and [Vol. II Ch. 04 · Functional Profile Monitoring](https://ktwyw.github.io/engstat-advanced/notebooks/profiles-and-changepoints).'
        ),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['17_non_normal_capability'], 1))),
    md(r"""## References

1. **Akaike, H.** (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, **19**(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
2. **Box, G. E. P., & Cox, D. R.** (1964). An analysis of transformations. *Journal of the Royal Statistical Society: Series B (Methodological)*, **26**(2), 211–252. https://doi.org/10.1111/j.2517-6161.1964.tb00553.x
3. **Clements, J. A.** (1989). Process capability calculations for non-normal distributions. *Quality Progress*, **22**(9), 95–100.
4. **Efron, B., & Tibshirani, R. J.** (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. https://doi.org/10.1201/9780429246593
5. **ISO 22514-2:2017** (2017). *Statistical methods in process management — Capability and performance — Part 2: Process capability and performance of time-dependent process models*. International Organization for Standardization, Geneva."""),
]

# ========================================================================================
# 18_attribute_agreement
CHAPTERS_10_18['18_attribute_agreement'] = [
    md(r"""[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/18_attribute_agreement.ipynb)

# 18 · Pass/Fail Inspector Agreement

**Prerequisites:** Chapters 03 (Binomial Confidence Limits), 05 (Classification Risks), and 12 (Gauge R&R)  ·  **Estimated Study Time:** 50–60 minutes

Many critical quality gates produce discrete pass/fail verdicts rather than millimeter readings: visual weld inspection, paint-blemish grading, ultrasonic crack sentencing, and go/no-go plug gauging. Suppose two visual weld inspectors examine 100 production welds independently and agree on 90 % of them. Does 90 % agreement prove your visual inspection gate is trustworthy?

Not necessarily. Imagine 95 % of welds coming off the robotic welder are good, and both inspectors simply say `"pass"` 95 % of the time out of habit without catching real cracks. Purely by independent chance, both will say `"pass"` on $0.95 \times 0.95 = 90.25$ % of welds and both will say `"fail"` on $0.05 \times 0.05 = 0.25$ % — delivering 90.5 % raw agreement with *zero* actual defect-detection skill.

Because discrete `"pass"`/`"fail"` labels have no continuous variance to plug into Chapter 12's ANOVA Gauge R&R, an *Attribute Agreement Analysis* presents $N \approx 30$ to 50 test specimens (deliberately balanced across good, defective, and borderline parts whose ground truth is verified by X-ray or master sectioning) to multiple inspectors across blinded repeat trials. We separate three distinct questions — does each inspector agree with their own earlier call (*repeatability*), do different inspectors agree with each other (*reproducibility*), and do they match X-ray ground truth (*accuracy*) — using chance-corrected kappa scores $\kappa$, exact binomial confidence intervals, and a breakdown between costly *false rejects* and dangerous *defect escapes*.

### Learning Objectives
- **Conceptual & Statistical:** Separate within-inspector repeatability, between-inspector reproducibility, and accuracy against a master standard; explain why high raw agreement on mostly good parts motivates chance-corrected kappa $\kappa$; and distinguish false rejects from defect escapes.
- **Algorithmic:** Compute pairwise Cohen's $\kappa$, multi-inspector Fleiss' $\kappa$ from an $N \times C$ vote-count table, and exact Clopper–Pearson Beta-quantile confidence bounds in plain NumPy and SciPy.
- **Verification:** Match manual Cohen's $\kappa$, Fleiss' $\kappa$, match percentages, and exact 95 % Clopper–Pearson intervals to machine precision against `engstat.msa`."""),
    code(r'''import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path("..").resolve()
if (ROOT / "src" / "engstat").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engstat") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat.git"]
    )

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from engstat import msa

from engstat import plotting

plotting.use_style(dpi=180)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "=" * len(text))'''),
    md(r"""## Physical Principles and Statistical Formulation

### How Visual Judgment Fails: Random Noise vs. a Shifted Personal Bar

Think of each physical weld $i \in \{1, \dots, N\}$ as having an underlying physical quality margin $q_i$, where $q_i > 0$ means a genuinely sound weld (with reference standard $s_i = \text{pass}$ label) and $q_i \le 0$ means an unacceptable flaw (with $s_i = \text{fail}$ label). On blinded repeat trial $t \in \{1, \dots, T\}$, inspector $j \in \{1, \dots, J\}$ forms a slightly noisy visual impression $Y_{ijt} = q_i + \varepsilon_{ijt}$ with perceptual scatter $\varepsilon_{ijt} \sim \mathcal{N}(0, \sigma_j^2)$ and calls `"pass"` whenever $Y_{ijt}$ exceeds their personal mental threshold $\tau_j$.

This simple physical picture separates two very different human failure modes:
- **Large perceptual scatter $\sigma_j$ (inconsistency):** Borderline welds near $q_i \approx \tau_j$ flip randomly between `"pass"` and `"fail"` from Trial 1 to Trial 2, ruining within-inspector repeatability.
- **Shifted personal threshold $\tau_j \ne 0$ (severity or leniency):** An inspector with tiny noise $\sigma_j$ but a lenient bar $\tau_j < 0$ will repeat the exact same `"pass"` call on both trials (100 % repeatable with themselves) while systematically letting cracked welds with $q_i \in (\tau_j, 0]$ escape.

### Subtracting Out Coin-Flip Luck: Cohen's $\kappa$ and Fleiss' $\kappa$

When two raters A and B classify $M$ items across categories $c \in \{1, \dots, C\}$, let $p_o$ be the observed fraction of items where their calls match, and let $p_{A,c}$ and $p_{B,c}$ be how often each rater uses category $c$ overall. If A and B guessed independently using those same overall habits, they would match purely by chance on fraction $p_e = \sum_{c=1}^C p_{A,c} p_{B,c}$ of items.

Cohen's (1960) $\kappa$ divides the *real agreement earned above chance*, $p_o - p_e$, in the numerator by the *maximum possible agreement available above chance*, $1 - p_e$, in the denominator, placing pure chance at $\kappa = 0$ and unanimous agreement at $\kappa = 1$:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}.
$$

When $J$ inspectors each grade all $N$ specimens $T$ times (giving $m = J T$ total verdicts per specimen), we tally how many of the $m$ verdicts placed specimen $i$ into category $c$ inside an $N \times C$ vote table $\mathbf{N} = [n_{ic}]$ whose rows each sum to $m$. Out of the $m(m - 1)$ ordered pairs of verdicts on specimen $i$, $\sum_{c=1}^C n_{ic}(n_{ic} - 1)$ pairs agree; averaging that pairwise match fraction $P_i$ across all $N$ specimens gives $\bar{P}$, which Fleiss (1971) compares against the pooled chance baseline $P_e$:

$$
\begin{aligned}
P_i &= \frac{1}{m(m - 1)}\sum_{c=1}^C n_{ic}(n_{ic} - 1), \qquad
\bar{P} = \frac{1}{N}\sum_{i=1}^N P_i, \\
P_e &= \sum_{c=1}^C \left(\frac{1}{N m}\sum_{i=1}^N n_{ic}\right)^2, \qquad
\kappa_F = \frac{\bar{P} - P_e}{1 - P_e}.
\end{aligned}
$$

Under AIAG MSA guidelines, $\kappa > 0.90$ indicates strong agreement, $0.75 \le \kappa \le 0.90$ is acceptable, and $\kappa < 0.75$ calls for retraining with physical boundary samples.

### Honest Small-Sample Error Bars: Exact Clopper–Pearson Binomial Bounds

Suppose an inspector matches the X-ray standard on all $k = 30$ out of $N = 30$ test welds (100 % observed match). Plugging $\hat{p} = 1$ into the textbook bell-curve formula $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/N}$ gives $100 \pm 0$ %, pretending a 30-part quiz proves zero defect escapes forever.

Clopper & Pearson (1934) avoid normal approximations altogether by inverting the exact binomial tail sums through quantiles $B^{-1}(\cdot)$ of the Beta distribution, guaranteeing at least $100(1 - \alpha)$ % coverage at every sample size $N$ — even at $k = 0$ or $k = N$ (where 30/30 honestly reports `[88.4 %, 100 %]` at 95 % confidence):

$$
p_{\mathrm{low}} = \begin{cases}
0, & k = 0, \\
B^{-1}(\alpha/2;\, k, N - k + 1), & k > 0,
\end{cases}
\qquad
p_{\mathrm{high}} = \begin{cases}
B^{-1}(1 - \alpha/2;\, k + 1, N - k), & k < N, \\
1, & k = N.
\end{cases}
$$

| Symbol | Meaning | Units |
| :--- | :--- | :--- |
| $q_i, \tau_j, \sigma_j$ | True weld quality margin, personal pass threshold, perception scatter | dimensionless |
| $N, J, T, m$ | Test parts, inspectors, repeat trials per inspector, total calls $J T$ | counts |
| $p_o, p_e, \kappa$ | Observed match rate, chance match rate, and Cohen's kappa | dimensionless |
| $n_{ic}, \bar{P}, \kappa_F$ | Votes for category $c$ on part $i$, mean pair match, and Fleiss' kappa | count, -, - |
| $[p_{\mathrm{low}}, p_{\mathrm{high}}]$ | Exact two-sided $100(1-\alpha)$ % Clopper–Pearson binomial interval | fraction or percent |"""),
    md(r"""## Inside the Algorithm: Step by Step in Plain Python

Let us simulate a 30-weld visual qualification study (14 clearly sound welds, 8 clearly cracked welds, and 8 deliberately borderline welds with $\lvert q_i \rvert < 0.8$ margin) graded twice in randomized order by three inspectors: Inspector A (well-calibrated and steady, with $\tau_A = 0, \sigma_A = 0.3$ parameters), Inspector B (unfocused and inconsistent, with $\tau_B = 0, \sigma_B = 0.6$ parameters), and Inspector C (steady but lenient, with $\tau_C = -0.6, \sigma_C = 0.3$ parameters). Below we compute Cohen's $\kappa$, Fleiss' $\kappa$, and Clopper–Pearson Beta confidence limits step by step and check exact agreement with `engstat.msa`.

> **Common Pitfalls and Watch-Outs:**
> - **High Repeatability Without an X-Ray Standard Hides Leniency:** An inspector who rubber-stamps `"pass"` on borderline cracks agrees with themselves 100 % of the time across repeat trials. Without an authoritative reference standard (`standard_w`), an attribute study cannot tell steady accuracy apart from steady leniency.
> - **30/30 Matches Does Not Mean 0 % Error:** At $N = 30$ test parts, a perfect 30/30 score still leaves the lower 95 % Clopper–Pearson bound down at 88.4 % — which is why qualification kits use 30 to 50 specimens enriched with borderline cases.
> - **Do Not Pull Study Parts Straight Off a 99 %-Good Line (The Kappa Paradox):** When 95 % to 99 % of test parts belong to one class, chance agreement $p_e$ approaches 1 and $(p_o - p_e)/(1 - p_e)$ collapses even for skilled inspectors. Always assemble a balanced test kit (roughly 40 % good, 40 % defective, 20 % borderline)."""),
    code(r'''# Step 1: Simulate 30 reference welds (14 clearly good, 8 clearly defective, 8 borderline) and 3 inspectors x 2 trials
rng_weld = np.random.default_rng(18)
quality_q = np.r_[
    rng_weld.uniform(2.0, 4.0, 14),
    rng_weld.uniform(-4.0, -2.0, 8),
    rng_weld.uniform(-0.8, 0.8, 8),
]
standard_w = np.where(quality_q > 0.0, "pass", "fail")
thresholds = np.array([0.0, 0.0, -0.6])
noise_sds = np.array([0.3, 0.6, 0.3])

ratings_w = np.empty((30, 3, 2), dtype=object)
for j_app in range(3):
    for t_tr in range(2):
        perceived = quality_q + rng_weld.normal(0.0, noise_sds[j_app], 30)
        ratings_w[:, j_app, t_tr] = np.where(perceived > thresholds[j_app], "pass", "fail")

res_ag = msa.attribute_agreement(ratings_w, standard_w, appraisers=["A", "B", "C"])

# Step 2: Compute pairwise Cohen's kappa (Inspector A vs. X-ray standard across all 60 calls)
a_flat = ratings_w[:, 0, :].ravel().astype(str)
s_rep = np.repeat(standard_w, 2)
po_manual = float(np.mean(a_flat == s_rep))
pe_manual = float(sum(np.mean(a_flat == c) * np.mean(s_rep == c) for c in ("pass", "fail")))
cohen_manual = (po_manual - pe_manual) / (1.0 - pe_manual)

# Step 3: Build the 30x2 vote-count matrix across all m = 6 calls per weld and compute Fleiss' kappa
flat_6 = ratings_w.reshape(30, 6).astype(str)
counts_30x2 = np.column_stack([(flat_6 == "fail").sum(axis=1), (flat_6 == "pass").sum(axis=1)]).astype(float)
m_rat = 6.0
P_i = np.sum(counts_30x2 * (counts_30x2 - 1.0), axis=1) / (m_rat * (m_rat - 1.0))
P_bar = float(P_i.mean())
p_cat = counts_30x2.sum(axis=0) / (30.0 * m_rat)
P_e = float(np.sum(p_cat**2))
fleiss_manual = (P_bar - P_e) / (1.0 - P_e)

# Step 4: Invert Beta quantiles for exact 95 % Clopper-Pearson bounds on Inspector A's repeatability
k_match_A = int(np.sum(ratings_w[:, 0, 0] == ratings_w[:, 0, 1]))
cp_lo_A = 100.0 * (float(stats.beta.ppf(0.025, k_match_A, 30 - k_match_A + 1)) if k_match_A > 0 else 0.0)
cp_hi_A = 100.0 * (float(stats.beta.ppf(0.975, k_match_A + 1, 30 - k_match_A)) if k_match_A < 30 else 1.0)

# Step 5: Verify exact agreement with engstat.msa
heading("Verification: Cohen Kappa, Fleiss Kappa & Clopper-Pearson vs. engstat.msa")
print(f"Cohen kappa (A vs std) manual = {cohen_manual:.8f} | msa = {res_ag.vs_standard[0][6]:.8f}")
print(f"Fleiss kappa (between) manual = {fleiss_manual:.8f} | msa = {res_ag.between[5]:.8f}")
print(f"Clopper-Pearson 95 % CI (A)   = [{cp_lo_A:.4f}, {cp_hi_A:.4f}] % | msa = [{res_ag.within[0][4]:.4f}, {res_ag.within[0][5]:.4f}] %")

assert np.isclose(cohen_manual, msa.cohen_kappa(a_flat, s_rep), rtol=1e-13, atol=0.0)
assert np.isclose(cohen_manual, res_ag.vs_standard[0][6], rtol=1e-13, atol=0.0)
assert np.isclose(fleiss_manual, msa.fleiss_kappa(counts_30x2), rtol=1e-13, atol=0.0)
assert np.isclose(fleiss_manual, res_ag.between[5], rtol=1e-13, atol=0.0)
assert np.isclose(cp_lo_A, res_ag.within[0][4], rtol=1e-12) and np.isclose(cp_hi_A, res_ag.within[0][5], rtol=1e-12)'''),
    md(r"""## Engineering Case Studies and Visualization

### Case Study 1: Diagnosing Inspectors A, B, and C — False Rejects vs. Defect Escapes

We print the full `msa.attribute_agreement` report for Inspectors A, B, and C, and then split every disagreement with the X-ray reference standard by its physical consequence: *false rejects* (sound welds called `"fail"`, causing unnecessary grinding and re-welding) versus *defect escapes* (cracked welds called `"pass"`, creating a structural safety hazard)."""),
    code(r'''false_reject_pct = []
escape_pct = []
for j_app, name_app in enumerate(("A", "B", "C")):
    r_sub = ratings_w[:, j_app, :]
    fr = 100.0 * float(np.mean(r_sub[standard_w == "pass"] == "fail"))
    esc = 100.0 * float(np.mean(r_sub[standard_w == "fail"] == "pass"))
    false_reject_pct.append(fr)
    escape_pct.append(esc)

heading("Case Study 1: 30-Weld Visual Inspection Attribute Agreement & Error Direction")
print(res_ag)
print()
for name_app, fr, esc in zip(("A", "B", "C"), false_reject_pct, escape_pct):
    print(f"  Inspector {name_app}: conforming welds falsely rejected = {fr:5.1f} % | defective welds escaped = {esc:5.1f} %")

# Inspector C has higher within-rater repeatability than B, yet far higher defect-escape rate
assert res_ag.within[2][3] >= res_ag.within[1][3]
assert escape_pct[2] > escape_pct[0] and escape_pct[2] > 15.0

fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
x_app = np.arange(3)
within_pct = np.array([row[3] for row in res_ag.within])
within_lo = within_pct - np.array([row[4] for row in res_ag.within])
within_hi = np.array([row[5] for row in res_ag.within]) - within_pct

std_pct = np.array([row[3] for row in res_ag.vs_standard])
std_lo = std_pct - np.array([row[4] for row in res_ag.vs_standard])
std_hi = np.array([row[5] for row in res_ag.vs_standard]) - std_pct

ax1.errorbar(
    x_app - 0.12,
    within_pct,
    yerr=[within_lo, within_hi],
    fmt="o",
    color=plotting.COLORS["cobalt"],
    ms=5.5,
    lw=1.5,
    capsize=3.5,
    label="Within-rater (repeatability)",
)
ax1.errorbar(
    x_app + 0.12,
    std_pct,
    yerr=[std_lo, std_hi],
    fmt="s",
    color=plotting.COLORS["crimson"],
    ms=5.5,
    lw=1.5,
    capsize=3.5,
    label="Vs. standard (accuracy)",
)
ax1.set_xticks(x_app, ["Inspector A", "Inspector B", "Inspector C"])
ax1.set(ylabel="Unanimous part match rate (%)", ylim=(45.0, 105.0))
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "Repeatability vs. accuracy (95 % CI)")

w_err = 0.34
ax2.bar(x_app - w_err / 2, false_reject_pct, w_err, color=plotting.COLORS["cobalt"], label="False rejects (rework)")
ax2.bar(x_app + w_err / 2, escape_pct, w_err, color=plotting.COLORS["crimson"], label="Defect escapes (safety)")
ax2.set_xticks(x_app, ["Inspector A", "Inspector B", "Inspector C"])
ax2.set_ylabel("Directional error rate (% of class)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "False rejects vs. defect escapes")
plt.show()'''),
    md(r"""**How to Read Figure 18.1:** Panel `(a)` places each inspector's two-trial self-consistency (cobalt circles) next to their two-trial accuracy against X-ray truth (crimson squares), with asymmetric exact 95 % Clopper–Pearson error bars: Inspector C scores 100 % within-rater repeatability (30/30 self-matches, 95 % CI from 88.4 % to 100 %) yet drops to 93.3 % against X-ray truth because consistent leniency repeats the exact same mistake on both tries, whereas noisy Inspector B drops on both metrics. Panel `(b)` exposes the safety risk directly: Inspector B makes errors in both directions, while lenient Inspector C triggers zero rework complaints by letting 18.2 % of defective welds slip past inspection.

### Case Study 2: Where Disputes Happen and How Rare Defects Create the Kappa Paradox

Finally, we plot where disputed calls occur along weld quality $q_i$ against the theoretical pass-probability curve $\Phi((q - \tau_j)/\sigma_j)$, and trace how raw agreement $p_o$ and Cohen's $\kappa$ behave when two skilled inspectors (each maintaining 95 % sensitivity on good welds and 95 % specificity on bad welds) inspect lots ranging from 2 % good up to 98 % good."""),
    code(r'''borderline_mask = np.abs(quality_q) < 1.0
unanimous_6 = np.all(flat_6 == flat_6[:, :1], axis=1)
n_disagree = int(np.sum(~unanimous_6))
n_disagree_border = int(np.sum((~unanimous_6) & borderline_mask))
weld_pass_pct = 100.0 * (flat_6 == "pass").mean(axis=1)

# Analytical kappa paradox curve for two conditionally independent raters with Se = Sp = 0.95
prev_grid = np.linspace(0.02, 0.98, 200)
se_fix, sp_fix = 0.95, 0.95
# Joint pass/fail probabilities averaged across true conforming (pi) and defective (1 - pi) parts
p_both_pass = prev_grid * (se_fix**2) + (1.0 - prev_grid) * ((1.0 - sp_fix) ** 2)
p_both_fail = prev_grid * ((1.0 - se_fix) ** 2) + (1.0 - prev_grid) * (sp_fix**2)
po_curve = p_both_pass + p_both_fail
p_marginal_pass = prev_grid * se_fix + (1.0 - prev_grid) * (1.0 - sp_fix)
pe_curve = p_marginal_pass**2 + (1.0 - p_marginal_pass) ** 2
kappa_curve = (po_curve - pe_curve) / (1.0 - pe_curve)

heading("Case Study 2: Borderline Localization & Prevalence Sensitivity of Cohen's Kappa")
print(f"Total welds with any disagreement : {n_disagree} / 30 ({n_disagree_border} / {n_disagree} lie inside borderline |q| < 1)")
print(f"Balanced study (pi = 0.50, Se=Sp=0.95): raw agreement po = {100 * float(np.interp(0.50, prev_grid, po_curve)):.1f} %, Cohen kappa = {float(np.interp(0.50, prev_grid, kappa_curve)):.3f}")
print(f"Skewed production (pi = 0.97, Se=Sp=0.95): raw agreement po = {100 * float(np.interp(0.97, prev_grid, po_curve)):.1f} %, Cohen kappa = {float(np.interp(0.97, prev_grid, kappa_curve)):.3f}")

assert n_disagree_border == n_disagree  # All disagreements occur in the borderline zone |q| < 1
assert float(np.interp(0.50, prev_grid, kappa_curve)) > 0.80
assert float(np.interp(0.97, prev_grid, kappa_curve)) < 0.45

q_smooth = np.linspace(-5.4, 4.2, 320)
fig, (ax1, ax2) = plotting.figure(1, 2, width=7.8, height=3.4)
ax1.axvspan(-1.0, 1.0, color=plotting.COLORS["peach"], alpha=0.55, label="Borderline |q| < 1")
ax1.plot(q_smooth, 100.0 * stats.norm.cdf((q_smooth - 0.0) / 0.3), color=plotting.COLORS["cobalt"], lw=1.6, label=r"Calibrated ($\tau=0$)")
ax1.plot(q_smooth, 100.0 * stats.norm.cdf((q_smooth - (-0.6)) / 0.3), "--", color=plotting.COLORS["crimson"], lw=1.6, label=r"Lenient C ($\tau=-0.6$)")
ax1.scatter(quality_q[unanimous_6], weld_pass_pct[unanimous_6], s=22, color=plotting.COLORS["ink"], zorder=3, label="Unanimous welds")
ax1.scatter(quality_q[~unanimous_6], weld_pass_pct[~unanimous_6], s=32, marker="D", color=plotting.COLORS["carmine"], zorder=4, label="Disputed welds")
ax1.axvline(0.0, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax1.set(xlabel="Latent weld quality index q (-)", ylabel="Observed pass verdicts (% of 6)", xlim=(-5.4, 4.3))
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Psychometric boundary & disputes")

ax2.plot(100.0 * prev_grid, po_curve, color=plotting.COLORS["cobalt"], lw=1.7, label=r"Raw agreement $p_o$")
ax2.plot(100.0 * prev_grid, kappa_curve, "--", color=plotting.COLORS["crimson"], lw=1.75, label=r"Cohen's $\kappa$ (Se=Sp=95 %)")
ax2.axhline(0.75, color=plotting.COLORS["ink"], ls=":", lw=1.1, label=r"AIAG $\kappa = 0.75$ threshold")
ax2.set(xlabel="Conforming weld prevalence (%)", ylabel="Agreement metric (-)", ylim=(0.0, 1.04))
ax2.legend(loc="lower center")
plotting.panel_label(ax2, "(b)", "The base-rate kappa paradox")
plt.show()'''),
    md(r"""**How to Read Figure 18.2:** Panel `(a)` plots the percentage of `"pass"` calls out of 6 total ratings on each weld against true weld quality $q$: all 22 clear-cut welds with $\lvert q \rvert \ge 2$ (dark circles) receive unanimous 0 % or 100 % votes, whereas every single disputed weld (carmine diamonds) sits inside the shaded borderline strip $\lvert q \rvert < 1$ where lenient Inspector C's dashed crimson curve at $\tau_C = -0.6$ shifts left of the X-ray boundary $q = 0$. Panel `(b)` shows the *base-rate kappa paradox* for two skilled inspectors with constant 95 % sensitivity and 95 % specificity: on a balanced 50:50 test kit they score $\kappa = 0.81$ (comfortably passing the dotted AIAG 0.75 line), whereas pulling samples straight from a 97 %-good production stream pushes chance agreement $p_e$ so high that $\kappa$ plunges below 0.40 even though raw agreement $p_o$ exceeds 90 %.

## Conceptual Exploration and Self-Check Questions

Building a pass/fail agreement study is an experimental-design task in its own right: curating a 30-to-50-part master test kit split roughly 40:40:20 across clearly good, clearly bad, and borderline parts prevents the base-rate kappa paradox and pinpoints whether an inspector needs better tools or boundary recalibration.

<details><summary><strong>Self-Check Question 1: What goes wrong if an engineer grabs 30 welds at random straight off a capable production line running at 200 ppm defective to conduct an Attribute Agreement study?</strong></summary>

With probability $(1 - 0.0002)^{30} = 99.4$ %, all 30 pulled welds are good and zero welds are defective. Inspectors can say `"pass"` 30 times in a row, report 100 % raw agreement, and give you *zero* information about whether anyone can actually spot a cracked weld (while $\kappa$ becomes undefined or dominated by a single stray call when $p_e \approx 1$ occurs).
</details>

<details><summary><strong>Self-Check Question 2: Based on Figure 18.1 and Figure 18.2(a), what completely different shop-floor fixes should you apply for Inspector C with $\tau_C = -0.6, \sigma_C = 0.3$ versus Inspector B with $\tau_B = 0.0, \sigma_B = 0.6$?</strong></summary>

Inspector C sees sharply (low $\sigma_C$ scatter) but places the pass/fail bar too low with $\tau_C < 0$: reviewing physical *boundary/limit weld photographs or mounted master samples* right at $q = 0$ realigns their threshold quickly. Inspector B has the right average threshold $\tau_B = 0$ but high random visual noise $\sigma_B = 0.6$: they need better task lighting, a magnifying weld gauge, a structured checklist, or less rushed cycle time to cut perceptual scatter.
</details>"""),
    md("## Exercises\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(EXERCISES['18_attribute_agreement'], 1))),
    md(r"""## References

1. **AIAG** (2010). *Measurement Systems Analysis (MSA) Reference Manual* (4th ed., Ch. III Section D: Attribute Gage Study). Automotive Industry Action Group, Southfield, MI.
2. **Clopper, C. J., & Pearson, E. S.** (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, **26**(4), 404–413. https://doi.org/10.1093/biomet/26.4.404
3. **Cohen, J.** (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, **20**(1), 37–46. https://doi.org/10.1177/001316446002000104
4. **Fleiss, J. L.** (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*, **76**(5), 378–382. https://doi.org/10.1037/h0031619"""),
]
