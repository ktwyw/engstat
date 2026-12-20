"""Worked-solution cell definitions for engstat (Chapters 10 through 18)."""

from __future__ import annotations

from _helpers import code, md

SOLUTIONS_10_18: dict[str, dict] = {}

# ========================================================================================
# 10_solutions (10_design_of_experiments)
SOLUTIONS_10_18['10_design_of_experiments'] = {
    'title': '10 · Designing Experiments: Factorials and Response Surfaces',
    'imports': ['import itertools', 'from scipy import stats', 'from engstat import datasets, doe'],
    'setup': r'''# Load Montgomery's 16-run 2^4 filtration dataset (A=temp, B=pressure, C=formaldehyde, D=stirring)
filtration = datasets.load("filtration")
y = filtration["rate"]
D = doe.full_factorial(4)
res = doe.effects(D, y, names=list("ABCD"))''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** In a two-level factorial design with $N = 16$ runs, each factor is coded as $x_f = -1$ at its low setting and $x_f = +1$ at its high setting. Each factorial effect $c_k = (2 / N)\mathbf x_k^{\mathsf{T}}\mathbf{y}$ measures the average jump in filtration rate across that full two-unit span from $x_f = -1$ to $x_f = +1$, so the regression slope per single coded unit is half the effect, $\hat\beta_k = c_k / 2$.

We first keep only the active terms $k \in \mathcal{A}$ whose magnitude $\lvert c_k \rvert$ exceeds Lenth's margin of error $\mathrm{ME}$. In the prediction equation below, we start from the overall average filtration rate $\bar{y}$ across all 16 runs and add half of each active effect multiplied by the product of its coded factor levels:

$$
\hat{y}(x_A, x_B, x_C, x_D) = \bar{y}
{}+ \sum_{k \in \mathcal{A}} \frac{c_k}{2} \prod_{f \in k} x_f
$$

Because this model contains only straight-line slopes and products of different factors (no squared curvature terms), changing any single factor moves $\hat{y}$ along a straight line when the other three are held fixed. As a result, the highest predicted filtration rate over the cube $[-1, +1]^4$ must sit at one of the $2^4 = 16$ corner combinations.'''),
            code(r'''# 1. Screen active main effects and interactions against Lenth's margin of error (ME)
active = res.significant()
sig = {k: float(res.effects[k]) for k in active}
print("Lenth active effects (gal/h):", {k: round(v, 3) for k, v in sig.items()})
print(f"Grand mean = {y.mean():.4f} gal/h, ME = {res.me:.4f} gal/h, SME = {res.sme:.4f} gal/h")

# 2. Build the simplified coded prediction model keeping only active terms (slope = effect / 2)
def predict_rate(a: float, b: float, c: float, d: float) -> float:
    levels = {"A": a, "B": b, "C": c, "D": d}
    return float(
        y.mean()
        + sum(0.5 * eff * float(np.prod([levels[f] for f in term])) for term, eff in sig.items())
    )

# 3. Evaluate all 2^4 = 16 coded corners and compare against the actual runs at the best corner
corners = list(itertools.product([-1.0, 1.0], repeat=4))
preds = {pt: predict_rate(*pt) for pt in corners}
best_rate = max(preds.values())
best_corners = [tuple(int(v) for v in pt) for pt, val in preds.items() if np.isclose(val, best_rate)]
obs_opt = y[(D[:, 0] == 1) & (D[:, 2] == -1) & (D[:, 3] == 1)]
print(f"Maximizing coded corners (A, B, C, D): {best_corners}")
print(f"Predicted maximum filtration rate: {best_rate:.3f} gal/h")
print(f"Observed replicates at (A=+1, C=-1, D=+1): {obs_opt.tolist()} gal/h (mean {obs_opt.mean():.2f})")

assert active == ["A", "C", "D", "AC", "AD"]
assert best_corners == [(1, -1, -1, 1), (1, 1, -1, 1)]
assert np.isclose(best_rate, 100.625, rtol=0.0, atol=1e-12)
assert np.isclose(obs_opt.mean(), 102.0, rtol=0.0, atol=1e-12)

# 4. Plot Lenth Pareto screening bars alongside the AC and AD interaction lines
fig, (ax1, ax2) = plotting.figure(1, 2)
ordered = sorted(res.effects.items(), key=lambda kv: abs(kv[1]))
labels = [kv[0] for kv in ordered]
mags = [abs(kv[1]) for kv in ordered]
bar_cols = [
    plotting.COLORS["crimson"] if nm in sig else plotting.COLORS["cerulean"]
    for nm in labels
]
ypos = np.arange(len(labels))
ax1.barh(ypos, mags, color=bar_cols, height=0.72)
ax1.axvline(res.me, color=plotting.COLORS["ink"], ls="--", lw=1.2, label=f"ME = {res.me:.2f}")
ax1.axvline(res.sme, color=plotting.COLORS["plum"], ls=":", lw=1.3, label=f"SME = {res.sme:.2f}")
ax1.set_yticks(ypos, labels)
ax1.set_xlabel(r"Absolute effect magnitude $|c_j|$ (gal/h)")
ax1.set_ylabel("Factorial contrast (-)")
ax1.legend(loc="lower right")
plotting.panel_label(ax1, "(a)", "Lenth Pareto screening")

x_a = np.array([-1.0, 1.0])
combo_specs = [
    (-1.0, 1.0, "C=-1, D=+1 (optimum)", plotting.COLORS["crimson"], "o-"),
    (1.0, 1.0, "C=+1, D=+1", plotting.COLORS["cobalt"], "s--"),
    (1.0, -1.0, "C=+1, D=-1", plotting.COLORS["cerulean"], "^-."),
    (-1.0, -1.0, "C=-1, D=-1", plotting.COLORS["plum"], "d:"),
]
for c_lv, d_lv, lbl, col, sty in combo_specs:
    y_line = [predict_rate(a_lv, 1.0, c_lv, d_lv) for a_lv in x_a]
    ax2.plot(x_a, y_line, sty, color=col, label=lbl)
ax2.scatter([1.0, 1.0], obs_opt, color=plotting.COLORS["carmine"], zorder=5, s=28)
ax2.set_xticks([-1.0, 1.0], ["-1 (low)", "+1 (high)"])
ax2.set_xlabel(r"Coded temperature $x_A$ (-)")
ax2.set_ylabel("Filtration rate (gal/h)")
ax2.set_ylim(35.0, 118.0)
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "AC and AD interaction profiles")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` ranks all 15 absolute factorial effects against Lenth's dashed individual cutoff $\mathrm{ME}$ and dotted simultaneous cutoff $\mathrm{SME}$, separating the five active crimson bars — $A$, $AC$, $AD$, $D$, and $C$ — cleanly from the ten cerulean noise contrasts. Panel `(b)` plots predicted filtration rate across low and high temperature $x_A$ for all four $(C, D)$ combinations, showing the non-parallel $AC$ slope reversal that pushes $(x_A = +1, x_C = -1, x_D = +1)$ to the top right alongside the two carmine replicate points.

**Engineering Takeaway:** Five terms stand clearly above the noise threshold $\mathrm{ME} = 6.75$ gal/h: temperature $A = +21.625$, formaldehyde concentration $C = +9.875$, stirring rate $D = +14.625$, and the two temperature interactions $AC = -18.125$ and $AD = +16.625$ gal/h. Vessel pressure $B$ and all interactions involving $B$ sit inside experimental noise. Even though formaldehyde $C$ has a positive main effect overall, the strong negative $AC$ interaction reverses its slope when running hot: operating at high temperature $x_A = +1$, low formaldehyde $x_C = -1$, and fast stirring $x_D = +1$ predicts a peak filtration rate of 100.625 gal/h, matching the two actual runs at those settings (100 and 104 gal/h). On the plant floor, this recipe maximizes throughput, cuts chemical usage, and lets engineers pick pressure $x_B \in [-1, +1]$ purely for pump economy.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** When we run only an 8-run $2^{4-1}$ half-fraction $\mathbf D_{1/2}$ instead of all 16 combinations, some main-effect and two-factor interaction columns become identical (aliased), giving a nonzero dot product so their physical effects are tangled together. Adding a second 8-run fold-over block $\mathbf D_{\mathrm{rev}} = -\mathbf D_{1/2}$ flips every $+1$ level to ${}-1$ and every ${}-1$ level to $+1$.

Flipping all factor signs multiplies any single-factor column of order $r = 1$ by $(-1)^1 = -1$ in the second block, whereas any two-factor interaction column of order $s = 2$ (the product of two flipped signs) is multiplied by $(-1)^2 = +1$. Summing the dot product between a column of order $r$ and a column of order $s$ across both 8-run blocks adds the original block to $(-1)^{r + s}$ times the original block:

$$
\mathbf{u}_r^{\mathsf{T}}\mathbf{v}_s
= \bigl[1 + (-1)^{r + s}\bigr]\,\bigl(\mathbf{u}_{r,1/2}^{\mathsf{T}}\mathbf{v}_{s,1/2}\bigr)
$$

Whenever we compare a main effect with $r = 1$ against a two-factor interaction with $s = 2$, the prefactor is $1 + (-1)^3 = 0$, guaranteeing zero cross-correlation $\mathbf X_{\mathrm{main}}^{\mathsf{T}}\mathbf X_{\mathrm{2FI}} = \mathbf{0}$ no matter which generator was used. By contrast, when we compare two two-factor interactions where $r = 2$ and $s = 2$, the prefactor is $1 + (-1)^4 = 2$, so interaction pairs that were already tied together remain tied together.'''),
            code(r'''# Compare aliasing before and after a full sign-reversed fold-over for D = AB vs D = ABC
summary_aliasing = {}
for gen in ("AB", "ABC"):
    half = doe.fractional_factorial(4, {"D": gen})
    fold = np.vstack([half, -half])  # append the 8-run block with all signs flipped
    for tag, des in (("half (8 runs)", half), ("fold-over (16 runs)", fold)):
        cols = doe.interaction_columns(des, names=list("ABCD"), max_order=2)
        X_main = np.column_stack([cols[k] for k in ("A", "B", "C", "D")])
        two_names = ["AB", "AC", "AD", "BC", "BD", "CD"]
        X_2fi = np.column_stack([cols[k] for k in two_names])

        # Dot products between main effects and 2-factor interactions (0 means cleanly separated)
        cross_gram = np.abs(X_main.T @ X_2fi).astype(int)
        # Off-diagonal dot products among 2-factor interactions themselves
        gram_2fi = np.abs(X_2fi.T @ X_2fi).astype(int)
        np.fill_diagonal(gram_2fi, 0)

        max_m_2fi = int(cross_gram.max())
        max_2fi_2fi = int(gram_2fi.max())
        summary_aliasing[(gen, tag)] = (max_m_2fi, max_2fi_2fi)
        print(f"D = {gen:<3} | {tag:<19} -> max |X_main^T X_2FI| = {max_m_2fi:2d}, "
              f"max off-diag |X_2FI^T X_2FI| = {max_2fi_2fi:2d}")

assert summary_aliasing[("AB", "half (8 runs)")] == (8, 0)
assert summary_aliasing[("AB", "fold-over (16 runs)")] == (0, 0)
assert summary_aliasing[("ABC", "half (8 runs)")] == (0, 8)
assert summary_aliasing[("ABC", "fold-over (16 runs)")] == (0, 16)'''),
            md(r'''**Engineering Takeaway:** Starting with the generator $D = AB$ tangles main effects $A$, $B$, and $D$ directly with $BD$, $AD$, and $AB$ in the first 8 runs (cross dot product equal to 8). Running the sign-flipped 8-run fold-over cancels that three-letter relation and drives every cross and off-diagonal dot product to 0, unlocking all main effects and two-factor interactions. By contrast, under $D = ABC$, all four main effects are already free of two-factor interactions in 8 runs (cross dot product 0), while pairs of interactions like $AB$ and $CD$ share the same column (dot product 8). Flipping all four signs at once simply repeats the same $D = +ABC$ half-fraction, doubling that $AB = CD$ dot product to 16; to untangle two-factor interactions after a $D = ABC$ plan, flip the sign of just one factor in the follow-up block rather than all four.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** In an unreplicated 16-run experiment, all 15 degrees of freedom are spent estimating the $m = 15$ factorial effects $c_1, \dots, c_m$, leaving zero repeat runs to compute an ordinary sample standard deviation. Lenth's method estimates background noise directly from the $m$ effects by noting that if no factors were active, the $c_j$ values would behave like zero-mean normal noise $N(0, \sigma_c^2)$. Half of all normal absolute values sit below $0.6745\sigma_c \approx \sigma_c / 1.5$, so multiplying the median of $\lvert c_j \rvert$ by $1.5$ estimates $\sigma_c$.

To keep a few genuinely large process effects from inflating the noise estimate, Lenth uses two passes: Step 1 computes a rough baseline $s_0$ across all $m$ effects, and Step 2 drops any large effects at or above $2.5 s_0$ before recomputing $1.5$ times the median of the remaining small effects to form the pseudo standard error $\mathrm{PSE}$:

$$
s_0 = 1.5\,\mathrm{median}_{1 \le j \le m} |c_j|,
\qquad
\mathrm{PSE} = 1.5\,\mathrm{median}\bigl\{|c_j| \colon |c_j| < 2.5\,s_0\bigr\}
$$

We then multiply $\mathrm{PSE}$ by Student $t$ cutoffs with $d = m / 3$ degrees of freedom: at upper-tail probability $\alpha / 2$ for the individual margin of error $\mathrm{ME}$, and at quantile $\gamma = [1 + (1 - \alpha)^{1/m}] / 2$ for the simultaneous margin of error $\mathrm{SME}$ across all $m$ contrasts.'''),
            code(r'''# Implement Lenth's two-step median noise estimator and Student-t margins from scratch
def lenth_from_scratch(contrasts: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, float]:
    abs_c = np.abs(np.asarray(contrasts, dtype=float))
    # Step 1: initial median noise scale across all m contrasts
    s0 = float(1.5 * np.median(abs_c))
    # Step 2: trim out likely active effects (>= 2.5 * s0) and recompute median noise scale
    trimmed = abs_c[abs_c < 2.5 * s0]
    pse = float(1.5 * np.median(trimmed)) if trimmed.size > 0 else s0

    # Calibrate individual (ME) and simultaneous (SME) thresholds on d = m / 3 degrees of freedom
    m = abs_c.size
    df_lenth = m / 3.0
    me = float(stats.t.isf(0.5 * alpha, df_lenth)) * pse
    gamma = 0.5 * (1.0 + (1.0 - alpha) ** (1.0 / m))
    sme = float(stats.t.ppf(gamma, df_lenth)) * pse
    return s0, pse, me, sme

c_vec = np.array(list(res.effects.values()), dtype=float)
s0_hand, pse_hand, me_hand, sme_hand = lenth_from_scratch(c_vec, alpha=0.05)
print(f"By hand : s0 = {s0_hand:.4f}, PSE = {pse_hand:.6f}, ME = {me_hand:.6f}, SME = {sme_hand:.6f}")
print(f"Library :           PSE = {res.pse:.6f}, ME = {res.me:.6f}, SME = {res.sme:.6f}")

assert np.isclose(pse_hand, res.pse, rtol=0.0, atol=1e-12)
assert np.isclose(me_hand, res.me, rtol=0.0, atol=1e-12)
assert np.isclose(sme_hand, res.sme, rtol=0.0, atol=1e-12)'''),
            md(r'''**Engineering Takeaway:** Across the 15 filtration effects, Step 1 gives $s_0 = 3.9375$ gal/h. Trimming at $2.5 s_0 = 9.84$ gal/h removes all five truly active drivers — namely $A, C, D, AC, AD$ — so Step 2 settles on a clean noise estimate of $\mathrm{PSE} = 2.625$ gal/h and $\mathrm{ME} = 6.75$ gal/h. Without that second trimming pass, the active factors themselves would push the apparent noise level up by 50 % and hide moderate process effects such as formaldehyde concentration $C = +9.875$ gal/h.'''),
        ],
    ],
}

# ========================================================================================
# 11_solutions (11_spc_and_capability)
SOLUTIONS_10_18['11_spc_and_capability'] = {
    'title': '11 · Control Charts and Process Capability',
    'imports': ['from scipy import stats', 'from engstat import spc'],
    'setup': '',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Average Run Length $\mathrm{ARL}$ counts how many plotted points a control chart needs, on average, to sound an alarm after the process mean shifts by $\delta$ part standard deviations. When we average $n$ parts per subgroup on a Shewhart $\bar{X}$ chart, the subgroup average has smaller standard error $\sigma / \sqrt{n}$, so a shift of $\delta\sigma$ moves the subgroup mean by $\delta\sqrt{n}$ standard errors.

Because a basic Shewhart chart looks only at the latest subgroup with no memory of past points, every subgroup has the same independent probability $p(\delta, n)$ of falling outside the $\pm L$ control lines. In the formula below, $p(\delta, n)$ adds the normal upper-tail chance of exceeding $+L$ to the lower-tail chance of falling below ${}-L$, and the average wait until the first alarm is its reciprocal $1 / p(\delta, n)$:

$$
p(\delta, n) = 1 - \Phi\bigl(L - \delta\sqrt{n}\bigr)
{}+ \Phi\bigl(-L - \delta\sqrt{n}\bigr),
\qquad
\mathrm{ARL}_{\mathrm{Shewhart}}(\delta, n) = \frac{1}{p(\delta, n)}
$$

By contrast, an EWMA chart blends new readings with past history via $z_t = \lambda y_t + (1 - \lambda)z_{t-1}$ against steady-state limits $\pm L\sigma_y\sqrt{\lambda / (2 - \lambda)}$, and a two-sided CUSUM chart accumulates persistent deviations above an allowance $k\sigma_y$ until reaching threshold $h\sigma_y$. We compare exact `spc` calculations against 15 000 simulated run-length trials.'''),
            code(r'''# 1. Exact theoretical ARLs under a 1.0-sigma shift for n = 5 subgroups and n = 1 individuals
delta = 1.0
arl_sh5 = spc.arl_shewhart(delta, L=3.0, n=5)
arl_ew5 = spc.arl_ewma(delta * np.sqrt(5.0), lam=0.2, L=3.0)
arl_cu5 = spc.arl_cusum(delta * np.sqrt(5.0), k=0.5, h=5.0)

arl_sh1 = spc.arl_shewhart(delta, L=3.0, n=1)
arl_ew1 = spc.arl_ewma(delta, lam=0.2, L=3.0)
arl_cu1 = spc.arl_cusum(delta, k=0.5, h=5.0)

# 2. Vectorized Monte Carlo run-length simulators across 15,000 independent streams
rng = np.random.default_rng(16)
n_trials = 15_000

def mc_shewhart(shift_se: float, L: float = 3.0) -> np.ndarray:
    rl = np.zeros(n_trials, dtype=int)
    active = np.ones(n_trials, dtype=bool)
    step = 0
    while np.any(active):
        step += 1
        y = rng.normal(shift_se, 1.0, int(active.sum()))
        hit = np.abs(y) > L
        idx = np.flatnonzero(active)
        rl[idx[hit]] = step
        active[idx[hit]] = False
    return rl

def mc_ewma_steady(shift_se: float, lam: float = 0.2, L: float = 3.0) -> np.ndarray:
    limit = L * np.sqrt(lam / (2.0 - lam))
    z = np.zeros(n_trials, dtype=float)
    rl = np.zeros(n_trials, dtype=int)
    active = np.ones(n_trials, dtype=bool)
    step = 0
    while np.any(active):
        step += 1
        idx = np.flatnonzero(active)
        z[idx] = lam * rng.normal(shift_se, 1.0, idx.size) + (1.0 - lam) * z[idx]
        hit = np.abs(z[idx]) > limit
        rl[idx[hit]] = step
        active[idx[hit]] = False
    return rl

def mc_cusum(shift_se: float, k: float = 0.5, h: float = 5.0) -> np.ndarray:
    cp = np.zeros(n_trials, dtype=float)
    cm = np.zeros(n_trials, dtype=float)
    rl = np.zeros(n_trials, dtype=int)
    active = np.ones(n_trials, dtype=bool)
    step = 0
    while np.any(active):
        step += 1
        idx = np.flatnonzero(active)
        y = rng.normal(shift_se, 1.0, idx.size)
        cp[idx] = np.maximum(0.0, cp[idx] + y - k)
        cm[idx] = np.maximum(0.0, cm[idx] - y - k)
        hit = (cp[idx] > h) | (cm[idx] > h)
        rl[idx[hit]] = step
        active[idx[hit]] = False
    return rl

# 3. Run Monte Carlo checks and compare empirical means against theory
rl_sh5 = mc_shewhart(delta * np.sqrt(5.0))
rl_ew5 = mc_ewma_steady(delta * np.sqrt(5.0))
rl_cu5 = mc_cusum(delta * np.sqrt(5.0))
rl_ew1 = mc_ewma_steady(delta)
rl_cu1 = mc_cusum(delta)

print("Subgroup n = 5 under 1.0 sigma shift (effective shift sqrt(5) = 2.236 sigma_xbar):")
print(f"  Shewhart X-bar : theory = {arl_sh5:6.3f}, MC = {rl_sh5.mean():6.3f} +/- {rl_sh5.std(ddof=1)/np.sqrt(n_trials):.3f} subgroups")
print(f"  EWMA (0.2, 3)  : theory = {arl_ew5:6.3f}, MC = {rl_ew5.mean():6.3f} +/- {rl_ew5.std(ddof=1)/np.sqrt(n_trials):.3f} subgroups")
print(f"  CUSUM (0.5, 5) : theory = {arl_cu5:6.3f}, MC = {rl_cu5.mean():6.3f} +/- {rl_cu5.std(ddof=1)/np.sqrt(n_trials):.3f} subgroups")
print("\nIndividuals n = 1 under 1.0 sigma shift:")
print(f"  Shewhart (n=1) : theory = {arl_sh1:6.2f} observations")
print(f"  EWMA (0.2, 3)  : theory = {arl_ew1:6.2f}, MC = {rl_ew1.mean():6.2f} +/- {rl_ew1.std(ddof=1)/np.sqrt(n_trials):.2f} observations")
print(f"  CUSUM (0.5, 5) : theory = {arl_cu1:6.2f}, MC = {rl_cu1.mean():6.2f} +/- {rl_cu1.std(ddof=1)/np.sqrt(n_trials):.2f} observations")

assert abs(arl_sh5 - rl_sh5.mean()) < 3.5 * rl_sh5.std(ddof=1) / np.sqrt(n_trials)
assert abs(arl_ew5 - rl_ew5.mean()) < 3.5 * rl_ew5.std(ddof=1) / np.sqrt(n_trials)
assert abs(arl_cu5 - rl_cu5.mean()) < 3.5 * rl_cu5.std(ddof=1) / np.sqrt(n_trials)
assert abs(arl_ew1 - rl_ew1.mean()) < 3.5 * rl_ew1.std(ddof=1) / np.sqrt(n_trials)
assert abs(arl_cu1 - rl_cu1.mean()) < 3.5 * rl_cu1.std(ddof=1) / np.sqrt(n_trials)
assert arl_ew1 < 0.26 * arl_sh1

# 4. Plot ARL curves across shift sizes and the geometric run-length distribution at n = 5
fig, (ax1, ax2) = plotting.figure(1, 2)
shifts = np.linspace(0.0, 2.5, 36)
ax1.semilogy(shifts, [spc.arl_shewhart(s, n=1) for s in shifts], color=plotting.COLORS["cobalt"], label="Shewhart (n = 1)")
ax1.semilogy(shifts, [spc.arl_ewma(s, lam=0.2, L=3.0) for s in shifts], color=plotting.COLORS["crimson"], label="EWMA (n = 1)")
ax1.semilogy(shifts, [spc.arl_cusum(s, k=0.5, h=5.0) for s in shifts], color=plotting.COLORS["cerulean"], ls="--", label="CUSUM (n = 1)")
ax1.semilogy(shifts, [spc.arl_shewhart(s, n=5) for s in shifts], color=plotting.COLORS["plum"], ls="-.", label="Shewhart (n = 5)")
ax1.set_xlabel(r"Process mean shift $\delta$ ($\sigma$ units)")
ax1.set_ylabel("Average run length (observations or subgroups)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "ARL shift-detection comparison")

k_vals = np.arange(1, 22)
p_det = 1.0 / arl_sh5
pmf_emp = np.array([np.mean(rl_sh5 == k) for k in k_vals])
pmf_geo = p_det * (1.0 - p_det) ** (k_vals - 1)
ax2.bar(k_vals, pmf_emp, width=0.68, color=plotting.COLORS["sky"], edgecolor=plotting.COLORS["cobalt"], label="Monte Carlo PMF")
ax2.plot(k_vals, pmf_geo, "o-", color=plotting.COLORS["crimson"], ms=4, label="Exact geometric PMF")
ax2.axvline(arl_sh5, color=plotting.COLORS["ink"], ls="--", lw=1.2, label=f"ARL = {arl_sh5:.2f}")
ax2.set_xlabel(r"Run length $k$ (subgroups of $n = 5$)")
ax2.set_ylabel(r"Detection probability $P(K = k)$ (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", r"Shewhart $n = 5$ run-length distribution")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` compares Average Run Length on a logarithmic axis across process shifts $\delta \in [0, 2\sigma]$, showing EWMA (solid crimson) and CUSUM (dashed cerulean) dropping far steeper than individual Shewhart $3\sigma$ limits (solid cobalt) on moderate shifts. Panel `(b)` overlays the simulated run-length histogram for the $n = 5$ $\bar{X}$ chart at $\delta = 1\sigma$ (sky bars) with the exact geometric probability mass function (crimson circles) and dashed $\mathrm{ARL} = 4.50$ mean.

**Engineering Takeaway:** With $n = 5$ parts per subgroup, a $1\sigma$ shift triggers a Shewhart $\bar{X}$ alarm in 4.50 subgroups (22.5 inspected parts) on average, while EWMA at 3.32 subgroups and CUSUM at 3.52 subgroups save more than a full subgroup by carrying memory across samples. When parts are checked individually with $n = 1$ (common in chemical batches or slow CMM inspections), the memory gap widens fourfold: Shewhart averages 43.9 parts to catch a $1\sigma$ drift versus 10.8 parts for EWMA and 10.4 parts for CUSUM. Panel (b) also highlights a key shop-floor risk of memoryless charts: because geometric wait times have a wide right tail, more than 10 % of $1\sigma$ shifts run past 9 subgroups (45 parts) before triggering a $3\sigma$ alarm.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** An estimated capability index $\hat C_{pk}$ computed from $n$ parts carries two sources of sampling noise: uncertainty in where the sample average $\bar{x}$ sits relative to the specification limits, and uncertainty in the estimated short-term spread $\hat\sigma_W$ computed from consecutive two-point moving ranges.

Bissell's $1 - \alpha$ confidence interval combines both noise sources under a single square root. Inside the radical below, the first term $1 / (9n)$ comes from uncertainty in the sample mean $\bar{x}$, while the second term $\hat C_{pk}^2 / (2\nu_W)$ comes from uncertainty in $\hat\sigma_W$ based on $\nu_W = 0.62(n - 1)$ effective degrees of freedom:

$$
\mathrm{CI}_{1 - \alpha}(C_{pk}) = \hat{C}_{pk}
\pm z_{1 - \alpha/2}\sqrt{\frac{1}{9n} + \frac{\hat{C}_{pk}^2}{2\nu_W}},
\qquad
\nu_W = 0.62(n - 1)
$$

Because sample size $n$ enters both denominators inside a square root, the uncertainty band shrinks slowly in proportion to $1 / \sqrt{n}$, and at small sample sizes the spread-estimation term $\hat C_{pk}^2 / (2\nu_W)$ dominates.'''),
            code(r'''# Simulate 1,000 capability trials at n = 30 vs n = 100 when true Cp = Cpk = 4/3 (1.333)
rng = np.random.default_rng(17)
lsl, usl = -4.0, 4.0  # mm deviation from nominal; sigma = 1 => true Cp = Cpk = 4/3
true_cpk = 4.0 / 3.0
stats_by_n = {}
for n in (30, 100):
    widths, lowers, point_ests = [], [], []
    for _ in range(1000):
        cap = spc.capability(rng.normal(0.0, 1.0, n), lsl=lsl, usl=usl)
        widths.append(cap.cpk_ci[1] - cap.cpk_ci[0])
        lowers.append(cap.cpk_ci[0])
        point_ests.append(cap.cpk)
    w_arr = np.asarray(widths)
    l_arr = np.asarray(lowers)
    # Analytical Bissell 95% interval width evaluated at the true Cpk = 1.333
    nu_w = 0.62 * (n - 1)
    theo_width = 2.0 * stats.norm.ppf(0.975) * np.sqrt(1.0 / (9.0 * n) + true_cpk**2 / (2.0 * nu_w))
    pass_133 = float(np.mean(l_arr >= 1.33))
    stats_by_n[n] = (float(w_arr.mean()), float(l_arr.mean()), float(theo_width), pass_133)
    print(f"n = {n:>3}: mean 95% CI width = {w_arr.mean():.3f} (theory {theo_width:.3f}), "
          f"mean lower bound = {l_arr.mean():.3f}, P(lower >= 1.33) = {pass_133:.1%}")

assert stats_by_n[30][0] > 1.8 * stats_by_n[100][0]
assert abs(stats_by_n[30][0] - stats_by_n[30][2]) < 0.04
assert abs(stats_by_n[100][0] - stats_by_n[100][2]) < 0.02
assert stats_by_n[30][1] < 1.00'''),
            md(r'''**Engineering Takeaway:** Even when a machine truly operates right at the $C_{pk} = 1.33$ benchmark, a 30-piece trial produces an average 95 % confidence band 0.90 units wide, or $\pm 0.45$ around the estimate, and pulls the average lower bound down to 0.88; fewer than 2 % of 30-part trials can prove $\hat C_{pk,\mathrm{low}} \ge 1.33$. Expanding the run to $n = 100$ parts cuts the interval width nearly in half to 0.48, which is why automotive PPAP and medical-device validation standards require 100 to 125 parts and judge acceptance against a realistic lower confidence bound (such as 1.00 or 1.15) rather than a single noisy point estimate.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** An EWMA tracker starts at the exact target $z_0 = \mu_0$ (which has zero random scatter) and updates on each reading via $z_i = \lambda x_i + (1 - \lambda)z_{i-1}$. Unrolling that update backward shows that $z_i$ blends the $i$ readings collected so far with geometrically decaying weights $\lambda(1 - \lambda)^j$ for $j = 0, \dots, i - 1$, plus a shrinking remainder $(1 - \lambda)^i\mu_0$.

Because the independent in-control readings each have variance $\sigma^2$ while the constant target $\mu_0$ contributes zero variance, the variance of $z_i$ at step $i$ sums the squared weights $\lambda^2(1 - \lambda)^{2j}$. Evaluating that finite geometric sum gives the exact step-by-step variance $\sigma_{z_i}^2$ and the widening $\pm L\sigma_{z_i}$ control limits $\mathrm{CL}\mathstrut_i$:

$$
\sigma_{z_i}^2 = \lambda^2 \sigma^2 \sum_{j=0}^{i-1}(1 - \lambda)^{2j}
= \sigma^2 \frac{\lambda}{2 - \lambda}\bigl[1 - (1 - \lambda)^{2i}\bigr],
\qquad
\mathrm{CL}_i = \mu_0 \pm L\sigma_{z_i}
$$'''),
            code(r'''# Simulate 40 observations with a slight +0.3 sigma offset and compute EWMA from scratch
rng = np.random.default_rng(18)
x = rng.normal(0.3, 1.0, 40)
lam, L, target, sigma = 0.2, 3.0, 0.0, 1.0

# 1. Plain Python recursion for smoothed points z_i starting from z_0 = target
z_hand = np.empty(x.size, dtype=float)
prev = target
for idx, xi in enumerate(x):
    prev = lam * xi + (1.0 - lam) * prev
    z_hand[idx] = prev

# 2. Exact finite-step control limits widening from step i = 1 toward steady state
step_i = np.arange(1, x.size + 1, dtype=float)
half_width = L * sigma * np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2.0 * step_i)))
lcl_hand = target - half_width
ucl_hand = target + half_width

# 3. Verify bit-level agreement against spc.ewma(..., asymptotic=False)
chart = spc.ewma(x, target=target, sigma=sigma, lam=lam, L=L, asymptotic=False)
dz_max = float(np.max(np.abs(z_hand - chart.points)))
ducl_max = float(np.max(np.abs(ucl_hand - chart.ucl)))
dlcl_max = float(np.max(np.abs(lcl_hand - chart.lcl)))
print(f"max |z_hand - chart.points| = {dz_max:.2e}")
print(f"max |ucl_hand - chart.ucl|  = {ducl_max:.2e}")
print(f"First UCL (i=1): {ucl_hand[0]:.4f} vs steady-state UCL (i=40): {ucl_hand[-1]:.4f}")
print(f"Out-of-control sample indices: {chart.out_of_control.tolist()}")

assert dz_max < 1e-14
assert ducl_max < 1e-14
assert dlcl_max < 1e-14'''),
            md(r'''**Engineering Takeaway:** At $\lambda = 0.2$ and $L = 3$, the exact EWMA control limits open at $\pm 0.600\sigma$ on Part 1 and widen smoothly to their long-run plateau of $\pm 1.000\sigma$, coming within 0.1 % of steady state by Part 16. Using exact startup limits keeps the false-alarm probability uniform from the very first piece and prevents an early tool-offset mistake right after setup from hiding inside overly wide steady-state lines.'''),
        ],
    ],
}

# ========================================================================================
# 12_solutions (12_measurement_systems)
SOLUTIONS_10_18['12_measurement_systems'] = {
    'title': '12 · Gauge R&R: Separating Part Scatter from Instrument Noise',
    'imports': ['from scipy import integrate, stats', 'from engstat import msa'],
    'setup': '',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** In a crossed $10 \times 3 \times 2$ Gauge R&R study (10 parts measured twice each by 3 operators), every reading combines true part size, operator offset, operator-by-part interaction, and repeat instrument noise: $Y_{ijk} = \mu + P_i + O_j + {(PO)}\mathstrut_{ij} + \varepsilon_{ijk}$. If Operator 3 consistently reads $\Delta = +0.15$ mm higher than Operators 1 and 2 on every measurement, that constant offset cancels out inside Operator 3's own repeat pairs $Y_{i31} - Y_{i32}$, leaving equipment *repeatability* completely unchanged.

Instead, the offset goes directly into between-operator *reproducibility*. Across $o = 3$ operators with offsets $\delta = (0, 0, \Delta)$ and mean offset $\bar{\delta} = \Delta / 3$, the sample variance of those operator offsets adds $\Delta^2 / 3$ to operator variance:

$$
\Delta\sigma_O^2 = \frac{1}{o - 1}\sum_{j=1}^{o}(\delta_j - \bar{\delta})^2
= \frac{\Delta^2}{3}
$$

Because total gauge scatter $\hat\sigma_{\mathrm{GRR}} = \sqrt{\hat\sigma_{\mathrm{repeat}}^2 + \hat\sigma_{\mathrm{reprod}}^2}$ climbs while true part spread $\hat\sigma_{\mathrm{part}}$ stays fixed, `%GRR` rises and the number of distinct categories $\mathrm{ndc} = \max(1, \lfloor 1.41\hat\sigma_{\mathrm{part}} / \hat\sigma_{\mathrm{GRR}}\rfloor)$ — how many non-overlapping size buckets the gauge can reliably distinguish — drops sharply.'''),
            code(r'''# Run identical 10x3x2 Gauge R&R studies with 0.00 mm vs +0.15 mm systematic bias on Operator 3
def run_grr_study(bias_op3: float, seed: int = 19) -> msa.GaugeRR:
    rng = np.random.default_rng(seed)
    parts = rng.normal(10.0, 0.30, 10)  # true part dimensions (mm)
    op_offsets = np.array([0.0, 0.0, bias_op3], dtype=float)
    noise = rng.normal(0.0, 0.02, (10, 3, 2))  # pure instrument repeat scatter (mm)
    data = parts[:, None, None] + op_offsets[None, :, None] + noise
    return msa.gauge_rr(data, tolerance=1.80)

g0 = run_grr_study(0.0)
g15 = run_grr_study(0.15)
for b_val, g_res in ((0.0, g0), (0.15, g15)):
    print(f"Op 3 bias = +{b_val:.2f} mm | repeat var = {g_res.variance['repeatability']:.6f} mm^2 | "
          f"reprod var = {g_res.variance['reproducibility']:.6f} mm^2 | "
          f"%GRR (SV) = {g_res.percent_study_var['gauge R&R']:5.1f}% | "
          f"%GRR (Tol) = {g_res.percent_tolerance['gauge R&R']:5.1f}% | ndc = {g_res.ndc}")

assert np.isclose(g0.variance["repeatability"], g15.variance["repeatability"], rtol=0.0, atol=1e-15)
assert g15.variance["reproducibility"] > 0.0065
assert g0.percent_study_var["gauge R&R"] < 10.0
assert g15.percent_study_var["gauge R&R"] > 25.0
assert g0.ndc >= 15
assert g15.ndc < 5'''),
            md(r'''**Engineering Takeaway:** Adding a $+0.15$ mm offset to Operator 3 leaves equipment repeatability untouched at $0.000283$ $\mathrm{mm}^2$ while pushing reproducibility variance from $0.000071$ to $0.00745$ $\mathrm{mm}^2$, matching our formula increment $\Delta^2 / 3 = 0.00750$ $\mathrm{mm}^2$. Total `%GRR` jumps from an acceptable 8.1 % of study variation (6.3 % of tolerance, with $\mathrm{ndc} = 17$ categories) to 35.6 % of study variation (29.3 % of tolerance, with $\mathrm{ndc} = 3$ categories), failing both AIAG's 30 % ceiling and its $\mathrm{ndc} \ge 5$ requirement. Because the breakdown clearly isolates reproducibility rather than repeatability, the fix on the floor is standardizing how operators zero and seat the gauge — not buying a pricier sensor.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Let the drawing limits $[\mathrm{LSL}, \mathrm{USL}]$ span tolerance width $T = \mathrm{USL} - \mathrm{LSL}$. When a gauge consumes 25 % of the tolerance band, meaning $6\sigma_{\mathrm{GRR}} = 0.25 T$, each single reading adds zero-mean normal measurement noise with standard deviation $\sigma_{\mathrm{GRR}} = T / 24$.

For a genuinely good part with true size $x \in [\mathrm{LSL}, \mathrm{USL}]$, a *false reject* happens if random gauge noise pushes the displayed reading below $\mathrm{LSL}$ or above $\mathrm{USL}$. Conversely, for an out-of-spec part with true size $x \notin [\mathrm{LSL}, \mathrm{USL}]$, a *false accept* happens if gauge noise pulls the displayed reading back between $\mathrm{LSL}$ and $\mathrm{USL}$. Expressing both events via the standard normal cumulative distribution $\Phi$ gives the exact misclassification probabilities at any true dimension $x$:

$$
P_{\mathrm{FR}}(x) = \Phi\!\left(\frac{\mathrm{LSL} - x}{\sigma_{\mathrm{GRR}}}\right)
{}+ \Phi\!\left(\frac{x - \mathrm{USL}}{\sigma_{\mathrm{GRR}}}\right),
\qquad
P_{\mathrm{FA}}(x) = \Phi\!\left(\frac{\mathrm{USL} - x}{\sigma_{\mathrm{GRR}}}\right)
{}- \Phi\!\left(\frac{\mathrm{LSL} - x}{\sigma_{\mathrm{GRR}}}\right)
$$

We simulate 500 000 good parts distributed uniformly across $[\mathrm{LSL}, \mathrm{USL}]$ and 250 000 out-of-spec parts in $\pm 0.25 T$ shoulders outside each limit, and verify against exact numerical integration of $P_{\mathrm{FR}}(x)$ and $P_{\mathrm{FA}}(x)$.'''),
            code(r'''# 1. Define specification band T = 1.0 mm and 25% GRR noise sigma_grr = 0.25 * T / 6
rng = np.random.default_rng(20)
lsl, usl = 10.0, 11.0  # mm
tol = usl - lsl
sigma_grr = 0.25 * tol / 6.0

# 2. Simulate 500,000 conforming parts across [LSL, USL] and count false rejects
n_good = 500_000
x_good = rng.uniform(lsl, usl, n_good)
y_good = x_good + rng.normal(0.0, sigma_grr, n_good)
false_rej_mask = (y_good < lsl) | (y_good > usl)
near_5pct = (x_good < lsl + 0.05 * tol) | (x_good > usl - 0.05 * tol)
fr_mc = float(false_rej_mask.mean())
fr_near = float(false_rej_mask[near_5pct].mean())

# 3. Simulate 250,000 out-of-spec parts in +/-0.25T shoulders and count false accepts
n_bad = 250_000
x_bad = np.concatenate([
    rng.uniform(lsl - 0.25 * tol, lsl, n_bad // 2),
    rng.uniform(usl, usl + 0.25 * tol, n_bad // 2),
])
y_bad = x_bad + rng.normal(0.0, sigma_grr, x_bad.size)
fa_mc = float(np.mean((y_bad >= lsl) & (y_bad <= usl)))

# 4. Cross-check Monte Carlo fractions against exact numerical integration
p_fr = lambda x: stats.norm.cdf((lsl - x) / sigma_grr) + stats.norm.cdf((x - usl) / sigma_grr)
p_fa = lambda x: stats.norm.cdf((usl - x) / sigma_grr) - stats.norm.cdf((lsl - x) / sigma_grr)
fr_exact = float(integrate.quad(p_fr, lsl, usl)[0] / tol)
fa_exact = float(2.0 * integrate.quad(p_fa, usl, usl + 0.25 * tol)[0] / (0.50 * tol))

print(f"False-reject rate on U[LSL, USL]       : MC = {fr_mc:.4%}, exact = {fr_exact:.4%}")
print(f"False-reject rate within 5% of limits  : MC = {fr_near:.2%}")
print(f"False-accept rate on +/-0.25T shoulders: MC = {fa_mc:.4%}, exact = {fa_exact:.4%}")

assert abs(fr_mc - fr_exact) < 6e-4
assert abs(fa_mc - fa_exact) < 1.2e-3
assert fr_near > 0.28

# 5. Plot pointwise misclassification near spec limits and overall scrap rate vs %GRR
fig, (ax1, ax2) = plotting.figure(1, 2)
xg_in = np.linspace(lsl, usl, 300)
xg_lo = np.linspace(lsl - 0.20 * tol, lsl, 120)
xg_hi = np.linspace(usl, usl + 0.20 * tol, 120)
ax1.plot(xg_in, 100.0 * p_fr(xg_in), color=plotting.COLORS["cobalt"], label="False reject (good part)")
ax1.plot(xg_lo, 100.0 * p_fa(xg_lo), color=plotting.COLORS["crimson"], label="False accept (bad part)")
ax1.plot(xg_hi, 100.0 * p_fa(xg_hi), color=plotting.COLORS["crimson"])
ax1.axvline(lsl, color=plotting.COLORS["ink"], ls="--", lw=1.1)
ax1.axvline(usl, color=plotting.COLORS["ink"], ls="--", lw=1.1, label="LSL / USL")
ax1.set_xlabel(r"True part dimension $x$ (mm)")
ax1.set_ylabel("Misclassification probability (%)")
ax1.legend(loc="upper center")
plotting.panel_label(ax1, "(a)", "Risk near spec limits (25% GRR)")

grr_pcts = np.linspace(5.0, 40.0, 36)
fr_curve = []
for pct in grr_pcts:
    sg = (pct / 100.0) * tol / 6.0
    val, _ = integrate.quad(
        lambda x: stats.norm.cdf((lsl - x) / sg) + stats.norm.cdf((x - usl) / sg), lsl, usl
    )
    fr_curve.append(100.0 * val / tol)
ax2.plot(grr_pcts, fr_curve, color=plotting.COLORS["cobalt"])
ax2.axvline(10.0, color=plotting.COLORS["cerulean"], ls=":", lw=1.2, label="10% acceptable")
ax2.axvline(30.0, color=plotting.COLORS["crimson"], ls="--", lw=1.2, label="30% unacceptable")
ax2.plot(25.0, 100.0 * fr_exact, "o", color=plotting.COLORS["carmine"], ms=6)
ax2.set_xlabel(r"Gauge precision-to-tolerance ratio $6\sigma_{\mathrm{GRR}} / T$ (%)")
ax2.set_ylabel("Mean false-reject rate (%)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Producer scrap risk vs %GRR")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` plots pointwise misclassification risk near the dashed specification walls $\mathrm{LSL}$ and $\mathrm{USL}$ at 25 % Gauge R&R: false-reject probability on good parts (cobalt) climbs steeply toward 50 % right inside each wall while false-accept probability on out-of-spec parts (crimson) mirrors it just outside. Panel `(b)` traces average producer scrap rate across gauge precision-to-tolerance ratios from 5 % to 40 %, marking the 25 % operating point (carmine circle) between the dotted 10 % acceptable and dashed 30 % unacceptable AIAG gates.

**Engineering Takeaway:** A borderline gauge taking up 25 % of the tolerance band falsely scraps 3.32 % of uniformly spread good parts — and 28.5 % of good parts sitting within 0.05 mm of $\mathrm{LSL}$ or $\mathrm{USL}$ — while falsely passing 6.65 % of out-of-spec parts in the adjacent $\pm 0.25$ mm shoulders. Whenever machining spread fills most of the tolerance band near $C_p \approx 1.0$, quality engineers protect customers by *guard-banding* (tightening internal shop acceptance limits inward by $1\sigma_{\mathrm{GRR}}$ to $2\sigma_{\mathrm{GRR}}$ units), trading higher internal rework for fewer nonconforming escapes.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** In a balanced $p \times o \times r$ measurement array (parts $\times$ operators $\times$ repeats), two-way ANOVA computes four mean squares from overall average $\bar Y_{\cdots}$, part averages $\bar Y_{i\cdot\cdot}$, operator averages $\bar Y_{\cdot j\cdot}$, and part-operator cell averages $\bar Y_{ij\cdot}$: within-cell repeat scatter $\mathrm{MS}\mathstrut_E$, part-by-operator interaction $\mathrm{MS}\mathstrut_{PO}$, between-operator spread $\mathrm{MS}\mathstrut_O$, and between-part spread $\mathrm{MS}\mathstrut_P$.

Because each higher-level average automatically includes a fraction of the lower-level scatter beneath it, we isolate each pure variance component by subtracting the next-lower mean square and dividing by the number of readings averaged together, clipping any negative sample noise at zero:

$$
\hat{\sigma}_E^2 = \mathrm{MS}_E,\quad
\hat{\sigma}_{PO}^2 = \max\!\left(0, \frac{\mathrm{MS}_{PO} - \mathrm{MS}_E}{r}\right),\quad
\hat{\sigma}_O^2 = \max\!\left(0, \frac{\mathrm{MS}_O - \mathrm{MS}_{PO}}{pr}\right),\quad
\hat{\sigma}_P^2 = \max\!\left(0, \frac{\mathrm{MS}_P - \mathrm{MS}_{PO}}{or}\right)
$$

Following AIAG MSA practice, we first test whether an operator-by-part interaction is actually present via $F_{PO} = \mathrm{MS}\mathstrut_{PO} / \mathrm{MS}\mathstrut_E$. If its tail $p$ value exceeds 0.25, we combine (*pool*) the interaction and error sums of squares into $\mathrm{MS}\mathstrut_{E,\mathrm{pool}} = (\mathrm{SS}\mathstrut_{PO} + \mathrm{SS}\mathstrut_E) / (\nu_{PO} + \nu_E)$, set $\hat\sigma_{PO}^2 = 0$, and subtract $\mathrm{MS}\mathstrut_{E,\mathrm{pool}}$ in place of $\mathrm{MS}\mathstrut_{PO}$ when computing $\hat\sigma_O^2$ and $\hat\sigma_P^2$.'''),
            code(r'''# Compute two-way random-effects ANOVA Gauge R&R variance components in plain NumPy
def gauge_rr_scratch(y: np.ndarray, pool_alpha: float = 0.25) -> dict:
    p_n, o_n, r_n = y.shape
    grand = float(y.mean())
    pm = y.mean(axis=(1, 2))  # part means
    om = y.mean(axis=(0, 2))  # operator means
    cm = y.mean(axis=2)       # part x operator cell means

    # Sums of squares and degrees of freedom
    ss_p = float(o_n * r_n * np.sum((pm - grand) ** 2))
    ss_o = float(p_n * r_n * np.sum((om - grand) ** 2))
    ss_po = max(0.0, float(r_n * np.sum((cm - grand) ** 2)) - ss_p - ss_o)
    ss_e = float(np.sum((y - cm[:, :, None]) ** 2))
    df_p, df_o = p_n - 1, o_n - 1
    df_po, df_e = (p_n - 1) * (o_n - 1), p_n * o_n * (r_n - 1)
    ms_p, ms_o, ms_po, ms_e = ss_p / df_p, ss_o / df_o, ss_po / df_po, ss_e / df_e

    # AIAG interaction pooling test at alpha = 0.25
    p_po = float(stats.f.sf(ms_po / ms_e, df_po, df_e))
    pooled = bool(p_po > pool_alpha)
    if pooled:
        ms_rep = (ss_po + ss_e) / (df_po + df_e)
        v_rep, v_po = ms_rep, 0.0
        v_op = max(0.0, (ms_o - ms_rep) / (p_n * r_n))
        v_part = max(0.0, (ms_p - ms_rep) / (o_n * r_n))
    else:
        v_rep = ms_e
        v_po = max(0.0, (ms_po - ms_e) / r_n)
        v_op = max(0.0, (ms_o - ms_po) / (p_n * r_n))
        v_part = max(0.0, (ms_p - ms_po) / (o_n * r_n))

    out = {
        "pooled": pooled,
        "p_po": p_po,
        "repeatability": v_rep,
        "operator": v_op,
        "reproducibility": v_op + v_po,
        "gauge R&R": v_rep + v_op + v_po,
        "part": v_part,
    }
    if not pooled:
        out["operator x part"] = v_po
    return out

# Test both branches: synthetic study WITH interaction vs study WITHOUT interaction
rng = np.random.default_rng(21)
y_int = (
    rng.normal(10.0, 0.30, 10)[:, None, None]
    + rng.normal(0.0, 0.05, 3)[None, :, None]
    + rng.normal(0.0, 0.03, (10, 3))[:, :, None]
    + rng.normal(0.0, 0.02, (10, 3, 3))
)
rng_pool = np.random.default_rng(18)
y_noint = (
    rng_pool.normal(10.0, 0.30, 10)[:, None, None]
    + rng_pool.normal(0.0, 0.05, 3)[None, :, None]
    + rng_pool.normal(0.0, 0.02, (10, 3, 3))
)

for label, arr in (("With interaction", y_int), ("No interaction", y_noint)):
    hand = gauge_rr_scratch(arr)
    lib = msa.gauge_rr(arr)
    max_err = max(abs(hand[k] - lib.variance[k]) for k in lib.variance if k != "total")
    print(f"{label:<16} | p_PO = {hand['p_po']:.3e} | pooled = {hand['pooled']} (lib {lib.interaction_pooled}) | "
          f"max |variance diff| = {max_err:.2e}")
    assert hand["pooled"] == lib.interaction_pooled
    assert max_err < 1e-14

assert gauge_rr_scratch(y_int)["pooled"] is False
assert gauge_rr_scratch(y_noint)["pooled"] is True'''),
            md(r'''**Engineering Takeaway:** Both the pooled and unpooled branches of our plain-NumPy ANOVA match `msa.gauge_rr` within $10^{-15}$ $\mathrm{mm}^2$. Using the $p = 0.25$ pooling rule balances two shop-floor diagnostics: when $p_{PO} \le 0.25$, keeping $\hat\sigma_{PO}^2$ separate alerts engineers that certain part shapes are harder for specific operators to clamp consistently; when $p_{PO} > 0.25$, pooling expands repeatability degrees of freedom from 60 to 78 in a $10 \times 3 \times 3$ study for a steadier instrument-noise estimate.'''),
        ],
    ],
}

# ========================================================================================
# 13_solutions (13_reliability)
SOLUTIONS_10_18['13_reliability'] = {
    'title': '13 · Reliability and Lifetimes with Unfailed Survivors',
    'imports': ['from scipy import stats', 'from engstat import reliability as rel'],
    'setup': r'''# 12 bearing test hours and failure flags (1 = failed, 0 = unfailed right-censored survivor)
hours = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
failed = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=bool)''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Under a two-parameter Weibull survival curve $R(t) = \exp[-(t / \eta)^\beta]$ with characteristic scale $\eta$ and wear-out slope $\beta$, the $B_p$ life (the operating time by which $p$ % of bearings fail) satisfies $\ln B_p = \ln \eta + c_p / \beta$, where $c_p = \ln[-\ln(1 - p / 100)]$.

Because lifetimes must stay strictly positive and small-sample quantile estimates are skewed, `fit.b_life_ci` builds its confidence band on the log scale $\ln B_p$ first and then exponentiates back to hours. Using the $2 \times 2$ covariance matrix $\boldsymbol\Sigma_{\log}$ of $(\ln\hat\beta, \ln\hat\eta)$ and the sensitivity vector $\mathbf g_p = [-c_p / \hat\beta, 1]^{\mathsf{T}}$ showing how $\ln B_p$ shifts with $\ln\beta$ and $\ln\eta$, we obtain the log-scale standard error $\sigma_{\ln B_p}$ and positive confidence endpoints:

$$
\sigma_{\ln B_p} = \sqrt{\mathbf{g}_p^{\mathsf{T}}\boldsymbol{\Sigma}_{\log}\mathbf{g}_p},
\qquad
\mathrm{CI}_{1-\alpha}(B_p) = \hat{B}_p\exp\bigl(\pm z_{1-\alpha/2}\,\sigma_{\ln B_p}\bigr)
$$

Stopping the test bench earlier turns late failures into right-censored survivors, reducing the failure count $r$ and expanding $\boldsymbol\Sigma_{\log}$.'''),
            code(r'''# 1. Stop the bearing test earlier at 3000, 2800, and 2600 h and track B10 / B50 CI widths
trunc_levels = (None, 3000.0, 2800.0, 2600.0)
b10_widths, b50_widths, fits_trunc = [], [], []
for stop in trunc_levels:
    t_cur, f_cur = (
        (hours, failed)
        if stop is None
        else (np.minimum(hours, stop), failed & (hours <= stop))
    )
    fit = rel.weibull_fit(t_cur, f_cur)
    lo10, hi10 = fit.b_life_ci(10)
    lo50, hi50 = fit.b_life_ci(50)
    fits_trunc.append(fit)
    b10_widths.append(hi10 - lo10)
    b50_widths.append(hi50 - lo50)
    tag = "Original (3500 h)" if stop is None else f"Truncated {stop:4.0f} h"
    print(f"{tag:<18} | r = {int(f_cur.sum())} | B10 = {fit.b_life(10):6.1f} h "
          f"[{lo10:5.0f}, {hi10:5.0f}] (width {hi10 - lo10:6.1f} h) | "
          f"B50 width = {hi50 - lo50:6.1f} h")

# 2. Verify the log-scale delta-method formula directly against fit.b_life_ci(10)
c10 = float(np.log(-np.log1p(-0.10)))
f0 = fits_trunc[0]
grad10 = np.array([-c10 / f0.beta, 1.0])
se_log10 = float(np.sqrt(grad10 @ f0.cov_log @ grad10))
z975 = float(stats.norm.ppf(0.975))
hand_ci10 = (f0.b_life(10) * np.exp(-z975 * se_log10), f0.b_life(10) * np.exp(z975 * se_log10))

assert np.allclose(f0.b_life_ci(10), hand_ci10, rtol=1e-13, atol=0.0)
assert all(b10_widths[i] < b10_widths[i + 1] for i in range(len(b10_widths) - 1))
assert all(b50_widths[i] < b50_widths[i + 1] for i in range(len(b50_widths) - 1))'''),
            md(r'''**Engineering Takeaway:** Stopping the test rig earlier — from 3500 h with $r = 8$ failures down to 2600 h with $r = 5$ failures — leaves the $\hat B_{10}$ point estimate tightly anchored between 1482 h and 1508 h because all early failures between 1150 h and 2050 h had already occurred before 2600 h. However, losing those late failures makes the wear-out slope $\hat\beta$ less certain, widening the 95 % confidence interval on $B_{10}$ by 13.9 % (from 1305 h to 1487 h) and widening the median-life $B_{50}$ interval by 46.8 % (from 1116 h to 1638 h). Terminating a life test early primarily sacrifices precision on the wear-out slope and mid-to-late service life.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Fatigue-limited bearings wear out over time with shape $\beta > 3$: their instantaneous failure rate $h_{\mathrm{W}}(t) = (\beta / \eta)(t / \eta)^{\beta - 1}$ starts near zero when rolling surfaces are fresh and climbs steeply with operating hours. By contrast, an exponential lifetime model locks $\beta = 1$ (a flat, memoryless failure rate), estimates mean time between failures by dividing total test hours across all $n$ units by the $r$ observed failures via $\hat\theta_{\mathrm{exp}} = \sum_{i=1}^{n} t_i / r$, and forces survival to drop steeply right from $t = 0$.

Both models find the $B_{10}$ life (where 90 % of bearings survive) by multiplying their characteristic life scale by $[-\ln(0.90)]^{1 / \beta}$:

$$
\hat{B}_{10,\mathrm{exp}} = -\hat{\theta}_{\mathrm{exp}}\ln(0.90),
\qquad
\hat{B}_{10,\mathrm{W}} = \hat{\eta}\,\bigl[-\ln(0.90)\bigr]^{1 / \hat{\beta}}
$$

Because $\ln(0.90) \approx -0.1054$, locking $\beta = 1$ puts $B_{10}$ at just 10.5 % of $\mathrm{MTBF}$, whereas raising 0.1054 to the power $1 / 3.36$ lifts that fraction nearly fivefold to 0.511 (or 51.1 % of $\hat\eta$ in hours).'''),
            code(r'''# 1. Compare two-parameter Weibull MLE against a constant-hazard exponential (MTBF) fit
weib = rel.weibull_fit(hours, failed)
mtbf, mtbf_bounds = rel.mtbf_ci(float(hours.sum()), int(failed.sum()))
b10_weib = weib.b_life(10)
ci10_weib = weib.b_life_ci(10)
b10_exp = -mtbf * float(np.log(0.90))
km = rel.kaplan_meier(hours, failed)

print(f"Weibull MLE     : beta = {weib.beta:.3f}, eta = {weib.eta:.1f} h, "
      f"B10 = {b10_weib:.1f} h (95% CI [{ci10_weib[0]:.0f}, {ci10_weib[1]:.0f}] h)")
print(f"Exponential MLE : beta = 1.000, MTBF = {mtbf:.1f} h, B10 = {b10_exp:.1f} h")
print(f"Underestimation factor B10_Weibull / B10_Exp = {b10_weib / b10_exp:.2f}x")

assert weib.beta > 3.0
assert b10_weib / b10_exp > 3.8
assert ci10_weib[0] > 2.4 * b10_exp

# 2. Plot survival curves (with Kaplan-Meier steps) and instantaneous hazard rates
fig, (ax1, ax2) = plotting.figure(1, 2)
t_grid = np.linspace(20.0, 3800.0, 300)
ax1.step(np.r_[0.0, km.time], np.r_[1.0, km.survival], where="post",
         color=plotting.COLORS["cerulean"], lw=1.5, label="Kaplan-Meier")
ax1.plot(t_grid, weib.reliability(t_grid), color=plotting.COLORS["cobalt"], label=rf"Weibull ($\beta = {weib.beta:.2f}$)")
ax1.plot(t_grid, np.exp(-t_grid / mtbf), "--", color=plotting.COLORS["crimson"], label=r"Exponential ($\beta = 1$)")
ax1.axhline(0.90, color=plotting.COLORS["muted"], ls=":", lw=1.0)
ax1.errorbar([b10_weib], [0.90], xerr=[[b10_weib - ci10_weib[0]], [ci10_weib[1] - b10_weib]],
             fmt="o", color=plotting.COLORS["cobalt"], capsize=3, ms=5, label=r"Weibull $B_{10}$ (95% CI)")
ax1.plot(b10_exp, 0.90, "s", color=plotting.COLORS["crimson"], ms=5)
ax1.set_xlabel(r"Operating time $t$ (h)")
ax1.set_ylabel(r"Reliability $R(t)$ (-)")
ax1.set_ylim(0.0, 1.05)
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", r"Survival and $B_{10}$ life comparison")

ax2.plot(t_grid, 1e4 * weib.hazard(t_grid), color=plotting.COLORS["cobalt"], label="Weibull wear-out hazard")
ax2.axhline(1e4 / mtbf, color=plotting.COLORS["crimson"], ls="--", label="Exponential constant hazard")
ax2.set_xlabel(r"Operating time $t$ (h)")
ax2.set_ylabel(r"Hazard rate $h(t)$ ($10^{-4}\ \mathrm{h}^{-1}$)")
ax2.legend(loc="upper left")
plotting.panel_label(ax2, "(b)", "Instantaneous failure rate")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` compares the nonparametric Kaplan–Meier survival staircase (cerulean) against the fitted wear-out Weibull curve (solid cobalt) and constant-rate exponential curve (dashed crimson): along the dotted $R(t) = 0.90$ line, the exponential $B_{10}$ marker (crimson square) drops far to the left of the Weibull $B_{10}$ interval (cobalt circle and error bar). Panel `(b)` plots instantaneous hazard rates, contrasting the flat dashed exponential rate against the accelerating cobalt Weibull wear-out curve.

**Engineering Takeaway:** Forcing a constant-rate exponential model onto fatigue-limited bearings where $\hat\beta = 3.36$ yields $\mathrm{MTBF} = 3605$ h and predicts $\hat B_{10,\mathrm{exp}} = 380$ h — nearly four times shorter than the Weibull estimate $\hat B_{10,\mathrm{W}} = 1499$ h, and less than one-third of the earliest observed failure at 1150 h. Using $\mathrm{MTBF}$ rules on mechanical wear-out parts causes two costly maintenance mistakes: it schedules premature replacements during the virtually failure-free first 1000 hours while failing to anticipate the steep wear-out hazard past 2500 hours shown in Panel (b).'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Starting from the Weibull cumulative failure curve $F(t) = 1 - \exp[-(t / \eta)^\beta]$, taking logarithms twice turns the curve into a straight line between $\ln t$ and $y = \ln[-\ln(1 - F(t))]$. For $n$ complete failure times sorted from earliest to latest, $t_{(1)} \le \dots \le t_{(n)}$, we estimate the cumulative failure fraction at order index $i$ using Bénard's median-rank formula $F_i = (i - 0.3) / (n + 0.4)$, which closely approximates the median of order statistic $i$ out of $n$ uniform $[0, 1]$ random values.

Writing noisy log-failure time $\ln t_{(i)}$ as a straight-line function of the fixed rank coordinate $y_i$ puts $\ln\eta$ as the intercept and $1 / \beta$ as the slope:

$$
\ln t_{(i)} = \ln \eta + \frac{1}{\beta}\,y_i + e_i,
\qquad
y_i = \ln\bigl[-\ln(1 - F_i)\bigr]
$$

Fitting ordinary least squares of $x_i = \ln t_{(i)}$ against $y_i$ recovers $\hat\beta = 1 / \text{slope}$ and $\hat\eta = \exp(\text{intercept})$.'''),
            code(r'''# 1. Extract the n = 8 complete failure times and compute Benard vs exact Beta median ranks
t_complete = np.sort(hours[failed])
n_fail = t_complete.size
ranks_i = np.arange(1, n_fail + 1, dtype=float)
F_benard = (ranks_i - 0.3) / (n_fail + 0.4)
F_exact_beta = stats.beta.ppf(0.5, ranks_i, n_fail - ranks_i + 1.0)

# 2. Standard Weibull rank regression: regress noisy log-times (X) on fixed transformed ranks (Y)
x_logt = np.log(t_complete)
y_weib = np.log(-np.log1p(-F_benard))
slope_xy, intercept_xy = np.polyfit(y_weib, x_logt, 1)
beta_xy = float(1.0 / slope_xy)
eta_xy = float(np.exp(intercept_xy))

# 3. Compare against reversed Y-on-X regression and library method="rank_regression"
slope_yx, intercept_yx = np.polyfit(x_logt, y_weib, 1)
beta_yx = float(slope_yx)
eta_yx = float(np.exp(-intercept_yx / slope_yx))

lib_rr = rel.weibull_fit(t_complete, method="rank_regression")
print(f"Max |Bénard rank - exact Beta median| = {np.max(np.abs(F_benard - F_exact_beta)):.4e}")
print(f"Bénard X-on-Y (ln t on y) : beta = {beta_xy:.6f}, eta = {eta_xy:.4f} h")
print(f"Library rank_regression   : beta = {lib_rr.beta:.6f}, eta = {lib_rr.eta:.4f} h")
print(f"Bénard Y-on-X (y on ln t) : beta = {beta_yx:.6f}, eta = {eta_yx:.4f} h")

assert np.allclose(F_benard, rel.median_ranks(n_fail), rtol=0.0, atol=1e-15)
assert np.max(np.abs(F_benard - F_exact_beta)) < 3e-3
assert np.isclose(beta_xy, lib_rr.beta, rtol=0.0, atol=1e-12)
assert np.isclose(eta_xy, lib_rr.eta, rtol=0.0, atol=1e-11)'''),
            md(r'''**Engineering Takeaway:** Bénard's simple fraction $(i - 0.3)/(n + 0.4)$ matches exact Beta median ranks within 0.0013 across all $n = 8$ failures, and regressing $\ln t_{(i)}$ on $y_i$ reproduces `reliability.weibull_fit(..., method='rank_regression')` to machine precision with $\hat\beta = 3.281$ and $\hat\eta = 2463.4$ h. Notice that flipping the regression axes to fit $y_i$ on $\ln t_{(i)}$ flattens the estimated slope slightly by $R^2$ to $\hat\beta_{y \mid x} = 3.248$; standard Weibull probability plotting regresses $\ln t_{(i)}$ on $y_i$ because the observed failure clocks carry the physical scatter while the median ranks $F_i$ are fixed by sample size $n$.'''),
        ],
    ],
}

# ========================================================================================
# 14_solutions (14_measurement_uncertainty)
SOLUTIONS_10_18['14_measurement_uncertainty'] = {
    'title': '14 · Propagating Measurement Uncertainty Through Formulas',
    'imports': ['from scipy import stats', 'from engstat import uncertainty'],
    'setup': r'''# Six analytical-balance mass readings (Type A) and vernier-caliper dimensions (Type B)
m_readings = np.array([48.3021, 48.3035, 48.3018, 48.3029, 48.3041, 48.3025])  # g
m_val = float(m_readings.mean())
u_m = float(m_readings.std(ddof=1) / np.sqrt(m_readings.size))
d_val, h_val = 1.9985, 1.9870  # cm
u_d = float(np.hypot(0.001 / np.sqrt(3.0), 0.0010))
u_h = float(np.hypot(0.001 / np.sqrt(3.0), 0.0010))

def cyl_density(m, d, h):
    return 4.0 * m / (np.pi * d**2 * h)''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** In a multiplication and division formula like cylinder density $\rho = 4m / (\pi d^2 h)$ with independent input errors, relative (percentage) uncertainties combine as a sum of squares weighted by the square of each variable's exponent. Mass $m$ has power $+1$, height $h$ has power ${}-1$, and diameter $d$ is squared in the denominator with power ${}-2$, so any 1 % error in diameter changes density by 2 % and carries $(-2)^2 = 4$ times the variance weight:

$$
\left(\frac{u_c(\rho)}{\rho}\right)^2 =
\left(\frac{u(m)}{m}\right)^2
{}+ 4\left(\frac{u(d)}{d}\right)^2
{}+ \left(\frac{u(h)}{h}\right)^2
$$

If input $k$ accounts for fraction $w_k \in [0, 1]$ of the total variance and we upgrade that instrument to cut its uncertainty in half, its variance drops to one-quarter of its old value (removing $0.75 w_k$ of total variance), shrinking combined uncertainty to $\sqrt{1 - 0.75 w_k}$ of the baseline.'''),
            code(r'''# 1. Propagate baseline uncertainties and inspect each input's percentage share of variance
vals_cyl = {"m": m_val, "d": d_val, "h": h_val}
uncs_cyl = {"m": u_m, "d": u_d, "h": u_h}
base_cyl = uncertainty.propagate(cyl_density, vals_cyl, uncs_cyl, dof={"m": 5})
print("GUM variance shares (%):", {k: round(v, 4) for k, v in base_cyl.percent.items()})
print(f"Baseline: rho = {base_cyl.value:.5f} g/cm^3, u_c = {base_cyl.u:.6f} g/cm^3")

# 2. Test cutting each single input uncertainty in half one at a time
halved_budgets = {}
for key in ("d", "h", "m"):
    b_half = uncertainty.propagate(
        cyl_density, vals_cyl, {**uncs_cyl, key: 0.5 * uncs_cyl[key]}, dof={"m": 5}
    )
    halved_budgets[key] = b_half
    red_pct = 100.0 * (1.0 - b_half.u / base_cyl.u)
    print(f"Halve u({key}) -> u_c = {b_half.u:.6f} g/cm^3 ({red_pct:6.2f}% reduction)")

assert np.isclose(sum(base_cyl.percent.values()), 100.0, rtol=0.0, atol=1e-9)
assert base_cyl.percent["d"] > 79.0
assert 1.0 - halved_budgets["d"].u / base_cyl.u > 0.36
assert 1.0 - halved_budgets["m"].u / base_cyl.u < 1e-4'''),
            md(r'''**Engineering Takeaway:** Although the vernier caliper gives the exact same $1.155 \times 10^{-3}$ cm uncertainty on both diameter and height, the $d^2$ term makes diameter responsible for 79.81 % of total density variance, height for 20.18 %, and the analytical balance for just 0.0032 %. Switching to a micrometer on diameter alone (cutting $u(d)$ in half) lowers combined density uncertainty by 36.64 %, from $0.01002$ down to $0.00635$ $\mathrm{g/cm^3}$, whereas halving height uncertainty saves only 7.88 % and upgrading the mass balance alters total uncertainty by 0.001 %. Uncertainty budgets point capital upgrades directly at the bottleneck sensor.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Linear slope propagation (`uncertainty.propagate`) replaces $y = x^2$ by its straight tangent line of slope $2\mu$ at the mean $\mu$, predicting output mean $\mu^2$ and symmetric normal variance $(2\mu)^2\sigma^2$. In reality, squaring a noisy input $X = \mu + \varepsilon$ with $\varepsilon \sim N(0, \sigma^2)$ gives $Y = \mu^2 + 2\mu\varepsilon + \varepsilon^2$: because $\varepsilon^2$ is always positive regardless of the sign of $\varepsilon$, negative swings fold back above zero and stretch out a long right-skewed upper tail.

Taking exact expectations of $Y = X^2$ reveals an upward mean shift $+\sigma^2$ and an extra curvature variance term $+2\sigma^4$ that linear slope propagation misses completely:

$$
\mathbb{E}[Y] = \mu^2 + \sigma^2 \neq \mu^2,
\qquad
\mathrm{Var}(Y) = 4\mu^2\sigma^2 + 2\sigma^4 > (2\mu)^2\sigma^2
$$

At $\mu = \sigma = 0.1$, input noise is as large as the mean itself, so linear propagation misses half the true mean and draws a symmetric bell curve extending into impossible negative values where $y < 0$.'''),
            code(r'''# 1. Compare linear slope propagation vs 200,000-draw Monte Carlo on y = x^2 at x = 0.1 +/- 0.1
mu_x, u_x = 0.1, 0.1
gum_q = uncertainty.propagate(lambda x: x**2, {"x": mu_x}, {"x": u_x})
mc_q = uncertainty.monte_carlo(
    lambda x: x**2, {"x": uncertainty.normal(mu_x, u_x)}, n=200_000, seed=142
)
exact_mean = mu_x**2 + u_x**2
exact_sd = float(np.sqrt(4.0 * mu_x**2 * u_x**2 + 2.0 * u_x**4))
gum_lo, gum_hi = gum_q.value - gum_q.U, gum_q.value + gum_q.U

print(f"GUM linear  : y = {gum_q.value:.5f}, u = {gum_q.u:.5f}, 95% CI [{gum_lo:.5f}, {gum_hi:.5f}]")
print(f"JCGM 101 MC : mean = {mc_q.mean:.5f}, u = {mc_q.u:.5f}, shortest 95% CI [{mc_q.interval[0]:.5f}, {mc_q.interval[1]:.5f}]")
print(f"Exact theory: mean = {exact_mean:.5f}, u = {exact_sd:.5f}")

assert gum_lo < 0.0
assert mc_q.interval[0] >= 0.0
assert abs(mc_q.mean - exact_mean) < 2.5e-4
assert abs(mc_q.u - exact_sd) < 2.5e-4
assert mc_q.interval[1] > 1.4 * gum_hi

# 2. Plot cylinder instrument-upgrade leverage (Panel a) and skewed y = x^2 propagation (Panel b)
fig, (ax1, ax2) = plotting.figure(1, 2)
cases = ["Baseline", "Halve u(m)", "Halve u(h)", "Halve u(d)"]
uc_vals = [
    base_cyl.u,
    halved_budgets["m"].u,
    halved_budgets["h"].u,
    halved_budgets["d"].u,
]
bar_c = [
    plotting.COLORS["cobalt"],
    plotting.COLORS["sky"],
    plotting.COLORS["cerulean"],
    plotting.COLORS["crimson"],
]
xp = np.arange(len(cases))
ax1.bar(xp, 1e3 * np.asarray(uc_vals), width=0.58, color=bar_c)
ax1.set_xticks(xp, cases, rotation=15)
ax1.set_xlabel("Instrument upgrade scenario (-)")
ax1.set_ylabel(r"Combined uncertainty $u_c(\rho)$ ($\mathrm{mg/cm^3}$)")
ax1.set_ylim(0.0, 11.8)
plotting.panel_label(ax1, "(a)", "Cylinder density upgrade leverage")

ax2.hist(mc_q.samples, bins=160, range=(0.0, 0.12), density=True,
         color=plotting.COLORS["sky"], edgecolor="none", label="JCGM 101 MC")
yg = np.linspace(-0.04, 0.12, 320)
ax2.plot(yg, stats.norm.pdf(yg, gum_q.value, gum_q.u), color=plotting.COLORS["crimson"],
         label="GUM normal approx")
ax2.axvline(mc_q.interval[1], color=plotting.COLORS["cobalt"], ls="--", lw=1.2, label="MC 95% upper")
ax2.axvline(gum_lo, color=plotting.COLORS["crimson"], ls=":", lw=1.2, label="GUM 95% lower (< 0)")
ax2.set_xlabel(r"Output quantity $y = x^2$ (-)")
ax2.set_ylabel("Probability density (-)")
ax2.set_xlim(-0.04, 0.11)
ax2.set_ylim(0.0, 55.0)
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", r"Nonlinear propagation $y = x^2$")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` summarizes the Exercise 1 cylinder-density upgrade leverage: halving diameter uncertainty cuts combined $u_c(\rho)$ nearly in half, whereas halving height uncertainty trims it modestly and halving balance uncertainty leaves the bar virtually unchanged from baseline. Panel `(b)` compares the JCGM 101 Monte Carlo density of $y = x^2$ at $x = 0.10 \pm 0.10$ (sky histogram, piled against $y \ge 0$ with a long right tail reaching the dashed cobalt 95 % upper bound) against the symmetric GUM bell curve (solid crimson), whose dotted lower 95 % bound spills unphysically below zero.

**Engineering Takeaway:** At $x = 0.10 \pm 0.10$, linear slope propagation reports $0.010 \pm 0.039$ with a 95 % interval of $[-0.029, +0.049]$ — assigning substantial probability to negative values of a squared number while understating the true Monte Carlo 95 % upper bound of 0.070 by nearly 30 %. Whenever second-order curvature $\frac{1}{2}\lvert f^{\prime\prime}(x)\rvert u^2(x)$ approaches the linear slope term $\lvert f^{\prime}(x)\rvert u(x)$ — such as orifice-plate flowmeters near zero differential pressure — use Monte Carlo propagation so output bounds respect physical limits and capture the skewed tail.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Monte Carlo uncertainty propagation bypasses partial derivatives by drawing $M = 200000$ random input sets $(m^{(r)}, d^{(r)}, h^{(r)})$ directly from each input's distribution (a scaled Student $t$ distribution with $\nu = 5$ degrees of freedom for the 6 balance readings, and normal distributions for diameter and height) and evaluating $\rho^{(r)} = 4m^{(r)} / (\pi [d^{(r)}]^2 h^{(r)})$ on every draw.

Sorting the $M$ simulated densities from smallest to largest, $y_{(1)} \le \dots \le y_{(M)}$, means that any contiguous block of $q = \lfloor pM + 0.5\rfloor$ sorted points contains fraction $p = 0.95$ of the simulated outcomes. Sliding a window of width $q$ across all starting indices $j = 1, \dots, M - q$ and picking the index $j^\star$ with the smallest width $y_{(j + q)} - y_{(j)}$ gives the shortest 95 % coverage interval:

$$
j^\star = \arg\min_{1 \le j \le M - q} \bigl(y_{(j + q)} - y_{(j)}\bigr),
\qquad
I_{\mathrm{short}} = \bigl[y_{(j^\star)},\; y_{(j^\star + q)}\bigr]
$$'''),
            code(r'''# 1. Draw M = 200,000 simulated inputs (Student-t with dof=5 for mass, normal for d and h)
M = 200_000
seed_mc = 23
rng = np.random.default_rng(seed_mc)
m_draws = m_val + u_m * rng.standard_t(5, M)
d_draws = rng.normal(d_val, u_d, M)
h_draws = rng.normal(h_val, u_h, M)

# 2. Evaluate cylinder density, sort outputs, and slide a window of q = floor(0.95*M + 0.5) points
rho_samples = cyl_density(m_draws, d_draws, h_draws)
rho_sorted = np.sort(rho_samples)
q_span = int(np.floor(0.95 * M + 0.5))
j_best = int(np.argmin(rho_sorted[q_span:] - rho_sorted[: M - q_span]))
lo_hand, hi_hand = float(rho_sorted[j_best]), float(rho_sorted[j_best + q_span])
mean_hand = float(rho_samples.mean())
u_hand = float(rho_samples.std(ddof=1))

# 3. Compare bit-for-bit against uncertainty.monte_carlo(..., interval="shortest")
lib_mc = uncertainty.monte_carlo(
    cyl_density,
    {
        "m": uncertainty.student_t(m_val, u_m, dof=5),
        "d": uncertainty.normal(d_val, u_d),
        "h": uncertainty.normal(h_val, u_h),
    },
    n=M,
    conf=0.95,
    seed=seed_mc,
    interval="shortest",
)
print(f"By hand (M = {M:,}) : mean = {mean_hand:.6f}, u = {u_hand:.6f}, "
      f"shortest 95% [{lo_hand:.5f}, {hi_hand:.5f}] g/cm^3")
print(f"Library (M = {M:,}) : mean = {lib_mc.mean:.6f}, u = {lib_mc.u:.6f}, "
      f"shortest 95% [{lib_mc.interval[0]:.5f}, {lib_mc.interval[1]:.5f}] g/cm^3")

assert M == 200_000
assert np.isclose(mean_hand, lib_mc.mean, rtol=0.0, atol=1e-14)
assert np.isclose(u_hand, lib_mc.u, rtol=0.0, atol=1e-14)
assert np.allclose((lo_hand, hi_hand), lib_mc.interval, rtol=0.0, atol=1e-14)'''),
            md(r'''**Engineering Takeaway:** Using the same seed and $\nu = 5$ Student $t$ distribution for the six balance readings, our sliding-window NumPy loop reproduces `uncertainty.monte_carlo` to $10^{-14}$ $\mathrm{g/cm^3}$ across all 200 000 draws. Because the cylinder dimensions are known to better than 0.1 % relative uncertainty around $7.7495$ $\mathrm{g/cm^3}$, the density formula is nearly flat over that tiny window, so the Monte Carlo shortest 95 % interval $[7.7300, 7.7695]$ $\mathrm{g/cm^3}$ matches the linear propagation interval $7.7496 \pm 0.0196$ $\mathrm{g/cm^3}$ to four decimal places.'''),
        ],
    ],
}

# ========================================================================================
# 15_solutions (15_messy_data_to_decision)
SOLUTIONS_10_18['15_messy_data_to_decision'] = {
    'title': '15 · Putting It Together: From Messy Lab Sheet to Engineering Decision',
    'imports': ['import pandas as pd', 'from scipy import stats', 'from engstat import datasets, describe', 'from engstat import hypothesis as ht'],
    'setup': r'''# Load the raw incoming tensile-test sheet for S355 structural steel (355 MPa minimum yield)
raw_df = pd.read_csv(datasets.path("tensile_tests_messy.csv"), comment="#")
SPEC_MIN_MPA = 355.0
KSI_TO_MPA = 6.894757''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Qualifying a structural steel supplier at 99 %/95 % requires 95 % statistical confidence at $\gamma = 0.95$ that at least 99 % of all bars from that mill (corresponding to $p = 0.99$ coverage) exceed the 355 MPa yield-strength floor. For a bell-shaped strength distribution, the exact one-sided lower tolerance bound steps downward from the sample average $\bar{x}$ by $k_1$ sample standard deviations $s$, where the safety factor $k_1(n, p, \gamma)$ comes from the noncentral Student $t$ quantile $t_{\gamma}^{\prime}$ divided by $\sqrt{n}$:

$$
L_{p, \gamma}(x_1, \dots, x_n) = \bar{x} - k_1(n, p, \gamma)\,s,
\qquad
k_1(n, p, \gamma) = \frac{1}{\sqrt{n}}\,t^{\prime}_{\gamma}\!\bigl(n - 1,\; z_p\sqrt{n}\bigr)
$$

Row `TS-008` in Supplier A's data reads 3901.0 MPa — roughly ten times real steel strength. Quarantine-dropping `TS-008` leaves $n = 29$ specimens with $k_1 = 3.0803$, whereas guessing a slipped decimal point and dividing by 10 inserts 390.1 MPa at $n = 30$ with $k_1 = 3.0639$. Comparing both bounds reveals how much a single unverified spreadsheet edit shifts the safety margin above 355.0 MPa.'''),
            code(r'''# 1. Deduplicate, normalize supplier labels, convert ksi to MPa, and drop missing values
base_df = raw_df.drop_duplicates().copy()
base_df["supplier"] = base_df["supplier"].str.strip().str.upper().str.replace("SUPPLIER ", "", regex=False)
is_ksi = base_df["unit"] == "ksi"
base_df.loc[is_ksi, "yield_strength"] *= KSI_TO_MPA
base_df.loc[is_ksi, "unit"] = "MPa"
base_df = base_df.dropna(subset=["yield_strength"]).copy()

# 2. Flag gross transcription typos (> 5 scaled MAD units from each supplier's median)
med_s = base_df.groupby("supplier")["yield_strength"].transform("median")
mad_s = base_df.groupby("supplier")["yield_strength"].transform(
    lambda s: 1.4826 * np.median(np.abs(s - np.median(s)))
)
is_outlier = ((base_df["yield_strength"] - med_s) / mad_s).abs() > 5.0

# 3. Compare Supplier A's 99%/95% lower tolerance bound when dropping TS-008 vs dividing by 10
a_excl = base_df.loc[(~is_outlier) & (base_df["supplier"] == "A"), "yield_strength"].to_numpy()
corr_df = base_df.copy()
corr_df.loc[is_outlier, "yield_strength"] /= 10.0
a_corr = corr_df.loc[corr_df["supplier"] == "A", "yield_strength"].to_numpy()

lo_excl, _ = describe.tolerance_interval(a_excl, 0.99, 0.95, kind="lower")
lo_corr, _ = describe.tolerance_interval(a_corr, 0.99, 0.95, kind="lower")

for tag, arr, lo_val in (("Exclude TS-008", a_excl, lo_excl), ("Divide by 10 ", a_corr, lo_corr)):
    k1 = describe.tolerance_factor(arr.size, 0.99, 0.95, sides=1)
    print(f"{tag} : n = {arr.size}, mean = {arr.mean():.2f} MPa, s = {arr.std(ddof=1):.2f} MPa, "
          f"k1 = {k1:.4f}, L_99/95 = {lo_val:.2f} MPa (margin {lo_val - SPEC_MIN_MPA:+.2f} MPa)")

assert a_excl.size == 29
assert a_corr.size == 30
assert 0.5 < (lo_excl - SPEC_MIN_MPA) < 1.0
assert 0.0 < (lo_corr - lo_excl) < 0.6'''),
            md(r'''**Engineering Takeaway:** Dividing `TS-008` by 10 inserts 390.1 MPa (about one standard deviation above Supplier A's average) and lifts the 99 %/95 % lower tolerance bound by $+0.44$ MPa, from 355.71 to 356.15 MPa. Even though Supplier A passes the 355.0 MPa specification under both choices, the entire passing cushion of $+0.71$ MPa is nearly the same size as the $+0.44$ MPa swing from guessing a single digit — and if the signed mill sheet actually read 360.1 MPa rather than 390.1 MPa, guessing would have reversed a failing verdict. Under ISO/IEC 17025 traceability rules, `TS-008` must be excluded with a logged discrepancy until the mill reissues the original test certificate.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** We first check whether Supplier C's $n = 29$ cleaned readings look bell-shaped in the bulk using `hypothesis.normality` (Shapiro–Wilk and Anderson–Darling tests), and compute the normal-theory 99 %/95 % lower bound. To see what we can prove *without* assuming any bell curve at all, we also check the weakest tested bar $X_{(1)} = \min(X_1, \dots, X_n)$.

For any continuous strength distribution, $X_{(1)}$ fails to sit below 99 % of the mill's output only if all $n$ random specimens happened to land inside the top $p = 0.99$ fraction of production — an event of probability $p^n$. Subtracting $p^n$ from 1 gives the exact distribution-free confidence $\gamma_{\mathrm{np}}(n, p)$, and solving $1 - p^n \ge \gamma$ for $n$ gives the minimum sample size $n_{\min}$ required to certify 99 %/95 % from the sample minimum alone:

$$
\gamma_{\mathrm{np}}(n, p) = \mathbb{P}\bigl(1 - F(X_{(1)}) \ge p\bigr) = 1 - p^n,
\qquad
n_{\min}(p, \gamma) = \left\lceil \frac{\ln(1 - \gamma)}{\ln p} \right\rceil
$$'''),
            code(r'''# 1. Run Shapiro-Wilk and Anderson-Darling normality checks on Supplier C (n = 29)
clean_no_typo = base_df.loc[~is_outlier].copy()
c_vals = clean_no_typo.loc[clean_no_typo["supplier"] == "C", "yield_strength"].to_numpy()
norm_tests = ht.normality(c_vals)
for r_test in norm_tests.values():
    print(r_test.conclusion())

# 2. Compare normal-theory 99%/95% lower bound against distribution-free minimum X_(1)
lo_norm_c, _ = describe.tolerance_interval(c_vals, 0.99, 0.95, kind="lower")
c_min = float(c_vals.min())
conf_np_at_99 = float(1.0 - 0.99 ** c_vals.size)
cov_np_at_95conf = float(0.05 ** (1.0 / c_vals.size))
n_min_np = int(np.ceil(np.log(0.05) / np.log(0.99)))

print(f"Supplier C (n = {c_vals.size}): parametric normal 99%/95% lower bound = {lo_norm_c:.2f} MPa")
print(f"Nonparametric minimum X_(1) = {c_min:.2f} MPa -> covers 99% at only {conf_np_at_99:.1%} confidence "
      f"(or covers {cov_np_at_95conf:.2%} at 95% confidence)")
print(f"Minimum n for nonparametric 99%/95% lower bound X_(1): n = {n_min_np}")

assert all(not r_test.significant(0.05) for r_test in norm_tests.values())
assert lo_norm_c < SPEC_MIN_MPA
assert c_min < SPEC_MIN_MPA
assert n_min_np == 299

# 3. Plot Supplier C normal probability plot and compare bounds across Suppliers A, B, and C
fig, (ax1, ax2) = plotting.figure(1, 2)
(osm, osr), (slope_qq, int_qq, _) = stats.probplot(c_vals)
ax1.plot(osm, osr, "o", color=plotting.COLORS["cobalt"], ms=4.5, label="Supplier C data")
ax1.plot(osm, slope_qq * osm + int_qq, "-", color=plotting.COLORS["crimson"], label="Normal fit")
ax1.axhline(SPEC_MIN_MPA, color=plotting.COLORS["ink"], ls="--", lw=1.1, label="S355 min (355 MPa)")
ax1.set_xlabel("Standard normal quantile z (-)")
ax1.set_ylabel("Yield strength (MPa)")
ax1.legend(loc="upper left")
plotting.panel_label(ax1, "(a)", "Supplier C normal probability plot")

suppliers = ["A", "B", "C"]
grp_arrays = [clean_no_typo.loc[clean_no_typo["supplier"] == s, "yield_strength"].to_numpy() for s in suppliers]
means_g = [float(a.mean()) for a in grp_arrays]
lows_g = [describe.tolerance_interval(a, 0.99, 0.95, kind="lower")[0] for a in grp_arrays]
mins_g = [float(a.min()) for a in grp_arrays]
xpos = np.arange(len(suppliers))
ax2.plot(xpos, means_g, "o", color=plotting.COLORS["cobalt"], ms=6, label="Sample mean")
ax2.plot(xpos, mins_g, "^", color=plotting.COLORS["cerulean"], ms=6, label=r"Order statistic $X_{(1)}$")
ax2.plot(xpos, lows_g, "s", color=plotting.COLORS["crimson"], ms=6, label="Normal 99%/95% lower")
for xi, lo_i, mu_i in zip(xpos, lows_g, means_g):
    ax2.plot([xi, xi], [lo_i, mu_i], "-", color=plotting.COLORS["muted"], lw=1.1, zorder=1)
ax2.axhline(SPEC_MIN_MPA, color=plotting.COLORS["ink"], ls="--", lw=1.2, label="355 MPa spec")
ax2.set_xticks(xpos, [f"Supplier {s}" for s in suppliers])
ax2.set_xlim(-0.45, 2.55)
ax2.set_ylim(336.0, 426.0)
ax2.set_xlabel("Steel supplier (-)")
ax2.set_ylabel("Yield strength (MPa)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Parametric vs order-statistic bounds")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` plots Supplier C's cleaned yield strengths (cobalt circles) along the straight crimson normal reference line, showing one specimen already dipping below the dashed 355 MPa S355 floor. Panel `(b)` compares each supplier's sample mean (cobalt circles), minimum tested bar $X_{(1)}$ (cerulean triangles), and normal 99 %/95 % lower tolerance bound (crimson squares) against the dashed 355 MPa specification, confirming that Suppliers A and B clear 355 MPa while Supplier C falls below on both bounds.

**Engineering Takeaway:** Supplier C's readings look comfortably bell-shaped (with Shapiro–Wilk $p = 0.672$ and Anderson–Darling $p = 0.673$ showing no departure), giving a normal-theory 99 %/95 % lower tolerance bound of 340.87 MPa — 14.1 MPa below the 355 MPa S355 floor. Even without any bell-curve assumption, Supplier C's weakest tested bar at $X_{(1)} = 346.30$ MPa already failed below 355 MPa, and with only $n = 29$ pulls $X_{(1)}$ covers 90.19 % of production at 95 % confidence (certifying 99 %/95 % from $X_{(1)}$ alone requires $n = 299$ destructive tests). Supplier C clearly fails S355 qualification.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** A reliable incoming-material cleaning function copies the raw table first (so the original CSV data are never overwritten) and records an explicit audit-log line across five sequential stages: (1) drop exact duplicate rows, (2) trim whitespace and standardize supplier labels to `"A"`, `"B"`, `"C"`, (3) convert any `ksi` rows to `MPa` using 1 ksi = 6.894757 MPa, (4) remove rows with missing yield strength, and (5) screen each supplier group for gross decimal-point typos using a robust $z$ score.

In the outlier screening ratio below, the numerator measures how far reading $x_i$ sits from its supplier's median $\tilde x_{g(i)}$, while the denominator multiplies that supplier's median absolute deviation $\mathrm{MAD}\mathstrut_{g(i)}$ by 1.4826 so it matches one standard deviation on clean normal data without being inflated by the typo itself:

$$
z_{\mathrm{MAD}, i} = \frac{x_i - \tilde{x}_{g(i)}}{1.4826\,\mathrm{MAD}_{g(i)}},
\qquad
|z_{\mathrm{MAD}, i}| > 5
$$'''),
            code(r'''# Wrap the 5-stage certificate-cleaning workflow into a single pure, audited function
def clean_certificates(
    raw_table: pd.DataFrame, *, fix_typo: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    df = raw_table.copy()
    audit_log: list[str] = []

    # Stage 1: remove exact duplicate rows
    n0 = len(df)
    df = df.drop_duplicates().copy()
    audit_log.append(f"removed {n0 - len(df)} duplicated rows")

    # Stage 2: standardize supplier text labels (" a ", "Supplier B", etc. -> "A", "B", "C")
    df["supplier"] = (
        df["supplier"].str.strip().str.upper().str.replace("SUPPLIER ", "", regex=False)
    )
    labels = sorted(df["supplier"].unique().tolist())
    audit_log.append(f"normalized supplier labels to {labels}")

    # Stage 3: convert imperial ksi entries to MPa
    ksi_mask = df["unit"] == "ksi"
    df.loc[ksi_mask, "yield_strength"] = df.loc[ksi_mask, "yield_strength"] * KSI_TO_MPA
    df.loc[ksi_mask, "unit"] = "MPa"
    audit_log.append(f"converted {int(ksi_mask.sum())} results from ksi to MPa")

    # Stage 4: drop blank / NaN yield-strength rows
    n1 = len(df)
    df = df.dropna(subset=["yield_strength"]).copy()
    audit_log.append(f"removed {n1 - len(df)} rows with missing yield_strength")

    # Stage 5: group-wise scaled-MAD outlier check (> 5 robust standard deviations)
    med = df.groupby("supplier")["yield_strength"].transform("median")
    mad = df.groupby("supplier")["yield_strength"].transform(
        lambda s: 1.4826 * np.median(np.abs(s - np.median(s)))
    )
    bad_mask = ((df["yield_strength"] - med) / mad).abs() > 5.0
    flagged_ids = ", ".join(df.loc[bad_mask, "specimen_id"].tolist())
    if fix_typo:
        df.loc[bad_mask, "yield_strength"] = df.loc[bad_mask, "yield_strength"] / 10.0
        audit_log.append(f"divided {int(bad_mask.sum())} decimal-shifted row(s) ({flagged_ids}) by 10")
    else:
        df = df.loc[~bad_mask].copy()
        audit_log.append(f"excluded {int(bad_mask.sum())} decimal-shifted row(s) ({flagged_ids})")
    return df, audit_log

clean_df, audit_log = clean_certificates(raw_df)
print("Audit log:")
for idx, entry in enumerate(audit_log, 1):
    print(f"  {idx}. {entry}")
summary_tbl = clean_df.groupby("supplier")["yield_strength"].agg(["count", "mean", "std"])
print("\nCleaned supplier summary (MPa):")
print(summary_tbl.round(3))

assert len(raw_df) == 92
assert len(clean_df) == 87
assert len(audit_log) == 5
assert summary_tbl["count"].to_dict() == {"A": 29, "B": 29, "C": 29}
assert np.allclose(summary_tbl["mean"].to_numpy(), [381.744828, 392.279310, 370.727019], rtol=0.0, atol=1e-5)
assert np.allclose(summary_tbl["std"].to_numpy(), [8.451736, 6.860830, 9.693626], rtol=0.0, atol=1e-5)'''),
            md(r'''**Engineering Takeaway:** Packaging the five cleaning stages inside `clean_certificates(raw_df)` leaves all 92 raw incoming rows untouched, generates a complete five-step audit log, and reproduces the exact cleaned counts $n_A = n_B = n_C = 29$, averages (381.74, 392.28, and 370.73 MPa), and standard deviations (8.45, 6.86, and 9.69 MPa) identically across automated incoming-material reviews.'''),
        ],
    ],
}

# ========================================================================================
# 16_solutions (16_acceptance_sampling)
SOLUTIONS_10_18['16_acceptance_sampling'] = {
    'title': '16 · Lot Acceptance Sampling Plans',
    'imports': ['from scipy import optimize, stats', 'from engstat import sampling'],
    'setup': '',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Under a single-sample pass/fail plan $(n = 132, c = 3)$, an inspector pulls $n = 132$ distinct items without replacement from a finite box of $N$ items containing $D = \lfloor pN + 0.5\rfloor$ defectives and accepts the box if $k \le c$ defectives appear. Because drawing without replacement changes the remaining pool after every pick, the exact finite-lot acceptance chance $P_{a,\mathrm{hyp}}$ counts combinations via the hypergeometric formula: choosing $k$ bad items out of $D$ and $n - k$ good items out of $N - D$, divided by all $\binom{N}{n}$ possible samples. When the lot $N$ is huge compared with $n$, the odds barely shift during sampling, approaching the binomial formula $P_{a,\mathrm{bin}}$:

$$
P_{a,\mathrm{hyp}}(p; N) = \sum_{k=0}^{c}\frac{\binom{D}{k}\binom{N-D}{n-k}}{\binom{N}{n}},
\qquad
P_{a,\mathrm{bin}}(p) = \sum_{k=0}^{c} \binom{n}{k} p^k (1 - p)^{n - k}
$$

Sampling without replacement shrinks sample-count variance by $(N - n) / (N - 1)$, bending the acceptance curve noticeably steeper whenever the sampled fraction $n / N$ exceeds 10 %.'''),
            code(r'''# Compare finite-lot hypergeometric acceptance (N = 200 and N = 5000) against the binomial limit
n_plan, c_plan = 132, 3
oc_table = {}
for p_val in (0.01, 0.02, 0.03, 0.05):
    pa_200 = sampling.oc_attributes(n_plan, c_plan, p_val, lot_size=200)
    pa_5000 = sampling.oc_attributes(n_plan, c_plan, p_val, lot_size=5000)
    pa_bin = sampling.oc_attributes(n_plan, c_plan, p_val)
    oc_table[p_val] = (pa_200, pa_5000, pa_bin)
    print(f"p = {p_val:4.1%} | N = 200: Pa = {pa_200:.4f} | N = 5000: Pa = {pa_5000:.4f} | "
          f"Binomial: Pa = {pa_bin:.4f}")

assert max(abs(v[1] - v[2]) for v in oc_table.values()) < 4e-3
assert oc_table[0.01][0] > oc_table[0.01][2] + 0.03
assert oc_table[0.05][0] < oc_table[0.05][2] - 0.07'''),
            md(r'''**Engineering Takeaway:** On 5000-bolt shipments where $n / N = 2.64$ %, the quick binomial formula matches the exact hypergeometric probability within 0.003. On a small 200-bolt lot where 132 bolts represent two-thirds of the box at $n / N = 66$ %, sampling without replacement sharpens discrimination dramatically: at 1 % incoming defects the 200-bolt box holds only $D = 2 \le c = 3$ bad bolts in total, raising acceptance from 0.956 to 1.000, while at 5 % defects the chance of accepting a bad lot drops fivefold from 0.099 to 0.019. Whenever a sample inspects more than 10 % of a finite lot, use the exact hypergeometric curve.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Under rectifying inspection of shipments containing $N$ bolts, lots that pass the sample check with probability $P_a(p)$ require inspecting only the $n$ sampled bolts, whereas rejected lots with probability $1 - P_a(p)$ go to a sorting table where all remaining $N - n$ bolts are 100 % inspected and any bad bolts are replaced. Average Total Inspection $\mathrm{ATI}$ averages those two workloads to count how many bolts technicians inspect per incoming delivery:

$$
\mathrm{ATI}(p) = n\,P_a(p) + N\bigl[1 - P_a(p)\bigr]
= n + \bigl[1 - P_a(p)\bigr]\,(N - n)
$$'''),
            code(r'''# Compare lot rejection rate and Average Total Inspection (ATI) at p = 1.0% vs p = 0.3%
plan_5000 = sampling.SamplingPlan(132, 3, lot_size=5000)
pa_10, ati_10 = plan_5000.pa(0.010), plan_5000.ati(0.010)
pa_03, ati_03 = plan_5000.pa(0.003), plan_5000.ati(0.003)
rej_10, rej_03 = 1.0 - pa_10, 1.0 - pa_03

print(f"p = 1.0% defective : lot rejection rate = {rej_10:6.2%}, ATI = {ati_10:6.1f} bolts/lot")
print(f"p = 0.3% defective : lot rejection rate = {rej_03:6.2%}, ATI = {ati_03:6.1f} bolts/lot")
print(f"Inspection savings : {ati_10 - ati_03:.1f} bolts/lot ({100.0 * (1.0 - ati_03 / ati_10):.1f}% lower ATI)")

assert rej_03 < 0.02 * rej_10
assert ati_10 - ati_03 > 195.0
assert ati_03 < 135.5'''),
            md(r'''**Engineering Takeaway:** When a supplier ships right at a contractual 1.0 % Acceptable Quality Limit (AQL), 4.20 % of 5000-bolt deliveries still fail the sample check and trigger 100 % sorting, pushing average inspection labor from 132 bolts up to 336.3 bolts per lot (2.55 times the sample size). Helping the supplier improve process quality to 0.3 % defective cuts rejected lots more than eightyfold to 0.05 % and drops $\mathrm{ATI}$ to 134.5 bolts per lot, saving 201.8 manual inspections on every shipment.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** When every defective bolt found in the $n$ sampled items and in 100 %-sorted rejected lots is swapped for a good bolt, defective bolts can reach downstream assembly *only* inside the uninspected $N - n$ remainder of lots that passed the sample check. Multiplying incoming defect fraction $p$ by acceptance probability $P_a(p)$ and by the uninspected lot fraction $(N - n) / N$ gives Average Outgoing Quality $\mathrm{AOQ}(p)$, whose peak across all possible incoming defect rates $p$ is the Average Outgoing Quality Limit $\mathrm{AOQL}$:

$$
\mathrm{AOQ}(p) = p\,P_a(p)\,\frac{N - n}{N},
\qquad
\mathrm{AOQL} = \max_{0 \le p \le 1} \mathrm{AOQ}(p)
$$'''),
            code(r'''# 1. Maximize binomial AOQ(p) directly and verify against SamplingPlan.aoql()
N_lot, n_s, c_s = 5000, 132, 3
aoq_binom = lambda q: float(q * stats.binom.cdf(c_s, n_s, q) * (N_lot - n_s) / N_lot)
opt_res = optimize.minimize_scalar(
    lambda q: -aoq_binom(q), bounds=(0.0, 0.10), method="bounded", options={"xatol": 1e-13}
)
aoql_hand, p_star_hand = float(-opt_res.fun), float(opt_res.x)

lib_bin_aoql, lib_bin_p = sampling.SamplingPlan(n_s, c_s).aoql(lot_size=N_lot)
lib_hyp_aoql, lib_hyp_p = sampling.SamplingPlan(n_s, c_s, lot_size=N_lot).aoql()

print(f"By hand (binomial)                    : AOQL = {aoql_hand:.6%} at p* = {p_star_hand:.4%}")
print(f"SamplingPlan(132, 3).aoql(5000)       : AOQL = {lib_bin_aoql:.6%} at p* = {lib_bin_p:.4%}")
print(f"SamplingPlan(132, 3, lot_size=5000)   : AOQL = {lib_hyp_aoql:.6%} at p* = {lib_hyp_p:.4%}")

assert abs(aoql_hand - lib_bin_aoql) < 1e-14
assert abs(p_star_hand - lib_bin_p) < 1e-9
assert abs(aoql_hand - lib_hyp_aoql) < 1e-5

# 2. Plot finite-lot vs binomial OC curves (Panel a) and the rectifying AOQ hump (Panel b)
fig, (ax1, ax2) = plotting.figure(1, 2)
p_grid = np.linspace(0.0, 0.08, 240)
p_200 = np.arange(0, 17) / 200.0
ax1.plot(100.0 * p_200, sampling.oc_attributes(n_s, c_s, p_200, lot_size=200), "o-",
         color=plotting.COLORS["plum"], ms=3.5, label="Hypergeometric (N = 200)")
ax1.plot(100.0 * p_grid, sampling.oc_attributes(n_s, c_s, p_grid, lot_size=5000),
         color=plotting.COLORS["cobalt"], label="Hypergeometric (N = 5000)")
ax1.plot(100.0 * p_grid, sampling.oc_attributes(n_s, c_s, p_grid), "--",
         color=plotting.COLORS["crimson"], label="Binomial limit")
ax1.set_xlabel(r"Incoming lot fraction defective $p$ (%)")
ax1.set_ylabel(r"Acceptance probability $P_a(p)$ (-)")
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "OC curves (n = 132, c = 3)")

aoq_curve = 100.0 * p_grid * stats.binom.cdf(c_s, n_s, p_grid) * (N_lot - n_s) / N_lot
ax2.plot(100.0 * p_grid, aoq_curve, color=plotting.COLORS["cobalt"], label="AOQ(p)")
ax2.axhline(100.0 * aoql_hand, color=plotting.COLORS["crimson"], ls="--", lw=1.2,
            label=f"AOQL = {100.0 * aoql_hand:.2f}%")
ax2.plot(100.0 * p_star_hand, 100.0 * aoql_hand, "o", color=plotting.COLORS["carmine"], ms=5.5)
ax2.set_xlabel(r"Incoming lot fraction defective $p$ (%)")
ax2.set_ylabel("Average outgoing quality AOQ (%)")
ax2.set_ylim(0.0, 1.58)
ax2.legend(loc="center right")
plotting.panel_label(ax2, "(b)", "Rectifying AOQ ceiling (N = 5000)")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` compares Operating Characteristic curves for $(n = 132, c = 3)$: the small-lot $N = 200$ hypergeometric curve (plum circles) drops noticeably steeper than the large-lot $N = 5000$ curve (solid cobalt), which lies virtually on top of the dashed crimson binomial limit. Panel `(b)` traces the rectifying Average Outgoing Quality curve $\mathrm{AOQ}(p)$ for $N = 5000$ bolts, rising with incoming defects at small $p$, peaking at the carmine dot along the dashed $\mathrm{AOQL} = 1.43$ % ceiling near $p^\star = 2.22$ %, and falling back toward zero as heavy lot rejections trigger 100 % screening.

**Engineering Takeaway:** Maximizing the binomial $\mathrm{AOQ}(p)$ curve matches `SamplingPlan(132, 3).aoql(5000)` to $10^{-15}$ with worst-case peak $\mathrm{AOQL} = 1.4330$ % at $p^\star = 2.2197$ % incoming defects, and agrees with the exact discrete 5000-bolt hypergeometric peak (1.4337 % at $D / N = 110 / 5000 = 2.20$ % defects) within $7 \times 10^{-6}$. Provided rejected lots truly receive 100 % error-free sorting, long-run outgoing quality reaching the assembly line is capped at 1.43 % defective even during an unexpected supplier quality upset.'''),
        ],
    ],
}

# ========================================================================================
# 17_solutions (17_non_normal_capability)
SOLUTIONS_10_18['17_non_normal_capability'] = {
    'title': '17 · Process Capability When Data Are Skewed',
    'imports': ['from scipy import optimize, stats', 'from engstat import spc'],
    'setup': r'''# Right-skewed lognormal surface-roughness process (median 0.6 um, USL = 1.6 um, n = 150 shafts)
true_dist = stats.lognorm(0.35, scale=0.6)
usl = 1.6  # um
true_ppm = float(1e6 * true_dist.sf(usl))
ra = true_dist.rvs(150, random_state=np.random.default_rng(17))
true_ppu = float((usl - 0.6) / (0.6 * np.exp(3.0 * 0.35) - 0.6))''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Surface roughness $R_a$ has a hard zero floor and a stretched upper tail from tool wear, so standard bell-curve capability $(\mathrm{USL} - \bar{x}) / (3s)$ understates upper-tail defects. Instead, ISO 22514-2 (Clements' percentile method) replaces the mean with the median $x_{0.50}$ and replaces $3s$ with the actual upper-tail distance from the median out to the 99.865 % quantile $x_{0.99865}$ (matching the 0.99865 cumulative probability below $+3\sigma$ on a normal curve), while expected $\mathrm{ppm}$ multiplies the fitted tail probability above $\mathrm{USL}$ by $10^6$:

$$
P_{pu} = \frac{\mathrm{USL} - x_{0.50}}{x_{0.99865} - x_{0.50}},
\qquad
\mathrm{ppm} = 10^6\,\bigl[1 - F(\mathrm{USL})\bigr]
$$

For a lognormal distribution where $\ln X \sim N(\ln m, s^2)$, the upper quantile $x_{0.99865} = m\exp(3s)$ triples and exponentiates any random bounce in the sample log-spread $\hat{s}$, creating wide variation across small $n = 30$ samples.'''),
            code(r'''# Draw 300 independent 30-shaft samples from the skewed process and measure tail-estimate scatter
rng = np.random.default_rng(171)
ppu_30 = np.empty(300, dtype=float)
ppm_30 = np.empty(300, dtype=float)
for idx in range(300):
    sample_30 = true_dist.rvs(30, random_state=rng)
    c_res = spc.capability_nonnormal(sample_30, usl=usl, dist="lognorm")
    ppu_30[idx] = c_res.ppu
    ppm_30[idx] = c_res.ppm_expected

ppu_q25, ppu_med, ppu_q75 = np.percentile(ppu_30, [25.0, 50.0, 75.0])
ppu_lo95, ppu_hi95 = np.percentile(ppu_30, [2.5, 97.5])
ppm_q25, ppm_med, ppm_q75 = np.percentile(ppm_30, [25.0, 50.0, 75.0])
ppm_lo95, ppm_hi95 = np.percentile(ppm_30, [2.5, 97.5])

print(f"True process (lognormal) : Ppu = {true_ppu:.3f}, tail = {true_ppm:.0f} ppm")
print(f"n = 30 Ppu  (300 trials) : median = {ppu_med:.3f}, IQR = {ppu_q75 - ppu_q25:.3f} "
      f"[{ppu_q25:.2f}, {ppu_q75:.2f}], 95% range [{ppu_lo95:.2f}, {ppu_hi95:.2f}]")
print(f"n = 30 ppm  (300 trials) : median = {ppm_med:.0f}, IQR = {ppm_q75 - ppm_q25:.0f} "
      f"[{ppm_q25:.0f}, {ppm_q75:.0f}], 95% range [{ppm_lo95:.0f}, {ppm_hi95:.0f}] ppm")

assert ppu_lo95 < true_ppu < ppu_hi95
assert (ppu_hi95 - ppu_lo95) > 0.50
assert ppm_hi95 / max(ppm_lo95, 1.0) > 25.0'''),
            md(r'''**Engineering Takeaway:** Even when fitting the exact true distribution family (`lognorm`, true $P_{pu} = 0.897$ and 2536 ppm above the $\mathrm{USL} = 1.6$ $\mu\mathrm{m}$ limit), 30-part trials bounce across a 95 % range from $\hat P_{pu} = 0.59$ to 1.45, while predicted nonconforming parts swing more than twohundredfold from 67 ppm to 14 941 ppm. Small 30-piece trials on skewed characteristics cannot support precise ppm claims without bootstrap confidence intervals and sample sizes well above $n = 100$.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Two-parameter lognormal and Weibull curves can both trace the main hump of a 150-part right-skewed histogram closely, yet predict completely different defect rates beyond $\mathrm{USL}$ because their upper tails die off at very different mathematical speeds. Taking the negative logarithm of upper-tail exceedance probability $S(x) = 1 - F(x)$ compares how fast each tail drops off at large $x$:

$$
-\ln S_{\mathrm{LN}}(x) \sim \frac{(\ln x - \mu)^2}{2\sigma^2},
\qquad
-\ln S_{\mathrm{W}}(x) = \left(\frac{x}{\eta}\right)^\beta
$$

As $x$ increases, $(\ln x)^2$ grows much more slowly than a power law $x^\beta$ with $\hat\beta > 2.5$, so the Weibull fit pinches off its 99.865 % upper quantile and predicted $\mathrm{ppm}$ far faster than the lognormal fit.'''),
            code(r'''# 1. Fit both lognormal and Weibull curves to the same n = 150 roughness sample
cap_ln = spc.capability_nonnormal(ra, usl=usl, dist="lognorm")
cap_wb = spc.capability_nonnormal(ra, usl=usl, dist="weibull_min")
fd_ln = stats.lognorm(*cap_ln.params)
fd_wb = stats.weibull_min(*cap_wb.params)
q99865_ln = float(fd_ln.isf(stats.norm.cdf(-3.0)))
q99865_wb = float(fd_wb.isf(stats.norm.cdf(-3.0)))

print(f"Lognormal fit (n = 150) : Ppu = {cap_ln.ppu:.3f}, x_99.865 = {q99865_ln:.3f} um, "
      f"expected = {cap_ln.ppm_expected:6.0f} ppm")
print(f"Weibull fit   (n = 150) : Ppu = {cap_wb.ppu:.3f}, x_99.865 = {q99865_wb:.3f} um, "
      f"expected = {cap_wb.ppm_expected:6.0f} ppm")
print(f"True lognormal process  : Ppu = {true_ppu:.3f}, x_99.865 = {true_dist.isf(stats.norm.cdf(-3.0)):.3f} um, "
      f"true     = {true_ppm:6.0f} ppm")

assert cap_ln.ppu < 1.0
assert cap_wb.ppu > 1.15
assert cap_ln.ppm_expected > 18.0 * cap_wb.ppm_expected

# 2. Contrast bulk histogram agreement (Panel a) against log-scale upper-tail divergence (Panel b)
fig, (ax1, ax2) = plotting.figure(1, 2)
xg = np.linspace(0.15, 2.05, 300)
ax1.hist(ra, bins=22, density=True, color=plotting.COLORS["sky"], edgecolor=plotting.COLORS["cobalt"],
         alpha=0.75, label="Observed (n = 150)")
ax1.plot(xg, fd_ln.pdf(xg), color=plotting.COLORS["cobalt"], label="Lognormal")
ax1.plot(xg, fd_wb.pdf(xg), "--", color=plotting.COLORS["crimson"], label="Weibull")
ax1.axvline(usl, color=plotting.COLORS["ink"], ls=":", lw=1.2, label=r"USL ($1.6\ \mu\mathrm{m}$)")
ax1.set_xlabel(r"Surface roughness $R_a$ ($\mu\mathrm{m}$)")
ax1.set_ylabel(r"Probability density ($\mu\mathrm{m}^{-1}$)")
ax1.set_xlim(0.10, 2.95)
ax1.legend(loc="upper right")
plotting.panel_label(ax1, "(a)", "Bulk density agreement")

xt = np.linspace(0.55, 2.00, 250)
ra_s = np.sort(ra)
emp_sf = 1e6 * (1.0 - np.arange(1, ra_s.size + 1) / (ra_s.size + 1.0))
mask_t = ra_s >= 0.55
ax2.semilogy(ra_s[mask_t], emp_sf[mask_t], "o", color=plotting.COLORS["cerulean"], ms=3.5, label="Empirical tail")
ax2.semilogy(xt, 1e6 * true_dist.sf(xt), ":", color=plotting.COLORS["ink"], lw=1.3, label="True lognormal")
ax2.semilogy(xt, 1e6 * fd_ln.sf(xt), color=plotting.COLORS["cobalt"], label="Lognormal fit")
ax2.semilogy(xt, 1e6 * fd_wb.sf(xt), "--", color=plotting.COLORS["crimson"], label="Weibull fit")
ax2.axvline(usl, color=plotting.COLORS["ink"], ls="--", lw=1.1)
ax2.set_xlabel(r"Surface roughness threshold $R_a$ ($\mu\mathrm{m}$)")
ax2.set_ylabel("Exceedance rate (ppm)")
ax2.set_ylim(10.0, 7e5)
ax2.legend(loc="lower left")
plotting.panel_label(ax2, "(b)", "Upper-tail divergence above USL")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` overlays the 150-shaft roughness histogram with fitted lognormal (solid cobalt) and Weibull (dashed crimson) density curves to the left of the dotted $\mathrm{USL} = 1.6$ $\mu\mathrm{m}$ limit, where both curves appear deceptively similar over the main body. Panel `(b)` switches to a logarithmic exceedance-rate axis in ppm: past $1.3$ $\mu\mathrm{m}$, the dashed crimson Weibull tail dives an order of magnitude below the empirical cerulean points and dotted true lognormal curve across the dashed $\mathrm{USL}$ line.

**Engineering Takeaway:** On the exact same 150 turned-shaft readings, the lognormal fit rightly flags an incapable machining operation at $\hat P_{pu} = 0.842$ with 3500 expected ppm (close to the true 2536 ppm), whereas the Weibull fit's pinched upper tail reports $\hat P_{pu} = 1.188$ and just 171 ppm — a twentyfold underestimate that flips the engineering verdict. Looking only at a bulk histogram is hazardous when both models fit the main bars similarly; always pair skewed capability numbers with logarithmic tail or probability plots past $1.3$ $\mu\mathrm{m}$.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Rather than choosing a skewed distribution curve, the Box–Cox power transformation $y^{(\lambda)} = (x^\lambda - 1) / \lambda$ (which smoothly becomes $\ln x$ as $\lambda \to 0$ in the limit) stretches or compresses positive measurements $x_i > 0$ until they follow a symmetric normal bell curve.

To compare different exponents $\lambda$ fairly on the original measurement scale, the Box–Cox profile log-likelihood $\ell_{\mathrm{BC}}(\lambda)$ combines two pieces: the first term rewards exponents that make the transformed spread around $\bar{y}^{(\lambda)}$ tightly bell-shaped, while the second term $(\lambda - 1)\sum \ln x_i$ accounts for how much the power transform stretched or compressed the $x$ axis:

$$
\ell_{\mathrm{BC}}(\lambda) = -\frac{n}{2}\ln\!\left[
\frac{1}{n}\sum_{i=1}^{n}\bigl(y_i^{(\lambda)} - \bar{y}^{(\lambda)}\bigr)^2
\right] + (\lambda - 1)\sum_{i=1}^{n}\ln x_i
$$

Once we find the optimal exponent $\hat\lambda$, we transform both the data and the upper specification limit $\mathrm{USL}$ through the exact same $\hat\lambda$ map and evaluate standard normal capability $\hat P_{pu,\mathrm{BC}} = (\mathrm{USL}^{(\hat\lambda)} - \bar{y}^{(\hat\lambda)}) / (3 s_y)$.'''),
            code(r'''# 1. Maximize the Box-Cox log-likelihood to find the best normalizing exponent lambda
opt_bc = optimize.minimize_scalar(
    lambda lmb: -stats.boxcox_llf(lmb, ra), bracket=(-2.0, 2.0), tol=1e-14
)
lam_hand = float(opt_bc.x)

# 2. Cancellation-safe Box-Cox map using expm1(lambda * ln x) / lambda near lambda = 0
def bc_map(val, lmb: float):
    arr = np.asarray(val, dtype=float)
    if abs(lmb) < 1e-12:
        return np.log(arr)
    return np.expm1(lmb * np.log(arr)) / lmb

# 3. Transform both data and USL, then evaluate normal capability on the transformed scale
y_trans = bc_map(ra, lam_hand)
usl_trans = float(bc_map(usl, lam_hand))
llf_explicit = float(
    -0.5 * ra.size * np.log(np.mean((y_trans - y_trans.mean()) ** 2))
    + (lam_hand - 1.0) * np.sum(np.log(ra))
)
mu_t, sd_t = float(y_trans.mean()), float(y_trans.std(ddof=1))
ppu_hand = (usl_trans - mu_t) / (3.0 * sd_t)
ppm_hand = float(1e6 * stats.norm.sf(usl_trans, mu_t, sd_t))

lib_bc = spc.capability_nonnormal(ra, usl=usl, method="boxcox")
print(f"By hand : lambda = {lam_hand:.8f}, Ppu = {ppu_hand:.8f}, expected = {ppm_hand:.2f} ppm")
print(f"Library : lambda = {lib_bc.boxcox_lambda:.8f}, Ppu = {lib_bc.ppu:.8f}, expected = {lib_bc.ppm_expected:.2f} ppm")

assert np.isclose(llf_explicit, float(stats.boxcox_llf(lam_hand, ra)), rtol=1e-13, atol=1e-12)
assert abs(lam_hand - lib_bc.boxcox_lambda) < 1e-8
assert abs(ppu_hand - lib_bc.ppu) < 1e-8
assert abs(ppm_hand - lib_bc.ppm_expected) < 1e-4'''),
            md(r'''**Engineering Takeaway:** Maximizing $\ell_{\mathrm{BC}}(\lambda)$ selects $\hat\lambda = -0.0551$ — right next to the exact $\lambda = 0$ log transform of a lognormal distribution — and matches `spc.capability_nonnormal(..., method='boxcox')` to eight digits at $\hat P_{pu} = 0.875$ and 4314 expected ppm. Evaluating $(x^\lambda - 1) / \lambda$ via `np.expm1(lmb * np.log(x)) / lmb` avoids rounding loss when $\lambda$ sits near zero, and passing $\mathrm{USL}$ through the exact same $\hat\lambda$ map keeps the transformed specification distance consistent.'''),
        ],
    ],
}

# ========================================================================================
# 18_solutions (18_attribute_agreement)
SOLUTIONS_10_18['18_attribute_agreement'] = {
    'title': '18 · Pass/Fail Inspector Agreement',
    'imports': ['from scipy import stats', 'from engstat import describe, msa'],
    'setup': r'''# 30 reference welds (14 clear good, 8 clear bad, 8 borderline) graded twice by 3 inspectors
rng = np.random.default_rng(18)
quality = np.r_[rng.uniform(2, 4, 14), rng.uniform(-4, -2, 8), rng.uniform(-0.8, 0.8, 8)]
standard = np.where(quality > 0, "pass", "fail")
threshold = np.array([0.0, 0.0, -0.6])
consistency = np.array([0.3, 0.6, 0.3])
ratings = np.empty((30, 3, 2), dtype=object)
for j in range(3):
    for t in range(2):
        ratings[:, j, t] = np.where(
            quality + rng.normal(0, consistency[j], 30) > threshold[j], "pass", "fail"
        )
res = msa.attribute_agreement(ratings, standard, appraisers=["A", "B", "C"])''',
    'answers': [
        [
            md(r'''**Step-by-Step Plan:** Raw agreement $p_o$ simply counts the fraction of parts on which Inspector A and Inspector B give the same verdict. When 95 % of parts are good and both inspectors pass roughly 95 % of parts, they would agree on $0.95^2 + 0.05^2 = 0.905$ (or 90.5 %) of parts purely by blind chance even if their calls were completely independent.

Cohen's kappa $\kappa$ removes that accidental baseline $p_e = p_{A,\mathrm{pass}}p_{B,\mathrm{pass}} + p_{A,\mathrm{fail}}p_{B,\mathrm{fail}}$. In the ratio below, the numerator $p_o - p_e$ measures how much *extra* agreement the inspectors achieved above blind luck, and the denominator $1 - p_e$ measures the maximum extra agreement above chance that was possible. When both inspectors have equal overall pass rate $\pi$, the formula simplifies to $\kappa_{\mathrm{sym}}$:

$$
\kappa = \frac{p_o - p_e}{1 - p_e},
\qquad
\kappa_{\mathrm{sym}}(p_o, \pi) = 1 - \frac{1 - p_o}{2\pi(1 - \pi)}
$$

At $\pi = 0.95$, the denominator $2\pi(1 - \pi) = 0.095$ is five times smaller than in a balanced $\pi = 0.50$ test deck where $2\pi(1 - \pi) = 0.50$, so even a small 5 % disagreement rate pulls $\kappa$ well below acceptable thresholds.'''),
            code(r'''# Simulate 100 production parts (95 good, 5 bad) graded by two inspectors who miss 60% of bad parts
rng_kp = np.random.default_rng(43)
n_study = 100
true_batch = np.array(["pass"] * 95 + ["fail"] * 5)
insp_a = np.where(
    true_batch == "pass",
    np.where(rng_kp.random(n_study) < 0.975, "pass", "fail"),
    np.where(rng_kp.random(n_study) < 0.40, "fail", "pass"),
)
insp_b = np.where(
    true_batch == "pass",
    np.where(rng_kp.random(n_study) < 0.975, "pass", "fail"),
    np.where(rng_kp.random(n_study) < 0.40, "fail", "pass"),
)

# Compute raw agreement p_o, expected chance agreement p_e, and chance-corrected Cohen's kappa
po_sim = float(np.mean(insp_a == insp_b))
pa_p, pb_p = float(np.mean(insp_a == "pass")), float(np.mean(insp_b == "pass"))
pe_sim = pa_p * pb_p + (1.0 - pa_p) * (1.0 - pb_p)
kappa_sim = msa.cohen_kappa(insp_a, insp_b)
both_pass = int(np.sum((insp_a == "pass") & (insp_b == "pass")))
both_fail = int(np.sum((insp_a == "fail") & (insp_b == "fail")))

print(f"100-part batch (95 conforming, 5 nonconforming): both pass = {both_pass}, both fail = {both_fail}")
print(f"Marginal pass rates: Inspector A = {pa_p:.1%}, Inspector B = {pb_p:.1%}")
print(f"Observed raw agreement p_o = {po_sim:.1%}, chance agreement p_e = {pe_sim:.2%}")
print(f"Cohen's kappa = {kappa_sim:.4f} (hand {(po_sim - pe_sim) / (1.0 - pe_sim):.4f})")

assert n_study == 100
assert po_sim >= 0.94
assert kappa_sim < 0.40
assert np.isclose(kappa_sim, (po_sim - pe_sim) / (1.0 - pe_sim), rtol=0.0, atol=1e-14)'''),
            md(r'''**Engineering Takeaway:** Even though the two inspectors agree on 95.0 % of the 100 parts (94 shared passes and 1 shared reject), their overall pass rates of 97 % and 96 % already guarantee $p_e = 0.9324$, or 93.24 % agreement by pure luck, leaving Cohen's $\kappa = 0.260$ — far below AIAG's 0.75 minimum. Pulling random parts straight off a 95 %-good production line hides poor defect-catching skill behind high raw agreement; attribute gauge studies should always assemble a dedicated 50 %/50 % test deck seeded with known defects and borderline parts.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** When an inspector classifies $k_n = \mathrm{round}(0.90 n)$ out of $n$ reference parts accurately, normal bell-curve error bars become skewed near 90 % to 100 % accuracy. Instead, the exact two-sided $1 - \alpha$ Clopper–Pearson interval inverts cumulative binomial tail probabilities via Beta distribution quantiles $B(q; a, b)$ (`describe.proportion_ci(..., method="clopper-pearson")`):

$$
L_{\mathrm{CP}}(k_n, n) = B\!\left(\frac{\alpha}{2};\; k_n,\; n - k_n + 1\right),
\qquad
U_{\mathrm{CP}}(k_n, n) = B\!\left(1 - \frac{\alpha}{2};\; k_n + 1,\; n - k_n\right)
$$

We scan $n$ upward at $\alpha = 0.05$ to find the smallest test-kit size $n$ where the full 95 % interval width $W(n) = U_{\mathrm{CP}}(k_n, n) - L_{\mathrm{CP}}(k_n, n)$ drops to 0.20 (within $\pm 10$ percentage points) or narrower.'''),
            code(r'''# 1. Scan sample sizes n = 15..80 at 90% observed accuracy and compute exact Clopper-Pearson widths
ns_scan = np.arange(15, 81, dtype=int)
widths_cp = np.empty(ns_scan.size, dtype=float)
widths_wilson = np.empty(ns_scan.size, dtype=float)
for idx, n_val in enumerate(ns_scan):
    k_val = int(round(0.90 * int(n_val)))
    lo_cp, hi_cp = describe.proportion_ci(k_val, int(n_val), conf=0.95, method="clopper-pearson")
    lo_w, hi_w = describe.proportion_ci(k_val, int(n_val), conf=0.95, method="wilson")
    widths_cp[idx] = hi_cp - lo_cp
    widths_wilson[idx] = hi_w - lo_w

# 2. Locate first crossing <= 0.20, permanent crossing, and smallest exact 9/10 multiple
first_idx = int(np.flatnonzero(widths_cp <= 0.20)[0])
n_min_cp = int(ns_scan[first_idx])
k_min_cp = int(round(0.90 * n_min_cp))
lo_42, hi_42 = describe.proportion_ci(k_min_cp, n_min_cp, conf=0.95, method="clopper-pearson")

n_perm = int(ns_scan[int(np.flatnonzero(widths_cp > 0.20)[-1]) + 1])
n_exact10 = next(
    n_v for n_v in range(10, 101, 10)
    if (lambda ci: ci[1] - ci[0])(describe.proportion_ci(int(0.9 * n_v), n_v, method="clopper-pearson")) <= 0.20
)
lo_50, hi_50 = describe.proportion_ci(45, 50, conf=0.95, method="clopper-pearson")

print(f"Minimum integer n (k = round(0.9n)) : n = {n_min_cp} ({k_min_cp}/{n_min_cp} = {k_min_cp/n_min_cp:.2%}), "
      f"95% CP [{lo_42:.4f}, {hi_42:.4f}], width = {hi_42 - lo_42:.4f}")
print(f"All n >= {n_perm} stay <= 0.20 (discrete sawtooth bump at n = 45 gives width {widths_cp[ns_scan == 45][0]:.4f})")
print(f"Smallest exact 90% ratio (k = 0.9n) : n = {n_exact10} (45/50 = 90.00%), "
      f"95% CP [{lo_50:.4f}, {hi_50:.4f}], width = {hi_50 - lo_50:.4f}")

assert n_min_cp == 42
assert widths_cp[ns_scan == 41][0] > 0.20
assert (hi_42 - lo_42) <= 0.20
assert n_perm == 46
assert n_exact10 == 50

# 3. Plot the kappa prevalence paradox (Panel a) and Clopper-Pearson CI width vs n (Panel b)
fig, (ax1, ax2) = plotting.figure(1, 2)
pi_grid = np.linspace(0.50, 0.985, 200)
for po_lvl, col, sty in (
    (0.98, plotting.COLORS["cobalt"], "-"),
    (0.95, plotting.COLORS["crimson"], "--"),
    (0.90, plotting.COLORS["plum"], "-."),
):
    kap_curve = 1.0 - (1.0 - po_lvl) / (2.0 * pi_grid * (1.0 - pi_grid))
    ax1.plot(100.0 * pi_grid, kap_curve, sty, color=col, label=rf"$p_o$ = {po_lvl:.0%}")
ax1.axhline(0.75, color=plotting.COLORS["muted"], ls=":", lw=1.0, label="AIAG 0.75 min")
ax1.plot(100.0 * 0.5 * (pa_p + pb_p), kappa_sim, "o", color=plotting.COLORS["carmine"], ms=5.5)
ax1.set_xlabel(r"Marginal pass prevalence $\pi$ (%)")
ax1.set_ylabel(r"Cohen's $\kappa$ (-)")
ax1.set_ylim(-0.2, 1.02)
ax1.legend(loc="lower left")
plotting.panel_label(ax1, "(a)", "The kappa prevalence paradox")

ax2.plot(ns_scan, widths_cp, color=plotting.COLORS["cobalt"], label="Clopper-Pearson (exact)")
ax2.plot(ns_scan, widths_wilson, "--", color=plotting.COLORS["cerulean"], label="Wilson score")
ax2.axhline(0.20, color=plotting.COLORS["crimson"], ls=":", lw=1.2, label="Target width 0.20")
ax2.plot(n_min_cp, hi_42 - lo_42, "o", color=plotting.COLORS["carmine"], ms=5.5, label=rf"$n_{{\min}} = {n_min_cp}$")
ax2.set_xlabel(r"Inspected sample size $n$ (parts)")
ax2.set_ylabel("95% confidence interval width (-)")
ax2.legend(loc="upper right")
plotting.panel_label(ax2, "(b)", "Exact binomial CI width at 90% accuracy")
plt.show()'''),
            md(r'''**How to Read the Figure:** Panel `(a)` illustrates the Exercise 1 prevalence paradox: even at high raw agreement (with $p_o = 90$ % to 98 %), Cohen's $\kappa$ plunges below the dotted AIAG $0.75$ threshold toward zero (carmine dot at $\pi = 95$ % pass rate) whenever defects become rare and chance agreement dominates. Panel `(b)` tracks the two-sided 95 % binomial confidence-interval width at 90 % observed inspector accuracy across kit sizes $n$, showing exact Clopper–Pearson width (solid cobalt, slightly wider and jagged compared with dashed cerulean Wilson bounds) crossing below the dotted $0.20$ target at the carmine $n_{\min} = 42$ marker and staying below $0.20$ for all $n \ge 46$.

**Engineering Takeaway:** On a 30-weld test kit, 27/30 (90.0 %) accuracy leaves a wide 95 % Clopper–Pearson interval from 73.5 % to 97.9 % (width 0.244). Enlarging the kit first brings the width under 0.20 at $n = 42$ parts (38/42 = 90.48 %, width 0.1997), experiences one small integer-rounding bump to 0.2035 at $n = 45$ (40/45 = 88.89 %), and stays permanently $\le 0.20$ for all $n \ge 46$, reaching width 0.1849 at 45/50 (90.00 %). That binomial precision requirement directly explains AIAG MSA's standard recommendation of $n = 50$ reference parts when qualifying visual inspectors and go/no-go gauges.'''),
        ],
        [
            md(r'''**Step-by-Step Plan:** Reshaping the $30 \times 3 \times 2$ inspection table across all 3 inspectors and 2 repeat trials gives $m = 6$ pass/fail verdicts on each of the $N = 30$ welds. Counting how many times weld $i$ was called `"pass"` (count $n_{i,1}$ in column 1) versus `"fail"` (count $n_{i,2}$ in column 2) produces a $30 \times 2$ count matrix whose rows sum to $m = 6$.

Fleiss' multi-rater kappa generalizes Cohen's formula to $m$ verdicts per part in three steps: first, $P_i$ divides the number of agreeing pairs of verdicts on weld $i$ by all $m(m - 1)$ ordered pairs (and $\bar{P}$ averages $P_i$ over all $N$ welds); second, $P_e$ computes the baseline chance that two random verdicts agree from the overall pooled pass and fail proportions squared; third, $\kappa$ divides the extra agreement $\bar{P} - P_e$ above chance by the maximum possible extra agreement $1 - P_e$:

$$
P_i = \frac{1}{m(m - 1)}\sum_{j=1}^{2} n_{ij}(n_{ij} - 1),\qquad
P_e = \sum_{j=1}^{2}\left(\frac{1}{Nm}\sum_{i=1}^{N} n_{ij}\right)^2,\qquad
\kappa = \frac{\bar{P} - P_e}{1 - P_e}
$$'''),
            code(r'''# 1. Flatten the 30x3x2 ratings array into 6 verdicts per weld and build the 30x2 count matrix
flat_verdicts = ratings.reshape(30, -1).astype(str)
counts_30x2 = np.column_stack([
    np.sum(flat_verdicts == "pass", axis=1),
    np.sum(flat_verdicts == "fail", axis=1),
])

# 2. Compute per-weld pairwise agreement P_i, pooled chance baseline P_e, and Fleiss' kappa
m_raters = float(counts_30x2.sum(axis=1)[0])
p_cat = counts_30x2.sum(axis=0) / float(counts_30x2.sum())
P_weld = np.sum(counts_30x2 * (counts_30x2 - 1.0), axis=1) / (m_raters * (m_raters - 1.0))
P_bar = float(P_weld.mean())
P_e = float(np.sum(p_cat**2))
kappa_fleiss_hand = (P_bar - P_e) / (1.0 - P_e)
kappa_fleiss_lib = msa.fleiss_kappa(counts_30x2)

print(f"Count matrix shape: {counts_30x2.shape}, trials per weld m = {int(m_raters)}")
print(f"Pooled proportions (pass, fail) = ({p_cat[0]:.4f}, {p_cat[1]:.4f}), P_e = {P_e:.6f}")
print(f"Mean pairwise weld agreement P_bar = {P_bar:.6f}")
print(f"Fleiss' kappa by hand   : {kappa_fleiss_hand:.8f}")
print(f"msa.fleiss_kappa(counts): {kappa_fleiss_lib:.8f}")
print(f"res.between[5]          : {res.between[5]:.8f}")

assert counts_30x2.shape == (30, 2)
assert np.all(counts_30x2.sum(axis=1) == 6)
assert np.isclose(kappa_fleiss_hand, kappa_fleiss_lib, rtol=0.0, atol=1e-15)
assert np.isclose(kappa_fleiss_hand, res.between[5], rtol=0.0, atol=1e-15)'''),
            md(r'''**Engineering Takeaway:** Computing directly from the $30 \times 2$ pass/fail count matrix gives $\bar{P} = 0.9067$ observed pair agreement against $P_e = 0.5299$ chance baseline, yielding $\kappa = 0.8015$ and matching both `msa.fleiss_kappa` and `attribute_agreement(...).between[5]` to $10^{-15}$. Even though $\kappa = 0.801$ lands inside AIAG's 0.75 to 0.90 conditionally acceptable band, every non-unanimous weld where $P_i < 1$ sits in the borderline quality zone where Inspector C's lenient threshold passes defective welds — showing why team-wide $\kappa$ should always be paired with each inspector's false-accept rate against the master reference standard.'''),
        ],
    ],
}
