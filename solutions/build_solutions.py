"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("course", HERE.parent / "notebooks" / "build_notebooks.py")
course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course)
md, code = course.md, course.code
SOLUTIONS: dict[str, dict] = {}


def solutions(name, setup="", imports=()):
    """Register the solutions of one course notebook: a function returning one list of cells per exercise."""
    def deco(fn):
        SOLUTIONS[name] = {"setup": setup, "imports": list(imports), "answers": fn()}
        return fn
    return deco


def exercises(name) -> list[str]:
    cells = course.apply_extras(name, list(course.NOTEBOOKS[name]))
    text = [c.source for c in cells if c.cell_type == "markdown" and "## Exercises" in c.source][0]
    items = re.split(r"\n(?=\d+\. )", text.split("## Exercises")[1].strip())
    return [re.sub(r"^\d+\.\s*", "", it).strip() for it in items]


def notebook_cells(name) -> list:
    title = re.sub(r"^#\s*", "", course.NOTEBOOKS[name][0].source.splitlines()[0])
    entry = SOLUTIONS[name]
    ex = exercises(name)
    if len(ex) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex)} exercises but {len(entry['answers'])} solutions")
    cells = [md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""), course.setup_cell(entry["imports"])] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return cells


def write_all(only=()):
    import nbclient

    for name in SOLUTIONS:
        if only and not name.startswith(tuple(only)):
            continue
        nb = new_notebook(cells=notebook_cells(name),
                          metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                    "language_info": {"name": "python"}})
        nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name[:2]}_solutions.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.name)




# =====================================================================================================
@solutions("00_python_numpy_pandas", imports=["import pandas as pd", "from engstat import datasets, describe"],
           setup=r"""data = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)
df = pd.DataFrame({"probe": data[:, 0].astype(int), "resistivity": data[:, 1]})""")
def _():
    return [
        [code(r"""g = df.groupby("probe")["resistivity"]
table = pd.DataFrame({"median": g.median(), "IQR": g.quantile(0.75) - g.quantile(0.25),
                      "mean": g.mean(), "SD": g.std()})
print(table.round(4))"""),
         md(r"""
The medians agree with the means about the extremes (probes 1 and 2 read highest, probe 4 lowest) but
shuffle the middle. The IQRs vary six-fold between probes (0.03 to 0.16) while the standard deviations
vary less than two-fold: with only five values, a quartile depends on just one or two observations and is
very unstable. Robust statistics pay off with larger samples and occasional wild readings - not with
five values per group.
""")],
        [code(r"""def standard_error(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(x.size)
print(df.groupby("probe")["resistivity"].agg(["mean", standard_error]).round(4))"""),
         md(r"""
`agg` accepts any function that turns a group's values into one number. Each probe mean is uncertain by
about 0.04-0.06 ohm·cm, comparable to the differences between the probe means - a first hint (confirmed
in notebook 09) that those differences may be just noise.
""")],
        [code(r"""def my_summary(x):
    x = np.asarray(x, float)
    q1, q3 = np.percentile(x, [25, 75])
    return {"n": x.size, "mean": x.mean(), "std": x.std(ddof=1), "se": x.std(ddof=1)/np.sqrt(x.size),
            "median": np.median(x), "iqr": q3 - q1}

mine = my_summary(df.resistivity)
lib = describe.summary(df.resistivity)
for k, v in mine.items():
    print(f"{k:<7} mine {v:12.6f}   library {getattr(lib, k):12.6f}")"""),
         md(r"""
All six statistics agree. (Quartiles can be defined in several ways; NumPy's default linear interpolation
is what the library uses, so the IQRs agree too - another package may differ slightly for small samples.)
""")],
    ]


# =====================================================================================================
@solutions("01_describing_data", imports=["from scipy import stats", "from engstat import describe",
                                          "from engstat import hypothesis as ht"])
def _():
    return [
        [code(r"""rng = np.random.default_rng(1)
x = rng.normal(100, 5, 20)
x_bad = np.r_[x, 10*np.median(x)]
mad = lambda v: 1.4826*np.median(np.abs(v - np.median(v)))
for label, v in (("clean", x), ("with one wild value", x_bad)):
    print(f"{label:<20}: mean {v.mean():7.2f}, SD {v.std(ddof=1):7.2f} | median {np.median(v):7.2f}, MAD {mad(v):5.2f}")"""),
         md(r"""
One wild value out of 21 moves the mean by more than 40 units and inflates the standard deviation more
than sixty-fold; the median and MAD hardly move. Robust statistics have a high *breakdown point*: the median is
unaffected until half of the data are bad. That is why data should be screened - and why robust statistics
are the right tools for screening.
""")],
        [code(r"""rng = np.random.default_rng(2)
base = rng.normal(100, 5, 20)
for label, v in (("one outlier (+25 = 5 SD)", np.r_[base, 125]), ("two outliers (both +25)", np.r_[base, 125, 125])):
    r = ht.grubbs(v)
    print(f"{label:<24}: G = {r.statistic:.3f}  ->  {r.conclusion()}")"""),
         md(r"""
A single outlier five standard deviations from the mean is detected easily. Add a **second** identical one
and the test no longer rejects: together they inflate the standard deviation and pull the mean towards
themselves, so neither looks extreme relative to the statistics they have distorted. The outliers *mask*
each other - and two bad values are more likely to be missed than one. Remedies: robust screening (e.g. distance
from the median in MADs, as in notebook 15), tests designed for several outliers, and - always - plots.
""")],
        [code(r"""def trimmed_mean(x, proportion=0.1):
    v = np.sort(np.asarray(x, float))
    k = int(proportion * v.size)               # values cut from EACH end
    return v[k:v.size - k].mean()

x = np.r_[np.random.default_rng(3).normal(50, 2, 18), 80, 95]
print(f"mine {trimmed_mean(x):.6f}   scipy {stats.trim_mean(x, 0.1):.6f}   plain mean {x.mean():.6f}")"""),
         md(r"""
Both drop 10 % of the values at each end (rounding the count down) and average the rest. The trimmed mean
is a compromise between the mean (efficient for normal data) and the median (robust): here it ignores the
two large values that pull the plain mean upwards.
""")],
    ]


# =====================================================================================================
@solutions("02_distributions", imports=["from scipy import stats", "from engstat import distributions"])
def _():
    return [
        [code(r"""rng = np.random.default_rng(4)
for n in (1, 2, 5, 30, 100):
    means = rng.exponential(1.0, (100_000, n)).mean(axis=1)
    print(f"n = {n:>3}: skewness of the means {stats.skew(means):.3f}   (theory 2/sqrt(n) = {2/np.sqrt(n):.3f})")"""),
         md(r"""
The skewness of the mean falls like $2/\sqrt n$: averaging makes distributions more symmetric, which is the
central limit theorem at work. But it is slow for skewed data - with $n$ = 30 the skewness is still about
0.37, clearly visible in tail probabilities. "$n \ge 30$ is enough" is a rule of thumb that fails for
strongly skewed quantities such as times to failure or particle sizes.
""")],
        [code(r"""for n in (20, 200):
    x = stats.weibull_min.rvs(2.0, scale=10.0, size=n, random_state=np.random.default_rng(5))
    fits = distributions.fit_best(x, candidates=("norm", "lognorm", "weibull_min"))
    print(f"n = {n}:"); print(distributions.comparison_table(fits)); print()"""),
         md(r"""
Compare the AIC values: differences of less than about 2 mean the data cannot distinguish the models. With
20 values the ranking is unreliable - several distributions fit about equally well - while with 200 values
the true (Weibull) model separates more clearly from the others. Small samples cannot identify the shape of
a distribution, especially in the tails, which is exactly where engineering decisions are made.
""")],
        [code(r"""x = stats.norm.rvs(20, 3, size=40, random_state=np.random.default_rng(6))
mu, sd_mle = x.mean(), x.std(ddof=0)                  # maximum likelihood uses the n-divisor
loglik = np.sum(stats.norm.logpdf(x, mu, sd_mle))
aic = 2*2 - 2*loglik
lib = [f for f in distributions.fit_best(x, candidates=("norm",))][0]
print(f"by hand: log L = {loglik:.6f}, AIC = {aic:.6f}")
print(f"library: log L = {lib.loglik:.6f}, AIC = {lib.aic:.6f}")"""),
         md(r"""
AIC $= 2k - 2\ln L$ rewards fit (large likelihood) and penalises parameters ($k$ = 2 for the normal
distribution). Note that the maximum-likelihood standard deviation divides by $n$, not $n - 1$.
""")],
    ]


# =====================================================================================================
@solutions("03_confidence_and_tolerance_intervals", imports=["from scipy import stats", "from engstat import describe"])
def _():
    return [
        [code(r"""rng = np.random.default_rng(7)
for dist, sample, true_mean in (("normal", lambda: rng.normal(1, 1, 8), 1.0),
                                ("exponential", lambda: rng.exponential(1.0, 8), 1.0)):
    hits = 0
    for _ in range(20000):
        lo, hi = describe.mean_ci(sample())
        hits += lo <= true_mean <= hi
    print(f"{dist:<12}: coverage of the nominal 95 % t interval = {hits/20000:.1%}")"""),
         md(r"""
For normal data the t interval delivers its promised 95 %. For small samples from a strongly skewed
distribution the coverage falls noticeably short: the interval is symmetric, but the sampling distribution
of the mean is not. Larger samples, a transformation (e.g. logarithms) or the bootstrap (notebook 04) help.
""")],
        [code(r"""ns = np.array([5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 100, 150, 200])   # each factor needs a numerical integration
k = [describe.tolerance_factor(n, 0.99, 0.95) for n in ns]
plt.plot(ns, k, "o-", label="two-sided 99 %/95 % tolerance factor")
plt.axhline(stats.norm.ppf(0.995), color="k", ls="--", label=f"z(0.995) = {stats.norm.ppf(0.995):.3f}")
plt.xlabel("sample size n"); plt.ylabel("k"); plt.legend(); plt.show()
for n in (5, 10, 30, 100, 200):
    print(f"n = {n:>3}: k = {describe.tolerance_factor(n, 0.99, 0.95):.3f}")"""),
         md(r"""
The factor falls steeply at first and then slowly approaches $z_{0.995} = 2.576$: the value for a perfectly
known normal distribution, where 99 % of values lie within $\mu \pm 2.576\sigma$. It can never go below that,
because with estimated $\mu$ and $\sigma$ we must allow extra room for their uncertainty. With 5 samples
the interval is more than twice as wide as the limit - a strong argument for more than a handful of tests.
""")],
        [code(r"""for n in (10, 30, 100):
    k_hand = stats.nct.ppf(0.95, n - 1, stats.norm.ppf(0.99)*np.sqrt(n)) / np.sqrt(n)
    print(f"n = {n:>3}: by hand {k_hand:.6f}, library {describe.tolerance_factor(n, 0.99, 0.95, sides=1):.6f}")"""),
         md(r"""
The one-sided factor is exact. If $L = \mu - z_{0.99}\sigma$ is the population's 1st percentile, the
quantity $\sqrt n(\bar x - L)/s$ follows a noncentral $t$ distribution with $n - 1$ degrees of freedom and
noncentrality $z_{0.99}\sqrt n$; requiring $\bar x - ks \le L$ with 95 % confidence makes $k$ its 95 %
quantile divided by $\sqrt n$. (The two-sided factor has no such closed form and is computed by numerical
integration - which is why it is slower.)
""")],
    ]


# =====================================================================================================
@solutions("04_bootstrap", imports=["from scipy import stats", "from engstat import describe"])
def _():
    return [
        [code(r"""rng = np.random.default_rng(8)
for n in (15, 60, 240):
    widths = [np.ptp(describe.bootstrap_ci(rng.lognormal(3, 0.5, n), np.median, n_resamples=2000, seed=i))
              for i in range(40)]
    print(f"n = {n:>3}: average width of the 95 % interval for the median {np.mean(widths):.2f}")"""),
         md(r"""
Quadrupling the sample size roughly halves the width: the bootstrap interval, like classical ones,
shrinks like $1/\sqrt n$. (Averaging over several samples removes the luck of one particular data set.)
""")],
        [code(r"""x = np.random.default_rng(9).lognormal(0, 1.0, 25)          # strongly skewed
t_ci = describe.mean_ci(x)
pct = describe.bootstrap_ci(x, np.mean, method="percentile")
bca = describe.bootstrap_ci(x, np.mean, method="BCa")
print(f"mean {x.mean():.3f}")
for name, (lo, hi) in (("t interval", t_ci), ("bootstrap percentile", pct), ("bootstrap BCa", bca)):
    print(f"{name:<22} [{lo:.3f}, {hi:.3f}]   below the mean {x.mean() - lo:.3f}, above {hi - x.mean():.3f}")"""),
         md(r"""
The t interval is symmetric around the mean; the bootstrap intervals are not - they extend further upwards,
following the skewness of the data (a few large values can make the mean much larger, nothing can make it
much smaller). BCa additionally corrects for bias and skewness. But better-shaped intervals are not
automatically *reliable* ones: the coverage simulation in the notebook shows that for small, heavily skewed
samples neither the t interval nor BCa reaches the promised 95 %. More data - or analysing log values -
helps more than a cleverer interval.
""")],
        [code(r"""rng = np.random.default_rng(10)
a = rng.normal(52, 6, 20); b = rng.normal(40, 5, 25)
boot = np.array([rng.choice(a, a.size).mean() / rng.choice(b, b.size).mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"ratio of means {a.mean()/b.mean():.3f}, 95 % percentile bootstrap interval [{lo:.3f}, {hi:.3f}]")"""),
         md(r"""
Each sample is resampled **separately**, because the two samples are independent - resampling them jointly
would mix them. A ratio has no simple textbook interval (its sampling distribution is skewed), which is
exactly where the bootstrap is useful.
""")],
    ]


# =====================================================================================================
@solutions("05_hypothesis_tests", imports=["from scipy import stats", "from engstat import datasets",
                                           "from engstat import hypothesis as ht"],
           setup=r"""ag = np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60)
inst1, inst2 = ag[ag[:, 0] == 1, 1], ag[ag[:, 0] == 2, 1]""")
def _():
    return [
        [code(r"""rng = np.random.default_rng(11)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, effect in zip(axs, (0.0, 0.5)):
    p = stats.ttest_ind(rng.normal(0, 1, (10000, 20)), rng.normal(effect, 1, (10000, 20)), axis=1).pvalue
    ax.hist(p, bins=20, range=(0, 1)); ax.set(title=f"true difference {effect} SD: {np.mean(p < 0.05):.1%} below 0.05",
                                               xlabel="p-value")
plt.show()"""),
         md(r"""
With no true difference the p-values are **uniformly** distributed: every value between 0 and 1 is equally
likely, and 5 % fall below 0.05 - those are the false alarms. With a real difference of 0.5 SD, small
p-values become more common, but with 20 per group only about a third of the experiments detect it: the
*power* is low (notebook 06). A non-significant result is often just an underpowered experiment.
""")],
        [code(r"""margin = 0.5e-6 * inst2.mean()              # ±0.5 parts per million, in atomic-weight units
r = ht.tost(inst1, inst2, low=-margin, high=margin)
print(f"difference {inst1.mean() - inst2.mean():.2e}, equivalence margin ±{margin:.2e}")
print(r.conclusion())"""),
         md(r"""
The equivalence test succeeds decisively ($p \approx 10^{-10}$): the difference of about 0.16 ppm is
statistically significant *and* demonstrably smaller than 0.5 ppm. Both statements are useful:
significance says the instruments differ;
equivalence says the difference is too small to matter for a purpose tolerating ±0.5 ppm. The choice of
the margin is an engineering decision, not a statistical one.
""")],
        [code(r"""rng = np.random.default_rng(12)
pooled = np.r_[inst1, inst2]
observed = abs(inst1.mean() - inst2.mean())
count = 0
for _ in range(10000):
    perm = rng.permutation(pooled)
    count += abs(perm[:24].mean() - perm[24:].mean()) >= observed
print(f"permutation p-value {(count + 1)/(10000 + 1):.5f}   Welch t test p-value {ht.t_test_2samp(inst1, inst2).p_value:.5f}")"""),
         md(r"""
If the instrument made no difference, the labels would be arbitrary, and shuffling them would produce
differences as large as the observed one reasonably often. It almost never does. The permutation test
makes no normality assumption and agrees with the Welch test that the difference is real. (The "+1" in
numerator and denominator counts the observed arrangement itself, so the p-value can never be zero.)
""")],
    ]


# =====================================================================================================
@solutions("06_power_and_equivalence", imports=["from scipy import stats, optimize", "from engstat import hypothesis as ht"])
def _():
    return [
        [code(r"""n = ht.sample_size_t(0.5, 1.0, power=0.9)
rng = np.random.default_rng(13)
p = stats.ttest_ind(rng.normal(0, 1, (20000, n)), rng.normal(0.5, 1, (20000, n)), axis=1).pvalue
print(f"required n per group: {n};  simulated power at that n: {np.mean(p < 0.05):.3f}")"""),
         md(r"""
Detecting half a standard deviation with 90 % power needs about 85 measurements **per group** - far more
than intuition suggests. The simulation confirms the formula. Small effects are expensive to detect; if
that sample size is unaffordable, it is better to know before the experiment than to run an experiment
that cannot answer its question.
""")],
        [code(r"""sd, n = 0.104, 5
delta_80 = optimize.brentq(lambda d: ht.power_t(n, d, sd) - 0.8, 1e-3, 1.0)
print(f"with 5 measurements per probe, 80 % power needs a true difference of {delta_80:.3f} ohm·cm "
      f"({delta_80/sd:.1f} within-probe standard deviations)")"""),
         md(r"""
Only differences of about two within-probe standard deviations would be detected reliably. So the ANOVA
result for the silicon probes ("no significant difference") rules out large probe biases but not moderate
ones: absence of evidence is not evidence of absence. To *demonstrate* agreement within a stated margin,
an equivalence test with an adequate sample size is needed.
""")],
        [code(r"""rng = np.random.default_rng(14)
for n, delta, sd in ((12, 1.0, 1.2), (20, 0.5, 1.0), (40, 0.5, 1.0)):
    p = stats.ttest_ind(rng.normal(0, sd, (20000, n)), rng.normal(delta, sd, (20000, n)), axis=1).pvalue
    print(f"n = {n}, delta = {delta}, sd = {sd}: simulated power {np.mean(p < 0.05):.3f}, formula {ht.power_t(n, delta, sd):.3f}")"""),
         md(r"""
Simulation and formula agree to within the simulation's own uncertainty (about ±0.004 for 20 000
experiments). Simulation is slower but works for any test and any design - including ones with no formula.
""")],
    ]


# =====================================================================================================
@solutions("07_linear_regression", imports=["from engstat import datasets", "from engstat import regression as rg"],
           setup=r"""nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)
y_mon, x_ref = nd[:, 0], nd[:, 1]""")
def _():
    return [
        [code(r"""fit = rg.linear(x_ref, y_mon)
cook, lev = fit.cooks_distance, fit.leverage
i = int(np.argmax(cook))
print(f"largest leverage {lev.max():.3f} (average {lev.mean():.3f}); largest Cook's distance {cook[i]:.3f} at x = {x_ref[i]}")
keep = np.arange(len(x_ref)) != i
refit = rg.linear(x_ref[keep], y_mon[keep])
print(f"slope with all points {fit.coef[1]:.6f} ± {fit.se[1]:.6f};  without point {i}: {refit.coef[1]:.6f}")
fig, ax = plt.subplots(); ax.stem(x_ref, cook); ax.set(xlabel="reference", ylabel="Cook's distance"); plt.show()"""),
         md(r"""
Leverage is highest at the ends of the range, as always. The most influential point is the highest
reference value (x = 999): its Cook's distance of about 0.48 is right at the usual 0.5 guide value, and
removing it moves the slope by roughly 0.8 of its standard error. No point is wildly wrong, but the slope
leans noticeably on that single top-of-range measurement - worth re-checking, and a reason to calibrate with
**several** points near the ends of the range rather than one.
""")],
        [code(r"""d = datasets.load("longley")
names = ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]
full = rg.ols(np.column_stack([d[n] for n in names]), d["TOTEMP"], names)
vif = full.vif()                                    # {predictor: VIF}
worst = max(vif, key=vif.get)
print("VIF:", {k: round(v) for k, v in vif.items()}, "-> remove", worst)
kept = [n for n in names if n != worst]
reduced = rg.ols(np.column_stack([d[n] for n in kept]), d["TOTEMP"], kept)
for n in kept:
    print(f"{n:<8} SE full model {full.se[names.index(n) + 1]:12.4f}   reduced {reduced.se[kept.index(n) + 1]:12.4f}")"""),
         md(r"""
Removing the most collinear predictor (GNP, VIF about 1800) changes the standard errors of the others - all
of them fall, some by half or more, because
the remaining predictors no longer share their information with a near-duplicate. But collinearity among
the rest remains (GNP, population and year all grow together), so some standard errors stay large. Dropping
predictors is a trade-off: precision for the remaining coefficients against the risk of omitting a real
effect. The right remedy depends on the purpose (prediction tolerates collinearity; interpreting
individual coefficients does not).
""")],
        [code(r"""fit = rg.linear(x_ref, y_mon)
press = fit.residuals / (1 - fit.leverage)
for i in (0, 10, 20):
    keep = np.arange(len(x_ref)) != i
    f_i = rg.linear(x_ref[keep], y_mon[keep])
    direct = y_mon[i] - (f_i.coef[0] + f_i.coef[1]*x_ref[i])
    print(f"point {i:>2}: shortcut {press[i]:+.8f}   refit without it {direct:+.8f}")
print(f"PRESS = {np.sum(press**2):.4f} vs residual sum of squares {np.sum(fit.residuals**2):.4f}")"""),
         md(r"""
The shortcut is exact: the leave-one-out residual equals the ordinary residual divided by $1 - h_{ii}$, so
cross-validation of a linear model costs no refitting. PRESS (their sum of squares) is larger than the
residual sum of squares because each point is predicted by a model that has not seen it - an honest
measure of prediction error, useful for comparing models.
""")],
    ]


# =====================================================================================================
@solutions("08_calibration_and_nonlinear", imports=["from engstat import datasets", "from engstat import regression as rg"])
def _():
    return [
        [code(r"""nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)
cal = rg.Calibration(nd[:, 1], nd[:, 0])            # reference value -> monitor reading
x0, lo, hi = cal.concentration(200.0)
print(f"monitor reading 200 -> reference value {x0:.3f}, 95 % interval [{lo:.3f}, {hi:.3f}]")"""),
         md(r"""
A reading of 200 corresponds to a reference value of about 199.8: the calibration corrects the monitor's
small positive bias. The interval, about ±1.8 units, is dominated by the scatter of a single new reading;
averaging several readings (`replicates=`) would narrow it.
""")],
        [code(r"""cd = np.loadtxt(datasets.path("Chwirut2.dat"), skiprows=60)
yc, xc = cd[:, 0], cd[:, 1]
model = lambda x, b1, b2, b3: np.exp(-b1*x)/(b2 + b3*x)
plain = rg.nonlinear(model, xc, yc, [0.1, 0.01, 0.02], names=["b1", "b2", "b3"])
small, large = xc < 1, xc > 3
for power in (0.0, 0.5, 1.0):               # standard deviation assumed proportional to response**power
    s = plain.predict(xc)**power
    f = rg.nonlinear(model, xc, yc, plain.params, names=["b1", "b2", "b3"], sigma=s)
    r = (yc - f.predict(xc)) / f.predict(xc)**power        # standardised residuals
    print(f"sd ∝ response^{power}: b1 = {f.params[0]:.4f} ± {f.se[0]:.4f}; "
          f"standardised residual spread ratio (x<1 / x>3) {r[small].std(ddof=1)/r[large].std(ddof=1):.2f}")"""),
         md(r"""
Without weights the residual spread is about three times larger at small distances than at large ones.
Weighting with a standard deviation proportional to the response **overcorrects** (the ratio drops well
below 1): the scatter grows less than proportionally with the response. A standard deviation proportional
to the *square root* of the response evens it out (ratio close to 1), so that weighted fit's assumptions -
and its confidence and prediction bands - hold across the range. Note that $b_1$ itself shifts by almost a
standard error depending on the weights: the choice of weights affects the answer, not only its uncertainty.
""")],
        [code(r"""conc = np.array([0, 2, 4, 6, 8, 10.]); sig = np.array([0.05, 2.10, 4.02, 6.11, 7.95, 10.06])
cal = rg.Calibration(conc, sig)
s, b1 = cal.fit.sigma, cal.slope
print(f"LOD by hand {3.3*s/b1:.5f}, library {cal.lod():.5f}")
print(f"LOQ by hand {10*s/b1:.5f}, library {cal.loq():.5f}")"""),
         md(r"""
The ICH Q2 definitions: detection limit $3.3\,s/b_1$ and quantification limit $10\,s/b_1$, with $s$ the
residual standard deviation of the calibration. Below the LOD a signal cannot be reliably distinguished
from zero; between LOD and LOQ it can be detected but not quantified with useful precision.
""")],
    ]


# =====================================================================================================
@solutions("09_anova", imports=["from engstat import anova, datasets", "from engstat import hypothesis as ht"],
           setup=r"""si = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)
groups = [si[si[:, 0] == p, 1] for p in np.unique(si[:, 0])]
labels = [f"probe {int(p)}" for p in np.unique(si[:, 0])]""")
def _():
    return [
        [code(r"""res = anova.one_way(*groups, labels=labels)
print(anova.tukey_table(res))
print(ht.levene(*groups).conclusion())"""),
         md(r"""
No pair of probes differs significantly (all adjusted p-values are large), consistent with the overall
F test, and Levene's test finds no evidence of unequal variances - so the equal-variance assumption of the
ANOVA is reasonable. As exercise 2 of notebook 06 showed, though, 5 measurements per probe could only
detect fairly large differences.
""")],
        [code(r"""ag = np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60)
g = [ag[ag[:, 0] == i, 1] for i in (1, 2)]
N = sum(x.size for x in g)
grand = np.concatenate(g).mean()
one_pass = sum(x.size * x.mean()**2 for x in g) - N * grand**2
two_pass = sum(x.size * (x.mean() - grand)**2 for x in g)
certified = 3.63834187500000e-09
for name, v in (("one-pass (textbook shortcut)", one_pass), ("two-pass (deviations)", two_pass),
                ("library (shifted data)", anova.one_way(*g).rows[0][2])):
    err = abs(v/certified - 1)
    print(f"{name:<30} {v: .10e}   relative error {err:.1e}  (~{-np.log10(err) if err > 0 else 16:.0f} correct digits)")"""),
         md(r"""
The textbook shortcut subtracts two numbers of about $5.6\times10^5$ that agree in their first 14 digits,
to obtain a result of order $10^{-9}$: almost every significant digit cancels, and only about **one**
correct digit survives (a 4 % error here; with slightly different data the shortcut can even produce a
negative sum of squares). Working with deviations from the mean keeps about eight digits, and shifting
the data first (as the library does) about ten. Algebraically identical formulas can behave completely
differently in floating-point arithmetic.
""")],
        [code(r"""def f_stat(gs):                                 # just the F statistic (anova.one_way also computes Tukey - slow in a loop)
    allv = np.concatenate(gs); grand = allv.mean()
    ss_b = sum(g.size*(g.mean() - grand)**2 for g in gs); ss_w = sum(((g - g.mean())**2).sum() for g in gs)
    return (ss_b/(len(gs) - 1)) / (ss_w/(allv.size - len(gs)))

rng = np.random.default_rng(15)
F_obs = f_stat(groups)
values = np.concatenate(groups); cut = np.cumsum([x.size for x in groups])[:-1]
count = 0
for _ in range(10000):
    count += f_stat(np.split(rng.permutation(values), cut)) >= F_obs
print(f"permutation p-value {(count + 1)/10001:.4f};  F-test p-value {anova.one_way(*groups).p_value:.4f}")"""),
         md(r"""
The permutation p-value, which does not assume normality, agrees closely with the F-test's: the probes'
differences are what random allocation of the 25 measurements would typically produce.
""")],
    ]


# =====================================================================================================
@solutions("10_design_of_experiments", imports=["from engstat import datasets, doe"],
           setup=r"""y = datasets.load("filtration")["rate"]
D = doe.full_factorial(4)
res = doe.effects(D, y, names=list("ABCD"))""")
def _():
    return [
        [code(r"""sig = {k: v for k, v in res.effects.items() if k in res.significant()}
print("significant effects:", {k: round(float(v), 3) for k, v in sig.items()})
import itertools
def predict(a, b, c, d):
    lv = dict(A=a, B=b, C=c, D=d)
    return y.mean() + sum(e/2 * np.prod([lv[f] for f in k]) for k, e in sig.items())
best = max(itertools.product([-1, 1], repeat=4), key=lambda s: predict(*s))
print(f"best coded settings A, B, C, D = {best}: predicted rate {predict(*best):.2f}")
print(f"observed rates at A+, C-, D+: {y[(D[:, 0] == 1) & (D[:, 2] == -1) & (D[:, 3] == 1)]}")"""),
         md(r"""
The model contains the significant main effects and interactions, each contributing half its effect times
the product of the coded levels. Because of the strong AC and AD interactions, the best combination is
**not** found by setting each factor to its individually best level: high temperature (A) works best with
*low* concentration (C) and *high* stirring (D). The prediction agrees well with the two observed runs at
those settings - pressure (B) is irrelevant.
""")],
        [code(r"""def dot(u, v):                  # |dot| = number of runs: identical columns (aliased); 0: separable
    return int(abs(u @ v))

for gen in ("AB", "ABC"):
    half = doe.fractional_factorial(4, {"D": gen})
    both = np.vstack([half, -half])                   # fold-over: every sign reversed
    for label, des in (("half fraction, 8 runs ", half), ("with fold-over, 16 runs", both)):
        A, B, C, Dc = des.T
        checks = {"D vs AB": dot(Dc, A*B), "A vs BD": dot(A, B*Dc), "A vs BCD": dot(A, B*C*Dc), "AB vs CD": dot(A*B, C*Dc)}
        print(f"D = {gen:<3} {label}: {checks}")"""),
         md(r"""
A dot product equal to the number of runs means two columns are identical (aliased); zero means their
effects can be separated.

**D = AB (resolution III):** in the half fraction, main effects are aliased with two-factor interactions
(D with AB, A with BD). After the fold-over every main effect is separated from them. Reversing all signs
flips the sign of every *main-effect* column but leaves every *two-factor* column unchanged, so the second
block breaks exactly those aliases.

**D = ABC (resolution IV):** main effects are already clear of two-factor interactions, and the fold-over
changes nothing - A stays aliased with BCD and AB with CD. The defining word ABCD has four letters, and a
product of four reversed columns is unchanged. The full fold-over helps only when the defining words have
an **odd** number of letters; for resolution IV designs, reversing the sign of a *single* factor (a partial
fold-over) is used to separate the aliased two-factor interactions.
""")],
        [code(r"""e = np.array(list(res.effects.values()))
s0 = 1.5 * np.median(np.abs(e))
pse = 1.5 * np.median(np.abs(e[np.abs(e) < 2.5*s0]))
print(f"by hand: s0 = {s0:.4f}, PSE = {pse:.4f};  library PSE = {res.pse:.4f}")"""),
         md(r"""
Lenth's method estimates the noise from the effects themselves: most effects in a screening experiment are
zero plus noise, so a robust (median-based) spread of all effects, recomputed after removing the obviously
large ones, estimates their standard error without replicated runs.
""")],
    ]


# =====================================================================================================
@solutions("11_spc_and_capability", imports=["from scipy import stats", "from engstat import spc"])
def _():
    return [
        [code(r"""arl = spc.arl_shewhart(1.0, n=5)
rng = np.random.default_rng(16)
runs = []
for _ in range(4000):
    k = 0
    while True:
        k += 1
        xbar = rng.normal(1.0, 1/np.sqrt(5))         # mean shifted by 1 sigma; limits at 0 ± 3 sigma/sqrt(5)
        if abs(xbar) > 3/np.sqrt(5):
            runs.append(k); break
print(f"ARL formula {arl:.2f} subgroups, simulation {np.mean(runs):.2f} ± {np.std(runs)/np.sqrt(len(runs)):.2f}")"""),
         md(r"""
A one-sigma shift is detected after about 4.5 subgroups on average - but the run lengths vary widely
(geometric distribution), so a shift can go unnoticed for ten or more subgroups. EWMA and CUSUM charts
detect such moderate shifts faster; Shewhart charts excel at large, sudden shifts.
""")],
        [code(r"""rng = np.random.default_rng(17)
lsl, usl = -4.0, 4.0                                 # sigma = 1, centred: true Cpk = 4/3
for n in (30, 100):
    widths, lows = [], []
    for _ in range(300):
        cap = spc.capability(rng.normal(0, 1, n), lsl, usl)
        widths.append(cap.cpk_ci[1] - cap.cpk_ci[0]); lows.append(cap.cpk_ci[0])
    print(f"n = {n:>3}: average 95 % interval width {np.mean(widths):.2f}; average lower bound {np.mean(lows):.2f} (true Cpk 1.33)")"""),
         md(r"""
With 30 parts the confidence interval of $C_{pk}$ is roughly ±0.35 wide: a process that truly meets
$C_{pk}$ = 1.33 typically gets a lower bound near 1.0 - it **cannot demonstrate** the 1.33 requirement,
even though it meets it. With 100 parts the interval roughly halves. Capability studies on 30 parts give
point estimates that sound precise but are not; judge them by their lower confidence bound.
""")],
        [code(r"""x = np.random.default_rng(18).normal(0.3, 1.0, 40)     # small upward shift
lam, L, target, sigma = 0.2, 3.0, 0.0, 1.0
z = np.empty(x.size); prev = target
for i, xi in enumerate(x):
    prev = lam*xi + (1 - lam)*prev; z[i] = prev
i = np.arange(1, x.size + 1)
ucl = target + L*sigma*np.sqrt(lam/(2 - lam)*(1 - (1 - lam)**(2*i)))
chart = spc.ewma(x, target=target, sigma=sigma, lam=lam, L=L)
print(f"max |z difference| {np.max(np.abs(z - chart.points)):.1e}, max |UCL difference| {np.max(np.abs(ucl - chart.ucl)):.1e}")"""),
         md(r"""
The EWMA is a running weighted average with weights decaying geometrically into the past. Its limits
widen during the first samples (the factor $1 - (1 - \lambda)^{2i}$) and then settle at
$\pm L\sigma\sqrt{\lambda/(2 - \lambda)}$ - narrower than Shewhart limits, which is why small persistent
shifts are detected sooner.
""")],
    ]


# =====================================================================================================
@solutions("12_measurement_systems", imports=["from engstat import msa"])
def _():
    return [
        [code(r"""def study(bias_op3, seed=19):
    rng = np.random.default_rng(seed)
    parts = rng.normal(10, 0.3, 10)
    op_bias = np.array([0.0, 0.0, bias_op3])
    data = parts[:, None, None] + op_bias[None, :, None] + rng.normal(0, 0.02, (10, 3, 2))   # parts x operators x replicates
    return msa.gauge_rr(data, tolerance=1.0)
for b in (0.0, 0.03, 0.06):
    g = study(b)
    print(f"operator 3 bias {b:.2f}: reproducibility SD {g.sd['reproducibility']:.4f}, "
          f"%GRR (of tolerance) {g.percent_tolerance['gauge R&R']:.1f} %")"""),
         md(r"""
A systematic bias of one operator appears as **reproducibility** (differences between operators), not
repeatability, and it pushes %GRR up. The remedy is not a better instrument but a better procedure -
training, a fixture, a clear measurement instruction - which is why gauge studies separate the two
components.
""")],
        [code(r"""rng = np.random.default_rng(20)
lsl, usl = 0.0, 1.0
sigma_gauge = 0.25 * (usl - lsl) / 6                  # %GRR = 6 sigma_gauge / tolerance = 25 %
true = rng.uniform(lsl, usl, 1_000_000)               # every part is truly within specification
measured = true + rng.normal(0, sigma_gauge, true.size)
rejected = (measured < lsl) | (measured > usl)
near = (true < lsl + 0.05) | (true > usl - 0.05)
print(f"good parts wrongly rejected: {rejected.mean():.2%} of all parts; "
      f"{rejected[near].mean():.1%} of the parts within 5 % of a limit")"""),
         md(r"""
All parts here are good, yet about 3 % are rejected - and most of those wrong rejections (about 86 %) come
from the 10 % of parts lying within 5 % of a specification limit, where the gauge's scatter decides the
outcome. With parts outside the tolerance the
reverse error (accepting bad parts) occurs just as often. A "marginal" gauge is acceptable only if the
process rarely produces parts near the limits.
""")],
        [code(r"""rng = np.random.default_rng(21)
p_, o_, r_ = 10, 3, 3
y = (rng.normal(10, 0.3, p_)[:, None, None] + rng.normal(0, 0.05, o_)[None, :, None]
     + rng.normal(0, 0.03, (p_, o_))[:, :, None] + rng.normal(0, 0.02, (p_, o_, r_)))
g = y.mean(); pm, om, cm = y.mean(axis=(1, 2)), y.mean(axis=(0, 2)), y.mean(axis=2)
ms_p = o_*r_*np.sum((pm - g)**2)/(p_ - 1); ms_o = p_*r_*np.sum((om - g)**2)/(o_ - 1)
ms_po = r_*np.sum((cm - pm[:, None] - om[None, :] + g)**2)/((p_ - 1)*(o_ - 1))
ms_e = np.sum((y - cm[:, :, None])**2)/(p_*o_*(r_ - 1))
by_hand = {"repeatability": ms_e, "operator": max((ms_o - ms_po)/(p_*r_), 0),
           "part": max((ms_p - ms_po)/(o_*r_), 0), "interaction": max((ms_po - ms_e)/r_, 0)}
lib = msa.gauge_rr(y)
print("by hand:", {k: f"{v:.3e}" for k, v in by_hand.items()})
print("library:", {k: f"{lib.variance[k]:.3e}" for k in ("repeatability", "operator", "part")},
      "| interaction pooled:", lib.interaction_pooled)"""),
         md(r"""
The expected mean squares of the crossed two-way ANOVA give each component: repeatability is the error
mean square; the others follow by subtracting the mean square one level down and dividing by the number of
observations behind each mean. The library agrees when it keeps the operator × part interaction
(significant here). When the interaction is *not* significant, the library pools it into repeatability
(AIAG practice) and the numbers differ slightly from these unpooled formulas.
""")],
    ]


# =====================================================================================================
@solutions("13_reliability", imports=["from engstat import reliability as rel"],
           setup=r"""hours = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
failed = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], bool)""")
def _():
    return [
        [code(r"""def b_life_interval(t, f, percent, n_boot=1500, seed=22):
    rng = np.random.default_rng(seed); vals = []
    with np.errstate(all="ignore"):        # some resamples push the optimiser to extreme parameters (harmless)
        while len(vals) < n_boot:
            i = rng.integers(0, t.size, t.size)
            if f[i].sum() >= 2:
                vals.append(rel.weibull_fit(t[i], f[i]).b_life(percent))
    return np.percentile(vals, [2.5, 97.5])
for stop in (None, 2600.0, 2100.0):
    t, f = (hours, failed) if stop is None else (np.minimum(hours, stop), failed & (hours <= stop))
    fit = rel.weibull_fit(t, f)
    (l10, h10), (l50, h50) = b_life_interval(t, f, 10), b_life_interval(t, f, 50)
    label = "original test" if stop is None else f"stopped at {stop:.0f} h"
    print(f"{label:<18} {f.sum()} failures: B10 interval width {h10 - l10:5.0f} h | B50 width {h50 - l50:5.0f} h | "
          f"beta 95 % CI [{fit.beta_ci[0]:.2f}, {fit.beta_ci[1]:.2f}]")"""),
         md(r"""
The answer is not what one might expect: the B10 interval barely changes. B10 describes **early** life, and
the early failures (1150-2050 h) are present in every version of the test, so stopping later changes little
about it. What the lost failures cost is knowledge of **later** life: the B50 interval widens considerably,
and the shape parameter $\beta$ - which governs how quickly failures accumulate - becomes much less
certain (its upper confidence limit almost doubles when the test stops at 2100 h). Suspended units still
carry information (they survived that long), but far less than failures. Plan a life test around the
quantity you need: a B10 claim needs early failures, a wear-out analysis needs the test to run long enough
to see the wear-out. (The library gives intervals for $\beta$ and $\eta$; the B-life intervals here come
from a bootstrap of the units.)
""")],
        [code(r"""weib = rel.weibull_fit(hours, failed)
mtbf = hours.sum() / failed.sum()                    # exponential MLE with suspensions: total time / failures
b10_exp = -mtbf*np.log(0.9)
print(f"Weibull: beta = {weib.beta:.2f}, B10 = {weib.b_life(10):.0f} h")
print(f"Exponential (beta = 1): MTBF = {mtbf:.0f} h, B10 = {b10_exp:.0f} h")"""),
         md(r"""
The bearings wear out ($\beta$ well above 1): failures concentrate late, after an initial period with very
few. The exponential model assumes a constant failure rate and therefore predicts many early failures - its
B10 life is several times shorter here, while it underestimates the late failure rate. For wear-out
components the MTBF alone is misleading, and a single number cannot describe when failures happen.
""")],
        [code(r"""t = np.sort(hours[failed])                            # complete data: the eight failures only
n = t.size
F = (np.arange(1, n + 1) - 0.3) / (n + 0.4)          # Bernard's median ranks
x, y = np.log(t), np.log(-np.log(1 - F))
b_yx = np.polyfit(x, y, 1)                           # y on x
beta_yx, eta_yx = b_yx[0], np.exp(-b_yx[1]/b_yx[0])
s_xy = np.polyfit(y, x, 1)                           # x on y
beta_xy, eta_xy = 1/s_xy[0], np.exp(s_xy[1])
lib = rel.weibull_fit(t, method="rank_regression")
print(f"regress y on x: beta {beta_yx:.4f}, eta {eta_yx:.1f}")
print(f"regress x on y: beta {beta_xy:.4f}, eta {eta_xy:.1f}")
print(f"library:        beta {lib.beta:.4f}, eta {lib.eta:.1f}")"""),
         md(r"""
The two regressions give different $\beta$: least squares minimises vertical distances, so the answer
depends on which variable is treated as uncertain. The library follows the classical Weibull-paper
convention and regresses $\ln t$ on the probability scale ("x on y"), treating the failure times as the
uncertain quantity. Maximum likelihood (the library default) avoids the choice altogether and handles
suspensions properly.
""")],
    ]


# =====================================================================================================
@solutions("14_measurement_uncertainty", imports=["from scipy import stats", "from engstat import uncertainty"])
def _():
    return [
        [code(r"""def density(m, V):
    return m / V
vals, u = {"m": 25.012, "V": 10.03}, {"m": 0.004, "V": 0.02}
base = uncertainty.propagate(density, vals, u)
print("contributions (%):", {k: round(float(v), 1) for k, v in base.percent.items()})
for k in vals:
    halved = uncertainty.propagate(density, vals, {**u, k: u[k]/2})
    print(f"halve u({k}): combined u {base.u:.5f} -> {halved.u:.5f} ({(1 - halved.u/base.u):.0%} smaller)")"""),
         md(r"""
The volume contributes almost all of the variance, so improving the volume measurement is what pays:
halving its uncertainty nearly halves the result's, while halving the mass uncertainty changes almost
nothing. An uncertainty budget's first job is to show where improvement effort is worthwhile.
""")],
        [code(r"""gum = uncertainty.propagate(lambda x: x**2, {"x": 0.1}, {"x": 0.1})
mc = uncertainty.monte_carlo(lambda x: x**2, {"x": uncertainty.normal(0.1, 0.1)}, n=1_000_000)
print(f"GUM:         y = {gum.value:.4f} ± {gum.u:.4f}  -> 95 % interval [{gum.value - 1.96*gum.u:.4f}, {gum.value + 1.96*gum.u:.4f}]")
print(f"Monte Carlo: mean {mc.mean:.4f}, u = {mc.u:.4f}, 95 % interval [{mc.interval[0]:.4f}, {mc.interval[1]:.4f}]")
plt.hist(mc.samples[:200000], bins=200, density=True); plt.xlim(0, 0.12); plt.xlabel("y = x²"); plt.show()"""),
         md(r"""
The GUM linearises $y = x^2$ at $x$ = 0.1, where the slope is small, and misses the curvature: its interval
even includes impossible negative values. Monte Carlo shows the true, strongly skewed distribution: the
mean is about twice the GUM value (because $E[x^2] = \mu^2 + \sigma^2$), the standard uncertainty is
larger, and the interval starts at zero. The GUM fails whenever the uncertainty is large relative to the
curvature of the model - here the uncertainty equals the value itself.
""")],
        [code(r"""rng = np.random.default_rng(23)
N = 1_000_000
m = rng.normal(25.012, 0.004, N); V = rng.normal(10.03, 0.02, N)
rho = np.sort(m / V)
k = int(0.95*N)
i = np.argmin(rho[k:] - rho[:N - k])                 # shortest interval containing 95 % of the samples
lib = uncertainty.monte_carlo(lambda m, V: m/V, {"m": uncertainty.normal(25.012, 0.004),
                                                   "V": uncertainty.normal(10.03, 0.02)}, n=N)
print(f"by hand: mean {rho.mean():.6f}, u {rho.std(ddof=1):.6f}, shortest 95 % [{rho[i]:.5f}, {rho[i + k]:.5f}]")
print(f"library: mean {lib.mean:.6f}, u {lib.u:.6f}, 95 % [{lib.interval[0]:.5f}, {lib.interval[1]:.5f}]")"""),
         md(r"""
Propagating the distributions themselves needs no derivatives - just the model evaluated a million
times. The shortest interval is found by sliding a window containing 95 % of the sorted samples and taking
the narrowest one (JCGM 101). For this nearly linear model Monte Carlo and GUM agree, as they should; the
results differ from the library only in the last digit, because the random draws differ.
""")],
    ]


# =====================================================================================================
@solutions("15_messy_data_to_decision", imports=["import pandas as pd", "from scipy import stats",
                                                 "from engstat import datasets, describe",
                                                 "from engstat import hypothesis as ht"],
           setup=r"""raw = pd.read_csv(datasets.path("tensile_tests_messy.csv"), comment="#")

def clean_certificates(raw, fix_typo=False):
    df, log = raw.copy(), []
    n = len(df); df = df.drop_duplicates(); log.append(f"removed {n - len(df)} duplicated rows")
    df["supplier"] = df.supplier.str.strip().str.upper().str.replace("SUPPLIER ", "", regex=False)
    ksi = df.unit == "ksi"
    df.loc[ksi, "yield_strength"] *= 6.894757; df.loc[ksi, "unit"] = "MPa"
    log.append(f"converted {ksi.sum()} results from ksi to MPa")
    n = len(df); df = df.dropna(subset=["yield_strength"]); log.append(f"removed {n - len(df)} rows without a result")
    med = df.groupby("supplier")["yield_strength"].transform("median")
    mad = df.groupby("supplier")["yield_strength"].transform(lambda x: 1.4826*np.median(np.abs(x - np.median(x))))
    bad = ((df.yield_strength - med)/mad).abs() > 5
    if fix_typo:
        df.loc[bad, "yield_strength"] /= 10; log.append(f"corrected {bad.sum()} decimal-point error(s) by dividing by 10")
    else:
        df = df[~bad]; log.append(f"excluded {bad.sum()} probable decimal-point error(s)")
    return df, log""")
def _():
    return [
        [code(r"""for fix in (False, True):
    df, _ = clean_certificates(raw, fix_typo=fix)
    a = df.yield_strength[df.supplier == "A"].to_numpy()
    lower, _ = describe.tolerance_interval(a, 0.99, 0.95, kind="lower")
    print(f"{'corrected' if fix else 'excluded ':<9}: supplier A n = {a.size}, mean {a.mean():.1f}, "
          f"SD {a.std(ddof=1):.2f}, lower tolerance bound {lower:.1f} MPa")"""),
         md(r"""
Correcting the typing error instead of excluding it adds one value (390.1 MPa) close to supplier A's mean,
so the conclusion - A meets the specification, but only just - does not change. It would change if the
corrected value were extreme; that is why the certificate should be checked rather than guessed. When a
decision is this close to the limit, it is worth reporting that it depends on data-handling choices.
""")],
        [code(r"""df, _ = clean_certificates(raw)
c = df.yield_strength[df.supplier == "C"].to_numpy()
for r in ht.normality(c).values():
    print(r.conclusion())
(osm, osr), (slope, intercept, r) = stats.probplot(c)
plt.plot(osm, osr, "o"); plt.plot(osm, slope*osm + intercept); plt.xlabel("normal quantile"); plt.ylabel("MPa"); plt.show()"""),
         md(r"""
The tests find no evidence against normality and the probability plot is straight. But with 29 values
they could only detect gross departures - and the tolerance interval depends on the normal distribution's
**tails**, which 29 values cannot check. If the true lower tail were longer than normal, the fraction
below 355 MPa could be larger than estimated. For a critical decision, more data or a
distribution-free tolerance interval (which needs many more samples) would be required.
""")],
        [code(r"""df, log = clean_certificates(raw)
print("\n".join(log))
print(df.groupby("supplier")["yield_strength"].agg(["count", "mean", "std"]).round(1))"""),
         md(r"""
Wrapping the steps in a function documents them, makes them reusable for next month's certificates, and
lets alternative choices (such as correcting instead of excluding) be compared with a single argument.
The results reproduce the notebook's.
""")],
    ]



# =====================================================================================================
@solutions("16_acceptance_sampling", imports=["from scipy import stats", "from engstat import sampling"])
def _():
    return [
        [code(r"""for p in (0.01, 0.02, 0.05):
    row = [f"{sampling.oc_attributes(132, 3, p, lot_size=N):.3f}" for N in (200, 5000)]
    print(f"p = {p:.0%}: P(accept) lot of 200: {row[0]}, lot of 5000: {row[1]}, binomial (large lot): "
          f"{sampling.oc_attributes(132, 3, p):.3f}")"""),
         md(r"""
For lots of 5000 the exact (hypergeometric) OC curve is practically the binomial one. For lots of 200 the
sample is two thirds of the lot, and sampling without replacement makes the plan noticeably more
discriminating: good lots are accepted more often and bad lots rejected more often. Lot size matters only
when the sample is a substantial fraction of the lot (a common rule: more than about 10 %).
""")],
        [code(r"""rect = sampling.SamplingPlan(132, 3, lot_size=5000)
for p in (0.01, 0.003):
    print(f"supplier at {p:.1%} defective: lots rejected {1 - rect.pa(p):.2%}, bolts inspected per lot {rect.ati(p):.0f}")"""),
         md(r"""
At 1 % defective about 4 % of lots are rejected and must be sorted, which raises the average inspection
from 132 to about 340 bolts per lot. At 0.3 % defective rejections almost vanish, and the plant inspects
little more than the sample itself. Better incoming quality pays twice: fewer defective bolts **and**
less inspection - an argument for supplier development rather than stricter sampling.
""")],
        [code(r"""N, n, c = 5000, 132, 3
p = np.linspace(0, 0.2, 200001)
aoq = p * stats.binom.cdf(c, n, p) * (N - n) / N
i = int(np.argmax(aoq))
print(f"by hand: AOQL {aoq[i]:.6%} at p = {p[i]:.4%}")
lib = sampling.SamplingPlan(n, c).aoql(N)
print(f"library: AOQL {lib[0]:.6%} at p = {lib[1]:.4%}")"""),
         md(r"""
AOQ rises with incoming defectives at first (more defectives slip through accepted lots), then falls
(more lots are rejected and sorted). Its maximum - here a little over 1.4 % - bounds the long-run
outgoing quality whatever the supplier sends, provided rejected lots really are sorted.
""")],
    ]


# =====================================================================================================
@solutions("17_non_normal_capability", imports=["from scipy import stats", "from engstat import spc"],
           setup=r"""true = stats.lognorm(0.35, scale=0.6)
usl = 1.6
true_ppm = 1e6 * true.sf(usl)
ra = true.rvs(150, random_state=np.random.default_rng(17))
true_ppu = (usl - 0.6) / (0.6*np.exp(3*0.35) - 0.6)""")
def _():
    return [
        [code(r"""rng = np.random.default_rng(171)
ppu, ppm = [], []
for _ in range(300):
    c = spc.capability_nonnormal(true.rvs(30, random_state=rng), usl=usl, dist="lognorm")
    ppu.append(c.ppu); ppm.append(c.ppm_expected)
print(f"true Ppu {true_ppu:.2f}, true {true_ppm:.0f} ppm")
print(f"30 parts: Ppu middle 90 % range [{np.percentile(ppu, 5):.2f}, {np.percentile(ppu, 95):.2f}]")
print(f"30 parts: expected ppm middle 90 % range [{np.percentile(ppm, 5):.0f}, {np.percentile(ppm, 95):.0f}]")"""),
         md(r"""
With 30 parts the index varies a lot from sample to sample, and the expected ppm - a far-tail quantity -
varies over more than an order of magnitude, even though the distribution family is correct. A capability
study on 30 parts can tell a poor process from a good one, but its ppm figure should not be quoted as if
it were a measurement.
""")],
        [code(r"""for dist in ("lognorm", "weibull_min"):
    c = spc.capability_nonnormal(ra, usl=usl, dist=dist)
    print(f"{dist:<12}: Ppu = {c.ppu:.3f}, expected {c.ppm_expected:7.0f} ppm")
print(f"truth (lognormal): Ppu = {true_ppu:.3f}, {true_ppm:.0f} ppm")"""),
         md(r"""
Both distributions fit the bulk of the data, but they differ in the tail - and the tail is exactly where
the specification limit lies. From the **same 150 parts**, the Weibull fit predicts about twenty times fewer
nonconforming parts than the lognormal fit, and its index ($P_{pu}$ about 1.2) would suggest a capable
process while the lognormal index (about 0.84) says it is not: the conclusion flips with the choice of
distribution. Here the truth is lognormal, and the Weibull's lighter upper tail is badly optimistic. The
choice of distribution is a modelling decision that must be justified (physics, probability plots,
experience with the process) and reported - and when two plausible models disagree this much, the honest
conclusion is that the data cannot settle the question.
""")],
        [code(r"""lams = np.linspace(-1.0, 1.0, 20001)
llf = [stats.boxcox_llf(lam, ra) for lam in lams]
lam = lams[int(np.argmax(llf))]
t = np.log(ra) if abs(lam) < 1e-12 else (ra**lam - 1) / lam
tu = np.log(usl) if abs(lam) < 1e-12 else (usl**lam - 1) / lam
ppu_hand = (tu - t.mean()) / (3 * t.std(ddof=1))
lib = spc.capability_nonnormal(ra, usl=usl, method="boxcox")
print(f"by hand: lambda {lam:.4f}, Ppu {ppu_hand:.4f}")
print(f"library: lambda {lib.boxcox_lambda:.4f}, Ppu {lib.ppu:.4f}")"""),
         md(r"""
The Box-Cox $\lambda$ maximises the normal log-likelihood of the transformed data (including the Jacobian of
the transformation). Here $\lambda$ is close to zero - the logarithm - as expected for lognormal data. The
specification limit must be transformed with the same $\lambda$ before computing the index.
""")],
    ]


# =====================================================================================================
@solutions("18_attribute_agreement", imports=["from scipy import stats", "from engstat import msa"],
           setup=r"""rng = np.random.default_rng(18)
quality = np.r_[rng.uniform(2, 4, 14), rng.uniform(-4, -2, 8), rng.uniform(-0.8, 0.8, 8)]
standard = np.where(quality > 0, "pass", "fail")
threshold, consistency = np.array([0.0, 0.0, -0.6]), np.array([0.3, 0.6, 0.3])
ratings = np.empty((30, 3, 2), dtype=object)
for j in range(3):
    for t in range(2):
        ratings[:, j, t] = np.where(quality + rng.normal(0, consistency[j], 30) > threshold[j], "pass", "fail")
res = msa.attribute_agreement(ratings, standard, appraisers=["A", "B", "C"])""")
def _():
    return [
        [code(r"""# 200 parts, about 95 % good: both pass 191, both fail 3, disagree on 6
a = np.array(["pass"]*191 + ["fail"]*3 + ["pass"]*3 + ["fail"]*3)
b = np.array(["pass"]*191 + ["fail"]*3 + ["fail"]*3 + ["pass"]*3)
po = np.mean(a == b)
print(f"percent agreement {po:.1%}, Cohen's kappa {msa.cohen_kappa(a, b):.2f}")
print(f"agreement expected by chance alone: {np.mean(a == 'pass')*np.mean(b == 'pass') + np.mean(a == 'fail')*np.mean(b == 'fail'):.1%}")"""),
         md(r"""
97 % agreement sounds excellent, yet kappa is only about 0.5. When almost every part is good, two
inspectors who simply pass everything would agree about 94 % of the time by chance; kappa measures
agreement *beyond* that. The paradox has a practical lesson: a study dominated by obviously good parts
cannot show whether inspectors recognise bad ones. Balance the study - include enough bad and borderline
parts - and look at the error types, not only at a single summary number.
""")],
        [code(r"""for n in range(10, 200):
    ci = stats.binomtest(round(0.9*n), n).proportion_ci(method="exact")
    if (ci.high - ci.low) / 2 <= 0.10:
        print(f"n = {n}: {round(0.9*n)}/{n} agreed, 95 % CI [{ci.low:.1%}, {ci.high:.1%}]"); break"""),
         md(r"""
To pin an inspector's agreement down to about ±10 percentage points needs roughly 40 parts; the usual
recommendation of 30-50 parts for attribute studies follows from this kind of calculation. With the 30
parts of this study, the intervals in the results table are wider - as they show.
""")],
        [code(r"""flat = ratings.reshape(30, -1).astype(str)                # 6 verdicts per weld
counts = np.column_stack([(flat == "pass").sum(axis=1), (flat == "fail").sum(axis=1)])
m = counts.sum(axis=1)[0]
p_j = counts.sum(axis=0) / counts.sum()
P_i = (counts * (counts - 1)).sum(axis=1) / (m * (m - 1))
kappa = (P_i.mean() - np.sum(p_j**2)) / (1 - np.sum(p_j**2))
print(f"by hand: Fleiss kappa {kappa:.6f}   library: {res.between[5]:.6f}")"""),
         md(r"""
Fleiss' kappa generalises Cohen's to many ratings per part: $P_i$ is the fraction of agreeing *pairs* among
the six verdicts on weld $i$, averaged over welds, and compared with the pair agreement expected from the
overall pass/fail proportions.
""")],
    ]


if __name__ == "__main__":
    write_all(only=[a for a in sys.argv[1:] if not a.startswith("--")])
