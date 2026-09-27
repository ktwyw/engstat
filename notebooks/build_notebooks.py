"""Generate the course notebooks (single source of truth) and execute them.

    python notebooks/build_notebooks.py            # write and execute all notebooks
    python notebooks/build_notebooks.py 03 11      # only notebooks whose names start with 03 or 11
    python notebooks/build_notebooks.py --no-run   # write without executing
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _content import IMPORTS, PARTS  # noqa: E402

NOTEBOOKS: dict[str, list] = {}
EXTRAS: dict[str, dict] = {}

COLAB = '''try:                      # on Google Colab (or anywhere engstat is missing): install it from GitHub
    import engstat
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engstat"], check=True)'''

STYLE = '''plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

import inspect
from IPython.display import Code

def show_source(obj):
    """Display the source code of a library function or class."""
    return Code(inspect.getsource(obj), language="python")

def heading(text):
    print(f"\\n{text}\\n" + "=" * len(text))'''


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports=()):
    lines = ["import matplotlib.pyplot as plt", "import numpy as np"]
    for imp in extra_imports:
        for ln in imp.splitlines():
            if ln not in lines:
                lines.append(ln)
    return code(COLAB + "\n" + "\n".join(lines) + "\n" + STYLE)


def course(name, title, intro, parts, extra_imports=(), sections=None):
    """Assemble a notebook: title + intro, setup, then the converted parts (each script's cells)
    with optional extra sections {after_part: [cells]}."""
    imports = [imp for p in parts for imp in IMPORTS[p]] + list(extra_imports)
    cells = [md(f"# {name[:2]} · {title}\n\n{intro.strip()}"), setup_cell(imports)]
    for p in parts:
        for kind, text in PARTS[p]:
            cells.append(md(text) if kind == "md" else code(text))
        for extra in (sections or {}).get(p, []):
            cells.append(extra)
    NOTEBOOKS[name] = cells



# =====================================================================================================
# New content: notebook 00, real-data sections, notebook 15
NB00 = [
    md(r"""
# 00 · Python, NumPy and pandas for statistics

**Goal:** the Python tools used throughout the course - arrays, summary statistics, grouping, plots and
reproducible random numbers - through one real engineering data set.

**The data.** NIST measured the resistivity of one silicon wafer with **five different probes**, five
times each. Do the probes agree? The file `SiRstv.dat` ships with `engstat` and is read exactly like a
file from your own laboratory.
"""),
    setup_cell(["import pandas as pd", "from engstat import datasets, describe"]),
    md("## Reading a data file"),
    code(r"""path = datasets.path("SiRstv.dat")
with open(path, encoding="utf-8") as fh:
    lines = fh.readlines()
print("".join(lines[:12]))
print("... the data start after a 60-line description:")
print("".join(lines[59:63]))"""),
    code(r"""data = np.loadtxt(path, skiprows=60)        # two columns: probe number, resistivity
probe, rho = data[:, 0], data[:, 1]
print(f"{rho.size} measurements from probes {np.unique(probe).astype(int)}")
print(f"mean {rho.mean():.4f}, sample standard deviation {rho.std(ddof=1):.4f} ohm·cm")"""),
    md(r"""
`ddof=1` gives the **sample** standard deviation (divide by $n - 1$), the right choice for estimating the
spread of a process from a sample. NumPy's default, `ddof=0`, divides by $n$ and underestimates it.

## Selecting with boolean masks
A comparison such as `probe == 3` produces an array of True/False values that selects matching elements:
"""),
    code(r"""for p in np.unique(probe):
    r = rho[probe == p]
    print(f"probe {int(p)}: n = {r.size}, mean {r.mean():.4f}, SD {r.std(ddof=1):.4f}")"""),
    md(r"""
## pandas: tables with named columns
For tabular data with several columns, a pandas **DataFrame** is more convenient: `groupby` does the
loop above in one line.
"""),
    code(r"""df = pd.DataFrame({"probe": probe.astype(int), "resistivity": rho})
print(df.head(3))
summary = df.groupby("probe")["resistivity"].agg(["count", "mean", "std"])
print(summary.round(4))"""),
    md("## Plot before you test"),
    code(r"""fig, ax = plt.subplots()
ax.boxplot([rho[probe == p] for p in np.unique(probe)], tick_labels=[f"probe {int(p)}" for p in np.unique(probe)])
for i, p in enumerate(np.unique(probe), start=1):
    ax.plot(np.full(5, i) + np.linspace(-0.08, 0.08, 5), rho[probe == p], "o", alpha=0.6)
ax.set(ylabel="resistivity (ohm·cm)", title="Five probes, one wafer")
plt.show()"""),
    md(r"""
The spread *within* each probe is similar to the differences *between* probes, which suggests that the
probes agree. Notebook 09 turns this impression into a formal test (analysis of variance).

## Random numbers and reproducibility
Statistics is about what would happen if we repeated an experiment. Simulations answer such questions,
and a **seeded** random-number generator makes them reproducible - anyone running this notebook gets the
same numbers.
"""),
    code(r"""rng = np.random.default_rng(42)            # the seed makes the simulation reproducible
sd = rho.std(ddof=1)
means_of_5 = rng.normal(rho.mean(), sd, size=(10000, 5)).mean(axis=1)
print(f"spread of single measurements: {sd:.4f}")
print(f"spread of means of 5:          {means_of_5.std():.4f}   (theory sd/sqrt(5) = {sd/np.sqrt(5):.4f})")"""),
    md(r"""
Averaging five measurements reduces the scatter by a factor $\sqrt 5$: the **standard error** of the mean,
$s/\sqrt n$, which appears in almost every later notebook.

## The library does the bookkeeping
`engstat` collects standard summaries in one call:
"""),
    code(r"""print(describe.summary(rho))"""),
    md(r"""
## Exercises
1. Compute the median and the interquartile range of the resistivity per probe with pandas (`median`,
   `quantile`). Do they tell the same story as the means and standard deviations?
2. Write a function `standard_error(x)` that returns $s/\sqrt n$, and apply it to each probe with
   `groupby(...).agg(standard_error)`.
"""),
]

SEC05 = [
    md(r"""
## Real data: do two instruments agree? The atomic weight of silver
NIST determined the atomic weight of a reference sample of silver with **two instruments**, 24
measurements each (`AtmWtAg.dat`, Powell, Murphy and Gramlich 1982). Is there a systematic difference?
"""),
    code(r"""from engstat import datasets
ag = np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60)
inst1, inst2 = ag[ag[:, 0] == 1, 1], ag[ag[:, 0] == 2, 1]
print(f"instrument 1: mean {inst1.mean():.9f}, SD {inst1.std(ddof=1):.2e}  (n = {inst1.size})")
print(f"instrument 2: mean {inst2.mean():.9f}, SD {inst2.std(ddof=1):.2e}  (n = {inst2.size})")
diff = inst1.mean() - inst2.mean()
print(f"difference {diff:.2e}  = {diff / inst2.mean() * 1e6:.3f} parts per million")
print(ht.t_test_2samp(inst1, inst2).conclusion())"""),
    md(r"""
The instruments differ by only a fraction of a part per million - yet the difference is highly
significant, because both instruments are extremely precise. Statistical significance says the
difference is **real**; whether it **matters** is an engineering judgement (here it matters: the purpose
was a reference value, so the bias between instruments had to be understood). Note also the data:
every value starts with 107.8681. Notebook 15 shows why such data can break naive calculations.
"""),
]

SEC08 = [
    md(r"""
## Real data: calibrating ozone monitors (NIST)
NIST's `Norris.dat` holds 36 readings of an ozone monitor ($y$) against a reference ($x$). A perfect
monitor would give slope 1 and intercept 0.
"""),
    code(r"""from engstat import datasets
nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)
y_mon, x_ref = nd[:, 0], nd[:, 1]
fit = rg.linear(x_ref, y_mon)
print(fit.summary())
lo, hi = fit.conf_int()[1]
print(f"\nslope 95 % CI [{lo:.5f}, {hi:.5f}] -> {'contains' if lo <= 1 <= hi else 'excludes'} 1")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(x_ref, y_mon, "o", ms=4); a1.plot([0, x_ref.max()], [0, x_ref.max()], "k:", lw=1)
a1.set(xlabel="reference", ylabel="monitor reading", title="Calibration data")
a2.plot(x_ref, fit.residuals, "o", ms=4); a2.axhline(0, color="k", lw=0.8)
a2.set(xlabel="reference", ylabel="residual", title="Residuals")
plt.show()"""),
    md(r"""
The fit reproduces NIST's certified coefficients (checked in `docs/validate.py`). $R^2$ is 0.99999, yet the
slope's confidence interval **excludes 1**: the monitor reads about 0.2 % high, a small proportional bias
that the calibration corrects. A very high $R^2$ does not mean "no correction needed".
"""),
    md(r"""
## Real data: an ultrasonic calibration curve (NIST)
`Chwirut2.dat` relates an ultrasonic response to metal distance with the nonlinear model
$y = e^{-b_1 x}/(b_2 + b_3 x)$:
"""),
    code(r"""cd = np.loadtxt(datasets.path("Chwirut2.dat"), skiprows=60)
yc, xc = cd[:, 0], cd[:, 1]
nl = rg.nonlinear(lambda x, b1, b2, b3: np.exp(-b1*x)/(b2 + b3*x), xc, yc, [0.1, 0.01, 0.02], names=["b1", "b2", "b3"])
print(nl)
xx = np.linspace(xc.min(), xc.max(), 200)
m, lo_b, hi_b = nl.predict(xx, "prediction")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.fill_between(xx, lo_b, hi_b, alpha=0.2, lw=0, label="95 % prediction band"); a1.plot(xx, m, label="fit")
a1.plot(xc, yc, "k.", label="NIST data"); a1.set(xlabel="metal distance", ylabel="ultrasonic response"); a1.legend()
a2.plot(xc, nl.y - nl.predict(xc), "o", ms=4); a2.axhline(0, color="k", lw=0.8)
a2.set(xlabel="metal distance", ylabel="residual", title="Residuals")
plt.show()"""),
    md(r"""
Look at the residuals: their scatter is largest at small distances, where the response is large - the
residual standard deviation falls from about 4.8 below $x$ = 1 to about 1.6 above $x$ = 3. The
constant-variance assumption behind ordinary least squares does not hold, so the prediction band
- which has the same width everywhere - is too narrow at small distances and too wide at large ones. A
weighted fit (`sigma=` in `nonlinear`) with weights reflecting the changing scatter would be the next step.
"""),
]

SEC09 = [
    md(r"""
## Real data: five probes on one silicon wafer (NIST)
Notebook 00 plotted NIST's resistivity measurements (`SiRstv.dat`) and suggested that the five probes agree.
The analysis of variance makes that formal:
"""),
    code(r"""from engstat import datasets
si = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)
groups = [si[si[:, 0] == p, 1] for p in np.unique(si[:, 0])]
res = anova.one_way(*groups, labels=[f"probe {int(p)}" for p in np.unique(si[:, 0])])
print(res)
print(f"\nF = {res.f_stat:.4f}, p = {res.p_value:.3f}")"""),
    md(r"""
With $F \approx 1.2$ and $p$ well above 0.05 there is no evidence of differences between the probes: the
variation between probes is no larger than the variation of repeated measurements with the same probe.
The table reproduces NIST's certified results (see `docs/validate.py`). "No evidence of a difference" is
not proof that the probes are identical - with 5 measurements per probe, only fairly large differences
could have been detected (notebook 06).
"""),
]

NB15 = [
    md(r"""
# 15 · From a messy data file to a decision

**Problem.** A fabricator buys S355 steel bar from three suppliers; the specified minimum yield strength is
355 MPa. The quality engineer has collected the suppliers' tensile-test certificates in one file. Do all
three suppliers meet the specification? Which is best?

Real files are never clean. This one (synthetic, so the analysis can be checked) has inconsistent supplier
names, results in two units, a typing error, duplicated rows and missing values. The notebook cleans it
step by step, then answers the question with the methods of the course: summaries, analysis of variance,
tolerance intervals and capability.
"""),
    setup_cell(["import pandas as pd", "from engstat import anova, datasets, describe, spc", "from engstat import hypothesis as ht"]),
    md("## 1. Look at the file first"),
    code(r"""path = datasets.path("tensile_tests_messy.csv")
with open(path, encoding="utf-8") as fh:
    print("".join(fh.readlines()[:8]))
raw = pd.read_csv(path, comment="#")
print(f"{len(raw)} rows; columns {list(raw.columns)}")
print("\nsupplier labels:", sorted(raw.supplier.unique()))
print("units:", raw.unit.value_counts().to_dict())
print(f"missing strengths: {raw.yield_strength.isna().sum()}")
print(raw.yield_strength.describe().round(1))"""),
    md(r"""
The header documents the specification and the unit conversion. The quick survey already shows the
problems: ten spellings of three supplier names, two units (the ksi values explain the implausible
minimum of about 50), missing results - and a maximum strength ten times larger than a typical value.

## 2. Clean, recording every step
"""),
    code(r"""df = raw.copy()
log = []
n = len(df); df = df.drop_duplicates()
log.append(f"removed {n - len(df)} duplicated rows")
df["supplier"] = df.supplier.str.strip().str.upper().str.replace("SUPPLIER ", "", regex=False)
log.append(f"normalised supplier labels -> {sorted(df.supplier.unique())}")
ksi = df.unit == "ksi"
df.loc[ksi, "yield_strength"] = df.loc[ksi, "yield_strength"] * 6.894757
df.loc[ksi, "unit"] = "MPa"
log.append(f"converted {ksi.sum()} results from ksi to MPa")
n = len(df); df = df.dropna(subset=["yield_strength"])
log.append(f"removed {n - len(df)} rows without a result")
print("\n".join(f"{i}. {entry}" for i, entry in enumerate(log, 1)))"""),
    md(r"""
Now the suspicious maximum. A robust check per supplier - distance from the median in units of the
median absolute deviation (MAD), which a single wild value cannot inflate:
"""),
    code(r"""def robust_z(x):
    mad = 1.4826 * np.median(np.abs(x - np.median(x)))
    return (x - np.median(x)) / mad
df["robust_z"] = df.groupby("supplier")["yield_strength"].transform(robust_z)
print(df.loc[df.robust_z.abs() > 5, ["specimen_id", "supplier", "yield_strength", "robust_z"]])"""),
    md(r"""
One value lies hundreds of robust standard deviations from its supplier's median, and it is almost exactly
ten times a typical value: a lost decimal point. We could correct it (divide by 10), but a correction is
a guess about what was meant. The safer choice is to **exclude it and record why**, and to ask the
supplier for the original certificate.
"""),
    code(r"""bad = df.robust_z.abs() > 5
log.append(f"excluded {bad.sum()} result(s) with a probable decimal-point error ({', '.join(df.specimen_id[bad])}); "
           "original certificate requested")
clean = df[~bad].drop(columns="robust_z")
print("\n".join(f"{i}. {entry}" for i, entry in enumerate(log, 1)))
print(f"\n{len(clean)} results remain")"""),
    md("## 3. Compare the suppliers"),
    code(r"""print(clean.groupby("supplier")["yield_strength"].agg(["count", "mean", "std"]).round(1))
groups = [clean.yield_strength[clean.supplier == s].to_numpy() for s in ("A", "B", "C")]
res = anova.one_way(*groups, labels=["A", "B", "C"])
print(); print(res); print(); print(anova.tukey_table(res))
fig, ax = plt.subplots()
ax.boxplot(groups, tick_labels=["A", "B", "C"]); ax.axhline(355, color="C3", ls="--", label="specified minimum")
ax.set(ylabel="yield strength (MPa)"); ax.legend(); plt.show()"""),
    md(r"""
The suppliers differ significantly, and the pairwise comparisons show which differences are real. But the
question is not "who has the highest mean": it is whether **individual bars** meet 355 MPa.

## 4. Do the suppliers meet the specification?
A confidence interval for the mean says nothing about individual bars. The right tool is a one-sided
**tolerance interval**: a bound that, with 95 % confidence, at least 99 % of each supplier's bars exceed
(notebook 03). The capability index $C_{pk}$ (notebook 11) summarises the same question.
"""),
    code(r"""from scipy import stats
for s, x in zip(("A", "B", "C"), groups):
    lower, _ = describe.tolerance_interval(x, 0.99, 0.95, kind="lower")
    frac_below = stats.norm.cdf((355 - x.mean()) / x.std(ddof=1))
    verdict = "meets" if lower >= 355 else "does NOT demonstrate"
    print(f"supplier {s}: 99 %/95 % lower tolerance bound {lower:6.1f} MPa -> {verdict} the specification; "
          f"estimated fraction below 355 MPa {frac_below:.2%}")"""),
    md(r"""
Supplier B meets the specification with a wide margin. Supplier A meets it **only just**: its tolerance
bound lies less than 1 MPa above 355, so a small drift of its process - or a few more results - could
change the verdict; it deserves monitoring (notebook 11). Supplier C does not demonstrate conformance:
about 5 % of its bars are expected to fall below the specified minimum, even though its *mean* is 16 MPa
above it. Decisions about individual parts need tolerance intervals, not means."""),
    md(r"""
## 5. Check against the truth
The file was generated with true mean strengths of 382, 391 and 368 MPa and standard deviations of 8, 7
and 9 MPa. Comparing the cleaned estimates with these values shows what cleaning bought:
"""),
    code(r"""truth = {"A": (382, 8), "B": (391, 7), "C": (368, 9)}
naive = raw.dropna(subset=["yield_strength"]).assign(supplier=raw.supplier.str.strip().str.upper().str[-1])
for s, x in zip(("A", "B", "C"), groups):
    n_mean = naive.yield_strength[naive.supplier == s].mean()
    print(f"supplier {s}: true mean {truth[s][0]} | cleaned {x.mean():6.1f} | uncleaned (units and typo left in) {n_mean:6.1f}")"""),
    md(r"""
Without cleaning, the mixed units and the single typo would have made supplier A look far stronger and
supplier C far weaker than they are - and the specification decision would have been nonsense.

## The workflow in brief
1. Read the file's header and survey the columns before analysing anything.
2. Clean in code, logging every step; never edit the raw file.
3. Detect outliers robustly; exclude with a documented reason rather than guessing a correction.
4. Plot, then answer the **engineering** question with the right tool - here tolerance intervals, not
   means.

## Exercises
1. Instead of excluding the typing error, correct it (divide by 10). How much do supplier A's tolerance
   bound and the conclusions change?
2. Test whether supplier C's results are consistent with a normal distribution (notebook 01). Why does
   the tolerance-interval conclusion depend on this assumption?
"""),
]



# =====================================================================================================
# Industrial additions: acceptance sampling, non-normal capability, attribute agreement
NB16 = [
    md(r"""
# 16 · Acceptance sampling: incoming inspection

**Problem.** A plant receives M8 bolts in lots of 5000. Inspecting every bolt is too expensive, so a
**sample** is inspected and the whole lot is accepted or rejected on that basis. The purchasing contract
states: lots with at most 1 % defective (the *acceptable quality level*, AQL) should almost always be
accepted; lots with 5 % defective (the *lot tolerance percent defective*, LTPD) should almost always be
rejected. How many bolts must be inspected, and how many defectives can be tolerated in the sample?

Sampling cannot sort good lots from bad perfectly: every plan has a **producer's risk** $\alpha$ (rejecting
a good lot) and a **consumer's risk** $\beta$ (accepting a bad one). The *operating-characteristic (OC)
curve* shows both.
"""),
    setup_cell(["from scipy import stats", "from engstat import sampling"]),
    md("## The operating-characteristic curve"),
    code(r"""p = np.linspace(0, 0.12, 400)
fig, ax = plt.subplots()
for n, c in ((50, 1), (100, 2), (200, 4)):
    ax.plot(p*100, sampling.oc_attributes(n, c, p), label=f"n = {n}, c = {c}")
ax.step([0, 3, 3, 12], [1, 1, 0, 0], "k:", where="post", label="ideal: perfect discrimination at 3 %")
ax.set(xlabel="lot fraction defective (%)", ylabel="probability of accepting the lot"); ax.legend(); plt.show()"""),
    md(r"""
A plan inspects $n$ items and accepts the lot if at most $c$ are defective; for large lots
$P(\text{accept}) = \sum_{k \le c}\binom nk p^k(1 - p)^{n-k}$. Larger samples give steeper curves - better
discrimination - but no finite sample reaches the ideal step.

## Designing a plan from the contract
"""),
    code(r"""plan = sampling.design_single(aql=0.01, ltpd=0.05, alpha=0.05, beta=0.10)
print(plan)
print(f"P(accept | 1 % defective) = {plan.pa(0.01):.3f}   (producer's risk {1 - plan.pa(0.01):.3f})")
print(f"P(accept | 5 % defective) = {plan.pa(0.05):.3f}   (consumer's risk)")
print(f"exact for lots of 5000 (hypergeometric): {sampling.oc_attributes(plan.n, plan.c, 0.01, lot_size=5000):.3f} "
      f"and {sampling.oc_attributes(plan.n, plan.c, 0.05, lot_size=5000):.3f}")
fig, ax = plt.subplots()
ax.plot(p*100, plan.pa(p))
ax.plot([1, 5], [plan.pa(0.01), plan.pa(0.05)], "ko")
ax.annotate("AQL: producer's risk", (1, plan.pa(0.01)), xytext=(2, 0.95))
ax.annotate("LTPD: consumer's risk", (5, plan.pa(0.05)), xytext=(6, 0.15))
ax.set(xlabel="lot fraction defective (%)", ylabel="P(accept)", title=str(plan)); plt.show()"""),
    md(r"""
Meeting both risks needs a sample of about 130 bolts. For lots of 5000 the binomial model and the exact
hypergeometric model agree closely; lot size matters only when the sample is a large fraction of the lot.

## The "zero defects" trap
Plans with $c = 0$ are popular - "any defective rejects the lot" sounds strict. Compare the smallest $c = 0$
plan that protects the consumer equally well:
"""),
    code(r"""n0 = next(n for n in range(1, 1000) if sampling.oc_attributes(n, 0, 0.05) <= 0.10)
zero = sampling.SamplingPlan(n0, 0)
print(zero)
for q in (0.005, 0.01, 0.02, 0.05):
    print(f"lot {q:>5.1%} defective: P(accept) c = 0 plan {zero.pa(q):.3f} | c = {plan.c} plan {plan.pa(q):.3f}")"""),
    md(r"""
The $c = 0$ plan needs a smaller sample, but it rejects a large share of perfectly acceptable lots at the
AQL - the producer's risk is many times higher than 5 %. Strictness in the acceptance number does not buy
better protection for the consumer; it mostly punishes good suppliers.

## Rectifying inspection: what quality reaches the line?
If rejected lots are inspected 100 % and defectives replaced, the **average outgoing quality** (AOQ) can
never be very bad: bad lots get sorted, good lots pass. Its maximum, the AOQL, is a guarantee on outgoing
quality; the average total inspection (ATI) is the price.
"""),
    code(r"""rect = sampling.SamplingPlan(plan.n, plan.c, lot_size=5000)
aoql, p_worst = rect.aoql()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(p*100, rect.aoq(p)*100); a1.axhline(aoql*100, color="k", ls=":")
a1.set(xlabel="incoming fraction defective (%)", ylabel="outgoing fraction defective (%)",
       title=f"AOQL = {aoql:.2%} at {p_worst:.1%} incoming")
a2.plot(p*100, rect.ati(p)); a2.set(xlabel="incoming fraction defective (%)", ylabel="bolts inspected per lot")
plt.show()"""),
    md(r"""
Whatever the incoming quality, on average no more than the AOQL reaches production - but when the
supplier's quality is poor, the plant pays by inspecting most of every lot.

## Variables sampling: measure instead of counting
If a quantity is **measured** - here each bolt's tensile strength against a lower specification limit - a
variables plan uses the measurements themselves: accept the lot if $(\bar x - LSL)/s \ge k$. Measurements
carry more information than pass/fail, so far fewer items are needed (assuming a normal distribution):
"""),
    code(r"""for known in (True, False):
    vp = sampling.design_variables(0.01, 0.05, sigma_known=known)
    print(f"{vp}\n    P(accept) at AQL {vp.pa(0.01):.3f}, at LTPD {vp.pa(0.05):.3f}")
print(f"attributes plan for the same risks: n = {plan.n}")
vp = sampling.design_variables(0.01, 0.05)
rng = np.random.default_rng(16)
lsl = 800.0                                                  # MPa
for frac_bad in (0.01, 0.05):
    mu = lsl + stats.norm.isf(frac_bad) * 20                 # process sd 20 MPa
    acc = np.mean([(np.mean(x := rng.normal(mu, 20, vp.n)) - lsl)/np.std(x, ddof=1) >= vp.k for _ in range(20000)])
    print(f"simulated lots with {frac_bad:.0%} below LSL: accepted {acc:.3f} (OC curve {vp.pa(frac_bad):.3f})")"""),
    md(r"""
The variables plan needs a fraction of the attributes sample. The price is an assumption: the risks hold only
if the characteristic is normally distributed - for skewed characteristics (notebook 17) variables plans can
be seriously wrong. Contractual inspection normally uses standardised tables (ISO 2859-1 for attributes,
ISO 3951-1 for variables), which add switching rules between normal, tightened and reduced inspection;
the OC-curve reasoning here is what lies behind them.
"""),
]

NB17 = [
    md(r"""
# 17 · Capability for non-normal data

**Problem.** A turned shaft must have surface roughness $Ra \le 1.6\ \mu m$ (an upper limit only). Roughness is
positive and **skewed**: most parts are smooth, a few much rougher. The standard indices
($C_{pk}$, $P_{pk}$) assume a normal distribution, and their expected ppm comes from normal tails. What
happens when that assumption is wrong - and what should be done instead?

The data here are simulated from a known lognormal distribution, so every estimate can be compared with
the truth.
"""),
    setup_cell(["from scipy import stats", "from engstat import spc"]),
    code(r"""rng = np.random.default_rng(17)
true = stats.lognorm(0.35, scale=0.6)                 # median 0.6 µm
ra = true.rvs(150, random_state=rng)
usl = 1.6
true_ppm = 1e6 * true.sf(usl)
print(f"150 parts: mean {ra.mean():.3f} µm, median {np.median(ra):.3f} µm, max {ra.max():.3f} µm; "
      f"skewness {stats.skew(ra):.2f}")
print(f"true fraction above {usl} µm: {true_ppm:.0f} ppm")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.hist(ra, bins=25); a1.axvline(usl, color="C3", ls="--", label="USL"); a1.set(xlabel="Ra (µm)"); a1.legend()
stats.probplot(ra, plot=a2); a2.set_title("Normal probability plot: curved")
plt.show()"""),
    md(r"""
## The normal calculation
With only an upper limit, the index is $P_{pu} = (USL - \bar x)/(3s)$ and the expected fraction above the
limit follows from the normal tail:
"""),
    code(r"""ppu_normal = (usl - ra.mean()) / (3 * ra.std(ddof=1))
ppm_normal = 1e6 * stats.norm.sf(usl, ra.mean(), ra.std(ddof=1))
print(f"normal assumption: Ppu = {ppu_normal:.2f}, expected {ppm_normal:.1f} ppm   (truth {true_ppm:.0f} ppm)")"""),
    md(r"""
The normal model's tail is far too thin: it predicts a small fraction of the parts that are really out of
specification. A process judged "capable" on this basis can ship rough parts at a much higher rate than
claimed.

## Percentile method (ISO 22514-2)
Fit a suitable distribution and replace the normal $\pm 3\sigma$ by the fitted distribution's 0.135 % and
99.865 % quantiles, measured from the median: $P_{pu} = (USL - \text{median})/(x_{99.865} - \text{median})$.
"""),
    code(r"""pct = spc.capability_nonnormal(ra, usl=usl)             # distribution chosen by AIC
print(pct)
bc = spc.capability_nonnormal(ra, usl=usl, method="boxcox")
print(); print(bc)
print(f"\ntruth: {true_ppm:.0f} ppm")"""),
    md(r"""
Both non-normal methods estimate the nonconforming rate within a factor of two of the truth (they come out
somewhat high here), whereas the normal calculation was too low by a factor of about 60. The remaining error
is real uncertainty: an expected ppm is a statement about the far tail, estimated from 150 parts of which
only one lies above the limit. Always check the fitted distribution against the data - the tail beyond the
observed values is an extrapolation:
"""),
    code(r"""fd = getattr(stats, pct.distribution)(*pct.params)
(osm, osr), _ = stats.probplot(ra, dist=fd)
plt.plot(osm, osr, "o", ms=3); plt.plot(osm, osm, "k--", lw=1)
plt.xlabel(f"fitted {pct.distribution} quantile"); plt.ylabel("observed Ra (µm)"); plt.title("Probability plot of the fitted distribution")
plt.show()"""),
    md(r"""
## How certain is the index?
A capability index from 150 parts is itself uncertain - and for non-normal methods there is no textbook
formula. The bootstrap (notebook 04) provides an interval:
"""),
    code(r"""boot_rng = np.random.default_rng(170)
vals = [spc.capability_nonnormal(boot_rng.choice(ra, ra.size), usl=usl, dist=pct.distribution).ppu for _ in range(500)]
lo, hi = np.percentile(vals, [2.5, 97.5])
print(f"Ppu (percentile method, {pct.distribution}) = {pct.ppu:.2f}, 95 % bootstrap interval [{lo:.2f}, {hi:.2f}]")"""),
    md(r"""
## Guidelines
1. Look at the data first (histogram, probability plot). Physical bounds - roughness, flatness, runout and
   impurity levels cannot be negative - often explain the skewness.
2. Prefer a distribution suggested by physics and confirmed by a probability plot; report which one.
3. Remember that all methods extrapolate into the tail; the expected ppm is a model result, not a
   measurement, and needs many more parts than an index computed from the mean and median.
4. Report the uncertainty of the index.
"""),
]

NB18 = [
    md(r"""
# 18 · Attribute agreement: can the inspectors be trusted?

**Problem.** Welds are inspected visually and classified *pass* or *fail*. Gauge R&R (notebook 12) needs
measurements; here there are only categories. An **attribute agreement study** asks: does each inspector
give the same verdict when shown the same weld twice (repeatability)? Do the inspectors agree with each
other (reproducibility)? And do they agree with the correct verdict (from a destructive test or an expert
panel)?

**Study.** 30 welds - including deliberately borderline ones - are inspected twice, in random order, by
three inspectors. The data are simulated from a known model (each weld has a "true quality"; each
inspector has a personal threshold and some inconsistency), so the results can be interpreted against it.
"""),
    setup_cell(["from engstat import msa"]),
    code(r"""rng = np.random.default_rng(18)
quality = np.r_[rng.uniform(2, 4, 14), rng.uniform(-4, -2, 8), rng.uniform(-0.8, 0.8, 8)]  # 8 borderline welds
standard = np.where(quality > 0, "pass", "fail")
threshold = np.array([0.0, 0.0, -0.6])                  # inspector C is lenient
consistency = np.array([0.3, 0.6, 0.3])                 # inspector B is less consistent
ratings = np.empty((30, 3, 2), dtype=object)
for j in range(3):
    for t in range(2):
        seen = quality + rng.normal(0, consistency[j], 30)
        ratings[:, j, t] = np.where(seen > threshold[j], "pass", "fail")
res = msa.attribute_agreement(ratings, standard, appraisers=["A", "B", "C"])
print(res)"""),
    md(r"""
**Reading the results.** *Within*: how often an inspector gives the same verdict twice - repeatability.
*Vs standard*: how often both verdicts are also correct. *Between*: how often all six verdicts on a weld
agree. Kappa corrects the percentages for the agreement expected by chance; a common guide (AIAG) is
kappa above 0.9 excellent, 0.75-0.9 acceptable, below 0.75 in need of improvement.

## Which errors, and where?
For decisions the *type* of error matters: a good weld rejected costs money; a bad weld accepted is a
safety risk.
"""),
    code(r"""for j, name in enumerate("ABC"):
    r = ratings[:, j, :]
    false_reject = np.mean(r[standard == "pass"] == "fail")
    escape = np.mean(r[standard == "fail"] == "pass")
    print(f"inspector {name}: good welds rejected {false_reject:5.1%}, bad welds passed {escape:5.1%}")
borderline = np.abs(quality) < 1
flat = ratings.reshape(30, -1)
unanimous = np.all(flat == flat[:, :1], axis=1)
print(f"\nwelds with disagreement: {np.sum(~unanimous)}, of which borderline: {np.sum(~unanimous & borderline)}"
      f" (borderline welds in the study: {borderline.sum()})")"""),
    md(r"""
The disagreements concentrate on the borderline welds, and the lenient inspector C passes bad welds far more
often than the others. Note that C is perfectly **consistent** - 100 % agreement with themselves - and
nevertheless wrong on bad welds: repeatability is not accuracy, which is why a study needs a standard.
Inspector B is the least consistent, and makes errors in both directions. Typical remedies are **boundary samples** (a catalogue of photographs or physical
specimens at the limit), clearer acceptance criteria, and calibrating inspectors against them - then
repeating the study. A study that contains only obvious good and bad parts would have shown near-perfect
agreement and proved nothing: include borderline parts deliberately.
"""),
]


PLAN = [
    ("01_describing_data", "Describing data and checking it", ["m01_describing_data", "ex24_outliers_normality"],
     "Every analysis starts with looking at the data: typical values, spread, shape - and anything that "
     "does not belong. This notebook contrasts classical and robust statistics and shows how to check "
     "data for outliers and normality before analysing it."),
    ("02_distributions", "Distributions and the central limit theorem",
     ["m02_distributions", "ex23_distribution_fitting"],
     "Which probability distribution describes your data, and why do so many methods assume a normal "
     "distribution? The central limit theorem, distribution fitting and probability plots."),
    ("03_confidence_and_tolerance_intervals", "Confidence, prediction and tolerance intervals",
     ["m03_confidence_intervals", "ex01_strength_intervals"],
     "What a confidence interval really means, and why engineering specifications usually need a "
     "different interval: the tolerance interval."),
    ("04_bootstrap", "The bootstrap", ["m04_bootstrap", "ex02_bootstrap_particles"],
     "Confidence intervals for statistics without a textbook formula - medians, percentiles, ratios - by "
     "resampling the data."),
    ("05_hypothesis_tests", "Hypothesis tests and p-values", ["m05_hypothesis_tests"],
     "What a p-value is and is not, error rates, and the multiple-testing trap."),
    ("06_power_and_equivalence", "Power, sample size and equivalence",
     ["m06_power_and_equivalence", "ex03_sample_size", "ex04_method_comparison"],
     "Planning how many measurements you need, and showing that two methods agree - which is not the same "
     "as failing to show that they differ."),
    ("07_linear_regression", "Linear regression and diagnostics",
     ["m07_linear_regression", "ex07_longley_collinearity", "ex08_heat_transfer_correlation"],
     "Fitting straight lines and multiple-regression models, and - more importantly - checking them: "
     "residuals, influential points, collinearity."),
    ("08_calibration_and_nonlinear", "Calibration and nonlinear models",
     ["m08_calibration_nonlinear", "ex05_calibration_lod", "ex06_arrhenius"],
     "Calibration curves read backwards, detection limits, and models that are not straight lines."),
    ("09_anova", "Analysis of variance", ["m09_anova", "ex09_anova_catalysts", "ex10_two_way_machining"],
     "Comparing several groups at once without inflating false alarms, and detecting interactions."),
    ("10_design_of_experiments", "Design of experiments",
     ["m10_design_of_experiments", "ex11_factorial_filtration", "ex12_screening_fractional",
      "ex13_response_surface"],
     "Why one-factor-at-a-time fails; factorial, fractional-factorial and response-surface designs."),
    ("11_spc_and_capability", "Statistical process control and capability",
     ["m11_spc_and_capability", "ex14_xbar_r_shafts", "ex15_ewma_cusum", "ex16_attribute_charts",
      "ex17_capability"],
     "Is a process stable, and does it meet the specification? Control charts and capability indices."),
    ("12_measurement_systems", "Measurement system analysis", ["m12_measurement_systems", "ex18_gauge_rr"],
     "How much of the variation you see comes from the measurement itself: gauge R&R."),
    ("13_reliability", "Reliability and life data",
     ["m13_reliability", "ex19_weibull_bearings", "ex20_kaplan_meier", "ex25_reliability_demonstration"],
     "Weibull analysis with units that have not failed, survival curves, and demonstration tests."),
    ("14_measurement_uncertainty", "Measurement uncertainty",
     ["m14_measurement_uncertainty", "ex21_gum_density", "ex22_monte_carlo_orifice"],
     "Uncertainty budgets by the GUM method, and Monte Carlo propagation when the GUM is not enough."),
]
SECTIONS = {"05_hypothesis_tests": {"m05_hypothesis_tests": SEC05},
            "08_calibration_and_nonlinear": {"ex06_arrhenius": SEC08},
            "09_anova": {"ex10_two_way_machining": SEC09}}
EXTRA_IMPORTS = {"05_hypothesis_tests": ["from engstat import hypothesis as ht"],
                 "08_calibration_and_nonlinear": ["from engstat import regression as rg"],
                 "09_anova": ["from engstat import anova"]}
NOTEBOOKS["00_python_numpy_pandas"] = NB00
for name, title, parts, intro in PLAN:
    course(name, title, intro, parts, EXTRA_IMPORTS.get(name, ()), SECTIONS.get(name))
NOTEBOOKS["15_messy_data_to_decision"] = NB15
NOTEBOOKS["16_acceptance_sampling"] = NB16
NOTEBOOKS["17_non_normal_capability"] = NB17
NOTEBOOKS["18_attribute_agreement"] = NB18
NOTEBOOKS = dict(sorted(NOTEBOOKS.items()))


# =====================================================================================================
# Teaching layer: learning objectives, prerequisites, time, "Inside the algorithm", exercises
def _x(objectives, prereq, time, inside, exercises=(), implement=""):
    return dict(objectives=objectives, prereq=prereq, time=time, inside=inside, exercises=list(exercises),
                implement=implement)


EXTRAS["00_python_numpy_pandas"] = _x(
    ["read a data file with NumPy and with pandas", "compute summary statistics correctly (ddof=1)",
     "select and group data with boolean masks and groupby", "make simulations reproducible with seeded random numbers"],
    "basic Python (variables, lists, loops, functions)", "45 min",
    [md(r"""
## Inside the algorithm: the sample standard deviation
The formula behind `np.std(x, ddof=1)`: the average squared deviation from the mean, with $n - 1$ in the
denominator because the mean itself was estimated from the same data.
"""), code(r"""x = rho[probe == 1]
s_by_hand = np.sqrt(np.sum((x - x.mean())**2) / (x.size - 1))
print(f"by hand {s_by_hand:.10f}   numpy {x.std(ddof=1):.10f}   pandas {pd.Series(x).std():.10f}")""")],
    implement="**Implement it yourself:** write `my_summary(x)` returning a dictionary with n, mean, standard "
              "deviation, standard error, median and IQR, and check it against `describe.summary`.")

EXTRAS["01_describing_data"] = _x(
    ["compute classical and robust summaries and know when each is appropriate",
     "recognise how single wild values distort means and standard deviations",
     "check data for outliers (Grubbs) and for normality before analysing them"],
    "notebook 00", "45 min",
    [md(r"""
## Inside the algorithm: Grubbs' test
Grubbs' statistic is the largest distance from the mean in units of the standard deviation,
$G = \max|x_i - \bar x|/s$. It is compared with a critical value derived from the $t$ distribution:
"""), code(r"""from scipy import stats as st
data = np.array([10.1, 9.8, 10.3, 10.0, 9.9, 10.2, 10.1, 12.4])
n = data.size
G = np.max(np.abs(data - data.mean())) / data.std(ddof=1)
t = st.t.ppf(1 - 0.05/(2*n), n - 2)
G_crit = (n - 1)/np.sqrt(n) * np.sqrt(t**2/(n - 2 + t**2))
print(f"by hand: G = {G:.4f}, critical value {G_crit:.4f} -> {'outlier' if G > G_crit else 'no outlier'}")
print("library:", ht.grubbs(data).conclusion())""")],
    ["Add a single value ten times the median to a sample of 20 normal values. How much do the mean and "
     "standard deviation change, and how much do the median and MAD change?",
     "Grubbs' test looks for **one** outlier. Add two equally large outliers to normal data and apply the "
     "test. What happens, and why is this called *masking*?"],
    "**Implement it yourself:** write a 10 % trimmed mean (drop the lowest and highest 10 % of the sorted "
    "values, average the rest) and check it against `scipy.stats.trim_mean`.")

EXTRAS["02_distributions"] = _x(
    ["describe common engineering distributions (normal, lognormal, Weibull)",
     "explain the central limit theorem and its limits", "fit distributions and compare them with AIC",
     "read probability plots"],
    "notebooks 00-01", "60 min",
    [md(r"""
## Inside the algorithm: a normal probability plot
Sort the data, assign each value a cumulative probability (plotting position), convert those
probabilities into normal quantiles, and plot data against quantiles: normal data fall on a straight
line. SciPy uses Filliben's plotting positions:
"""), code(r"""from scipy import stats as st
x = np.sort(np.random.default_rng(1).normal(50, 5, 20))
n = x.size
p = (np.arange(1, n + 1) - 0.3175) / (n + 0.365); p[0] = 1 - 0.5**(1/n); p[-1] = 0.5**(1/n)
q = st.norm.ppf(p)
r_hand = np.corrcoef(q, x)[0, 1]
(_, _), (_, _, r_scipy) = st.probplot(x)
print(f"straightness (correlation) by hand {r_hand:.8f}, scipy.stats.probplot {r_scipy:.8f}")""")],
    ["Simulate means of $n$ = 2, 5 and 30 values from an exponential distribution (strongly skewed). How "
     "does the skewness of the means change with $n$? How large must $n$ be for the normal approximation?",
     "Draw 20 values from a Weibull distribution (shape 2) and fit normal, lognormal and Weibull "
     "distributions. Which does AIC prefer? Repeat with 200 values."],
    "**Implement it yourself:** fit a normal distribution by maximum likelihood (mean and the $n$-divisor "
    "standard deviation), compute its AIC $= 2k - 2\\ln L$ by hand, and compare with `distributions.fit_best`.")

EXTRAS["03_confidence_and_tolerance_intervals"] = _x(
    ["interpret a confidence interval correctly", "distinguish confidence, prediction and tolerance intervals",
     "choose the right interval for a specification decision"],
    "notebooks 01-02", "60 min",
    [md(r"""
## Inside the algorithm: the t confidence interval
$\bar x \pm t_{0.975,\,n-1}\, s/\sqrt n$ - the $t$ quantile replaces the normal 1.96 because $s$ is only
an estimate of $\sigma$:
"""), code(r"""from scipy import stats as st
x = np.random.default_rng(3).normal(50, 4, 8)
half = st.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
print(f"by hand [{x.mean() - half:.6f}, {x.mean() + half:.6f}]")
print(f"library [{describe.mean_ci(x)[0]:.6f}, {describe.mean_ci(x)[1]:.6f}]")""")],
    ["The t interval assumes normal data. Simulate its coverage for samples of $n$ = 8 from a strongly skewed "
     "(exponential) distribution. Is it still 95 %?",
     "Plot the two-sided 99 %/95 % tolerance factor $k$ against $n$ from 5 to 200. What value does it approach, "
     "and why can it never go below it?"],
    "**Implement it yourself:** compute a one-sided lower tolerance factor with the noncentral $t$ "
    "distribution, $k = t'_{0.95}(n-1, z_{0.99}\\sqrt n)/\\sqrt n$ (`scipy.stats.nct.ppf`), and compare with "
    "`describe.tolerance_factor(n, 0.99, 0.95, sides=1)`.")

EXTRAS["04_bootstrap"] = _x(
    ["explain the bootstrap idea: resample the data to mimic repeated experiments",
     "compute bootstrap confidence intervals for any statistic", "know when the bootstrap fails"],
    "notebooks 01-03", "45 min",
    [md(r"""
## Inside the algorithm: the percentile bootstrap
Draw many samples *with replacement* from the data, compute the statistic for each, and take the middle
95 % of those values:
"""), code(r"""x = np.random.default_rng(4).lognormal(3, 0.5, 30)
rng = np.random.default_rng(0)
medians = np.array([np.median(rng.choice(x, x.size, replace=True)) for _ in range(9999)])
lo, hi = np.percentile(medians, [2.5, 97.5])
lib = describe.bootstrap_ci(x, np.median, method="percentile")
print(f"by hand [{lo:.3f}, {hi:.3f}]   library (percentile method, same seed) [{lib[0]:.3f}, {lib[1]:.3f}]")""")],
    ["Compute a 95 % bootstrap interval for the median of 15 and of 60 values from the same lognormal "
     "distribution. How does the width scale with $n$?",
     "For a strongly skewed sample, compare percentile and BCa bootstrap intervals for the mean with the "
     "t interval. Which differ most, and why?"],
    "**Implement it yourself:** bootstrap a 95 % interval for the **ratio** of the means of two independent "
    "samples (resample each sample separately).")

EXTRAS["05_hypothesis_tests"] = _x(
    ["state what a p-value is and is not", "distinguish statistical from practical significance",
     "control false alarms when testing many hypotheses", "apply a Welch t test to real instrument data"],
    "notebooks 01-03", "60 min",
    [md(r"""
## Inside the algorithm: Welch's t test
The difference of the means divided by its standard error; the degrees of freedom follow the
Welch-Satterthwaite formula, which does not assume equal variances:
"""), code(r"""from scipy import stats as st
v1, v2 = inst1.var(ddof=1)/inst1.size, inst2.var(ddof=1)/inst2.size
t_stat = (inst1.mean() - inst2.mean()) / np.sqrt(v1 + v2)
df = (v1 + v2)**2 / (v1**2/(inst1.size - 1) + v2**2/(inst2.size - 1))
p = 2*st.t.sf(abs(t_stat), df)
r = ht.t_test_2samp(inst1, inst2)
print(f"by hand: t = {t_stat:.6f}, df = {df:.3f}, p = {p:.6e}")
print(f"library: t = {r.statistic:.6f}, df = {r.df:.3f}, p = {r.p_value:.6e}")""")],
    ["Simulate 10 000 two-sample t tests with no true difference and plot the p-values. Repeat with a true "
     "difference of 0.5 standard deviations ($n$ = 20 per group). What fraction is below 0.05 in each case?",
     "The silver instruments differ significantly. Are they nevertheless **equivalent** within ±0.5 parts "
     "per million? Use the TOST procedure (`ht.tost`)."],
    "**Implement it yourself:** a permutation test for the difference between the two silver instruments: "
    "shuffle the instrument labels 10 000 times and count how often the shuffled difference is at least as "
    "large as the observed one. Compare with the Welch p-value.")

EXTRAS["06_power_and_equivalence"] = _x(
    ["calculate power and sample size before an experiment", "explain why 'not significant' is not 'equal'",
     "demonstrate equivalence with TOST", "compare two measurement methods"],
    "notebooks 03 and 05", "60 min",
    [md(r"""
## Inside the algorithm: power from the noncentral t distribution
Under a true difference $\delta$ the t statistic follows a *noncentral* t distribution with noncentrality
$\delta/(\sigma\sqrt{2/n})$; power is its probability beyond the critical values:
"""), code(r"""from scipy import stats as st
n, delta, sd = 12, 1.0, 1.2
df = 2*n - 2
nc = delta / (sd*np.sqrt(2/n))
tc = st.t.ppf(0.975, df)
power = st.nct.sf(tc, df, nc) + st.nct.cdf(-tc, df, nc)
print(f"by hand {power:.6f}   library {ht.power_t(n, delta, sd):.6f}")""")],
    ["How many measurements per group are needed to detect a difference of 0.5 standard deviations with "
     "90 % power? Check the answer by simulation.",
     "NIST's silicon probes (notebook 09) were measured 5 times each, with a within-probe standard deviation "
     "of about 0.104 ohm·cm. What difference between two probes would have been detected with 80 % power?"],
    "**Implement it yourself:** estimate the power of the two-sample t test by simulation (e.g. 20 000 "
    "simulated experiments) and compare with `ht.power_t`.")

EXTRAS["07_linear_regression"] = _x(
    ["fit linear and multiple regression models and interpret their coefficients and uncertainties",
     "diagnose models with residuals, leverage and Cook's distance", "recognise and handle collinearity"],
    "notebooks 03 and 05; basic matrix algebra", "60-75 min",
    [md(r"""
## Inside the algorithm: least squares with matrices
With the design matrix $X$ (a column of ones and the predictors), the coefficients solve the normal
equations $X^TX\,b = X^Ty$, and their standard errors are the square roots of the diagonal of
$s^2(X^TX)^{-1}$:
"""), code(r"""from engstat import datasets
nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)
X = np.column_stack([np.ones(len(nd)), nd[:, 1]]); y = nd[:, 0]
b = np.linalg.solve(X.T @ X, X.T @ y)
s2 = np.sum((y - X @ b)**2) / (len(y) - 2)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
lib = rg.linear(nd[:, 1], y)
print("by hand:", b, se); print("library:", lib.coef, lib.se)
print("(for badly conditioned problems such as Longley, the library uses a QR decomposition instead)")""")],
    ["Fit NIST's Norris calibration data (`datasets.path(\"Norris.dat\")`) and examine leverage and Cook's "
     "distance. Are any points influential? Does removing the most influential one change the slope "
     "meaningfully?",
     "In the Longley example, remove the predictor with the largest variance inflation factor and refit. What "
     "happens to the standard errors of the remaining coefficients?"],
    "**Implement it yourself:** compute the leave-one-out (PRESS) residuals with the shortcut "
    "$e_i/(1 - h_{ii})$ from the hat matrix, and check a few of them by actually refitting without point $i$.")

EXTRAS["08_calibration_and_nonlinear"] = _x(
    ["build a calibration curve and read it backwards with a confidence interval",
     "estimate detection and quantification limits", "fit nonlinear models and judge their residuals",
     "calibrate real instruments (NIST ozone and ultrasonic data)"],
    "notebooks 03 and 07", "60-75 min",
    [md(r"""
## Inside the algorithm: reading a calibration backwards
The concentration for a new signal $y_0$ is $x_0 = (y_0 - b_0)/b_1$; its standard error combines the
scatter of the new reading(s) with the uncertainty of the fitted line:
$s_{x_0} = \frac{s}{b_1}\sqrt{\frac1m + \frac1n + \frac{(y_0 - \bar y)^2}{b_1^2 S_{xx}}}$.
"""), code(r"""from scipy import stats as st
conc = np.array([0, 2, 4, 6, 8, 10.]); sig = np.array([0.05, 2.10, 4.02, 6.11, 7.95, 10.06])
cal = rg.Calibration(conc, sig)
y0, m = 5.0, 1
b1, b0 = cal.slope, cal.intercept
s = cal.fit.sigma; n = conc.size
x0 = (y0 - b0) / b1
se = s/b1*np.sqrt(1/m + 1/n + (y0 - sig.mean())**2/(b1**2*np.sum((conc - conc.mean())**2)))
half = st.t.ppf(0.975, n - 2)*se
print(f"by hand: x0 = {x0:.5f}, 95 % interval [{x0 - half:.5f}, {x0 + half:.5f}]")
print("library:", np.round(cal.concentration(y0), 5))""")],
    ["Use NIST's ozone calibration (`Norris.dat`) backwards: what reference value corresponds to a monitor "
     "reading of 200, with a 95 % interval?",
     "Refit the Chwirut2 ultrasonic data with weights, giving each point a standard deviation proportional to "
     "its fitted response (`sigma=` in `rg.nonlinear`). Do the residuals look better? How do the parameters change?"],
    "**Implement it yourself:** compute the limit of detection as $3.3\\,s/b_1$ and the limit of "
    "quantification as $10\\,s/b_1$ for the calibration above, and compare with `cal.lod` and `cal.loq`.")

EXTRAS["09_anova"] = _x(
    ["compare several groups with one-way ANOVA and Tukey's multiple comparisons",
     "detect interactions with two-way ANOVA", "check ANOVA assumptions",
     "analyse a real measurement-comparison study (NIST silicon probes)"],
    "notebooks 05-06", "60 min",
    [md(r"""
## Inside the algorithm: the sums of squares
Total variation splits into variation *between* group means and *within* groups; $F$ compares their mean
squares. Subtracting a reference value first (here the median) changes nothing mathematically but protects
against the loss of digits when data share many leading digits:
"""), code(r"""groups_si = [si[si[:, 0] == p, 1] for p in np.unique(si[:, 0])]
shift = np.median(np.concatenate(groups_si))
g = [x - shift for x in groups_si]
grand = np.concatenate(g).mean()
ss_b = sum(x.size*(x.mean() - grand)**2 for x in g)
ss_w = sum(((x - x.mean())**2).sum() for x in g)
k, N = len(g), sum(x.size for x in g)
F = (ss_b/(k - 1)) / (ss_w/(N - k))
print(f"by hand: SS_between {ss_b:.10f}, SS_within {ss_w:.10f}, F {F:.10f}")
print(f"library: F {anova.one_way(*groups_si).f_stat:.10f}")""")],
    ["For the silicon probes, look at the Tukey comparisons and Levene's test. Is any pair of probes "
     "different? Are the variances equal?",
     "Compute the between-instrument sum of squares for NIST's silver data (`AtmWtAg.dat`) with the "
     "textbook one-pass formula $\\sum n_i\\bar x_i^2 - N\\bar x^2$ on the raw values. How many correct digits "
     "remain compared with the certified value 3.63834187500000E-09?"],
    "**Implement it yourself:** a permutation version of one-way ANOVA: shuffle the group labels 10 000 times, "
    "recompute $F$ each time, and compare the permutation p-value with the F-test p-value for the silicon probes.")

EXTRAS["10_design_of_experiments"] = _x(
    ["explain why one-factor-at-a-time experiments mislead", "analyse full and fractional factorial designs",
     "find the significant effects with Lenth's method", "fit and interpret a response surface"],
    "notebooks 07 and 09", "75 min",
    [md(r"""
## Inside the algorithm: factorial effects from contrast columns
In a two-level design each effect is the mean response at the + level minus the mean at the − level. With
coded columns of ±1 that is simply $\text{effect} = 2\,(\text{column}\cdot y)/N$; interaction columns are
products of factor columns:
"""), code(r"""from engstat import datasets
y = datasets.load("filtration")["rate"]
D = doe.full_factorial(4)
by_hand = {"A": 2*D[:, 0] @ y/16, "C": 2*D[:, 2] @ y/16, "AC": 2*(D[:, 0]*D[:, 2]) @ y/16}
lib = doe.effects(D, y, names=list("ABCD")).effects
print("by hand:", {k: round(float(v), 4) for k, v in by_hand.items()})
print("library:", {k: round(float(lib[k]), 4) for k in by_hand})""")],
    ["Using only the significant effects of the filtration experiment, write the prediction model in coded "
     "units and find the settings that maximise the filtration rate. What rate does the model predict there?",
     "The $2^{4-1}$ design with D = AB (resolution III) aliases main effects with two-factor interactions "
     "(D with AB, A with BD, ...). Run the *fold-over* (all signs reversed) as a second block and show that "
     "the combined 16 runs separate every main effect from the two-factor interactions. Then try the same "
     "with the resolution IV design D = ABC: why does the fold-over not help there?"],
    "**Implement it yourself:** compute Lenth's pseudo standard error by hand ($s_0 = 1.5\\,$median$|$effects$|$, "
    "then PSE = 1.5 median of the effects with $|$effect$| < 2.5 s_0$) and compare with `doe.effects(...).pse`.")

EXTRAS["11_spc_and_capability"] = _x(
    ["build Shewhart, EWMA and CUSUM control charts and interpret signals",
     "choose charts for attribute data", "estimate capability indices with confidence intervals",
     "separate 'is it stable?' from 'is it capable?'"],
    "notebooks 01-03", "75-90 min",
    [md(r"""
## Inside the algorithm: X-bar and R chart limits
Estimate the process standard deviation from the average subgroup range, $\hat\sigma = \bar R/d_2$; the
tabulated constants $A_2 = 3/(d_2\sqrt n)$, $D_3$ and $D_4$ turn it into control limits:
"""), code(r"""sub = np.random.default_rng(14).normal(20, 0.5, (25, 5))
xbarbar, rbar = sub.mean(axis=1).mean(), np.ptp(sub, axis=1).mean()
lcl, ucl = xbarbar - spc.A2(5)*rbar, xbarbar + spc.A2(5)*rbar
xb_chart, r_chart = spc.xbar_r(sub)
print(f"by hand: X-bar limits [{lcl:.5f}, {ucl:.5f}], R limits [{spc.D3(5)*rbar:.5f}, {spc.D4(5)*rbar:.5f}]")
# the library stores one limit per subgroup (limits vary if subgroup sizes differ); here they are all equal
print(f"library: X-bar limits [{xb_chart.lcl[0]:.5f}, {xb_chart.ucl[0]:.5f}], R limits [{r_chart.lcl[0]:.5f}, {r_chart.ucl[0]:.5f}]")""")],
    ["How many subgroups does an X-bar chart ($n$ = 5) need on average to signal a shift of 1 standard "
     "deviation of individual values? Use `spc.arl_shewhart` and confirm by simulation.",
     "How wide is the 95 % confidence interval of $C_{pk}$ for 30 parts, and for 100 parts, when the true "
     "$C_{pk}$ is 1.33? What does that mean for capability studies with few parts?"],
    "**Implement it yourself:** compute the EWMA statistic $z_i = \\lambda x_i + (1 - \\lambda) z_{i-1}$ and its "
    "time-varying control limits by hand, and compare with `spc.ewma`.")

EXTRAS["12_measurement_systems"] = _x(
    ["split observed variation into part, repeatability and reproducibility components",
     "run and interpret a crossed gauge R&R study", "judge whether a gauge is fit for purpose"],
    "notebooks 09 and 11", "45-60 min",
    [md(r"""
## Inside the algorithm: repeatability from ranges
The simplest estimate of repeatability uses the ranges of repeated measurements of the same part by the
same operator: $\sigma_{repeat} \approx \bar R/d_2$, with $d_2$ = 1.128 for pairs. Compare it with the
ANOVA estimate for simulated data with a known repeatability of 0.02:
"""), code(r"""rng = np.random.default_rng(12)
parts = rng.normal(10, 0.3, 10)
# gauge_rr expects the array layout (parts, operators, replicates) - here 10 x 3 x 2. A transposed array
# is still a valid 3D array, so the function cannot detect the mistake: always check the layout.
data = parts[:, None, None] + rng.normal(0, 0.01, (1, 3, 1)) + rng.normal(0, 0.02, (10, 3, 2))
rbar = np.ptp(data, axis=2).mean()
print(f"range method: repeatability {rbar/1.128:.4f}   (true 0.02)")
print(f"ANOVA method: repeatability {np.sqrt(msa.gauge_rr(data).variance['repeatability']):.4f}")""")],
    ["In a simulated study, give one operator a systematic bias. How do the reproducibility and %GRR change?",
     "A gauge with %GRR = 25 % of the tolerance is 'marginal'. Simulate how often it would misclassify parts "
     "whose true values are uniformly spread across the tolerance band."],
    "**Implement it yourself:** compute the variance components (repeatability, operator, operator × part, "
    "part) by hand from the two-way ANOVA mean squares, and compare with `msa.gauge_rr`.")

EXTRAS["13_reliability"] = _x(
    ["fit Weibull models to life data including suspended (unfailed) units",
     "estimate B-lives with confidence intervals", "compute Kaplan-Meier survival curves",
     "plan reliability demonstration tests"],
    "notebooks 02-03", "60-75 min",
    [md(r"""
## Inside the algorithm: the Kaplan-Meier estimate
At each failure time the survival probability is multiplied by $(1 - d/n)$, with $d$ failures among the
$n$ units still at risk; suspended units leave the risk set without a failure:
"""), code(r"""from engstat import reliability
times = np.array([12, 15, 18, 22, 22, 30, 34, 40, 41, 50.])
failed = np.array([1, 1, 0, 1, 1, 0, 1, 1, 0, 1])
S, at_risk, curve = 1.0, len(times), []
for t in np.unique(times):
    d = np.sum((times == t) & (failed == 1))
    if d:
        S *= 1 - d/at_risk
        curve.append((t, S))
    at_risk -= np.sum(times == t)
km = reliability.kaplan_meier(times, failed)
print("by hand:", [(float(t), round(float(s), 6)) for t, s in curve])
print("library:", [(float(t), round(float(s), 6)) for t, s in zip(km.time, km.survival)])""")],
    ["Refit the bearing example with more of the units suspended (unfailed) at the end of the test. How "
     "does the confidence interval of the B10 life change?",
     "Fit the bearing data assuming an exponential distribution (Weibull shape 1). How different is the "
     "predicted B10 life from the Weibull fit, and why can the exponential assumption be dangerous?"],
    "**Implement it yourself:** fit a Weibull distribution by median-rank regression: Bernard's ranks "
    "$(i - 0.3)/(n + 0.4)$, then a straight line of $\\ln(-\\ln(1 - F))$ against $\\ln t$. Compare $\\beta$ and "
    "$\\eta$ with `reliability.weibull_fit(..., method='rank_regression')` for complete data.")

EXTRAS["14_measurement_uncertainty"] = _x(
    ["build an uncertainty budget with the GUM method", "identify the dominant uncertainty contributions",
     "propagate uncertainty by Monte Carlo when the GUM approximation fails", "report results correctly"],
    "notebooks 02-03", "60 min",
    [md(r"""
## Inside the algorithm: the GUM formula
Each input contributes its sensitivity coefficient $c_i = \partial f/\partial x_i$ (here by central
differences) times its standard uncertainty; independent contributions add in quadrature:
"""), code(r"""from engstat import uncertainty
def density(m, V):
    return m / V
vals, u = {"m": 25.012, "V": 10.03}, {"m": 0.004, "V": 0.02}
contrib = {}
for k in vals:
    h = 1e-6*vals[k]
    up, dn = dict(vals), dict(vals); up[k] += h; dn[k] -= h
    contrib[k] = (density(**up) - density(**dn))/(2*h) * u[k]
u_c = np.sqrt(sum(c**2 for c in contrib.values()))
b = uncertainty.propagate(density, vals, u)
print(f"by hand: value {density(**vals):.6f}, u = {u_c:.6f}")
print(f"library: value {b.value:.6f}, u = {b.u:.6f}")""")],
    ["In the density budget above, which input dominates? By how much does the combined uncertainty fall if "
     "that input's uncertainty is halved, and if the other one is halved?",
     "For $y = x^2$ with $x$ = 0.1 ± 0.1 (normal), compare the GUM result with a Monte Carlo propagation. "
     "Why does the GUM approximation fail here?"],
    "**Implement it yourself:** Monte Carlo propagation by hand - draw 10⁶ values of each input, compute the "
    "output, and report its mean, standard deviation and shortest 95 % interval - then compare with "
    "`uncertainty.monte_carlo`.")

EXTRAS["15_messy_data_to_decision"] = _x(
    ["inspect and clean a realistic data file, logging every step", "detect outliers robustly",
     "compare suppliers statistically", "make a specification decision with tolerance intervals"],
    "notebooks 00, 01, 03, 09 and 11", "60-75 min",
    [md(r"""
## Inside the algorithm: the one-sided tolerance factor
The lower bound $\bar x - k s$ covers at least 99 % of the population with 95 % confidence when
$k = t'_{0.95}(n - 1, z_{0.99}\sqrt n)/\sqrt n$, a quantile of the noncentral $t$ distribution:
"""), code(r"""from scipy import stats as st
n = groups[2].size
k = st.nct.ppf(0.95, n - 1, st.norm.ppf(0.99)*np.sqrt(n)) / np.sqrt(n)
print(f"by hand k = {k:.6f}, library k = {describe.tolerance_factor(n, 0.99, 0.95, sides=1):.6f}")
print(f"supplier C lower bound: {groups[2].mean() - k*groups[2].std(ddof=1):.2f} MPa")""")],
    implement="**Implement it yourself:** turn the cleaning steps into one function `clean_certificates(raw)` "
              "that returns the cleaned table and the log, and check that it reproduces the results above.")


EXTRAS["16_acceptance_sampling"] = _x(
    ["read an operating-characteristic curve and state producer's and consumer's risks",
     "design a single sampling plan from AQL and LTPD", "evaluate rectifying inspection (AOQ, AOQL, ATI)",
     "compare attribute and variables sampling"],
    "notebooks 02 (binomial distribution) and 05 (error types)", "60 min",
    [md(r"""
## Inside the algorithm: designing the plan
For each acceptance number $c = 0, 1, 2, \ldots$ find the smallest $n$ that protects the consumer
($P_a(LTPD) \le \beta$); the first $c$ whose plan also protects the producer ($P_a(AQL) \ge 1 - \alpha$) gives
the smallest sample:
"""), code(r"""def oc(n, c, q):
    return sum(stats.binom.pmf(k, n, q) for k in range(c + 1))
for c in range(10):
    n = c + 1
    while oc(n, c, 0.05) > 0.10:
        n += 1
    ok = oc(n, c, 0.01) >= 0.95
    print(f"c = {c}: smallest n protecting the consumer {n:>3}, producer protected: {ok}")
    if ok:
        break
print("library:", sampling.design_single(0.01, 0.05))""")],
    ["For the plan $n$ = 132, $c$ = 3, compare the OC curve for lots of 200 and of 5000 bolts "
     "(`lot_size=`). When does the lot size matter?",
     "The supplier improves from 1 % to 0.3 % defective. How much less often are lots rejected, and how many "
     "bolts per lot does the plant inspect on average (lots of 5000, rectifying inspection)?"],
    "**Implement it yourself:** compute the AOQ curve for the plan by hand from its definition "
    "AOQ = $p\\,P_a(p)(N - n)/N$ with the binomial $P_a$, find its maximum on a fine grid, and compare with "
    "`SamplingPlan(132, 3).aoql(5000)`.")

EXTRAS["17_non_normal_capability"] = _x(
    ["recognise when normal capability indices mislead", "compute capability with the percentile method and "
     "with a Box-Cox transformation", "check the fitted distribution and quantify the uncertainty of an index"],
    "notebooks 02 (distribution fitting), 04 (bootstrap) and 11 (capability)", "60 min",
    [md(r"""
## Inside the algorithm: the percentile index for a lognormal fit
For a lognormal distribution with shape $s$ and median $m$ the quantiles are $m\,e^{s z}$, so the
0.135 % and 99.865 % points are $m\,e^{\mp 3s}$ and $P_{pu} = (USL - m)/(m e^{3s} - m)$:
"""), code(r"""s, loc, m = stats.lognorm.fit(ra, floc=0)
ppu_hand = (usl - m) / (m*np.exp(3*s) - m)
lib = spc.capability_nonnormal(ra, usl=usl, dist="lognorm")
print(f"by hand: Ppu = {ppu_hand:.6f}   library (lognormal fit): {lib.ppu:.6f}")""")],
    ["Repeat the analysis with only 30 parts, many times (e.g. 300 simulated samples from the same "
     "distribution). How variable is the percentile-method $P_{pu}$? And the expected ppm?",
     "Fit a Weibull distribution instead of the lognormal to the 150 parts (`dist=\"weibull_min\"`). How much "
     "do $P_{pu}$ and the expected ppm change? What does that say about tail extrapolation?"],
    "**Implement it yourself:** find the Box-Cox $\\lambda$ by maximising the log-likelihood "
    "(`scipy.stats.boxcox_llf`) over a grid of $\\lambda$ values, transform data and limit, compute "
    "$P_{pu}$, and compare with `method=\"boxcox\"`.")

EXTRAS["18_attribute_agreement"] = _x(
    ["plan an attribute agreement study (parts, trials, borderline cases)",
     "compute and interpret within-, between- and against-standard agreement",
     "use kappa to correct agreement for chance", "separate false rejects from escapes"],
    "notebooks 05 and 12", "45-60 min",
    [md(r"""
## Inside the algorithm: Cohen's kappa
Kappa compares the observed agreement $p_o$ with the agreement $p_e$ expected by chance from each rater's
category frequencies: $\kappa = (p_o - p_e)/(1 - p_e)$. For inspector A against the standard (both trials):
"""), code(r"""a = ratings[:, 0, :].ravel().astype(str)
s = np.repeat(standard, 2)
po = np.mean(a == s)
pe = sum(np.mean(a == c) * np.mean(s == c) for c in ("pass", "fail"))
print(f"observed agreement {po:.4f}, chance agreement {pe:.4f}, kappa by hand {(po - pe)/(1 - pe):.4f}")
print(f"library: {res.vs_standard[0][6]:.4f}")""")],
    ["**The kappa paradox.** Simulate a study in which 95 % of the parts are good and two inspectors agree on "
     "97 % of them. Compute the percent agreement and kappa. Why can kappa be low when agreement is high?",
     "How many parts are needed so that the 95 % confidence interval of an inspector's percent agreement is "
     "at most ±10 percentage points wide, if the true agreement is about 90 %?"],
    "**Implement it yourself:** compute Fleiss' kappa for the between-inspector agreement by hand from the "
    "table of how many of the six verdicts on each weld were *pass* and *fail*, and compare with the library.")


def apply_extras(name, cells):
    ex = EXTRAS[name]
    header = md("**What you will learn**\n" + "\n".join(f"- {o}" for o in ex["objectives"])
                + f"\n\n**Before you start:** {ex['prereq']}  ·  **Time:** about {ex['time']}")
    cells = [cells[0], header] + list(cells[1:])
    idx = [i for i, c in enumerate(cells) if c.cell_type == "markdown" and "## Exercises" in c.source]
    if idx:                                   # notebooks with their own exercises cell: append the task
        i = idx[0]
        n_items = len(re.findall(r"^\d+\. ", cells[i].source, flags=re.M))
        cells[i] = md(cells[i].source.rstrip() + f"\n{n_items + 1}. {ex['implement']}")
        return cells[:i] + list(ex["inside"]) + cells[i:]
    items = ex["exercises"] + [ex["implement"]]
    exercises = md("## Exercises\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1)))
    return cells + list(ex["inside"]) + [exercises]


def write_all(run: bool = True, only=()):
    import nbclient

    for name, cells in NOTEBOOKS.items():
        if only and not name.startswith(tuple(only)):
            continue
        cells = apply_extras(name, cells)
        nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                "language": "python"},
                                                 "language_info": {"name": "python"}})
        if run:
            nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                    resources={"metadata": {"path": str(HERE)}}).execute()
        nbformat.write(nb, HERE / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    write_all(run="--no-run" not in sys.argv, only=[a for a in sys.argv[1:] if not a.startswith("--")])
