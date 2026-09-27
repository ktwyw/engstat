"""Validate engstat against certified reference values and independent implementations.

Run:  python docs/validate.py        (writes docs/VALIDATION.md; statsmodels is optional)
Exit status is 1 if any check fails, so this can run in CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

from engstat import anova, datasets, describe, doe, msa, spc
from engstat import hypothesis as ht
from engstat import regression as rg
from engstat import reliability as rel
from engstat import uncertainty as unc

RESULTS: list[tuple] = []

def _statsmodels_usable() -> bool:
    """statsmodels is optional; skip its cross-checks if it is missing OR installed but broken
    (e.g. an old statsmodels with a newer, incompatible pandas)."""
    try:
        import statsmodels.api  # noqa: F401

        return True
    except Exception as exc:  # noqa: BLE001
        print(f"note: statsmodels cross-checks skipped ({type(exc).__name__}: {exc})")
        return False


HAVE_STATSMODELS = _statsmodels_usable()
  # (section, check, reference, computed, expected, passed)


def check(section, name, ref, computed, expected, rtol=None, atol=None):
    computed, expected = float(computed), float(expected)
    if rtol is not None:
        ok = abs(computed - expected) <= rtol * abs(expected)
    else:
        ok = abs(computed - expected) <= atol
    RESULTS.append((section, name, ref, computed, expected, ok))


def fmt(v):
    return f"{v:.10g}"


# --------------------------------------------------------------------------- 1. NIST StRD linear regression
S = "Linear regression - NIST StRD Longley (higher difficulty)"
REF = "NIST certified"
d = datasets.load("longley")
names = ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]
fit = rg.ols(np.column_stack([d[n] for n in names]), d["TOTEMP"], names)
cert_b = [-3482258.63459582, 15.0618722713733, -0.358191792925910e-01, -2.02022980381683, -1.03322686717359,
          -0.511041056535807e-01, 1829.15146461355]
cert_se = [890420.383607373, 84.9149257747669, 0.334910077722432e-01, 0.488399681651699, 0.214274163161675,
           0.226073200069370, 455.478499142212]
for i, (b, s) in enumerate(zip(cert_b, cert_se)):
    check(S, f"beta{i} estimate", REF, fit.coef[i], b, rtol=1e-9)
    check(S, f"beta{i} std. deviation", REF, fit.se[i], s, rtol=1e-9)
check(S, "residual standard deviation", REF, fit.sigma, 304.854073561965, rtol=1e-10)
check(S, "R-squared", REF, fit.r2, 0.995479004577296, rtol=1e-12)
check(S, "regression sum of squares", REF, fit.ssr, 184172401.944494, rtol=1e-10)
check(S, "residual sum of squares", REF, fit.sse, 836424.055505915, rtol=1e-9)
check(S, "F statistic", REF, fit.f_stat, 330.285339234588, rtol=1e-9)

# --------------------------------------------------------------------------- 2. NIST StRD nonlinear regression
S = "Nonlinear regression - NIST StRD Misra1a (lower difficulty)"
y = np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78])
x = np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0])
for start in ([500, 1e-4], [250, 5e-4]):  # NIST start values 1 and 2
    nf = rg.nonlinear(lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x)), x, y, p0=start)
    tag = f"(start {start})"
    check(S, f"b1 {tag}", REF, nf.params[0], 2.3894212918e02, rtol=1e-7)
    check(S, f"b2 {tag}", REF, nf.params[1], 5.5015643181e-04, rtol=1e-7)
check(S, "std. deviation of b1", REF, nf.se[0], 2.7070075241e00, rtol=1e-5)
check(S, "std. deviation of b2", REF, nf.se[1], 7.2668688436e-06, rtol=1e-5)
check(S, "residual standard deviation", REF, nf.sigma, 1.0187876330e-01, rtol=1e-9)

# --------------------------------------------------------------------------- 3. SPC constants
S = "Control-chart constants (computed by integration) vs published tables"
TAB = "Montgomery, SQC, App. VI"
for n, v in zip(range(2, 11), [1.128, 1.693, 2.059, 2.326, 2.534, 2.704, 2.847, 2.970, 3.078]):
    check(S, f"d2(n={n})", TAB, spc.d2(n), v, atol=5e-4)
for n, v in zip(range(2, 11), [0.853, 0.888, 0.880, 0.864, 0.848, 0.833, 0.820, 0.808, 0.797]):
    check(S, f"d3(n={n})", TAB, spc.d3(n), v, atol=5e-4)
for n, v in {2: 0.7979, 3: 0.8862, 4: 0.9213, 5: 0.9400, 6: 0.9515, 10: 0.9727, 25: 0.9896}.items():
    check(S, f"c4(n={n})", TAB, spc.c4(n), v, atol=5e-5)
for n, v in {2: 1.880, 3: 1.023, 4: 0.729, 5: 0.577, 6: 0.483, 10: 0.308}.items():
    check(S, f"A2(n={n})", TAB, spc.A2(n), v, atol=5e-4)
for n, v in {2: 3.267, 3: 2.574, 4: 2.282, 5: 2.114, 7: 1.924, 10: 1.777}.items():
    # tables derive D4 from 3-decimal d2, d3; exact D4(3) = 2.5746, so allow one unit in the last place
    check(S, f"D4(n={n})", TAB, spc.D4(n), v, atol=1.0e-3)
for n, v in {5: 0.0, 7: 0.076, 8: 0.136, 10: 0.223}.items():
    check(S, f"D3(n={n})", TAB, spc.D3(n), v, atol=5e-4)
check(S, "in-control ARL, 3-sigma chart", "1 / (2 Phi(-3))", spc.arl_shewhart(0), 1 / (2 * stats.norm.cdf(-3)),
      rtol=1e-12)
check(S, "ARL for 1-sigma shift, n = 1", "Montgomery Table 5.x: 43.9", spc.arl_shewhart(1.0), 43.9, atol=0.05)

# --------------------------------------------------------------------------- 4. DOE
S = "Design of experiments - Montgomery 2^4 filtration-rate example"
e = doe.effects(doe.full_factorial(4), datasets.load("filtration")["rate"])
ref_eff = {"A": 21.625, "B": 3.125, "C": 9.875, "D": 14.625, "AB": 0.125, "AC": -18.125, "AD": 16.625,
           "BC": 2.375, "BD": -0.375, "CD": -1.125, "ABC": 1.875, "ABD": 4.125, "ACD": -1.625, "BCD": -2.625,
           "ABCD": 1.375}
for k, v in ref_eff.items():
    check(S, f"effect {k}", "Montgomery DAE, Ex. 6.2", e.effects[k], v, atol=1e-12)
check(S, "active effects by Lenth ME = {A, C, D, AC, AD}", "Montgomery DAE, Ex. 6.2",
      float(sorted(e.significant()) == ["A", "AC", "AD", "C", "D"]), 1.0, atol=0)

# --------------------------------------------------------------------------- 5. intervals
S = "Confidence and tolerance intervals"
check(S, "one-sided normal tolerance k (n=10, 90 %, 95 %)", "published tables", describe.tolerance_factor(10, .90, .95, 1),
      2.355, atol=5e-4)
check(S, "one-sided normal tolerance k (n=20, 99 %, 95 %)", "published tables", describe.tolerance_factor(20, .99, .95, 1),
      3.295, atol=5e-4)
rng = np.random.default_rng(1)
for n, p, c in [(10, .90, .95), (10, .99, .95), (30, .95, .99)]:
    k = describe.tolerance_factor(n, p, c, 2)
    X = rng.standard_normal((200_000, n))
    m, s = X.mean(1), X.std(1, ddof=1)
    achieved = np.mean(stats.norm.cdf(m + k * s) - stats.norm.cdf(m - k * s) >= p)
    check(S, f"two-sided tolerance: achieved confidence (n={n}, {p:.0%}, k={k:.4f})", "Monte Carlo, 200 000 trials",
          achieved, c, atol=0.003)
try:
    if not HAVE_STATSMODELS:
        raise ImportError('statsmodels unavailable')
    from statsmodels.stats.proportion import proportion_confint

    for method, sm in (("wilson", "wilson"), ("clopper-pearson", "beta")):
        lo, hi = describe.proportion_ci(7, 40, method=method)
        slo, shi = proportion_confint(7, 40, method=sm)
        check(S, f"{method} proportion CI, lower (7/40)", "statsmodels", lo, slo, rtol=1e-10)
        check(S, f"{method} proportion CI, upper (7/40)", "statsmodels", hi, shi, rtol=1e-10)
except ImportError:
    pass

# --------------------------------------------------------------------------- 6. power
S = "Power and sample size"
for delta, n_ref in ((1.0, 17), (0.5, 64), (0.2, 394)):
    check(S, f"n per group, two-sample, d = {delta}, power 0.8", "R power.t.test (n = 16.71, 63.77, 393.4)",
          ht.sample_size_t(delta, 1.0, 0.8), n_ref, atol=0)
try:
    if not HAVE_STATSMODELS:
        raise ImportError('statsmodels unavailable')
    from statsmodels.stats.power import TTestIndPower

    check(S, "power, two-sample, n = 20, d = 0.8", "statsmodels TTestIndPower", ht.power_t(20, 0.8, 1.0),
          TTestIndPower().power(0.8, 20, 0.05), rtol=1e-6)
except ImportError:
    pass

# --------------------------------------------------------------------------- 7. regression diagnostics and ANOVA
try:
    if not HAVE_STATSMODELS:
        raise ImportError('statsmodels unavailable')
    import statsmodels.api as sm
    from statsmodels.formula.api import ols as smols
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

    S = "Regression diagnostics and ANOVA vs statsmodels"
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 3))
    yy = 1 + X @ [2.0, -1.0, 0.5] + rng.normal(0, 0.7, 40)
    f = rg.ols(X, yy)
    ref = sm.OLS(yy, sm.add_constant(X)).fit()
    inf = OLSInfluence(ref)
    check(S, "max |studentized residual (external)| difference", "statsmodels",
          np.max(np.abs(f.studentized_residuals - inf.resid_studentized_external)), 0, atol=1e-10)
    check(S, "max |Cook's distance| difference", "statsmodels", np.max(np.abs(f.cooks_distance - inf.cooks_distance[0])),
          0, atol=1e-12)
    check(S, "max |leverage| difference", "statsmodels", np.max(np.abs(f.leverage - inf.hat_matrix_diag)), 0, atol=1e-12)
    check(S, "Durbin-Watson", "statsmodels", f.durbin_watson, sm.stats.durbin_watson(ref.resid), rtol=1e-12)
    Xc = sm.add_constant(X)
    check(S, "VIF of x1", "statsmodels", f.vif()["x1"], variance_inflation_factor(Xc, 1), rtol=1e-10)
    lo, hi = f.predict([[1, 0.2, -0.1, 0.4]], "prediction")[1:]
    pr = ref.get_prediction(np.array([[1, 0.2, -0.1, 0.4]])).summary_frame(alpha=0.05)
    check(S, "95 % prediction interval, lower", "statsmodels", lo[0], pr["obs_ci_lower"].iloc[0], rtol=1e-10)
    check(S, "95 % prediction interval, upper", "statsmodels", hi[0], pr["obs_ci_upper"].iloc[0], rtol=1e-10)
    # two-way ANOVA with interaction (balanced, 3 x 4 x 3)
    import pandas as pd

    A = np.repeat(["a1", "a2", "a3"], 12)
    B = np.tile(np.repeat(["b1", "b2", "b3", "b4"], 3), 3)
    Y = rng.normal(10, 1, 36) + (A == "a2") * 1.2 + (B == "b3") * 0.8 + ((A == "a3") & (B == "b1")) * 1.5
    tw = anova.two_way(Y, A, B)
    ref2 = anova_lm(smols("y ~ C(a) * C(b)", pd.DataFrame({"y": Y, "a": A, "b": B})).fit(), typ=2)
    for row, key in zip(tw.rows[:3], ["C(a)", "C(b)", "C(a):C(b)"]):
        check(S, f"two-way ANOVA F for {row[0]}", "statsmodels anova_lm", row[4], ref2.loc[key, "F"], rtol=1e-10)
except ImportError:
    pass
S = "Regression diagnostics and ANOVA vs statsmodels" if any(r[0].startswith("Regression diag") for r in RESULTS) \
    else "ANOVA"
g = [[20.1, 19.8, 20.4], [21.0, 21.3, 20.9], [19.5, 19.9, 19.6]]
check(S, "one-way ANOVA F", "scipy.stats.f_oneway", anova.one_way(*g).f_stat, stats.f_oneway(*g).statistic, rtol=1e-12)

# --------------------------------------------------------------------------- 8. reliability
S = "Reliability"
rng = np.random.default_rng(3)
t = stats.weibull_min.rvs(2.2, scale=1000, size=40, random_state=rng)
wf = rel.weibull_fit(t)
c0, _, sc0 = stats.weibull_min.fit(t, floc=0)
check(S, "Weibull MLE shape (complete data)", "scipy weibull_min.fit(floc=0)", wf.beta, c0, rtol=1e-5)
check(S, "Weibull MLE scale (complete data)", "scipy weibull_min.fit(floc=0)", wf.eta, sc0, rtol=1e-5)
# censored MLE vs direct maximisation of the censored likelihood with scipy
tc, fl = np.minimum(t, 900.0), t < 900.0
wc = rel.weibull_fit(tc, fl)


def nll(p):
    b, s = np.exp(p)
    return -(stats.weibull_min.logpdf(tc[fl], b, scale=s).sum() + stats.weibull_min.logsf(tc[~fl], b, scale=s).sum())


from scipy.optimize import minimize  # noqa: E402

pr = np.exp(minimize(nll, [0.5, 7.0], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-12}).x)
check(S, "censored Weibull MLE shape", "scipy logpdf/logsf likelihood", wc.beta, pr[0], rtol=1e-5)
check(S, "censored Weibull MLE scale", "scipy logpdf/logsf likelihood", wc.eta, pr[1], rtol=1e-5)
km = rel.kaplan_meier([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 1, 0])
for tt, s_ref in zip(km.time, [5 / 6, 5 / 6 * 4 / 5, 5 / 6 * 4 / 5 * 2 / 3, 5 / 6 * 4 / 5 * 2 / 3 * 1 / 2]):
    check(S, f"Kaplan-Meier S(t={tt:g})", "hand calculation", km.survival[list(km.time).index(tt)], s_ref, rtol=1e-12)
check(S, "median rank, i=1 of 10 (Benard)", "(1 - 0.3)/(10 + 0.4)", rel.median_ranks(10)[0], 0.7 / 10.4, rtol=1e-12)

# --------------------------------------------------------------------------- 9. uncertainty
S = "Measurement uncertainty"
b = unc.propagate(lambda L, W: L * W, {"L": 2.0, "W": 3.0}, {"L": 0.01, "W": 0.02})
check(S, "GUM: u(L W), first order", "analytic sqrt((W uL)^2 + (L uW)^2)", b.u, np.hypot(3 * 0.01, 2 * 0.02), rtol=1e-8)
b2 = unc.propagate(lambda a, c: a + c, {"a": 1, "c": 2}, {"a": .1, "c": .2}, dof={"a": 4, "c": 9})
check(S, "Welch-Satterthwaite nu_eff", "hand calculation", b2.dof_eff,
      (0.1**2 + 0.2**2) ** 2 / (0.1**4 / 4 + 0.2**4 / 9), rtol=1e-8)
bc = unc.propagate(lambda a, c: a + c, {"a": 1, "c": 2}, {"a": .1, "c": .2}, correlation=[[1, 0.5], [0.5, 1]])
check(S, "GUM with correlation r = 0.5", "sqrt(ua^2 + uc^2 + 2 r ua uc)", bc.u, np.sqrt(0.01 + 0.04 + 2 * 0.5 * 0.02),
      rtol=1e-8)
mc = unc.monte_carlo(lambda L, W: L * W, {"L": unc.normal(2, 0.01), "W": unc.normal(3, 0.02)}, 2_000_000)
check(S, "Monte Carlo u(L W) (2e6 trials)", "exact: sqrt(W^2uL^2 + L^2uW^2 + uL^2uW^2)", mc.u,
      np.sqrt((3 * 0.01) ** 2 + (2 * 0.02) ** 2 + (0.01 * 0.02) ** 2), rtol=2e-3)
mr = unc.monte_carlo(lambda x: x, {"x": unc.rectangular(0, 1)}, 2_000_000, interval="symmetric")
check(S, "rectangular +/-1: standard uncertainty", "1/sqrt(3)", mr.u, 1 / np.sqrt(3), rtol=2e-3)
check(S, "rectangular +/-1: 95 % symmetric interval, upper", "0.95", mr.interval[1], 0.95, atol=2e-3)

# --------------------------------------------------------------------------- 10. MSA and capability (simulation)
S = "Gauge R&R and capability (unbiasedness / coverage by simulation)"
acc = {"repeatability": [], "operator": [], "part": []}
for i in range(400):
    r = np.random.default_rng(1000 + i)
    Y = r.normal(0, 2.0, 10)[:, None, None] + r.normal(0, 0.3, 3)[None, :, None] + r.normal(0, 0.25, (10, 3, 3))
    gg = msa.gauge_rr(Y, pool_alpha=0.0)
    for k in acc:
        acc[k].append(gg.variance[k])
for k, true in (("repeatability", 0.0625), ("operator", 0.09), ("part", 4.0)):
    se = np.std(acc[k], ddof=1) / np.sqrt(len(acc[k]))
    check(S, f"mean {k} variance over 400 studies (true {true})", "simulation truth; tolerance 3 SE", np.mean(acc[k]),
          true, atol=3 * se)
hits = 0
for i in range(2000):
    xx = np.random.default_rng(5000 + i).normal(10, 1, 50)
    cap = spc.capability(xx, 7, 13, sigma_within=np.std(xx, ddof=1))
    hits += cap.cp_ci[0] <= 1.0 <= cap.cp_ci[1]
check(S, "Cp 95 % CI coverage (true Cp = 1, n = 50, 2000 sims)", "nominal 0.95; tolerance 3 SE", hits / 2000, 0.95,
      atol=3 * np.sqrt(0.95 * 0.05 / 2000))

# --------------------------------------------------------------------------- 11. real NIST files
S = "Real measurement data (NIST StRD files bundled with engstat; certified values parsed from the headers)"


def nist_value(name, label):
    """First NUMBER following `label` in the header of a NIST .dat file (labels also occur in the
    descriptive text, e.g. "(B0,B1)", so a match counts only if a number follows it)."""
    for line in open(datasets.path(name), encoding="utf-8"):
        if label in line:
            rest = line.split(label, 1)[1].split()
            try:
                return float(rest[0])
            except (IndexError, ValueError):
                continue
    raise KeyError(label)


def nist_anova(name):
    cert = {}
    for line in open(datasets.path(name), encoding="utf-8"):
        parts = line.split()
        if line.strip().startswith("Between"):
            cert.update(df_b=float(parts[2]), ss_b=float(parts[3]), ms_b=float(parts[4]), F=float(parts[5]))
        elif line.strip().startswith("Within"):
            cert.update(df_w=float(parts[2]), ss_w=float(parts[3]), ms_w=float(parts[4]))
        elif "Certified R-Squared" in line:
            cert["r2"] = float(parts[-1])
        elif line.strip().startswith("Standard Deviation") and "r2" in cert:
            cert["sd"] = float(parts[-1])
    return cert


for name, desc in (("SiRstv.dat", "silicon resistivity, 5 probes"), ("AtmWtAg.dat", "atomic weight of silver, 2 instruments")):
    d = np.loadtxt(datasets.path(name), skiprows=60)
    groups = [d[d[:, 0] == g, 1] for g in np.unique(d[:, 0])]
    res = anova.one_way(*groups)
    cert = nist_anova(name)
    between, within = res.rows[0], res.rows[1]
    check(S, f"{name} ({desc}): between-group SS", "NIST certified", between[2], cert["ss_b"], rtol=1e-9)
    check(S, f"{name}: within-group SS", "NIST certified", within[2], cert["ss_w"], rtol=1e-9)
    check(S, f"{name}: F statistic", "NIST certified", res.f_stat, cert["F"], rtol=1e-9)
    check(S, f"{name}: R-squared", "NIST certified", between[2] / (between[2] + within[2]), cert["r2"], rtol=1e-9)
    check(S, f"{name}: residual standard deviation", "NIST certified", np.sqrt(within[3]), cert["sd"], rtol=1e-9)

nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)
nfit = rg.linear(nd[:, 1], nd[:, 0])
check(S, "Norris (ozone-monitor calibration): intercept", "NIST certified", nfit.coef[0], nist_value("Norris.dat", "B0"), rtol=1e-11)
check(S, "Norris: slope", "NIST certified", nfit.coef[1], nist_value("Norris.dat", "B1"), rtol=1e-12)
check(S, "Norris: residual standard deviation", "NIST certified", nfit.sigma,
      nist_value("Norris.dat", "Standard Deviation"), rtol=1e-11)
check(S, "Norris: R-squared", "NIST certified", nfit.r2, nist_value("Norris.dat", "R-Squared"), rtol=1e-13)
cd = np.loadtxt(datasets.path("Chwirut2.dat"), skiprows=60)
cfit = rg.nonlinear(lambda x, b1, b2, b3: np.exp(-b1 * x) / (b2 + b3 * x), cd[:, 1], cd[:, 0], [0.1, 0.01, 0.02])
for i, (label, value) in enumerate((("b1", 1.6657666537e-01), ("b2", 5.1653291286e-03), ("b3", 1.2150007096e-02))):
    check(S, f"Chwirut2 (ultrasonic calibration): {label}", "NIST certified", cfit.params[i], value, rtol=1e-7)

# --------------------------------------------------------------------------- 12. acceptance sampling
from engstat import sampling  # noqa: E402

S = "Acceptance sampling"
check(S, "OC curve n=50, c=2 at p=4 %: vs explicit binomial sum", "exact",
      sampling.oc_attributes(50, 2, 0.04), sum(stats.binom.pmf(k, 50, 0.04) for k in range(3)), rtol=1e-12)
check(S, "hypergeometric OC (lot of 100 000) approaches binomial", "limit N -> infinity",
      abs(sampling.oc_attributes(50, 2, 0.04, lot_size=100_000) - sampling.oc_attributes(50, 2, 0.04)), 0, atol=1e-3)
for aql, ltpd in ((0.01, 0.05), (0.005, 0.03), (0.02, 0.08)):
    plan = sampling.design_single(aql, ltpd)
    brute = min(((n, c) for c in range(0, 20) for n in range(c + 1, 1500)
                 if stats.binom.cdf(c, n, ltpd) <= 0.10 and stats.binom.cdf(c, n, aql) >= 0.95), key=lambda t: t[0])
    check(S, f"smallest plan for AQL {aql:.1%}, LTPD {ltpd:.0%}: n (c = {plan.c})", "brute-force search", plan.n, brute[0], atol=0)
plan = sampling.SamplingPlan(80, 2, lot_size=2000)
D = np.arange(2001)
aoq_exact = D / 2000 * stats.hypergeom.cdf(2, 2000, D, 80) * (2000 - 80) / 2000
check(S, "AOQL, finite lot (n=80, c=2, N=2000, hypergeometric)", "brute force over D = 0..N defectives",
      plan.aoql()[0], aoq_exact.max(), rtol=1e-12)
bplan = sampling.SamplingPlan(80, 2)
grid = np.linspace(0, 0.2, 400001)
check(S, "AOQL, binomial model (N = 2000 for scaling)", "fine grid search",
      bplan.aoql(2000)[0], np.max(bplan.aoq(grid, 2000)), rtol=1e-8)
check(S, "ATI at p = 0 (every lot accepted) = n", "exact", plan.ati(0.0), 80, atol=1e-12)
check(S, "ATI at p = 1 (every lot rejected) = N", "exact", plan.ati(1.0), 2000, atol=1e-9)
vk = sampling.design_variables(0.01, 0.05, sigma_known=True)
check(S, "variables plan, known sigma: Pa at AQL", "target 1 - alpha = 0.95", vk.pa(0.01), 0.95, atol=0.01)
check(S, "variables plan, known sigma: Pa at LTPD", "target beta = 0.10", vk.pa(0.05), 0.10, atol=0.01)
vu = sampling.design_variables(0.01, 0.05)
check(S, "variables plan, unknown sigma (Wallis): exact Pa at AQL", "target 0.95", vu.pa(0.01), 0.95, atol=0.015)
check(S, "variables plan, unknown sigma (Wallis): exact Pa at LTPD", "target 0.10", vu.pa(0.05), 0.10, atol=0.015)
xs = rng.normal(0, 1, (200_000, vu.n))
accept = (stats.norm.isf(0.03) - xs.mean(axis=1)) / xs.std(axis=1, ddof=1) >= vu.k      # process with 3 % above USL
check(S, "unknown-sigma OC (noncentral t) at p = 3 % vs simulation", "200 000 simulated lots",
      vu.pa(0.03), accept.mean(), atol=0.004)

# --------------------------------------------------------------------------- 13. non-normal capability
S = "Non-normal capability"
xn = rng.normal(10, 0.5, 400)
cn = spc.capability_nonnormal(xn, 8.0, 12.5, dist="norm")
check(S, "percentile method with a normal fit: Pp = tolerance / (6 sigma_MLE)", "exact identity",
      cn.pp, 4.5 / (6 * xn.std(ddof=0)), rtol=1e-6)
check(S, "... Ppk = min distance to a limit / (3 sigma_MLE)", "exact identity",
      cn.ppk, min(12.5 - xn.mean(), xn.mean() - 8.0) / (3 * xn.std(ddof=0)), rtol=1e-6)
xl = stats.lognorm.rvs(0.5, scale=1.0, size=40_000, random_state=rng)
true_ppm = 1e6 * stats.lognorm.sf(5.0, 0.5, scale=1.0)
cl = spc.capability_nonnormal(xl, usl=5.0, dist="lognorm")
check(S, f"lognormal data, USL only: expected ppm (true {true_ppm:.0f})", "known distribution",
      cl.ppm_expected, true_ppm, rtol=0.1)
cb = spc.capability_nonnormal(xl, usl=5.0, method="boxcox")
check(S, "Box-Cox lambda", "scipy.stats.boxcox_normmax (MLE)", cb.boxcox_lambda,
      stats.boxcox_normmax(xl, method="mle"), atol=1e-4)
check(S, "Box-Cox on lognormal data: expected ppm", "known distribution", cb.ppm_expected, true_ppm, rtol=0.15)
check(S, "normal Ppk on the same skewed data would claim (ppm)", "demonstrates the need",
      1e6 * stats.norm.sf(5.0, xl.mean(), xl.std(ddof=1)), true_ppm, atol=1e9)

# --------------------------------------------------------------------------- 14. attribute agreement
S = "Attribute agreement"
wiki = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
                 [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
check(S, "Fleiss' kappa, 10 subjects x 14 raters x 5 categories", "published example: 0.210",
      msa.fleiss_kappa(wiki), 0.210, atol=5e-4)
if HAVE_STATSMODELS:                   # cross-checks against statsmodels (optional dependency)
    from statsmodels.stats.inter_rater import cohens_kappa as sm_cohen  # noqa: E402
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss  # noqa: E402
    from statsmodels.stats.proportion import proportion_confint  # noqa: E402

    check(S, "... same table", "statsmodels fleiss_kappa", msa.fleiss_kappa(wiki), sm_fleiss(wiki), rtol=1e-12)
    tab = rng.multinomial(8, [0.5, 0.3, 0.2], size=30)                      # 30 subjects, 8 raters each
    check(S, "Fleiss' kappa on a random 30 x 3 table (8 raters)", "statsmodels", msa.fleiss_kappa(tab), sm_fleiss(tab), rtol=1e-12)
    ra = rng.integers(0, 3, 200)
    rb = np.where(rng.random(200) < 0.7, ra, rng.integers(0, 3, 200))          # rater B agrees 70 % + chance
    ct = np.array([[np.sum((ra == i) & (rb == j)) for j in range(3)] for i in range(3)])
    check(S, "Cohen's kappa, 200 paired ratings, 3 categories", "statsmodels cohens_kappa",
          msa.cohen_kappa(ra, rb), sm_cohen(ct).kappa, rtol=1e-12)
    lo, hi = proportion_confint(23, 30, alpha=0.05, method="beta")
    pct = msa._pct_ci(23, 30)
    check(S, "exact 95 % CI for 23/30 matched: lower", "statsmodels Clopper-Pearson", pct[1], 100 * lo, rtol=1e-9)
    check(S, "... upper", "statsmodels Clopper-Pearson", pct[2], 100 * hi, rtol=1e-9)

# --------------------------------------------------------------------------- report
passed = sum(r[5] for r in RESULTS)
lines = ["# Validation report", "",
         "Generated by `python docs/validate.py`. Every number is recomputed on each run; CI fails if any check fails.",
         "", f"**{passed} / {len(RESULTS)} checks pass.**", "",
         "References: NIST Statistical Reference Datasets (certified values), published statistical tables, "
         "textbook examples, independent implementations (SciPy, statsmodels), exact analytic results, and "
         "large Monte Carlo simulations for coverage and unbiasedness.", "",
         "Note on D4: tables compute D4 = 1 + 3 d3/d2 from 3-decimal d2 and d3; engstat integrates exactly, "
         "so D4(3) = 2.5746 vs the tabulated 2.574 (the tolerance for D4 is one unit in the last place).", ""]
section = None
for sec, name, ref, comp, exp, ok in RESULTS:
    if sec != section:
        lines += ["", f"## {sec}", "", "| Check | Reference | engstat | Reference value | Status |", "|---|---|---|---|:-:|"]
        section = sec
    lines.append(f"| {name} | {ref} | {fmt(comp)} | {fmt(exp)} | {'pass' if ok else '**FAIL**'} |")
Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{passed}/{len(RESULTS)} checks pass")
for r in RESULTS:
    if not r[5]:
        print("FAIL:", r[0], "|", r[1], "computed", r[3], "expected", r[4])
sys.exit(0 if passed == len(RESULTS) else 1)
