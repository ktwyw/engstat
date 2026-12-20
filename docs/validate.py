"""Validate engstat against certified reference values, published tables, and independent implementations.

Usage:
    python docs/validate.py          # recomputes all checks and writes docs/VALIDATION.md
    python docs/validate.py --check  # verifies all checks (including statsmodels) pass and VALIDATION.md is current
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from engstat import anova, datasets, describe, doe, msa, sampling, spc
from engstat import hypothesis as ht
from engstat import regression as rg
from engstat import reliability as rel
from engstat import uncertainty as unc

RESULTS: list[tuple[str, str, str, float, float, bool]] = []
ROW_TOLS: dict[tuple[str, str], tuple[float, float]] = {}


def _statsmodels_usable() -> bool:
    """Return True when statsmodels is installed and importable."""
    try:
        import statsmodels.api  # noqa: F401

        return True
    except Exception as exc:  # noqa: BLE001
        print(f"note: statsmodels cross-checks skipped ({type(exc).__name__}: {exc})")
        return False


HAVE_STATSMODELS = _statsmodels_usable()


def check(section: str, name: str, ref: str, computed, expected, rtol: float | None = None, atol: float | None = None):
    c_val, e_val = float(computed), float(expected)
    if rtol is not None:
        ok = abs(c_val - e_val) <= rtol * abs(e_val)
    else:
        assert atol is not None
        ok = abs(c_val - e_val) <= atol
    RESULTS.append((section, name, ref, c_val, e_val, bool(ok)))
    ROW_TOLS[(name, ref)] = (max(float(rtol or 0.0), 1e-4), max(float(atol or 0.0), 1e-6))


def fmt(v: float) -> str:
    return f"{v:.10g}"


# --------------------------------------------------------------------------- 1. NIST StRD linear regression
S = "Linear regression - NIST StRD Longley (higher difficulty)"
REF = "NIST certified"
d = datasets.load("longley")
names = ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]
fit = rg.ols(np.column_stack([d[n] for n in names]), d["TOTEMP"], names)
cert_b = [
    -3482258.63459582,
    15.0618722713733,
    -0.358191792925910e-01,
    -2.02022980381683,
    -1.03322686717359,
    -0.511041056535807e-01,
    1829.15146461355,
]
cert_se = [
    890420.383607373,
    84.9149257747669,
    0.334910077722432e-01,
    0.488399681651699,
    0.214274163161675,
    0.226073200069370,
    455.478499142212,
]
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
y_misra = np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78])
x_misra = np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760.0])
for start in ([500, 1e-4], [250, 5e-4]):
    nf = rg.nonlinear(lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x)), x_misra, y_misra, p0=start)
    tag = f"(start {start})"
    check(S, f"b1 {tag}", REF, nf.params[0], 2.3894212918e02, rtol=1e-7)
    check(S, f"b2 {tag}", REF, nf.params[1], 5.5015643181e-04, rtol=1e-7)
check(S, "std. deviation of b1", REF, nf.se[0], 2.7070075241e00, rtol=1e-5)
check(S, "std. deviation of b2", REF, nf.se[1], 7.2668688436e-06, rtol=1e-5)
check(S, "residual standard deviation", REF, nf.sigma, 1.0187876330e-01, rtol=1e-9)

# Weighted nonlinear prediction-band physical-unit & weight-scale invariance (micron scale y ~ 1e-6)
y_misra_um = 1e-6 * y_misra
nf_um_unw = rg.nonlinear(lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x)), x_misra, y_misra_um, p0=[2.5e-4, 5e-4])
nf_um_w1 = rg.nonlinear(
    lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x)),
    x_misra,
    y_misra_um,
    p0=[2.5e-4, 5e-4],
    sigma=np.full_like(y_misra_um, 1e-7),
)
nf_um_w100 = rg.nonlinear(
    lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x)),
    x_misra,
    y_misra_um,
    p0=[2.5e-4, 5e-4],
    sigma=np.full_like(y_misra_um, 1e-5),
)
_, plo_unw, phi_unw = nf_um_unw.predict(300.0, "prediction")
_, plo_w1, phi_w1 = nf_um_w1.predict(300.0, "prediction")
_, plo_w100, phi_w100 = nf_um_w100.predict(300.0, "prediction", sigma_new=1e-5)
check(
    S,
    "weighted nonlinear 95 % PI width in physical units (1e-6 scale)",
    "unweighted physical PI width",
    phi_w1 - plo_w1,
    phi_unw - plo_unw,
    rtol=1e-7,
)
check(
    S,
    "weighted nonlinear 95 % PI invariance under 100x sigma rescaling",
    "exact weight-scale invariance",
    phi_w100 - plo_w100,
    phi_unw - plo_unw,
    rtol=1e-7,
)

# --------------------------------------------------------------------------- 3. SPC constants, ARLs, and run rules
S = "Control-chart constants, ARL integral equations, and run rules"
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
    check(S, f"D4(n={n})", TAB, spc.D4(n), v, atol=1.0e-3)
for n, v in {5: 0.0, 7: 0.076, 8: 0.136, 10: 0.223}.items():
    check(S, f"D3(n={n})", TAB, spc.D3(n), v, atol=5e-4)
check(
    S,
    "asymptotic B4(n=10^9) cancellation-free limit",
    "1 + 3 / sqrt(2 n)",
    spc.B4(10**9) - 1.0,
    3.0 / np.sqrt(2.0e9),
    rtol=1e-6,
)
check(
    S,
    "in-control ARL, 3-sigma Shewhart chart",
    "1 / (2 Phi(-3))",
    spc.arl_shewhart(0),
    1.0 / (2.0 * stats.norm.cdf(-3.0)),
    rtol=1e-12,
)
check(
    S,
    "Shewhart ARL for 1-sigma shift, n = 1",
    "Montgomery SQC Table 6.1 (1/(1-Phi(2)+Phi(-4))): 43.89",
    spc.arl_shewhart(1.0),
    1.0 / (stats.norm.sf(2.0) + stats.norm.cdf(-4.0)),
    rtol=1e-12,
)
check(
    S,
    "EWMA ARL(0), lam=0.2, L=2.962",
    "Lucas & Saccucci (1990) Table 1: 500",
    spc.arl_ewma(0.0, lam=0.2, L=2.962),
    500.0,
    atol=0.5,
)
check(
    S,
    "EWMA ARL(1), lam=0.2, L=2.962",
    "Lucas & Saccucci (1990) Table 1: 10.5",
    spc.arl_ewma(1.0, lam=0.2, L=2.962),
    10.5,
    atol=0.06,
)
check(
    S,
    "EWMA ARL(0), lam=0.2, L=2.859",
    "Montgomery SQC Table 9.11 (ARL0 = 370)",
    spc.arl_ewma(0.0, lam=0.2, L=2.859),
    370.0,
    atol=0.5,
)
check(
    S,
    "EWMA ARL(1), lam=0.2, L=2.859",
    "Montgomery SQC Table 9.11: 9.8",
    spc.arl_ewma(1.0, lam=0.2, L=2.859),
    9.8,
    atol=0.06,
)
check(
    S,
    "CUSUM ARL(0), k=0.5, h=4.77 (two-sided)",
    "Siegmund / Montgomery SQC Table 9.4: ~370",
    spc.arl_cusum(0.0, k=0.5, h=4.77),
    368.6,
    atol=1.5,
)
check(
    S,
    "CUSUM ARL(1), k=0.5, h=4.77 (two-sided)",
    "Siegmund / Montgomery SQC Table 9.4: ~9.92",
    spc.arl_cusum(1.0, k=0.5, h=4.77),
    9.92,
    atol=0.05,
)
check(
    S,
    "CUSUM ARL(0), k=0.5, h=5.0 (two-sided)",
    "Montgomery SQC Section 9.1.2: 465",
    spc.arl_cusum(0.0, k=0.5, h=5.0),
    465.4,
    atol=0.5,
)
we_r1 = spc.western_electric([3.2], 0.0, 1.0)
we_r2 = spc.western_electric([2.2, 2.3], 0.0, 1.0)
we_r3 = spc.western_electric([1.2, 1.3, 1.1, 1.4], 0.0, 1.0)
we_r4 = spc.western_electric([0.2] * 8, 0.0, 1.0)
check(S, "Western Electric Rule 1 at sample 1", "exact definition", float(we_r1[0][0] == 0), 1.0, atol=0)
check(S, "Western Electric Rule 2 earliest trigger at sample 2", "exact definition", float(we_r2[0][0] == 1), 1.0, atol=0)
check(S, "Western Electric Rule 3 earliest trigger at sample 4", "exact definition", float(we_r3[0][0] == 3), 1.0, atol=0)
check(S, "Western Electric Rule 4 earliest trigger at sample 8", "exact definition", float(we_r4[0][0] == 7), 1.0, atol=0)

# --------------------------------------------------------------------------- 4. DOE
S = "Design of experiments - Montgomery 2^4 filtration-rate example"
e = doe.effects(doe.full_factorial(4), datasets.load("filtration")["rate"])
ref_eff = {
    "A": 21.625,
    "B": 3.125,
    "C": 9.875,
    "D": 14.625,
    "AB": 0.125,
    "AC": -18.125,
    "AD": 16.625,
    "BC": 2.375,
    "BD": -0.375,
    "CD": -1.125,
    "ABC": 1.875,
    "ABD": 4.125,
    "ACD": -1.625,
    "BCD": -2.625,
    "ABCD": 1.375,
}
for k, v in ref_eff.items():
    check(S, f"effect {k}", "Montgomery DAE, Ex. 6.2", e.effects[k], v, atol=1e-12)
check(
    S,
    "active effects by Lenth ME = {A, C, D, AC, AD}",
    "Montgomery DAE, Ex. 6.2",
    float(sorted(e.significant()) == ["A", "AC", "AD", "C", "D"]),
    1.0,
    atol=0,
)
d_4_1 = doe.fractional_factorial(4, {"D": "ABC"})
y_4_1 = 50.0 + 6.0 * d_4_1[:, 0] - 4.0 * d_4_1[:, 2] + 0.1 * d_4_1[:, 1]
e_4_1 = doe.effects(d_4_1, y_4_1)
check(
    S,
    "2^(4-1) (I = +ABCD) deduplicated independent Lenth contrasts m",
    "exact 2^(4-1) - 1 = 7",
    len(e_4_1.effects),
    7,
    atol=0,
)
check(
    S,
    "2^(4-1) alias recovery (A + BCD and AB + CD)",
    "defining relation I = +ABCD",
    float(e_4_1.aliases["A"] == ["A", "+BCD"] and e_4_1.aliases["AB"] == ["AB", "+CD"]),
    1.0,
    atol=0,
)
d_7_4 = doe.fractional_factorial(7, {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"})
e_7_4 = doe.effects(d_7_4, 10.0 + 3.0 * d_7_4[:, 0] - 2.0 * d_7_4[:, 4])
check(
    S,
    "saturated 2^(7-4) screening design independent Lenth contrasts m",
    "exact 2^(7-4) - 1 = 7 main effects",
    len(e_7_4.effects),
    7,
    atol=0,
)

# --------------------------------------------------------------------------- 5. intervals
S = "Confidence and tolerance intervals"
check(
    S,
    "one-sided normal tolerance k (n=10, 90 %, 95 %)",
    "published tables",
    describe.tolerance_factor(10, 0.90, 0.95, 1),
    2.355,
    atol=5e-4,
)
check(
    S,
    "one-sided normal tolerance k (n=20, 99 %, 95 %)",
    "published tables",
    describe.tolerance_factor(20, 0.99, 0.95, 1),
    3.295,
    atol=5e-4,
)
rng = np.random.default_rng(1)
for n, p, c in [(10, 0.90, 0.95), (10, 0.99, 0.95), (30, 0.95, 0.99)]:
    k = describe.tolerance_factor(n, p, c, 2)
    X = rng.standard_normal((200_000, n))
    m, s = X.mean(1), X.std(1, ddof=1)
    achieved = np.mean(stats.norm.cdf(m + k * s) - stats.norm.cdf(m - k * s) >= p)
    check(
        S,
        f"two-sided tolerance: achieved confidence (n={n}, {p:.0%}, k={k:.4f})",
        "Monte Carlo, 200 000 trials",
        achieved,
        c,
        atol=0.003,
    )
if HAVE_STATSMODELS:
    from statsmodels.stats.proportion import proportion_confint

    for method, sm in (("wilson", "wilson"), ("clopper-pearson", "beta")):
        lo, hi = describe.proportion_ci(7, 40, method=method)
        slo, shi = proportion_confint(7, 40, method=sm)
        check(S, f"{method} proportion CI, lower (7/40)", "statsmodels", lo, slo, rtol=1e-10)
        check(S, f"{method} proportion CI, upper (7/40)", "statsmodels", hi, shi, rtol=1e-10)

# --------------------------------------------------------------------------- 6. power
S = "Power and sample size"
for delta, n_ref in ((1.0, 17), (0.5, 64), (0.2, 394)):
    check(
        S,
        f"n per group, two-sample, d = {delta}, power 0.8",
        "R power.t.test (n = 16.71, 63.77, 393.4)",
        ht.sample_size_t(delta, 1.0, 0.8),
        n_ref,
        atol=0,
    )
if HAVE_STATSMODELS:
    from statsmodels.stats.power import TTestIndPower

    check(
        S,
        "power, two-sample, n = 20, d = 0.8",
        "statsmodels TTestIndPower",
        ht.power_t(20, 0.8, 1.0),
        TTestIndPower().power(0.8, 20, 0.05),
        rtol=1e-6,
    )

# --------------------------------------------------------------------------- 7. regression diagnostics and ANOVA
if HAVE_STATSMODELS:
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.formula.api import ols as smols
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

    S = "Regression diagnostics and ANOVA vs statsmodels"
    rng_reg = np.random.default_rng(5)
    X = rng_reg.normal(size=(40, 3))
    yy = 1 + X @ [2.0, -1.0, 0.5] + rng_reg.normal(0, 0.7, 40)
    f = rg.ols(X, yy)
    ref = sm.OLS(yy, sm.add_constant(X)).fit()
    inf = OLSInfluence(ref)
    check(
        S,
        "max |studentized residual (external)| difference",
        "statsmodels",
        np.max(np.abs(f.studentized_residuals - inf.resid_studentized_external)),
        0,
        atol=1e-10,
    )
    check(
        S,
        "max |Cook's distance| difference",
        "statsmodels",
        np.max(np.abs(f.cooks_distance - inf.cooks_distance[0])),
        0,
        atol=1e-12,
    )
    check(
        S,
        "max |leverage| difference",
        "statsmodels",
        np.max(np.abs(f.leverage - inf.hat_matrix_diag)),
        0,
        atol=1e-12,
    )
    check(S, "Durbin-Watson", "statsmodels", f.durbin_watson, sm.stats.durbin_watson(ref.resid), rtol=1e-12)
    Xc = sm.add_constant(X)
    check(S, "VIF of x1", "statsmodels", f.vif()["x1"], variance_inflation_factor(Xc, 1), rtol=1e-10)
    lo, hi = f.predict([[1, 0.2, -0.1, 0.4]], "prediction")[1:]
    pr = ref.get_prediction(np.array([[1, 0.2, -0.1, 0.4]])).summary_frame(alpha=0.05)
    check(S, "95 % prediction interval, lower", "statsmodels", lo[0], pr["obs_ci_lower"].iloc[0], rtol=1e-10)
    check(S, "95 % prediction interval, upper", "statsmodels", hi[0], pr["obs_ci_upper"].iloc[0], rtol=1e-10)

    A = np.repeat(["a1", "a2", "a3"], 12)
    B = np.tile(np.repeat(["b1", "b2", "b3", "b4"], 3), 3)
    Y = rng_reg.normal(10, 1, 36) + (A == "a2") * 1.2 + (B == "b3") * 0.8 + ((A == "a3") & (B == "b1")) * 1.5
    tw = anova.two_way(Y, A, B)
    ref2 = anova_lm(smols("y ~ C(a) * C(b)", pd.DataFrame({"y": Y, "a": A, "b": B})).fit(), typ=2)
    for row, key in zip(tw.rows[:3], ["C(a)", "C(b)", "C(a):C(b)"]):
        check(S, f"two-way ANOVA F for {row[0]}", "statsmodels anova_lm", row[4], ref2.loc[key, "F"], rtol=1e-10)
else:
    S = "ANOVA"
g = [[20.1, 19.8, 20.4], [21.0, 21.3, 20.9], [19.5, 19.9, 19.6]]
check(S, "one-way ANOVA F", "scipy.stats.f_oneway", anova.one_way(*g).f_stat, stats.f_oneway(*g).statistic, rtol=1e-12)

x_wpi = np.linspace(0.0, 5.0, 20)
y_wpi = 2.0 + 1.5 * x_wpi + np.sin(np.arange(20)) * 0.1
f_ols_pi = rg.linear(x_wpi, y_wpi)
f_wls_pi = rg.linear(x_wpi, y_wpi, weights=np.full(20, 1e4))
_, plo_ols, phi_ols = f_ols_pi.predict([[1.0, 2.5]], "prediction")
_, plo_wls, phi_wls = f_wls_pi.predict([[1.0, 2.5]], "prediction")
check(
    S,
    "WLS 95 % prediction interval invariance under constant weight w = 10^4",
    "OLS prediction interval width",
    (phi_wls - plo_wls)[0],
    (phi_ols - plo_ols)[0],
    rtol=1e-12,
)
_, plo_wnew, phi_wnew = f_ols_pi.predict([[1.0, 2.5]], "prediction", weights_new=4.0)
_, cm_lo, cm_hi = f_ols_pi.predict([[1.0, 2.5]], "confidence")
t_wnew = stats.t.isf(0.025, f_ols_pi.df_resid)
se_mean_wnew = (cm_hi[0] - cm_lo[0]) / (2.0 * t_wnew)
check(
    S,
    "WLS 95 % prediction half-width with explicit weights_new = 4",
    "t * sqrt(se_mean^2 + s^2 / w_new)",
    0.5 * (phi_wnew[0] - plo_wnew[0]),
    t_wnew * np.hypot(se_mean_wnew, f_ols_pi.sigma / 2.0),
    rtol=1e-12,
)

# --------------------------------------------------------------------------- 8. reliability
S = "Reliability"
rng_rel = np.random.default_rng(3)
t = stats.weibull_min.rvs(2.2, scale=1000, size=40, random_state=rng_rel)
wf = rel.weibull_fit(t)
c0, _, sc0 = stats.weibull_min.fit(t, floc=0)
check(S, "Weibull MLE shape (complete data)", "scipy weibull_min.fit(floc=0)", wf.beta, c0, rtol=1e-5)
check(S, "Weibull MLE scale (complete data)", "scipy weibull_min.fit(floc=0)", wf.eta, sc0, rtol=1e-5)

tc, fl = np.minimum(t, 900.0), t < 900.0
wc = rel.weibull_fit(tc, fl)


def _censored_nll(p):
    b, s = np.exp(p)
    return -(stats.weibull_min.logpdf(tc[fl], b, scale=s).sum() + stats.weibull_min.logsf(tc[~fl], b, scale=s).sum())


pr = np.exp(optimize.minimize(_censored_nll, [0.5, 7.0], method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-13}).x)
check(S, "censored Weibull MLE shape", "scipy logpdf/logsf likelihood", wc.beta, pr[0], rtol=1e-6)
check(S, "censored Weibull MLE scale", "scipy logpdf/logsf likelihood", wc.eta, pr[1], rtol=1e-6)

wc_tiny = rel.weibull_fit(tc * 1e-150, fl)
wc_huge = rel.weibull_fit(tc * 1e150, fl)
check(S, "Weibull MLE scale invariance of beta at 1e-150x", "exact scale invariance", wc_tiny.beta, wc.beta, rtol=1e-13)
check(S, "Weibull MLE scale invariance of eta at 1e150x", "exact scale invariance", wc_huge.eta * 1e-150, wc.eta, rtol=1e-13)

b10 = wc.b_life(10.0)
b10_lo, b10_hi = wc.b_life_ci(10.0, conf=0.95)
c_b10 = np.log(-np.log1p(-0.10))
g_b10 = np.array([-c_b10 / wc.beta, 1.0])
se_b10 = np.sqrt(float(g_b10 @ wc.cov_log @ g_b10))
z95 = stats.norm.ppf(0.975)
check(S, "Weibull B10 lower 95 % CI (2x2 delta method)", "exact delta method", b10_lo, b10 * np.exp(-z95 * se_b10), rtol=1e-13)
check(S, "Weibull B10 upper 95 % CI (2x2 delta method)", "exact delta method", b10_hi, b10 * np.exp(z95 * se_b10), rtol=1e-13)

km = rel.kaplan_meier([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 1, 0])
for tt, s_ref in zip(km.time, [5 / 6, 5 / 6 * 4 / 5, 5 / 6 * 4 / 5 * 2 / 3, 5 / 6 * 4 / 5 * 2 / 3 * 1 / 2]):
    check(S, f"Kaplan-Meier S(t={tt:g})", "hand calculation", km.survival[list(km.time).index(tt)], s_ref, rtol=1e-12)
check(S, "median rank, i=1 of 10 (Benard)", "(1 - 0.3)/(10 + 0.4)", rel.median_ranks(10)[0], 0.7 / 10.4, rtol=1e-12)

_, (mtbf_t1_lo, mtbf_t1_hi) = rel.mtbf_ci(10_000.0, 5, conf=0.90, time_terminated=True)
_, (mtbf_t2_lo, mtbf_t2_hi) = rel.mtbf_ci(10_000.0, 5, conf=0.90, time_terminated=False)
_, (mtbf_r0_lo, _) = rel.mtbf_ci(10_000.0, 0, conf=0.95, time_terminated=True)
check(S, "MTBF Type I 90 % lower bound (T=10000, r=5)", "2T / chi2(0.95, 12)", mtbf_t1_lo, 20_000.0 / stats.chi2.ppf(0.95, 12), rtol=1e-12)
check(S, "MTBF Type II 90 % lower bound (T=10000, r=5)", "2T / chi2(0.95, 10)", mtbf_t2_lo, 20_000.0 / stats.chi2.ppf(0.95, 10), rtol=1e-12)
check(S, "MTBF Type I/II upper bound (T=10000, r=5)", "2T / chi2(0.05, 10)", mtbf_t1_hi, mtbf_t2_hi, rtol=1e-12)
check(S, "MTBF zero-failure 95 % lower bound (T=10000, r=0)", "-T / ln(0.05)", mtbf_r0_lo, -10_000.0 / np.log(0.05), rtol=1e-12)

# --------------------------------------------------------------------------- 9. uncertainty
S = "Measurement uncertainty"
b = unc.propagate(lambda L, W: L * W, {"L": 2.0, "W": 3.0}, {"L": 0.01, "W": 0.02})
check(S, "GUM: u(L W), first order", "analytic sqrt((W uL)^2 + (L uW)^2)", b.u, np.hypot(3 * 0.01, 2 * 0.02), rtol=1e-8)
b_tiny = unc.propagate(lambda q, V: q * V, {"q": 1.602176634e-19, "V": 5.0}, {"q": 1e-27, "V": 1e-3})
check(
    S,
    "GUM sub-1e-12 scale (elementary charge q * V)",
    "analytic hypot(V u_q, q u_V)",
    b_tiny.u,
    np.hypot(5.0 * 1e-27, 1.602176634e-19 * 1e-3),
    rtol=1e-9,
)
b_small_x = unc.propagate(lambda x: np.log(x), {"x": 1e-3}, {"x": 10.0})
check(
    S,
    "GUM Jacobian step accuracy for 0 < |x| << u(x) on ln(x) at x=1e-3, u=10",
    "analytic u(x) / x = 10 000",
    b_small_x.u,
    10.0 / 1e-3,
    rtol=1e-9,
)
b2 = unc.propagate(lambda a, c: a + c, {"a": 1, "c": 2}, {"a": 0.1, "c": 0.2}, dof={"a": 4, "c": 9})
check(
    S,
    "Welch-Satterthwaite nu_eff",
    "hand calculation",
    b2.dof_eff,
    (0.1**2 + 0.2**2) ** 2 / (0.1**4 / 4 + 0.2**4 / 9),
    rtol=1e-8,
)
bc = unc.propagate(lambda a, c: a + c, {"a": 1, "c": 2}, {"a": 0.1, "c": 0.2}, correlation=[[1, 0.5], [0.5, 1]])
check(
    S,
    "GUM with correlation r = 0.5",
    "sqrt(ua^2 + uc^2 + 2 r ua uc)",
    bc.u,
    np.sqrt(0.01 + 0.04 + 2 * 0.5 * 0.02),
    rtol=1e-8,
)
check(S, "correlated variance shares sum to 100 %", "exact decomposition", sum(bc.percent.values()), 100.0, atol=1e-10)
mc = unc.monte_carlo(lambda L, W: L * W, {"L": unc.normal(2, 0.01), "W": unc.normal(3, 0.02)}, 2_000_000, seed=0)
check(
    S,
    "Monte Carlo u(L W) (2e6 trials)",
    "exact: sqrt(W^2uL^2 + L^2uW^2 + uL^2uW^2)",
    mc.u,
    np.sqrt((3 * 0.01) ** 2 + (2 * 0.02) ** 2 + (0.01 * 0.02) ** 2),
    rtol=2e-3,
)
mr = unc.monte_carlo(lambda x: x, {"x": unc.rectangular(0, 1)}, 2_000_000, seed=0, interval="symmetric")
check(S, "rectangular +/-1: standard uncertainty", "1/sqrt(3)", mr.u, 1 / np.sqrt(3), rtol=2e-3)
check(S, "rectangular +/-1: 95 % symmetric interval, upper", "0.95", mr.interval[1], 0.95, atol=2e-3)

# --------------------------------------------------------------------------- 10. MSA and capability (simulation)
S = "Gauge R&R and capability (unbiasedness / coverage by simulation)"
acc: dict[str, list[float]] = {"repeatability": [], "operator": [], "part": []}
for i in range(400):
    r = np.random.default_rng(1000 + i)
    Y = r.normal(0, 2.0, 10)[:, None, None] + r.normal(0, 0.3, 3)[None, :, None] + r.normal(0, 0.25, (10, 3, 3))
    gg = msa.gauge_rr(Y, pool_alpha=0.0)
    for k in acc:
        acc[k].append(gg.variance[k])
for k, true in (("repeatability", 0.0625), ("operator", 0.09), ("part", 4.0)):
    se = np.std(acc[k], ddof=1) / np.sqrt(len(acc[k]))
    check(
        S,
        f"mean {k} variance over 400 studies (true {true})",
        "simulation truth; tolerance 3 SE",
        np.mean(acc[k]),
        true,
        atol=3 * se,
    )

Y_dyad = 0.25 * np.round(4.0 * np.random.default_rng(77).normal(0.0, 2.0, (6, 3, 2)))
g_base = msa.gauge_rr(Y_dyad, pool_alpha=0.0)
g_off = msa.gauge_rr(float(2**38) + Y_dyad, pool_alpha=0.0)
g_huge = msa.gauge_rr(1e160 * Y_dyad, pool_alpha=0.0)
check(
    S,
    "crossed gauge R&R offset invariance at 2^38 + Y (% study var)",
    "exact shift invariance",
    g_off.percent_study_var["gauge R&R"],
    g_base.percent_study_var["gauge R&R"],
    rtol=1e-12,
)
check(
    S,
    "crossed gauge R&R extreme-scale invariance at 1e160 * Y (sd / 1e160)",
    "exact scale invariance",
    g_huge.sd["gauge R&R"] * 1e-160,
    g_base.sd["gauge R&R"],
    rtol=1e-12,
)

hits_known_df = 0
hits_mr_df = 0
for i in range(2000):
    xx = np.random.default_rng(5000 + i).normal(10, 1, 50)
    cap_s = spc.capability(xx, 7, 13, sigma_within=float(np.std(xx, ddof=1)))
    cap_mr = spc.capability(xx, 7, 13)
    hits_known_df += cap_s.cp_ci[0] <= 1.0 <= cap_s.cp_ci[1]
    hits_mr_df += cap_mr.cp_ci[0] <= 1.0 <= cap_mr.cp_ci[1]
check(
    S,
    "Cp 95 % CI coverage with sample s (true Cp = 1, n = 50, 2000 sims)",
    "nominal 0.95; tolerance 3 SE",
    hits_known_df / 2000,
    0.95,
    atol=3 * np.sqrt(0.95 * 0.05 / 2000),
)
check(
    S,
    "Cp 95 % CI coverage with default moving-range sigma (Cryer & Ryan df, 2000 sims)",
    "nominal 0.95; tolerance 3 SE",
    hits_mr_df / 2000,
    0.95,
    atol=3 * np.sqrt(0.95 * 0.05 / 2000),
)

# --------------------------------------------------------------------------- 11. real NIST files
S = "Real measurement data (NIST StRD files bundled with engstat; certified values parsed from the headers)"


def nist_value(name: str, label: str) -> float:
    """First number following ``label`` in the header of a NIST .dat file."""
    with open(datasets.path(name), encoding="utf-8") as fh:
        for line in fh:
            if label in line:
                rest = line.split(label, 1)[1].split()
                try:
                    return float(rest[0])
                except (IndexError, ValueError):
                    continue
    raise KeyError(label)


def nist_anova(name: str) -> dict[str, float]:
    cert: dict[str, float] = {}
    with open(datasets.path(name), encoding="utf-8") as fh:
        for line in fh:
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


for name, desc in (
    ("SiRstv.dat", "silicon resistivity, 5 probes"),
    ("AtmWtAg.dat", "atomic weight of silver, 2 instruments"),
):
    d_nist = np.loadtxt(datasets.path(name), skiprows=60)
    groups = [d_nist[d_nist[:, 0] == g_id, 1] for g_id in np.unique(d_nist[:, 0])]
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
check(
    S,
    "Norris: residual standard deviation",
    "NIST certified",
    nfit.sigma,
    nist_value("Norris.dat", "Standard Deviation"),
    rtol=1e-11,
)
check(S, "Norris: R-squared", "NIST certified", nfit.r2, nist_value("Norris.dat", "R-Squared"), rtol=1e-13)
cd = np.loadtxt(datasets.path("Chwirut2.dat"), skiprows=60)
cfit = rg.nonlinear(lambda x, b1, b2, b3: np.exp(-b1 * x) / (b2 + b3 * x), cd[:, 1], cd[:, 0], [0.1, 0.01, 0.02])
for i, (label, value) in enumerate((("b1", 1.6657666537e-01), ("b2", 5.1653291286e-03), ("b3", 1.2150007096e-02))):
    check(S, f"Chwirut2 (ultrasonic calibration): {label}", "NIST certified", cfit.params[i], value, rtol=1e-7)

# --------------------------------------------------------------------------- 12. acceptance sampling
S = "Acceptance sampling"
check(
    S,
    "OC curve n=50, c=2 at p=4 %: vs explicit binomial sum",
    "exact",
    sampling.oc_attributes(50, 2, 0.04),
    sum(stats.binom.pmf(k, 50, 0.04) for k in range(3)),
    rtol=1e-12,
)
check(
    S,
    "hypergeometric OC (lot of 100 000) approaches binomial",
    "limit N -> infinity",
    abs(sampling.oc_attributes(50, 2, 0.04, lot_size=100_000) - sampling.oc_attributes(50, 2, 0.04)),
    0,
    atol=1e-3,
)
for aql, ltpd in ((0.01, 0.05), (0.005, 0.03), (0.02, 0.08)):
    plan = sampling.design_single(aql, ltpd)
    brute = min(
        (
            (n, c)
            for c in range(0, 20)
            for n in range(c + 1, 1500)
            if stats.binom.cdf(c, n, ltpd) <= 0.10 and stats.binom.cdf(c, n, aql) >= 0.95
        ),
        key=lambda tup: tup[0],
    )
    check(
        S,
        f"smallest plan for AQL {aql:.1%}, LTPD {ltpd:.0%}: n (c = {plan.c})",
        "brute-force search",
        plan.n,
        brute[0],
        atol=0,
    )
plan = sampling.SamplingPlan(80, 2, lot_size=2000)
D = np.arange(2001)
aoq_exact = D / 2000 * stats.hypergeom.cdf(2, 2000, D, 80) * (2000 - 80) / 2000
check(
    S,
    "AOQL, finite lot (n=80, c=2, N=2000, hypergeometric)",
    "brute force over D = 0..N defectives",
    plan.aoql()[0],
    aoq_exact.max(),
    rtol=1e-12,
)
bplan = sampling.SamplingPlan(80, 2)
grid = np.linspace(0, 0.2, 400001)
check(
    S,
    "AOQL, binomial model (N = 2000 for scaling)",
    "fine grid search",
    bplan.aoql(2000)[0],
    np.max(bplan.aoq(grid, 2000)),
    rtol=1e-8,
)
check(S, "ATI at p = 0 (every lot accepted) = n", "exact", plan.ati(0.0), 80, atol=1e-12)
check(S, "ATI at p = 1 (every lot rejected) = N", "exact", plan.ati(1.0), 2000, atol=1e-9)

vk = sampling.design_variables(0.01, 0.05, sigma_known=True)
check(S, "variables plan, known sigma: Pa at AQL >= 0.95", "target 1 - alpha = 0.95", vk.pa(0.01), 0.95, atol=0.01)
check(S, "variables plan, known sigma: Pa at LTPD <= 0.10", "target beta = 0.10", vk.pa(0.05), 0.10, atol=0.01)

vu = sampling.design_variables(0.01, 0.05)
check(S, "variables plan, unknown sigma: exact Pa at AQL", "target >= 0.95", vu.pa(0.01), 0.95, atol=0.01)
check(S, "variables plan, unknown sigma: exact Pa at LTPD", "target <= 0.10", vu.pa(0.05), 0.10, atol=0.01)
check(
    S,
    "variables plan, unknown sigma: strict consumer risk Pa(LTPD) <= beta",
    "exact noncentral t bound",
    float(vu.pa(0.05) <= 0.10 + 1e-6 and vu.pa(0.01) >= 0.95 - 1e-6),
    1.0,
    atol=0,
)
rng_samp = np.random.default_rng(12)
xs = rng_samp.normal(0, 1, (200_000, vu.n))
accept = (stats.norm.isf(0.03) - xs.mean(axis=1)) / xs.std(axis=1, ddof=1) >= vu.k
check(
    S,
    "unknown-sigma OC (noncentral t) at p = 3 % vs simulation",
    "200 000 simulated lots",
    vu.pa(0.03),
    accept.mean(),
    atol=0.004,
)

# --------------------------------------------------------------------------- 13. non-normal capability
S = "Non-normal capability"
rng_nn = np.random.default_rng(13)
xn = rng_nn.normal(10, 0.5, 400)
cn = spc.capability_nonnormal(xn, 8.0, 12.5, dist="norm")
check(
    S,
    "percentile method with a normal fit: Pp = tolerance / (6 sigma_MLE)",
    "exact identity",
    cn.pp,
    4.5 / (6 * xn.std(ddof=0)),
    rtol=1e-6,
)
check(
    S,
    "... Ppk = min distance to a limit / (3 sigma_MLE)",
    "exact identity",
    cn.ppk,
    min(12.5 - xn.mean(), xn.mean() - 8.0) / (3 * xn.std(ddof=0)),
    rtol=1e-6,
)
xl = stats.lognorm.rvs(0.5, scale=1.0, size=40_000, random_state=rng_nn)
true_ppm = 1e6 * stats.lognorm.sf(5.0, 0.5, scale=1.0)
cl = spc.capability_nonnormal(xl, usl=5.0, dist="lognorm")
check(
    S,
    f"lognormal data, USL only: expected ppm (true {true_ppm:.0f})",
    "known distribution",
    cl.ppm_expected,
    true_ppm,
    rtol=0.1,
)
cb = spc.capability_nonnormal(xl, usl=5.0, method="boxcox")
check(
    S,
    "Box-Cox lambda",
    "scipy.stats.boxcox_normmax (MLE)",
    cb.boxcox_lambda,
    stats.boxcox_normmax(xl, method="mle"),
    atol=1e-4,
)
check(S, "Box-Cox on lognormal data: expected ppm", "known distribution", cb.ppm_expected, true_ppm, rtol=0.15)
normal_ppm = 1e6 * float(stats.norm.sf(5.0, xl.mean(), xl.std(ddof=1)))
check(
    S,
    "naive normal tail ratio ppm_normal / ppm_nonnormal (< 0.01)",
    "falsifiable right-skewness check",
    normal_ppm / cl.ppm_expected,
    0.0,
    atol=1e-2,
)

# --------------------------------------------------------------------------- 14. attribute agreement
S = "Attribute agreement"
fleiss_1971_table2 = np.array(
    [
        [0, 0, 0, 6, 0],
        [0, 3, 0, 0, 3],
        [0, 1, 4, 0, 1],
        [0, 0, 0, 0, 6],
        [0, 3, 0, 3, 0],
        [2, 0, 4, 0, 0],
        [0, 0, 4, 0, 2],
        [2, 0, 3, 1, 0],
        [2, 0, 0, 4, 0],
        [0, 0, 0, 0, 6],
        [1, 0, 0, 5, 0],
        [1, 1, 0, 4, 0],
        [0, 3, 3, 0, 0],
        [1, 0, 0, 5, 0],
        [0, 2, 0, 3, 1],
        [0, 0, 5, 0, 1],
        [3, 0, 0, 1, 2],
        [5, 1, 0, 0, 0],
        [0, 2, 0, 4, 0],
        [1, 0, 2, 0, 3],
        [0, 0, 0, 0, 6],
        [0, 1, 0, 5, 0],
        [0, 2, 0, 1, 3],
        [2, 0, 0, 4, 0],
        [1, 0, 0, 4, 1],
        [0, 5, 0, 1, 0],
        [4, 0, 0, 0, 2],
        [0, 2, 0, 4, 0],
        [1, 0, 5, 0, 0],
        [0, 0, 0, 0, 6],
    ],
    dtype=float,
)
check(
    S,
    "Fleiss' kappa, psychiatric diagnoses (30 subjects x 6 raters x 5 categories)",
    "Fleiss (1971) Psychol. Bull. 76(5), Table 2: 0.430",
    msa.fleiss_kappa(fleiss_1971_table2),
    0.430,
    atol=5e-4,
)
wiki = np.array(
    [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ],
    dtype=float,
)
check(
    S,
    "Fleiss' kappa, 10 subjects x 14 raters x 5 categories",
    "published example: 0.210",
    msa.fleiss_kappa(wiki),
    0.210,
    atol=5e-4,
)
if HAVE_STATSMODELS:
    from statsmodels.stats.inter_rater import cohens_kappa as sm_cohen
    from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss
    from statsmodels.stats.proportion import proportion_confint

    check(
        S,
        "Fleiss (1971) Table 2 vs statsmodels",
        "statsmodels fleiss_kappa",
        msa.fleiss_kappa(fleiss_1971_table2),
        sm_fleiss(fleiss_1971_table2),
        rtol=1e-12,
    )
    check(S, "10 x 5 table vs statsmodels", "statsmodels fleiss_kappa", msa.fleiss_kappa(wiki), sm_fleiss(wiki), rtol=1e-12)
    rng_msa = np.random.default_rng(14)
    tab = rng_msa.multinomial(8, [0.5, 0.3, 0.2], size=30)
    check(
        S,
        "Fleiss' kappa on a random 30 x 3 table (8 raters)",
        "statsmodels",
        msa.fleiss_kappa(tab),
        sm_fleiss(tab),
        rtol=1e-12,
    )
    ra = rng_msa.integers(0, 3, 200)
    rb = np.where(rng_msa.random(200) < 0.7, ra, rng_msa.integers(0, 3, 200))
    ct = np.array([[np.sum((ra == i) & (rb == j)) for j in range(3)] for i in range(3)])
    check(
        S,
        "Cohen's kappa, 200 paired ratings, 3 categories",
        "statsmodels cohens_kappa",
        msa.cohen_kappa(ra, rb),
        sm_cohen(ct).kappa,
        rtol=1e-12,
    )
    lo, hi = proportion_confint(23, 30, alpha=0.05, method="beta")
    pct = msa._pct_ci(23, 30)
    check(S, "exact 95 % CI for 23/30 matched: lower", "statsmodels Clopper-Pearson", pct[1], 100 * lo, rtol=1e-9)
    check(S, "... upper", "statsmodels Clopper-Pearson", pct[2], 100 * hi, rtol=1e-9)


def build_report() -> str:
    passed = sum(r[5] for r in RESULTS)
    lines = [
        "# Validation report",
        "",
        "Generated by `python docs/validate.py`. Every number is recomputed on each run; CI fails (`python docs/validate.py --check`) if any check fails or if this report is out of date.",
        "",
        f"**{passed} / {len(RESULTS)} checks pass.**",
        "",
        "References: NIST Statistical Reference Datasets (certified values), published statistical tables "
        "(Montgomery, Lucas & Saccucci 1990, Siegmund, Fleiss 1971), textbook examples, independent "
        "implementations (SciPy, statsmodels), exact analytic identities, and seeded Monte Carlo simulations "
        "for coverage and unbiasedness.",
        "",
        "Note on D4: published tables compute `D4 = 1 + 3 d3 / d2` from three-decimal rounded `d2` and `d3`; "
        "`engstat` integrates `d2` and `d3` to 14 digits via 128-node Gauss-Legendre quadrature, so `D4(3) = 2.5746` "
        "versus the tabulated `2.574` (tolerance one unit in the third decimal place).",
        "",
    ]
    section = None
    for sec, name, ref, comp, exp, ok in RESULTS:
        if sec != section:
            lines += [
                "",
                f"## {sec}",
                "",
                "| Check | Reference | engstat | Reference value | Status |",
                "|---|---|---|---|:-:|",
            ]
            section = sec
        lines.append(f"| {name} | {ref} | {fmt(comp)} | {fmt(exp)} | {'pass' if ok else '**FAIL**'} |")
    return "\n".join(lines) + "\n"


def _reports_equivalent(current: str, expected: str) -> tuple[bool, str]:
    """Compare VALIDATION.md structure and values while tolerating OS/BLAS last-digit ULP differences."""
    cur_lines = current.splitlines()
    exp_lines = expected.splitlines()
    if len(cur_lines) != len(exp_lines):
        return False, f"line count mismatch: current has {len(cur_lines)} lines, expected {len(exp_lines)}"
    for lineno, (cur_ln, exp_ln) in enumerate(zip(cur_lines, exp_lines), start=1):
        if cur_ln == exp_ln:
            continue
        cur_parts = [p.strip() for p in cur_ln.rsplit("|", 5)]
        exp_parts = [p.strip() for p in exp_ln.rsplit("|", 5)]
        if (
            len(cur_parts) == 6
            and len(exp_parts) == 6
            and cur_ln.lstrip().startswith("|")
            and cur_parts[5] == ""
            and cur_parts[4] in ("pass", "**FAIL**")
            and cur_parts[:2] == exp_parts[:2]
            and cur_parts[4] == exp_parts[4]
        ):
            try:
                c_cur, e_cur = float(cur_parts[2]), float(cur_parts[3])
                c_exp, e_exp = float(exp_parts[2]), float(exp_parts[3])
            except ValueError:
                return False, f"line {lineno} non-numeric table value:\n  current : {cur_ln}\n  expected: {exp_ln}"
            row_name = cur_parts[0].lstrip("|").strip()
            row_ref = cur_parts[1]
            row_rtol, row_atol = ROW_TOLS.get((row_name, row_ref), (1e-4, 1e-6))
            if np.isclose(c_cur, c_exp, rtol=row_rtol, atol=row_atol, equal_nan=True) and np.isclose(
                e_cur, e_exp, rtol=row_rtol, atol=row_atol, equal_nan=True
            ):
                continue
        return False, f"line {lineno} differs:\n  current : {cur_ln}\n  expected: {exp_ln}"
    return True, ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate engstat against certified references.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that all checks (including statsmodels) pass and docs/VALIDATION.md is up to date.",
    )
    args = parser.parse_args(argv)

    passed = sum(r[5] for r in RESULTS)
    total = len(RESULTS)
    report = build_report()
    md_path = Path(__file__).with_name("VALIDATION.md")

    for r in RESULTS:
        if not r[5]:
            print("FAIL:", r[0], "|", r[1], "computed", r[3], "expected", r[4])

    if args.check:
        if not HAVE_STATSMODELS:
            print("FAIL: --check requires statsmodels so 100 % of cross-checks execute without skips.")
            return 1
        if passed != total:
            print(f"FAIL: {passed}/{total} checks pass.")
            return 1
        if not md_path.exists():
            print(f"FAIL: {md_path} does not exist. Run `python docs/validate.py`.")
            return 1
        current = md_path.read_text(encoding="utf-8")
        ok_doc, reason = _reports_equivalent(current, report)
        if not ok_doc:
            print(f"FAIL: {md_path} is out of date ({reason}). Run `python docs/validate.py` to regenerate it.")
            return 1
        print(f"OK: {passed}/{total} checks pass and VALIDATION.md is up to date.")
        return 0

    md_path.write_text(report, encoding="utf-8")
    print(f"{passed}/{total} checks pass")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
