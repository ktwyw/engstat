from __future__ import annotations

import numpy as np
import pytest

from engstat import anova
from engstat import regression as rg


def test_exact_line_recovered():
    x = np.arange(10.0)
    fit = rg.linear(x, 3 + 2 * x + np.array([0.01, -0.01] * 5))
    assert fit.coef == pytest.approx([3, 2], abs=0.01)
    assert fit.r2 > 0.9999


@pytest.mark.parametrize("scale", [1e-200, 1e-150, 1e150, 1e200])
def test_linear_regression_scale_invariance(scale):
    x0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    noise = np.array([0.02, -0.03, 0.01, -0.02, 0.03, -0.01])
    y0 = 1.5 + 2.5 * x0 + noise

    f_base = rg.linear(x0, y0)
    f_both = rg.linear(x0 * scale, y0 * scale)
    assert f_both.coef[0] == pytest.approx(f_base.coef[0] * scale, rel=1e-11)
    assert f_both.coef[1] == pytest.approx(f_base.coef[1], rel=1e-11)
    assert f_both.se[0] == pytest.approx(f_base.se[0] * scale, rel=1e-11)
    assert f_both.se[1] == pytest.approx(f_base.se[1], rel=1e-11)
    assert f_both.r2 == pytest.approx(f_base.r2, rel=1e-12)
    assert f_both.studentized_residuals == pytest.approx(f_base.studentized_residuals, rel=1e-11)


def test_linear_and_polynomial_offset_cancellation_resistance():
    t = 0.25 * np.arange(-12.0, 13.0)
    x_shift = 1e10 + t
    y = 4.0 + 3.0 * t + 0.1 * np.sin(np.arange(25))
    f0 = rg.linear(t, y)
    f1 = rg.linear(x_shift, y)
    assert f1.coef[1] == pytest.approx(f0.coef[1], rel=1e-13)
    assert f1.se[1] == pytest.approx(f0.se[1], rel=1e-13)
    assert f1.r2 == pytest.approx(f0.r2, rel=1e-13)

    # High-offset quadratic where naive [1, x, x^2] Vandermonde loses full rank
    xp = 1e8 + t
    yp = 2.0 + 1.5 * t - 0.4 * (t**2) + 0.01 * np.cos(np.arange(25))
    fp0 = rg.polynomial(t, yp, degree=2)
    fp1 = rg.polynomial(xp, yp, degree=2)
    assert fp1.r2 == pytest.approx(fp0.r2, rel=1e-12)
    assert fp1.fitted == pytest.approx(fp0.fitted, rel=1e-12)
    Xn = np.column_stack([np.ones(5), xp[:5], xp[:5] ** 2])
    m1, clo1, chi1 = fp1.predict(Xn, "confidence")
    Xn0 = np.column_stack([np.ones(5), t[:5], t[:5] ** 2])
    m0, clo0, chi0 = fp0.predict(Xn0, "confidence")
    assert m1 == pytest.approx(m0, rel=1e-12)
    assert clo1 == pytest.approx(clo0, rel=1e-12)
    assert chi1 == pytest.approx(chi0, rel=1e-12)


def test_polynomial_and_bands(rng):
    x = np.linspace(0, 5, 30)
    y = 1 + 0.5 * x - 0.2 * x**2 + rng.normal(0, 0.1, 30)
    fit = rg.polynomial(x, y, 2)
    Xn = np.column_stack([np.ones(5), np.linspace(0, 5, 5), np.linspace(0, 5, 5) ** 2])
    m, clo, chi = fit.predict(Xn, "confidence")
    _, plo, phi = fit.predict(Xn, "prediction")
    assert np.all(plo < clo)
    assert np.all(clo < m)
    assert np.all(m < chi)
    assert np.all(chi < phi)
    with pytest.raises(ValueError):
        fit.predict(Xn, "banana")
    with pytest.raises(ValueError):
        rg.polynomial(x, y, degree=0)
    with pytest.raises(TypeError):
        rg.polynomial(x, y, degree=True)


def test_summary_and_anova_text(rng):
    fit = rg.ols(rng.normal(size=(20, 2)), rng.normal(size=20), names=["temp", "pressure"])
    assert "temp" in fit.summary()
    assert "Residual" in fit.anova_table()


def test_weighted_fit_and_weight_validation():
    x = np.arange(8.0)
    y = 2 * x
    y[7] += 20
    w = np.ones(8)
    w[7] = 1e-6
    assert rg.linear(x, y, weights=w).coef[1] == pytest.approx(2, abs=1e-3)

    with pytest.raises(ValueError, match="non-negative"):
        rg.linear(x, y, weights=[-1.0, 1, 1, 1, 1, 1, 1, 1])
    # Only 2 positive weights for a 2-parameter model leaves 0 residual dof
    with pytest.raises(ValueError, match="positively weighted"):
        rg.linear([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], weights=[1.0, 1.0, 0.0, 0.0])


def test_weighted_linear_prediction_intervals_vif_and_has_intercept_reconciliation(rng):
    x = np.linspace(0.0, 4.0, 16)
    y = 1.5 + 2.2 * x + rng.normal(0.0, 0.15, 16)
    f_ols = rg.linear(x, y)
    f_wconst = rg.linear(x, y, weights=np.full(16, 2500.0))

    Xn = np.column_stack([np.ones(3), [0.5, 2.0, 3.5]])
    _, plo0, phi0 = f_ols.predict(Xn, "prediction")
    _, plow, phiw = f_wconst.predict(Xn, "prediction")
    assert plow == pytest.approx(plo0, rel=1e-12)
    assert phiw == pytest.approx(phi0, rel=1e-12)

    # Explicit weights_new scales observation noise variance as sigma^2 / weights_new
    _, plo_hi_w, phi_hi_w = f_ols.predict(Xn, "prediction", weights_new=100.0)
    _, clo0, chi0 = f_ols.predict(Xn, "confidence")
    assert np.all((phi_hi_w - plo_hi_w) < (phi0 - plo0))
    assert np.all((phi_hi_w - plo_hi_w) > (chi0 - clo0))
    with pytest.raises(ValueError):
        f_ols.predict(Xn, "prediction", weights_new=-1.0)
    with pytest.raises(ValueError):
        f_ols.predict(Xn, "prediction", weights_new=[1.0, 2.0])

    # Zero-weighted extreme predictor outlier must never corrupt VIF
    X_clean = rng.normal(size=(25, 3))
    y_clean = 1.0 + X_clean @ [2.0, -1.0, 0.5] + rng.normal(0, 0.1, 25)
    w_sub = np.linspace(1.0, 3.0, 25)
    vif_ref = rg.ols(X_clean, y_clean, weights=w_sub).vif()

    X_dirty = np.vstack([X_clean, [[1e9, -1e9, 5e8]]])
    y_dirty = np.append(y_clean, 1e12)
    w_dirty = np.append(w_sub, 0.0)
    vif_dirty = rg.ols(X_dirty, y_dirty, weights=w_dirty).vif()
    for k in vif_ref:
        assert vif_dirty[k] == pytest.approx(vif_ref[k], rel=1e-12)

    # Direct LinearFit(X_no_ones, y) without has_intercept=False reconciles has_intercept to False
    f_direct = rg.LinearFit(X_clean, y_clean, names=["a", "b", "c"])
    f_no_int = rg.ols(X_clean, y_clean, names=["a", "b", "c"], intercept=False)
    assert f_direct.has_intercept is False
    assert f_direct.r2 == pytest.approx(f_no_int.r2, rel=1e-12)
    assert set(f_direct.vif().keys()) == {"a", "b", "c"}


def test_rank_deficient_and_domain_errors():
    x = np.arange(6.0)
    with pytest.raises(np.linalg.LinAlgError):
        rg.ols(np.column_stack([x, 2 * x]), x)
    with pytest.raises(np.linalg.LinAlgError):
        rg.linear([3.0, 3.0, 3.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        rg.linear([True, False, True, False], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        rg.linear([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])


def test_too_few_points():
    with pytest.raises(ValueError):
        rg.ols([[1.0], [2.0]], [1, 2])


def test_diagnostics_shapes_flags_and_degenerate_cases(rng):
    x = rng.normal(size=30)
    y = 1 + x + rng.normal(0, 0.2, 30)
    y[5] += 3
    fit = rg.linear(x, y)
    assert np.argmax(np.abs(fit.studentized_residuals)) == 5
    assert fit.leverage.sum() == pytest.approx(2)
    assert 0 < fit.durbin_watson
    assert fit.durbin_watson < 4

    # High-leverage observation h_ii == 1.0 must yield NaN standardized residual and Cook's D without warnings
    X_lev = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]])
    y_lev = np.array([10.0, 2.1, 3.9, 6.1, 7.9])
    fit_lev = rg.ols(X_lev, y_lev)
    assert fit_lev.leverage[0] == pytest.approx(1.0)
    assert np.isnan(fit_lev.standardized_residuals[0])
    assert np.isnan(fit_lev.cooks_distance[0])
    assert np.all(np.isfinite(fit_lev.standardized_residuals[1:]))

    # df_resid == 1 (n=3, p=2): external studentized residuals have 0 dof and must be NaN (never 0.0)
    fit_df1 = rg.linear([1.0, 2.0, 3.0], [1.0, 2.5, 3.1])
    assert fit_df1.df_resid == 1
    assert np.all(np.isnan(fit_df1.studentized_residuals))

    # Exact noiseless fit (sigma == 0) and constant response (sst == 0)
    fit_exact = rg.linear([-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 5.0, 5.0])
    assert fit_exact.sigma == 0.0
    assert np.all(np.isnan(fit_exact.standardized_residuals))
    assert np.all(np.isnan(fit_exact.studentized_residuals))
    assert np.all(np.isnan(fit_exact.cooks_distance))
    assert np.isnan(fit_exact.durbin_watson)

    fit_const_y = rg.linear([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])
    assert fit_const_y.sst == 0.0
    assert fit_const_y.r2 == 1.0


def test_vif_detects_collinearity(rng):
    a = rng.normal(size=50)
    X = np.column_stack([a, a + rng.normal(0, 0.01, 50), rng.normal(size=50)])
    v = rg.ols(X, rng.normal(size=50)).vif()
    assert v["x1"] > 100
    assert v["x3"] < 2


def test_no_intercept_model():
    x = np.arange(1.0, 8.0)
    fit = rg.ols(x, 3 * x + 0.01, intercept=False)
    assert fit.names == ["x1"]
    assert fit.coef[0] == pytest.approx(3, abs=0.01)


def test_calibration_roundtrip_negative_slope_weighted_and_fieller():
    conc = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0])
    sig = 0.05 + 0.1 * conc + np.array([0.004, -0.003, 0.002, -0.004, 0.003, -0.002])
    cal = rg.Calibration(conc, sig)
    x0, lo, hi = cal.concentration(0.05 + 0.1 * 7)
    assert lo < 7.0
    assert 7.0 < hi
    assert x0 == pytest.approx(7.0, abs=0.1)

    # Inferred replicates from multi-element signal array vs explicit replicates
    x3_auto = cal.concentration([0.75, 0.75, 0.75])
    x3_exp = cal.concentration([0.75, 0.75, 0.75], replicates=3)
    assert x3_auto == pytest.approx(x3_exp)
    assert (x3_auto[2] - x3_auto[1]) < (hi - lo)
    with pytest.raises(ValueError, match="conflicts"):
        cal.concentration([0.75, 0.75, 0.75], replicates=2)

    # Fieller bounds agree closely with delta when slope is well-determined
    xf, lof, hif = cal.concentration(0.75, method="fieller")
    assert xf == pytest.approx(x0, abs=0.1)
    assert lof < xf
    assert xf < hif

    assert 0.0 < cal.lod()
    assert cal.lod() < cal.loq()
    assert cal.loq() / cal.lod() == pytest.approx(10.0 / 3.3)

    # Negative-slope calibration curve (e.g. competitive immunoassay) and paired NaN alignment
    conc_nan = np.array([0.0, np.nan, 1.0, 2.0, 5.0, 10.0, 20.0])
    sig_neg = np.array([2.50, 9.99, 2.35, 2.19, 1.76, 0.99, -0.51])
    w_cal = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    cal_neg = rg.Calibration(conc_nan, sig_neg, weights=w_cal)
    assert cal_neg.slope < 0.0
    assert cal_neg.lod() > 0.0
    assert cal_neg.loq() > 0.0
    xn, lon, hin = cal_neg.concentration(1.75, unknown_weight=2.0, method="fieller")
    assert lon < xn
    assert xn < hin

    # Weak/non-significant slope (Fieller g >= 1): Fieller raises ValueError, delta emits RuntimeWarning
    cal_weak = rg.Calibration([0.0, 1.0, 2.0, 3.0], [1.0, 2.2, 0.8, 2.1])
    with pytest.raises(ValueError, match="Fieller"):
        cal_weak.concentration(1.5, conf=0.99, method="fieller")
    with pytest.warns(RuntimeWarning, match="Fieller"):
        cal_weak.concentration(1.5, conf=0.99, method="delta")

    assert "LOD" in cal.summary()

    # Extreme concentration scales (1e-180 and 1e180) must never underflow/overflow sxx
    for sc in (1e-180, 1e180):
        cal_sc = rg.Calibration(conc * sc, sig)
        for meth in ("delta", "fieller"):
            x0_b, lo_b, hi_b = cal.concentration(0.75, method=meth)
            x0_s, lo_s, hi_s = cal_sc.concentration(0.75, method=meth)
            assert x0_s == pytest.approx(x0_b * sc, rel=1e-12)
            assert lo_s == pytest.approx(lo_b * sc, rel=1e-12)
            assert hi_s == pytest.approx(hi_b * sc, rel=1e-12)


def test_nonlinear_arrhenius_shapes_weights_and_singular_warning(rng):
    T = np.linspace(300, 400, 12)
    k = 1e7 * np.exp(-50000 / (8.314 * T)) * (1 + rng.normal(0, 0.02, 12))
    f = rg.nonlinear(lambda T, lnA, Ea: np.exp(lnA - Ea / (8.314 * T)), T, k, p0=[15, 45000], names=["lnA", "Ea"])
    lo, hi = f.conf_int()[1]
    assert lo < 50000
    assert 50000 < hi
    assert "Ea" in str(f)
    m, blo, bhi = f.predict(T, "prediction")
    assert np.all(blo < m)
    assert np.all(m < bhi)

    # Scalar prediction returns matching scalar shapes
    ms, los, his = f.predict(350.0, "confidence")
    assert np.ndim(ms) == 0
    assert np.ndim(los) == 0
    assert np.ndim(his) == 0
    assert los < ms
    assert ms < his
    assert np.ndim(f.predict(350.0)) == 0

    # Weighted nonlinear R^2 uses 1 / sigma^2
    x_w = np.linspace(0.0, 4.0, 10)
    y_w = 2.0 * np.exp(-0.5 * x_w)
    y_w[-1] += 5.0
    sig = np.ones(10) * 0.01
    sig[-1] = 100.0
    fw = rg.nonlinear(lambda x, a, b: a * np.exp(-b * x), x_w, y_w, p0=[1.8, 0.4], sigma=sig)
    assert fw.r2 > 0.999

    # Overparameterised model emits RuntimeWarning for singular pcov
    with pytest.warns(RuntimeWarning, match="pcov"):
        rg.nonlinear(lambda x, a, b: (a + b) * x, np.arange(1.0, 8.0), 3.0 * np.arange(1.0, 8.0), p0=[1.0, 1.0])

    with pytest.raises(ValueError):
        rg.nonlinear(lambda x, a, b: a + b * x, [1.0, 2.0], [3.0, 5.0], p0=[1.0, 2.0])
    with pytest.raises(ValueError):
        rg.nonlinear(lambda x, a: a * x, [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], p0=[1.0], sigma=[1.0, -1.0, 1.0])

    # Weighted nonlinear prediction intervals must stay in physical y units (never adding dimensionless 1.0)
    x_um = np.linspace(0.0, 3.0, 15)
    y_um = 1e-6 * (2.5 * np.exp(-0.4 * x_um) + np.sin(np.arange(15)) * 0.03)
    fn_exp = lambda xv, a, b: a * np.exp(-b * xv)
    f_unw = rg.nonlinear(fn_exp, x_um, y_um, p0=[2e-6, 0.3])
    f_w_scalar = rg.nonlinear(fn_exp, x_um, y_um, p0=[2e-6, 0.3], sigma=1e-8)
    f_w_arr = rg.nonlinear(fn_exp, x_um, y_um, p0=[2e-6, 0.3], sigma=np.full(15, 5e-7))
    assert f_w_scalar.sigma == pytest.approx(f_unw.sigma, rel=1e-12)

    _, lo_unw, hi_unw = f_unw.predict([1.0, 2.0], "prediction")
    _, lo_ws, hi_ws = f_w_scalar.predict([1.0, 2.0], "prediction")
    _, lo_wa, hi_wa = f_w_arr.predict([1.0, 2.0], "prediction")
    _, lo_wa_new, hi_wa_new = f_w_arr.predict([1.0, 2.0], "prediction", sigma_new=5e-7)
    assert (hi_ws - lo_ws) == pytest.approx(hi_unw - lo_unw, rel=1e-11)
    assert (hi_wa - lo_wa) == pytest.approx(hi_unw - lo_unw, rel=1e-11)
    assert (hi_wa_new - lo_wa_new) == pytest.approx(hi_unw - lo_unw, rel=1e-11)
    assert np.all((hi_wa - lo_wa) < 1e-5)
    with pytest.raises(ValueError):
        f_w_arr.predict([1.0, 2.0], "prediction", sigma_new=-1.0)


def test_deming_symmetric_scale_offset_and_ols_limit(rng):
    true = rng.uniform(0, 100, 60)
    x = true + rng.normal(0, 2, 60)
    y = 1.02 * true + 0.5 + rng.normal(0, 2, 60)
    d = rg.deming(x, y)
    assert d.slope_ci[0] < 1.02
    assert 1.02 < d.slope_ci[1]
    with pytest.raises(ValueError):
        rg.deming([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        rg.deming(x, y, error_ratio=-1.0)

    # As error_ratio -> inf (1e20), Deming converges smoothly to ordinary least squares without cancellation
    ols_fit = rg.linear(x, y)
    d_ols = rg.deming(x, y, error_ratio=1e20)
    assert d_ols.slope == pytest.approx(ols_fit.coef[1], rel=1e-10)
    assert d_ols.intercept == pytest.approx(ols_fit.coef[0], rel=1e-10)

    # Scale invariance (1e-150, 1e150) and offset invariance (1e12 + x)
    for sc in (1e-150, 1e150):
        ds = rg.deming(x * sc, y * sc)
        assert ds.slope == pytest.approx(d.slope, rel=1e-11)
        assert ds.intercept == pytest.approx(d.intercept * sc, rel=1e-11)

    x_dyad = np.round(x * 16.0) / 16.0
    d_dyad = rg.deming(x_dyad, y)
    d_shift = rg.deming(float(2**38) + x_dyad, y)
    assert d_shift.slope == pytest.approx(d_dyad.slope, rel=1e-12)


def test_one_way_anova_tukey_kramer_and_zero_within_ms():
    r = anova.one_way([1, 2, 3, 2], [5, 6, 5, 7], [1, 2, 2, 1], labels=["A", "B", "C"])
    assert r.p_value < 0.001
    assert r.extra["means"]["B"] == pytest.approx(5.75)
    t = anova.tukey_table(r)
    assert "A" in t
    assert len(r.extra["tukey"]) == 3
    assert "Between" in str(r)

    # Unbalanced design with a single-observation group still produces Tukey-Kramer comparisons
    r_unbal = anova.one_way([10.0, 10.2, 9.8], [15.0, 15.1, 14.9], [12.5], labels=["low", "high", "single"])
    assert len(r_unbal.extra["tukey"]) == 3

    # Zero within-group MS guarded cleanly without warnings
    r_zero_diff = anova.one_way([2.0, 2.0], [5.0, 5.0])
    assert np.isinf(r_zero_diff.f_stat)
    assert r_zero_diff.p_value == 0.0

    r_zero_same = anova.one_way([2.0, 2.0], [2.0, 2.0])
    assert r_zero_same.f_stat == 0.0
    assert r_zero_same.p_value == 1.0

    with pytest.raises(ValueError):
        anova.one_way([1.0, 2.0], [3.0, 4.0], labels=["only_one"])
    with pytest.raises(ValueError):
        anova.one_way([1.0], [2.0])


def test_one_way_needs_two_groups():
    with pytest.raises(ValueError):
        anova.one_way([1, 2, 3])


def test_two_way_ss_decomposition_cancellation_and_tests_dict(rng):
    A = np.repeat([0, 1], 12)
    B = np.tile(np.repeat([0, 1, 2], 4), 2)
    y = rng.normal(size=24) + A
    r = anova.two_way(y, A, B)
    ss = sum(row[2] for row in r.rows[:4])
    assert ss == pytest.approx(r.rows[4][2])
    assert r.rows[0][5] < 0.05
    assert set(r.extra["tests"].keys()) == {"A", "B", "A x B"}

    # Huge main effects with identically zero interaction must give non-negative ~0 ss_ab (no cancellation)
    A2 = np.repeat([0, 1], 6)
    B2 = np.tile(np.repeat([0, 1, 2], 2), 2)
    noise = np.tile([0.01, -0.01], 6)
    y_pure_main = 1e8 * A2 + 5e7 * B2 + noise
    r_main = anova.two_way(y_pure_main, A2, B2)
    ss_ab = r_main.rows[2][2]
    assert ss_ab >= 0.0
    assert ss_ab == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(TypeError):
        anova.two_way([True] * 8, [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0, 1, 1])
    with pytest.raises(ValueError):
        anova.two_way([1.0, 2.0, 3.0, 4.0], [0, 0, 0, 0], [0, 0, 1, 1])


def test_two_way_unbalanced_raises():
    with pytest.raises(ValueError, match="balanced"):
        anova.two_way([1, 2, 3, 4, 5], [0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
