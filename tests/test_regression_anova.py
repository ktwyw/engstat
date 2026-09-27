import numpy as np
import pytest

from engstat import anova
from engstat import regression as rg


def test_exact_line_recovered():
    x = np.arange(10.0)
    fit = rg.linear(x, 3 + 2 * x + np.array([0.01, -0.01] * 5))
    assert fit.coef == pytest.approx([3, 2], abs=0.01) and fit.r2 > 0.9999


def test_polynomial_and_bands(rng):
    x = np.linspace(0, 5, 30)
    y = 1 + 0.5 * x - 0.2 * x**2 + rng.normal(0, 0.1, 30)
    fit = rg.polynomial(x, y, 2)
    Xn = np.column_stack([np.ones(5), np.linspace(0, 5, 5), np.linspace(0, 5, 5) ** 2])
    m, clo, chi = fit.predict(Xn, "confidence")
    _, plo, phi = fit.predict(Xn, "prediction")
    assert np.all(plo < clo) and np.all(clo < m) and np.all(m < chi) and np.all(chi < phi)
    with pytest.raises(ValueError):
        fit.predict(Xn, "banana")


def test_summary_and_anova_text(rng):
    fit = rg.ols(rng.normal(size=(20, 2)), rng.normal(size=20), names=["temp", "pressure"])
    assert "temp" in fit.summary() and "Residual" in fit.anova_table()


def test_weighted_fit_downweights_outlier():
    x = np.arange(8.0)
    y = 2 * x
    y[7] += 20
    w = np.ones(8)
    w[7] = 1e-6
    assert rg.linear(x, y, weights=w).coef[1] == pytest.approx(2, abs=1e-3)


def test_rank_deficient_raises():
    x = np.arange(6.0)
    with pytest.raises(np.linalg.LinAlgError):
        rg.ols(np.column_stack([x, 2 * x]), x)


def test_too_few_points():
    with pytest.raises(ValueError):
        rg.ols([[1.0], [2.0]], [1, 2])


def test_diagnostics_shapes_and_flags(rng):
    x = rng.normal(size=30)
    y = 1 + x + rng.normal(0, .2, 30)
    y[5] += 3
    fit = rg.linear(x, y)
    assert np.argmax(np.abs(fit.studentized_residuals)) == 5
    assert fit.leverage.sum() == pytest.approx(2)
    assert 0 < fit.durbin_watson < 4


def test_vif_detects_collinearity(rng):
    a = rng.normal(size=50)
    X = np.column_stack([a, a + rng.normal(0, 0.01, 50), rng.normal(size=50)])
    v = rg.ols(X, rng.normal(size=50)).vif()
    assert v["x1"] > 100 and v["x3"] < 2


def test_no_intercept_model():
    x = np.arange(1.0, 8.0)
    fit = rg.ols(x, 3 * x + 0.01, intercept=False)
    assert fit.names == ["x1"] and fit.coef[0] == pytest.approx(3, abs=0.01)


def test_calibration_roundtrip_and_limits():
    conc = np.array([0, 1, 2, 5, 10, 20.0])
    sig = 0.05 + 0.1 * conc + np.array([0.004, -0.003, 0.002, -0.004, 0.003, -0.002])
    cal = rg.Calibration(conc, sig)
    x0, lo, hi = cal.concentration(0.05 + 0.1 * 7)
    assert lo < 7 < hi and x0 == pytest.approx(7, abs=0.1)
    x3 = cal.concentration([0.75, 0.75, 0.75], replicates=3)
    assert (x3[2] - x3[1]) < (hi - lo)  # replicates narrow the interval
    assert 0 < cal.lod() < cal.loq() and cal.loq() / cal.lod() == pytest.approx(10 / 3.3)


def test_nonlinear_arrhenius(rng):
    T = np.linspace(300, 400, 12)
    k = 1e7 * np.exp(-50000 / (8.314 * T)) * (1 + rng.normal(0, 0.02, 12))
    f = rg.nonlinear(lambda T, lnA, Ea: np.exp(lnA - Ea / (8.314 * T)), T, k, p0=[15, 45000], names=["lnA", "Ea"])
    lo, hi = f.conf_int()[1]
    assert lo < 50000 < hi and "Ea" in str(f)
    m, blo, bhi = f.predict(T, "prediction")
    assert np.all(blo < m) and np.all(m < bhi)


def test_deming_symmetric_case(rng):
    true = rng.uniform(0, 100, 60)
    x, y = true + rng.normal(0, 2, 60), 1.02 * true + 0.5 + rng.normal(0, 2, 60)
    d = rg.deming(x, y)
    assert d.slope_ci[0] < 1.02 < d.slope_ci[1]
    with pytest.raises(ValueError):
        rg.deming([1, 2, 3], [1, 2])


def test_one_way_anova_and_tukey():
    r = anova.one_way([1, 2, 3, 2], [5, 6, 5, 7], [1, 2, 2, 1], labels=["A", "B", "C"])
    assert r.p_value < 0.001 and r.extra["means"]["B"] == pytest.approx(5.75)
    t = anova.tukey_table(r)
    assert "A" in t and len(r.extra["tukey"]) == 3
    assert "Between" in str(r)


def test_one_way_needs_two_groups():
    with pytest.raises(ValueError):
        anova.one_way([1, 2, 3])


def test_two_way_ss_decomposition(rng):
    A = np.repeat([0, 1], 12)
    B = np.tile(np.repeat([0, 1, 2], 4), 2)
    y = rng.normal(size=24) + A
    r = anova.two_way(y, A, B)
    ss = sum(row[2] for row in r.rows[:4])
    assert ss == pytest.approx(r.rows[4][2])
    assert r.rows[0][5] < 0.05


def test_two_way_unbalanced_raises():
    with pytest.raises(ValueError, match="balanced"):
        anova.two_way([1, 2, 3, 4, 5], [0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
