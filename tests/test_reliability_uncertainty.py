import numpy as np
import pytest
from scipy import stats

from engstat import datasets
from engstat import distributions as dist
from engstat import reliability as rel
from engstat import uncertainty as unc


def test_weibull_methods_agree(rng):
    t = stats.weibull_min.rvs(1.5, scale=200, size=60, random_state=rng)
    m, r = rel.weibull_fit(t), rel.weibull_fit(t, method="rank_regression")
    assert m.beta == pytest.approx(r.beta, rel=0.2) and m.eta == pytest.approx(r.eta, rel=0.15)
    assert m.beta_ci[0] < m.beta < m.beta_ci[1] and "wear-out" in str(m)


def test_weibull_b_life_and_functions():
    f = rel.WeibullFit(2.0, 1000.0, "given")
    assert f.b_life(10) == pytest.approx(1000 * (-np.log(0.9)) ** 0.5)
    assert f.reliability(1000) == pytest.approx(np.exp(-1)) and f.cdf(0) == 0
    assert f.hazard(1000) == pytest.approx(2 / 1000)
    assert f.mean_life == pytest.approx(1000 * 0.886227, rel=1e-5)


def test_weibull_censored_rank_regression(rng):
    t = stats.weibull_min.rvs(2, scale=100, size=30, random_state=rng)
    f = rel.weibull_fit(np.minimum(t, 90), t < 90, method="rank_regression")
    assert f.n_censored == int((t >= 90).sum()) and 1 < f.beta < 3.5


def test_weibull_input_errors():
    with pytest.raises(ValueError):
        rel.weibull_fit([1, 2, 3], [True, False, False])
    with pytest.raises(ValueError):
        rel.weibull_fit([1, -2, 3])
    with pytest.raises(ValueError):
        rel.weibull_fit([1, 2, 3], method="guess")


def test_kaplan_meier_no_censoring_is_ecdf():
    km = rel.kaplan_meier([1, 2, 3, 4])
    assert km.survival.tolist() == pytest.approx([0.75, 0.5, 0.25, 0.0])
    assert np.all(km.lower <= km.survival) and np.all(km.survival <= km.upper)


def test_mtbf_ci():
    mtbf, (lo, hi) = rel.mtbf_ci(10000, 5)
    assert mtbf == 2000 and lo < mtbf < hi


def test_gum_linear_exact():
    b = unc.propagate(lambda a, c: 2 * a - 3 * c, {"a": 1.0, "c": 1.0}, {"a": 0.1, "c": 0.2})
    assert b.u == pytest.approx(np.hypot(0.2, 0.6)) and b.sensitivity["c"] == pytest.approx(-3)
    assert sum(b.percent.values()) == pytest.approx(100) and b.k == pytest.approx(1.95996, rel=1e-4)
    assert "nu_eff" in str(b)


def test_gum_small_dof_widens_k():
    b = unc.propagate(lambda a: a, {"a": 1.0}, {"a": 0.1}, dof={"a": 5})
    assert b.dof_eff == pytest.approx(5) and b.k == pytest.approx(stats.t.ppf(0.975, 5))


def test_monte_carlo_generators():
    for gen, u in ((unc.normal(0, 1), 1), (unc.rectangular(0, 1), 1 / np.sqrt(3)),
                   (unc.triangular(0, 1), 1 / np.sqrt(6)), (unc.student_t(0, 1, 10), np.sqrt(10 / 8))):
        r = unc.monte_carlo(lambda x: x, {"x": gen}, 400_000)
        assert r.u == pytest.approx(u, rel=0.01)
    with pytest.raises(ValueError):
        unc.monte_carlo(lambda x: x, {"x": unc.normal(0, 1)}, 1000, interval="widest")


def test_monte_carlo_nonlinear_asymmetric():
    r = unc.monte_carlo(lambda x: np.exp(x), {"x": unc.normal(0, 0.5)}, 400_000)
    lo, hi = r.interval
    assert (hi - 1) > (1 - lo) and "shortest" in str(r)


def test_fit_best_identifies_weibull(rng):
    x = stats.weibull_min.rvs(3.0, scale=10, size=500, random_state=rng)
    fits = dist.fit_best(x)
    assert fits[0].name == "weibull_min" and "delta AIC" in dist.comparison_table(fits)
    assert fits[0].dist.mean() == pytest.approx(x.mean(), rel=0.05)


def test_fit_best_skips_positive_families_for_negative_data(rng):
    names = [f.name for f in dist.fit_best(rng.normal(0, 1, 100))]
    assert "lognorm" not in names and "norm" in names


def test_probability_plot_data(rng):
    osm, osr, (slope, intercept, r) = dist.probability_plot_data(rng.normal(5, 2, 100))
    assert r > 0.98 and slope == pytest.approx(2, rel=0.2)


def test_datasets():
    d = datasets.load("longley")
    assert d["TOTEMP"].size == 16 and datasets.load("filtration")["rate"].size == 16
    with pytest.raises(KeyError):
        datasets.load("nope")
