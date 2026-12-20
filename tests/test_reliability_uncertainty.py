import numpy as np
import pytest
from scipy import stats

from engstat import datasets
from engstat import distributions as dist
from engstat import reliability as rel
from engstat import uncertainty as unc


# ---------------------------------------------------------------------------- reliability
def test_weibull_methods_agree(rng):
    t = stats.weibull_min.rvs(1.5, scale=200, size=60, random_state=rng)
    m = rel.weibull_fit(t)
    r = rel.weibull_fit(t, method="rank_regression")
    assert m.beta == pytest.approx(r.beta, rel=0.2)
    assert m.eta == pytest.approx(r.eta, rel=0.15)
    assert m.beta_ci[0] < m.beta < m.beta_ci[1]
    assert "wear-out" in str(m)


def test_weibull_scale_invariance_and_tight_clusters():
    t = np.array([1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0])
    f = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], bool)
    base = rel.weibull_fit(t, f)
    assert base.cov_log is not None
    eigs = np.linalg.eigvalsh(base.cov_log)
    assert np.all(eigs > 0.0)

    for scale in (1e-300, 1e-120, 1e120, 1e300):
        scaled = rel.weibull_fit(t * scale, f)
        assert scaled.beta == pytest.approx(base.beta, rel=1e-12)
        assert (scaled.eta / scale) == pytest.approx(base.eta, rel=1e-12)
        assert np.allclose(scaled.cov_log, base.cov_log, rtol=1e-12)

    # Tight failure cluster (high beta ~ 1e4) converges without overflow
    cluster = np.array([1000.0, 1000.05, 1000.08, 1000.12, 1000.15])
    fc = rel.weibull_fit(cluster)
    assert fc.beta > 5_000.0
    assert fc.eta == pytest.approx(1000.1, rel=1e-3)


def test_weibull_b_life_and_b_life_ci():
    f = rel.WeibullFit(2.0, 1000.0, "given")
    assert f.b_life(10) == pytest.approx(1000.0 * (-np.log(0.9)) ** 0.5)
    assert f.reliability(1000) == pytest.approx(np.exp(-1.0))
    assert f.cdf(0) == 0.0
    assert f.hazard(1000) == pytest.approx(2.0 / 1000.0)
    assert f.hazard(0.0) == 0.0
    assert rel.WeibullFit(1.0, 500.0, "given").hazard(0.0) == pytest.approx(1.0 / 500.0)
    assert np.isinf(rel.WeibullFit(0.5, 500.0, "given").hazard(0.0))
    h_arr = rel.WeibullFit(0.5, 500.0, "given").hazard([0.0, 500.0])
    assert np.isinf(h_arr[0])
    assert h_arr[1] == pytest.approx(0.5 / 500.0)
    for meth in (f.reliability, f.cdf, f.hazard):
        with pytest.raises(ValueError):
            meth(-1.0)
        with pytest.raises(ValueError):
            meth([1.0, -0.1])
    assert f.mean_life == pytest.approx(1000.0 * 0.886227, rel=1e-5)

    with pytest.raises(ValueError):
        f.b_life(0.0)
    with pytest.raises(ValueError):
        f.b_life(100.0)
    with pytest.raises(ValueError):
        f.b_life_ci(10.0)

    # Full 2x2 delta-method B10 CI includes off-diagonal covariance cross-term
    t = np.array([120.0, 180.0, 210.0, 260.0, 310.0, 400.0])
    fl = np.array([True, True, True, True, False, False])
    mle = rel.weibull_fit(t, fl)
    lo, hi = mle.b_life_ci(10.0, conf=0.95)
    b10 = mle.b_life(10.0)
    assert lo < b10 < hi
    # Verify cross-term is nonzero so 2x2 variance differs from naive diagonal-only variance
    assert abs(mle.cov_log[0, 1]) > 1e-6


def test_adjusted_ranks_tie_breaking_and_censored_rr(rng):
    # Failure and suspension tied at t = 20 must produce identical ranks regardless of input order
    t1 = np.array([10.0, 20.0, 20.0, 30.0])
    f1 = np.array([True, False, True, True])
    t2 = np.array([10.0, 20.0, 20.0, 30.0])
    f2 = np.array([True, True, False, True])
    tt1, F1 = rel.adjusted_ranks(t1, f1)
    tt2, F2 = rel.adjusted_ranks(t2, f2)
    assert np.array_equal(tt1, tt2)
    assert np.allclose(F1, F2, rtol=1e-15)

    t = stats.weibull_min.rvs(2, scale=100, size=30, random_state=rng)
    fit_rr = rel.weibull_fit(np.minimum(t, 90), t < 90, method="rank_regression")
    assert fit_rr.n_censored == int((t >= 90).sum())
    assert 1.0 < fit_rr.beta < 3.5


def test_weibull_and_rank_input_errors():
    with pytest.raises(ValueError):
        rel.median_ranks(0)
    with pytest.raises(ValueError):
        rel.weibull_fit([1, 2, 3], [True, False, False])
    with pytest.raises(ValueError):
        rel.weibull_fit([1, -2, 3])
    with pytest.raises(ValueError):
        rel.weibull_fit([1, 2, 3], method="guess")
    with pytest.raises(ValueError):
        rel.weibull_fit([5.0, 5.0, 5.0], method="rank_regression")
    with pytest.raises(ValueError):
        rel.weibull_fit([5.0, 5.0, 5.0], method="mle")


def test_kaplan_meier_no_censoring_and_validation():
    km = rel.kaplan_meier([1, 2, 3, 4])
    assert km.survival.tolist() == pytest.approx([0.75, 0.5, 0.25, 0.0])
    assert np.all(km.lower[:-1] <= km.survival[:-1])
    assert np.all(km.survival[:-1] <= km.upper[:-1])
    assert km.lower[-1] == 0.0
    assert np.isnan(km.upper[-1])
    assert "survival" in km.summary()

    with pytest.raises(ValueError):
        rel.kaplan_meier([1.0, 2.0], [True])
    with pytest.raises(ValueError):
        rel.kaplan_meier([-1.0, 2.0])


def test_mtbf_ci_modes_and_zero_failures():
    mtbf, (lo, hi) = rel.mtbf_ci(10_000, 5, time_terminated=True)
    assert mtbf == 2000.0
    assert lo < mtbf < hi

    _, (lo_t2, hi_t2) = rel.mtbf_ci(10_000, 5, time_terminated=False)
    assert lo_t2 > lo
    assert hi_t2 == pytest.approx(hi)

    mtbf0, (lo0, hi0) = rel.mtbf_ci(10_000.0, 0, conf=0.95, time_terminated=True)
    assert np.isinf(mtbf0)
    assert np.isinf(hi0)
    assert lo0 == pytest.approx(-10_000.0 / np.log(0.05), rel=1e-12)

    with pytest.raises(ValueError):
        rel.mtbf_ci(10_000.0, 0, time_terminated=False)
    with pytest.raises(ValueError):
        rel.mtbf_ci(0.0, 2)
    with pytest.raises(ValueError):
        rel.mtbf_ci(100.0, -1)


# ---------------------------------------------------------------------------- uncertainty
def test_gum_linear_exact_and_sub_picometer_scale():
    b = unc.propagate(lambda a, c: 2 * a - 3 * c, {"a": 1.0, "c": 1.0}, {"a": 0.1, "c": 0.2})
    assert b.u == pytest.approx(np.hypot(0.2, 0.6))
    assert b.sensitivity["c"] == pytest.approx(-3.0)
    assert sum(b.percent.values()) == pytest.approx(100.0)
    assert b.k == pytest.approx(1.95996, rel=1e-4)
    assert "nu_eff" in str(b)

    # Physical constants well below 1e-12 (elementary charge q = 1.602176634e-19 C)
    q_val = 1.602176634e-19
    uq = 1.0e-27
    bq = unc.propagate(lambda q, V: q * V, {"q": q_val, "V": 2.5}, {"q": uq, "V": 1e-4})
    assert bq.sensitivity["q"] == pytest.approx(2.5, rel=1e-9)
    assert bq.u == pytest.approx(np.hypot(2.5 * uq, q_val * 1e-4), rel=1e-9)

    # Small |x| << u(x) must step relative to |x| (not u(x)), avoiding x - h <= 0 domain violations
    b_log = unc.propagate(lambda x: np.log(x), {"x": 1e-3}, {"x": 50.0})
    assert b_log.sensitivity["x"] == pytest.approx(1e3, rel=1e-9)
    assert b_log.u == pytest.approx(5e4, rel=1e-9)

    b_cubic = unc.propagate(lambda x: x**3, {"x": 1e-4}, {"x": 100.0})
    assert b_cubic.sensitivity["x"] == pytest.approx(3e-8, rel=1e-8)


def test_gum_small_dof_and_correlated_warnings():
    b = unc.propagate(lambda a: a, {"a": 1.0}, {"a": 0.1}, dof={"a": 5})
    assert b.dof_eff == pytest.approx(5.0)
    assert b.k == pytest.approx(stats.t.ppf(0.975, 5))

    # Nonzero correlation with finite dof warns and avoids sub-unity nu_eff explosion
    with pytest.warns(RuntimeWarning, match="Welch-Satterthwaite"):
        bc = unc.propagate(
            lambda a, b: a + b,
            {"a": 1.0, "b": 1.0},
            {"a": 0.1, "b": 0.1},
            dof={"a": 4, "b": 4},
            correlation=[[1.0, -0.999], [-0.999, 1.0]],
        )
    assert np.isinf(bc.dof_eff)
    assert bc.k == pytest.approx(stats.norm.ppf(0.975))
    assert sum(bc.percent.values()) == pytest.approx(100.0)

    # Zero first-order gradient at stationary point emits RuntimeWarning
    with pytest.warns(RuntimeWarning, match="zero gradient"):
        bz = unc.propagate(lambda x: x**2, {"x": 0.0}, {"x": 0.1})
    assert bz.u == 0.0


def test_gum_validation_errors():
    with pytest.raises(ValueError):
        unc.propagate(lambda a: a, {"a": 1.0}, {"a": 0.1}, dof={"a": 5}, conf=1.2)
    with pytest.raises(ValueError):
        unc.propagate(lambda a: a, {"a": 1.0}, {"a": -0.1})
    with pytest.raises(ValueError):
        unc.propagate(lambda a: a, {"a": 1.0}, {"a": 0.1}, dof={"a": 0})
    with pytest.raises(ValueError, match="not present in values"):
        unc.propagate(lambda a: a, {"a": 1.0}, {"typo_a": 0.1})
    with pytest.raises(ValueError, match="not present in values"):
        unc.propagate(lambda a: a, {"a": 1.0}, {"a": 0.1}, dof={"typo_a": 5})
    with pytest.raises(ValueError):
        unc.propagate(
            lambda a, b: a + b,
            {"a": 1.0, "b": 1.0},
            {"a": 0.1, "b": 0.1},
            correlation=[[1.0, 0.5], [0.2, 1.0]],
        )
    with pytest.raises(ValueError):
        unc.propagate(
            lambda a, b: a + b,
            {"a": 1.0, "b": 1.0},
            {"a": 0.1, "b": 0.1},
            correlation=[[1.0, 1.5], [1.5, 1.0]],
        )


def test_monte_carlo_generators_and_validation():
    cases = (
        (unc.normal(0, 1), 1.0),
        (unc.rectangular(0, 1), 1.0 / np.sqrt(3.0)),
        (unc.triangular(0, 1), 1.0 / np.sqrt(6.0)),
        (unc.student_t(0, 1, 10), np.sqrt(10.0 / 8.0)),
    )
    for gen, expected_u in cases:
        r = unc.monte_carlo(lambda x: x, {"x": gen}, 400_000)
        assert r.u == pytest.approx(expected_u, rel=0.01)

    r_zero_tri = unc.monte_carlo(lambda x: x, {"x": unc.triangular(5.0, 0.0)}, 20)
    assert r_zero_tri.mean == pytest.approx(5.0)
    assert r_zero_tri.u == 0.0

    with pytest.raises(ValueError):
        unc.normal(0.0, -1.0)
    with pytest.raises(ValueError):
        unc.rectangular(0.0, -0.5)
    with pytest.raises(ValueError):
        unc.triangular(0.0, -0.5)
    with pytest.raises(ValueError):
        unc.student_t(0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        unc.monte_carlo(lambda x: x, {"x": unc.normal(0, 1)}, 1)
    with pytest.raises(ValueError):
        unc.monte_carlo(lambda x: x, {"x": unc.normal(0, 1)}, 1000, conf=1.0)
    with pytest.raises(ValueError):
        unc.monte_carlo(lambda x: x, {"x": unc.normal(0, 1)}, 1000, interval="widest")


def test_monte_carlo_nonlinear_asymmetric():
    r = unc.monte_carlo(lambda x: np.exp(x), {"x": unc.normal(0, 0.5)}, 400_000)
    lo, hi = r.interval
    assert (hi - 1.0) > (1.0 - lo)
    assert "shortest" in str(r)


# ---------------------------------------------------------------------------- distributions & datasets
def test_fit_best_identifies_weibull(rng):
    x = stats.weibull_min.rvs(3.0, scale=10, size=500, random_state=rng)
    fits = dist.fit_best(x)
    assert fits[0].name == "weibull_min"
    assert "delta AIC" in dist.comparison_table(fits)
    assert fits[0].dist.mean() == pytest.approx(x.mean(), rel=0.05)


def test_fit_best_skips_positive_families_for_negative_data(rng):
    names = [f.name for f in dist.fit_best(rng.normal(0, 1, 100))]
    assert "lognorm" not in names
    assert "norm" in names


def test_probability_plot_data(rng):
    _, _, (slope, _, r) = dist.probability_plot_data(rng.normal(5, 2, 100))
    assert r > 0.98
    assert slope == pytest.approx(2.0, rel=0.2)


def test_datasets():
    d = datasets.load("longley")
    assert d["TOTEMP"].size == 16
    assert datasets.load("filtration")["rate"].size == 16
    with pytest.raises(KeyError):
        datasets.load("nope")
