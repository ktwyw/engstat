from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from engstat import describe
from engstat import hypothesis as ht


def test_summary_matches_numpy(rng):
    x = rng.normal(5, 2, 200)
    s = describe.summary(x)
    assert s.n == 200
    assert s.mean == pytest.approx(x.mean())
    assert s.std == pytest.approx(x.std(ddof=1))
    assert s.median == pytest.approx(np.median(x))
    assert s.skewness == pytest.approx(stats.skew(x, bias=False))
    assert s.excess_kurtosis == pytest.approx(stats.kurtosis(x, bias=False))
    assert isinstance(s.mean, float)
    assert "median" in str(s)


def test_summary_constant_and_small_sample_kurtosis():
    s_const = describe.summary([7.5, 7.5, 7.5, 7.5, 7.5])
    assert s_const.mean == 7.5
    assert s_const.std == 0.0
    assert s_const.se == 0.0
    assert s_const.iqr == 0.0
    assert s_const.mad == 0.0
    assert np.isnan(s_const.skewness)
    assert np.isnan(s_const.excess_kurtosis)

    s2 = describe.summary([1.0, 3.0])
    assert np.isnan(s2.skewness)
    assert np.isnan(s2.excess_kurtosis)

    s3 = describe.summary([1.0, 2.0, 5.0])
    assert np.isfinite(s3.skewness)
    assert np.isnan(s3.excess_kurtosis)


@pytest.mark.parametrize("scale", [1e-200, 1e-150, 1e150, 1e200])
def test_describe_scale_invariance(rng, scale):
    base = rng.normal(3.0, 1.2, 40)
    xs = base * scale
    s0 = describe.summary(base)
    s1 = describe.summary(xs)
    assert s1.mean == pytest.approx(s0.mean * scale, rel=1e-12)
    assert s1.std == pytest.approx(s0.std * scale, rel=1e-12)
    assert s1.skewness == pytest.approx(s0.skewness, rel=1e-12)
    assert s1.excess_kurtosis == pytest.approx(s0.excess_kurtosis, rel=1e-12)

    m_lo0, m_hi0 = describe.mean_ci(base)
    m_lo1, m_hi1 = describe.mean_ci(xs)
    assert m_lo1 == pytest.approx(m_lo0 * scale, rel=1e-12)
    assert m_hi1 == pytest.approx(m_hi0 * scale, rel=1e-12)

    s_lo0, s_hi0 = describe.std_ci(base)
    s_lo1, s_hi1 = describe.std_ci(xs)
    assert s_lo1 == pytest.approx(s_lo0 * scale, rel=1e-12)
    assert s_hi1 == pytest.approx(s_hi0 * scale, rel=1e-12)

    if 1e-150 <= scale <= 1e150:
        v_lo0, v_hi0 = describe.variance_ci(base)
        v_lo1, v_hi1 = describe.variance_ci(xs)
        assert v_lo1 == pytest.approx(v_lo0 * (scale**2), rel=1e-12)
        assert v_hi1 == pytest.approx(v_hi0 * (scale**2), rel=1e-12)


def test_describe_offset_cancellation_resistance():
    base = np.array([-2.0, -1.0, 0.0, 1.0, 2.5, 3.5])
    shifted = 1e12 + base
    s0 = describe.summary(base)
    s1 = describe.summary(shifted)
    assert s1.std == pytest.approx(s0.std, rel=1e-10)
    assert s1.iqr == pytest.approx(s0.iqr, rel=1e-10)
    assert s1.skewness == pytest.approx(s0.skewness, rel=1e-9)
    assert s1.excess_kurtosis == pytest.approx(s0.excess_kurtosis, rel=1e-9)
    lo0, hi0 = describe.std_ci(base)
    lo1, hi1 = describe.std_ci(shifted)
    assert lo1 == pytest.approx(lo0, rel=1e-10)
    assert hi1 == pytest.approx(hi0, rel=1e-10)


def test_reject_bool_complex_and_inf():
    for bad in ([True, False, True], [1.0 + 2.0j, 2.0 + 0.0j, 3.0]):
        with pytest.raises(TypeError):
            describe.summary(bad)
        with pytest.raises(TypeError):
            ht.t_test_1samp(bad)
    with pytest.raises(ValueError, match="infinite"):
        describe.summary([1.0, np.inf, 2.0])
    with pytest.raises(ValueError, match="infinite"):
        ht.t_test_1samp([1.0, -np.inf, 2.0])


def test_nan_values_are_dropped():
    assert describe.summary([1, 2, np.nan, 3]).n == 3


def test_too_few_values_raise():
    with pytest.raises(ValueError, match="at least"):
        describe.mean_ci([1.0])


def test_mean_ci_matches_scipy(rng):
    x = rng.normal(0, 1, 15)
    lo, hi = describe.mean_ci(x, 0.9)
    ref = stats.t.interval(0.9, 14, loc=x.mean(), scale=stats.sem(x))
    assert (lo, hi) == pytest.approx(ref)


def test_variance_and_std_ci_bracket_estimate(rng):
    x = rng.normal(0, 3, 30)
    lo, hi = describe.std_ci(x)
    assert lo < x.std(ddof=1)
    assert x.std(ddof=1) < hi


@pytest.mark.parametrize("method", ["wilson", "clopper-pearson", "Wilson", "Clopper-Pearson"])
def test_proportion_ci_within_unit_interval_and_exact_endpoints(method):
    lo0, hi0 = describe.proportion_ci(0, 20, method=method)
    assert lo0 == 0.0
    assert 0.0 < hi0 <= 1.0

    lo_mid, hi_mid = describe.proportion_ci(3, 20, method=method)
    assert 0.0 < lo_mid < 3 / 20
    assert 3 / 20 < hi_mid < 1.0

    lo_n, hi_n = describe.proportion_ci(20, 20, method=method)
    assert 0.0 <= lo_n < 1.0
    assert hi_n == 1.0


def test_proportion_ci_validation():
    with pytest.raises(ValueError):
        describe.proportion_ci(3, 10, method="magic")
    with pytest.raises(TypeError):
        describe.proportion_ci(True, 10)
    with pytest.raises(TypeError):
        describe.proportion_ci(3.5, 10)
    with pytest.raises(ValueError):
        describe.proportion_ci(11, 10)
    with pytest.raises(ValueError):
        describe.proportion_ci(0, 0)


def test_bootstrap_ci_contains_mean_and_handles_degeneracy(rng):
    x = rng.exponential(2, 60)
    lo, hi = describe.bootstrap_ci(x, n_resamples=2000)
    assert lo < x.mean()
    assert x.mean() < hi

    lo_c, hi_c = describe.bootstrap_ci([4.0, 4.0, 4.0, 4.0], np.mean)
    assert lo_c == 4.0
    assert hi_c == 4.0

    # Degenerate jackknife acceleration for median on tied sample triggers percentile fallback warning
    with pytest.warns(RuntimeWarning, match="percentile"):
        lo_d, hi_d = describe.bootstrap_ci([1.0, 1.0, 1.0, 1.0, 2.0], np.median, method="bca", n_boot=500)
    assert np.isfinite(lo_d)
    assert np.isfinite(hi_d)
    assert lo_d <= hi_d

    with pytest.raises(ValueError):
        describe.bootstrap_ci(x, n_boot=5)
    with pytest.raises(ValueError):
        describe.bootstrap_ci(x, method="magic")


def test_tolerance_interval_kinds_and_extreme_regimes(rng):
    x = rng.normal(10, 1, 25)
    two = describe.tolerance_interval(x, 0.95, 0.95)
    lower = describe.tolerance_interval(x, 0.95, 0.95, kind="lower")
    upper = describe.tolerance_interval(x, 0.95, 0.95, kind="upper")
    assert two[0] < lower[0]
    assert upper[1] < two[1]
    assert lower[1] == np.inf
    assert upper[0] == -np.inf
    with pytest.raises(ValueError):
        describe.tolerance_interval(x, kind="middle")

    # Small n=2, high confidence/coverage yields k > 200 (exceeded old hardcoded [0.5, 200] bracket)
    k_large = describe.tolerance_factor(2, coverage=0.99, conf=0.99, sides=2)
    assert k_large > 200.0
    assert np.isfinite(k_large)

    # Small coverage yields k < 0.5 (below old hardcoded [0.5, 200] bracket)
    k_small = describe.tolerance_factor(100, coverage=0.20, conf=0.50, sides=2)
    assert 0.0 < k_small < 0.5

    # Deep tail coverage without Phi(z+r) - Phi(z-r) cancellation
    k_tail = describe.tolerance_factor(20, coverage=1.0 - 1e-9, conf=0.95, sides=2)
    assert k_tail > stats.norm.isf(0.5e-9)

    with pytest.raises(TypeError):
        describe.tolerance_factor(True)
    with pytest.raises(ValueError):
        describe.tolerance_factor(10, sides=3)


def test_tolerance_factor_nct_nonfinite_cornish_fisher_fallback(monkeypatch):
    monkeypatch.setattr(stats.nct, "ppf", lambda *args, **kwargs: np.nan)
    # gamma < 0.5 must shift below z_p rather than picking positive quadratic root
    k_low_conf = describe.tolerance_factor(10, coverage=0.95, conf=0.25, sides=1)
    assert np.isfinite(k_low_conf)
    assert k_low_conf < float(stats.norm.ppf(0.95))

    # Small n=2 with high conf=0.999 makes a_coef = 1 - z_gamma^2 / (2 * nu) < 0
    k_neg_a = describe.tolerance_factor(2, coverage=0.99, conf=0.999, sides=1)
    assert np.isfinite(k_neg_a)
    assert k_neg_a > float(stats.norm.ppf(0.99))


def test_tolerance_factor_decreases_with_n():
    ks = [describe.tolerance_factor(n, 0.95, 0.95) for n in (5, 10, 50, 200)]
    for earlier, later in zip(ks, ks[1:]):
        assert earlier > later
    assert ks[-1] > stats.norm.ppf(0.975)


def test_t_tests_against_scipy(rng):
    a = rng.normal(0, 1, 20)
    b = rng.normal(0.8, 1.5, 25)
    assert ht.t_test_2samp(a, b).p_value == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue)
    assert ht.t_test_2samp(a, b, equal_var=True).p_value == pytest.approx(stats.ttest_ind(a, b).pvalue)
    assert ht.t_test_paired(a, a + 0.3 + rng.normal(0, 0.1, 20)).p_value < 1e-6


def test_paired_nan_alignment_in_paired_tests():
    x = np.array([10.1, np.nan, 12.0, 14.3, 15.2, 16.4, 18.1])
    y = np.array([10.0, 99.0, np.nan, 14.0, 15.0, 16.1, 17.9])
    xc = np.array([10.1, 14.3, 15.2, 16.4, 18.1])
    yc = np.array([10.0, 14.0, 15.0, 16.1, 17.9])

    tp_nan = ht.t_test_paired(x, y)
    tp_ref = ht.t_test_paired(xc, yc)
    assert tp_nan.statistic == pytest.approx(tp_ref.statistic)
    assert tp_nan.p_value == pytest.approx(tp_ref.p_value)

    wx_nan = ht.wilcoxon_signed_rank(x, y)
    wx_ref = ht.wilcoxon_signed_rank(xc, yc)
    assert wx_nan.statistic == pytest.approx(wx_ref.statistic)
    assert wx_nan.p_value == pytest.approx(wx_ref.p_value)

    tost_nan = ht.tost(x, y, low=-0.5, high=0.5, paired=True)
    tost_ref = ht.tost(xc, yc, low=-0.5, high=0.5, paired=True)
    assert tost_nan.p_value == pytest.approx(tost_ref.p_value)
    assert tost_nan.ci == pytest.approx(tost_ref.ci)


def test_alternative_validation_everywhere():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [1.5, 2.5, 3.5, 4.5]
    for fn in (
        lambda: ht.t_test_1samp(a, alternative="bad"),
        lambda: ht.t_test_2samp(a, b, alternative="bad"),
        lambda: ht.t_test_paired(a, b, alternative="bad"),
        lambda: ht.f_test_variances(a, b, alternative="bad"),
        lambda: ht.mann_whitney(a, b, alternative="bad"),
        lambda: ht.wilcoxon_signed_rank(a, b, alternative="bad"),
        lambda: ht.power_t(10, 0.5, 1.0, alternative="bad"),
        lambda: ht.sample_size_t(0.5, 1.0, alternative="bad"),
    ):
        with pytest.raises(ValueError, match="alternative"):
            fn()


def test_zero_variance_t_and_tost_guards():
    c5 = [5.0, 5.0, 5.0, 5.0]
    r_eq = ht.t_test_1samp(c5, mu0=5.0)
    assert r_eq.statistic == 0.0
    assert r_eq.p_value == 1.0
    assert r_eq.ci == (5.0, 5.0)

    r_gt = ht.t_test_1samp(c5, mu0=4.0, alternative="greater")
    assert r_gt.p_value == 0.0

    r2_eq = ht.t_test_2samp(c5, c5)
    assert r2_eq.statistic == 0.0
    assert r2_eq.p_value == 1.0

    tost_in = ht.tost([0.02, 0.02, 0.02], low=-0.1, high=0.1)
    assert tost_in.p_value == 0.0
    assert tost_in.ci == (0.02, 0.02)

    tost_out = ht.tost([0.5, 0.5, 0.5], low=-0.1, high=0.1)
    assert tost_out.p_value == 1.0
    assert tost_out.ci == (0.5, 0.5)

    with pytest.raises(ValueError):
        ht.tost([1.0, 2.0, 3.0], low=1.0, high=-1.0)
    with pytest.raises(ValueError):
        ht.tost([1.0, 2.0, 3.0], low=-1.0, high=1.0, conf=0.5)


def test_ci_consistent_with_test(rng):
    x = rng.normal(0.4, 1, 30)
    r = ht.t_test_1samp(x, 0.0)
    assert (r.p_value < 0.05) == (not (r.ci[0] <= 0 <= r.ci[1]))


def test_one_sided_ci(rng):
    r = ht.t_test_1samp(rng.normal(1, 1, 20), 0.0, alternative="greater")
    assert r.ci[1] == np.inf


def test_paired_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        ht.t_test_paired([1, 2, 3], [1, 2])


def test_conclusion_text(rng):
    assert "reject H0" in ht.t_test_1samp(rng.normal(3, 1, 20), 0).conclusion()


def test_f_test_and_levene(rng):
    a = rng.normal(0, 1, 30)
    b = rng.normal(0, 3, 30)
    ft = ht.f_test_variances(a, b, conf=0.90)
    assert ft.p_value < 0.01
    assert ft.ci is not None
    assert ft.ci[0] < ft.estimate < ft.ci[1]
    assert (ft.p_value < 0.10) == (not (ft.ci[0] <= 1.0 <= ft.ci[1]))

    ft_gt = ht.f_test_variances(b, a, alternative="greater", conf=0.95)
    assert ft_gt.ci[1] == np.inf
    assert ft_gt.ci[0] > 1.0
    ft_lt = ht.f_test_variances(a, b, alternative="less", conf=0.95)
    assert ft_lt.ci[0] == 0.0
    assert ft_lt.ci[1] < 1.0

    lev = ht.levene(a, b)
    assert lev.p_value < 0.05
    assert lev.df == (1.0, 58.0)
    assert ht.levene([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]).df == (1.0, 4.0)


def test_normality_detects_skew_and_resists_cancellation(rng):
    res = ht.normality(rng.exponential(1, 200))
    assert res["shapiro-wilk"].p_value < 0.01
    assert res["anderson-darling"].p_value < 0.01

    base = np.round(rng.normal(0, 1, 100) * 64.0) / 64.0
    ok0 = ht.normality(base)
    ok_shift = ht.normality(float(2**35) + base)
    assert ok0["anderson-darling"].p_value > 0.01
    assert ok_shift["shapiro-wilk"].statistic == pytest.approx(ok0["shapiro-wilk"].statistic, rel=1e-12)
    assert ok_shift["anderson-darling"].statistic == pytest.approx(ok0["anderson-darling"].statistic, rel=1e-12)

    with pytest.raises(ValueError, match="non-constant"):
        ht.normality([3.0, 3.0, 3.0, 3.0])


def test_chi2_warning_and_validation():
    r = ht.chi2_independence([[2, 1], [1, 3]])
    assert "warning" in r.extra
    with pytest.raises(ValueError):
        ht.chi2_independence([1, 2, 3, 4])
    with pytest.raises(ValueError):
        ht.chi2_independence([[1, -1], [2, 3]])
    with pytest.raises(ValueError):
        ht.chi2_independence([[0, 0], [2, 3]])


def test_nonparametric(rng):
    a = rng.normal(0, 1, 30)
    b = rng.normal(1.5, 1, 30)
    assert ht.mann_whitney(a, b).p_value < 0.01
    assert ht.wilcoxon_signed_rank(a, a + 1 + rng.normal(0, 0.2, 30)).p_value < 0.01


def test_tost_equivalence_and_not(rng):
    close = ht.tost(rng.normal(0.02, 0.1, 40), low=-0.1, high=0.1)
    far = ht.tost(rng.normal(0.3, 0.1, 40), low=-0.1, high=0.1)
    assert close.p_value < 0.05
    assert far.p_value > 0.5
    two = ht.tost(rng.normal(0, 1, 30), rng.normal(0, 1, 30), low=-1, high=1)
    assert two.ci[0] < two.estimate
    assert two.estimate < two.ci[1]

    # Sample with p_value between 0.01 and 0.05: significant at conf=0.95, not significant at conf=0.99
    sample_border = np.array([0.02, 0.09, -0.01, 0.12, 0.04, 0.10, 0.01, 0.11])
    r95 = ht.tost(sample_border, low=-0.10, high=0.10, conf=0.95)
    r99 = ht.tost(sample_border, low=-0.10, high=0.10, conf=0.99)
    assert 0.01 < r99.p_value < 0.05
    assert r95.significant() is True
    assert r99.significant() is False
    assert "alpha = 0.01" in r99.conclusion()


def test_power_increases_with_n_and_signed_one_sided_tails():
    p = [ht.power_t(n, 0.5, 1) for n in (5, 20, 80)]
    assert p[0] < p[1]
    assert p[1] < p[2]
    assert p[2] < 1.0

    # Wrong-direction effect must have power < alpha, not high power from abs(nc)
    p_wrong_gt = ht.power_t(20, -1.0, 1.0, alpha=0.05, alternative="greater")
    p_right_lt = ht.power_t(20, -1.0, 1.0, alpha=0.05, alternative="less")
    assert p_wrong_gt < 1e-4
    assert p_right_lt > 0.92

    assert ht.power_t(15, 0.6, 1.0, two_sample=False) == pytest.approx(
        ht.power_t(15, 0.6, 1.0, kind="one-sample")
    )
    with pytest.raises(TypeError):
        ht.power_t(15, 0.6, 1.0, two_sample="yes")
    with pytest.raises(ValueError):
        ht.power_t(1, 0.6, 1.0)
    with pytest.raises(ValueError):
        ht.power_t(10, 0.6, -1.0)


def test_sample_size_achieves_power():
    for kind in ("two-sample", "one-sample", "paired"):
        n = ht.sample_size_t(0.4, 1.0, 0.9, kind=kind)
        assert ht.power_t(n, 0.4, 1.0, kind=kind) >= 0.9
        assert 0.9 > ht.power_t(n - 1, 0.4, 1.0, kind=kind)


def test_sample_size_one_sided_and_validation():
    assert ht.sample_size_t(0.5, 1, alternative="greater") < ht.sample_size_t(0.5, 1)
    assert ht.sample_size_t(-0.5, 1, alternative="less") == ht.sample_size_t(0.5, 1, alternative="greater")
    with pytest.raises(ValueError):
        ht.sample_size_t(0.0, 1.0)
    with pytest.raises(ValueError):
        ht.sample_size_t(-0.5, 1.0, alternative="greater")
    with pytest.raises(ValueError):
        ht.sample_size_t(0.5, 1.0, alternative="less")
    with pytest.raises(ValueError):
        ht.sample_size_t(0.5, 1.0, power=0.04, alpha=0.05)


def test_grubbs_finds_planted_outlier_and_handles_constant(rng):
    x = np.append(rng.normal(10, 0.1, 20), 11.0)
    r = ht.grubbs(x)
    assert r.extra["index"] == 20
    assert r.statistic > r.extra["critical_value"]
    assert r.p_value < 0.01

    rc = ht.grubbs([4.2, 4.2, 4.2, 4.2, 4.2])
    assert rc.statistic == 0.0
    assert rc.p_value == 1.0
