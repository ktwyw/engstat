import numpy as np
import pytest
from scipy import stats

from engstat import describe
from engstat import hypothesis as ht


def test_summary_matches_numpy(rng):
    x = rng.normal(5, 2, 200)
    s = describe.summary(x)
    assert s.n == 200 and s.mean == pytest.approx(x.mean()) and s.std == pytest.approx(x.std(ddof=1))
    assert s.median == pytest.approx(np.median(x))
    assert isinstance(s.mean, float) and "median" in str(s)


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
    assert lo < x.std(ddof=1) < hi


@pytest.mark.parametrize("method", ["wilson", "clopper-pearson", "wald"])
def test_proportion_ci_within_unit_interval(method):
    for k in (0, 3, 20):
        lo, hi = describe.proportion_ci(k, 20, method=method)
        assert 0 <= lo <= k / 20 <= hi <= 1


def test_proportion_ci_bad_method():
    with pytest.raises(ValueError):
        describe.proportion_ci(3, 10, method="magic")


def test_bootstrap_ci_contains_mean(rng):
    x = rng.exponential(2, 60)
    lo, hi = describe.bootstrap_ci(x, n_resamples=2000)
    assert lo < x.mean() < hi


def test_tolerance_interval_kinds(rng):
    x = rng.normal(10, 1, 25)
    two = describe.tolerance_interval(x, 0.95, 0.95)
    lower = describe.tolerance_interval(x, 0.95, 0.95, kind="lower")
    upper = describe.tolerance_interval(x, 0.95, 0.95, kind="upper")
    assert two[0] < lower[0] and upper[1] < two[1] and lower[1] == np.inf and upper[0] == -np.inf
    with pytest.raises(ValueError):
        describe.tolerance_interval(x, kind="middle")


def test_tolerance_factor_decreases_with_n():
    ks = [describe.tolerance_factor(n, 0.95, 0.95) for n in (5, 10, 50, 200)]
    assert all(a > b for a, b in zip(ks, ks[1:])) and ks[-1] > stats.norm.ppf(0.975)


def test_t_tests_against_scipy(rng):
    a, b = rng.normal(0, 1, 20), rng.normal(0.8, 1.5, 25)
    assert ht.t_test_2samp(a, b).p_value == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue)
    assert ht.t_test_2samp(a, b, equal_var=True).p_value == pytest.approx(stats.ttest_ind(a, b).pvalue)
    assert ht.t_test_paired(a, a + 0.3 + rng.normal(0, .1, 20)).p_value < 1e-6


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
    a, b = rng.normal(0, 1, 30), rng.normal(0, 3, 30)
    assert ht.f_test_variances(a, b).p_value < 0.01 and ht.levene(a, b).p_value < 0.05


def test_normality_detects_skew(rng):
    res = ht.normality(rng.exponential(1, 200))
    assert res["shapiro-wilk"].p_value < 0.01 and res["anderson-darling"].p_value < 0.01
    ok = ht.normality(rng.normal(0, 1, 200))
    assert ok["anderson-darling"].p_value > 0.01


def test_chi2_warning_for_small_counts():
    r = ht.chi2_independence([[2, 1], [1, 3]])
    assert "warning" in r.extra


def test_nonparametric(rng):
    a, b = rng.normal(0, 1, 30), rng.normal(1.5, 1, 30)
    assert ht.mann_whitney(a, b).p_value < 0.01
    assert ht.wilcoxon_signed_rank(a, a + 1 + rng.normal(0, .2, 30)).p_value < 0.01


def test_tost_equivalence_and_not(rng):
    close = ht.tost(rng.normal(0.02, 0.1, 40), low=-0.1, high=0.1)
    far = ht.tost(rng.normal(0.3, 0.1, 40), low=-0.1, high=0.1)
    assert close.p_value < 0.05 and far.p_value > 0.5
    two = ht.tost(rng.normal(0, 1, 30), rng.normal(0, 1, 30), low=-1, high=1)
    assert two.ci[0] < two.estimate < two.ci[1]


def test_power_increases_with_n():
    p = [ht.power_t(n, 0.5, 1) for n in (5, 20, 80)]
    assert p[0] < p[1] < p[2] < 1


def test_sample_size_achieves_power():
    for kind in ("two-sample", "one-sample", "paired"):
        n = ht.sample_size_t(0.4, 1.0, 0.9, kind=kind)
        assert ht.power_t(n, 0.4, 1.0, kind=kind) >= 0.9 > ht.power_t(n - 1, 0.4, 1.0, kind=kind)


def test_sample_size_one_sided_smaller():
    assert ht.sample_size_t(0.5, 1, alternative="greater") < ht.sample_size_t(0.5, 1)


def test_sample_size_bad_input():
    with pytest.raises(ValueError):
        ht.sample_size_t(0.0, 1.0)


def test_grubbs_finds_planted_outlier(rng):
    x = np.append(rng.normal(10, 0.1, 20), 11.0)
    r = ht.grubbs(x)
    assert r.extra["index"] == 20 and r.statistic > r.extra["critical_value"] and r.p_value < 0.01
