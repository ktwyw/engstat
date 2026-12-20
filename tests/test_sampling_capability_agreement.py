import numpy as np
import pytest
from scipy import stats

from engstat import msa, sampling, spc


# ---------------------------------------------------------------- acceptance sampling
def test_sampling_errors_and_text():
    with pytest.raises(ValueError):
        sampling.design_single(0.05, 0.01)
    with pytest.raises(ValueError):
        sampling.design_single(0.01, 0.05, alpha=0.5, beta=0.6)
    with pytest.raises(ValueError):
        sampling.oc_attributes(200, 1, 0.01, lot_size=100)
    with pytest.raises(ValueError):
        sampling.oc_attributes(0, 0, 0.01)
    with pytest.raises(ValueError):
        sampling.oc_attributes(10, -1, 0.01)
    with pytest.raises(ValueError):
        sampling.oc_attributes(10, 1, 1.2)
    plan = sampling.SamplingPlan(50, 1)
    with pytest.raises(ValueError):
        plan.aoq(0.02)
    with pytest.raises(ValueError):
        plan.aoq(0.02, lot_size=20)
    assert "n = 50" in str(plan)


def test_oc_curve_half_up_rounding_and_c0_formula():
    p = np.linspace(0, 0.2, 50)
    pa = sampling.oc_attributes(40, 2, p)
    assert np.all(np.diff(pa) <= 1e-15)
    assert pa[0] == pytest.approx(1.0)
    assert sampling.oc_attributes(30, 0, 0.02) == pytest.approx(0.98**30)

    # At p * N = 2.5 (p = 0.025, N = 100), half-up rounding gives D = 3 (not banker's even 2)
    pa_half_up = sampling.oc_attributes(20, 0, 0.025, lot_size=100)
    assert pa_half_up == pytest.approx(float(stats.hypergeom.cdf(0, 100, 3, 20)), rel=1e-12)


def test_aoq_replacement_and_narrow_peak_aoql():
    plan = sampling.SamplingPlan(50, 1, lot_size=500)
    aoq_rep = plan.aoq(0.04, replace_defectives=True)
    aoq_norep = plan.aoq(0.04, replace_defectives=False)
    assert aoq_norep > aoq_rep
    assert plan.aoq(1.0, replace_defectives=False) == 0.0

    # Large-n narrow-peak binomial AOQL (peak near 1 / (n + 1) = 5e-5)
    large_plan = sampling.SamplingPlan(20_000, 0)
    aoql_val, p_star = large_plan.aoql(lot_size=1_000_000)
    expected_peak = (1.0 / (20_000 * np.e)) * (980_000 / 1_000_000)
    assert p_star == pytest.approx(1.0 / 20_000, rel=1e-3)
    assert aoql_val == pytest.approx(expected_peak, rel=1e-3)


def test_variables_plan_exact_risks_and_boundary_p():
    attr = sampling.design_single(0.01, 0.05)
    var_known = sampling.design_variables(0.01, 0.05, sigma_known=True)
    var_unknown = sampling.design_variables(0.01, 0.05, sigma_known=False)
    assert var_known.n < var_unknown.n
    assert var_unknown.n < attr.n

    # Both producer and consumer risk bounds hold strictly
    assert var_known.pa(0.01) >= 0.95
    assert var_known.pa(0.05) <= 0.10
    assert var_unknown.pa(0.01) >= 0.95
    assert var_unknown.pa(0.05) <= 0.10

    # Boundary probabilities p = 0 and p = 1 never produce NaN
    assert var_unknown.pa(0.0) == 1.0
    assert var_unknown.pa(1.0) == 0.0
    assert np.allclose(var_unknown.pa([0.0, 1.0]), [1.0, 0.0])

    pa = var_unknown.pa(np.linspace(0.001, 0.2, 40))
    assert np.all(np.diff(pa) < 0)
    assert "k =" in str(var_unknown)


# ---------------------------------------------------------------- non-normal capability
def test_nonnormal_capability_options():
    x = stats.lognorm.rvs(0.4, scale=2.0, size=500, random_state=np.random.default_rng(1))
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x)
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x, lsl=10.0, usl=5.0)
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x - 5, usl=10, method="boxcox")
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x, usl=10, method="magic")
    with pytest.raises(ValueError, match="constant"):
        spc.capability_nonnormal(np.full(15, 3.0), usl=10.0)
    with pytest.raises(ValueError, match="Unknown SciPy"):
        spc.capability_nonnormal(x, usl=10.0, dist="not_a_real_dist")
    with pytest.raises(ValueError, match="1D"):
        spc.capability_nonnormal(np.ones((6, 3)), usl=10.0)

    c = spc.capability_nonnormal(x, usl=10.0)
    assert c.distribution in ("lognorm", "gamma", "weibull_min")
    assert np.isnan(c.pp)
    assert np.isnan(c.ppl)
    assert c.ppk == pytest.approx(c.ppu)
    assert "percentile method" in str(c)

    b = spc.capability_nonnormal(x, lsl=0.5, usl=10.0, method="boxcox")
    assert b.ppk == pytest.approx(min(b.ppl, b.ppu))
    assert np.isfinite(b.pp)
    assert "Box-Cox" in str(b)


# ---------------------------------------------------------------- attribute agreement
def test_attribute_agreement_perfect_and_structure():
    std = np.array(["pass", "fail"] * 10)
    ratings = np.repeat(np.repeat(std[:, None, None], 3, axis=1), 2, axis=2)
    res = msa.attribute_agreement(ratings, std, appraisers=["Ann", "Ben", "Cho"])
    for row in res.within:
        assert row[3] == 100.0
        assert row[6] == pytest.approx(1.0)
    for row in res.vs_standard:
        assert row[3] == 100.0
    assert res.between[2] == 100.0
    assert res.all_vs_standard[0] == 20
    assert "Ann" in str(res)
    assert "95% low" in res.summary()

    res90 = msa.attribute_agreement(ratings, std, appraisers=["Ann", "Ben", "Cho"], conf=0.90)
    assert res90.conf == pytest.approx(0.90)
    assert "90% low" in res90.summary()
    assert "90% high" in res90.summary()
    assert "95% low" not in res90.summary()

    no_std = msa.attribute_agreement(ratings)
    assert no_std.vs_standard == []
    assert no_std.all_vs_standard == ()

    # Single appraiser, single trial (n_app * n_tr == 1 < 2) returns NaN between-kappa cleanly
    one_trial = msa.attribute_agreement(std[:, None, None], std)
    assert np.isnan(one_trial.between[5])

    with pytest.raises(ValueError):
        msa.attribute_agreement(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        msa.attribute_agreement(ratings, standard=["pass", "fail"])
    with pytest.raises(ValueError):
        msa.attribute_agreement(ratings, appraisers=["OnlyOne"])
    with pytest.raises(ValueError):
        msa.attribute_agreement(ratings, conf=1.0)


def test_kappa_edge_cases():
    assert msa.cohen_kappa([1, 2, 1, 2], [1, 2, 1, 2]) == pytest.approx(1.0)
    # 100 % single-category chance agreement returns NaN rather than 1.0
    assert np.isnan(msa.cohen_kappa(["pass", "pass", "pass"], ["pass", "pass", "pass"]))
    assert np.isnan(msa.fleiss_kappa([[4, 0], [4, 0], [4, 0]]))

    with pytest.raises(ValueError):
        msa.cohen_kappa([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        msa.fleiss_kappa([[2, 0], [1, 2]])
    with pytest.raises(ValueError):
        msa.fleiss_kappa([[3, -1], [2, 0]])
