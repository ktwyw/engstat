import numpy as np
import pytest
from scipy import stats

from engstat import msa, sampling, spc


# ---------------------------------------------------------------- acceptance sampling
def test_sampling_errors_and_text():
    with pytest.raises(ValueError):
        sampling.design_single(0.05, 0.01)
    with pytest.raises(ValueError):
        sampling.oc_attributes(200, 1, 0.01, lot_size=100)
    plan = sampling.SamplingPlan(50, 1)
    with pytest.raises(ValueError):
        plan.aoq(0.02)
    assert "n = 50" in str(plan)


def test_oc_curve_decreases_and_c0_formula():
    p = np.linspace(0, 0.2, 50)
    pa = sampling.oc_attributes(40, 2, p)
    assert np.all(np.diff(pa) <= 1e-15) and pa[0] == pytest.approx(1.0)
    assert sampling.oc_attributes(30, 0, 0.02) == pytest.approx(0.98**30)


def test_variables_plan_smaller_than_attributes_and_monotone():
    attr = sampling.design_single(0.01, 0.05)
    var_known = sampling.design_variables(0.01, 0.05, sigma_known=True)
    var_unknown = sampling.design_variables(0.01, 0.05)
    assert var_known.n < var_unknown.n < attr.n
    pa = var_unknown.pa(np.linspace(0.001, 0.2, 40))
    assert np.all(np.diff(pa) < 0)
    assert "k =" in str(var_unknown)


# ---------------------------------------------------------------- non-normal capability
def test_nonnormal_capability_options():
    x = stats.lognorm.rvs(0.4, scale=2.0, size=500, random_state=np.random.default_rng(1))
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x)
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x - 5, usl=10, method="boxcox")
    with pytest.raises(ValueError):
        spc.capability_nonnormal(x, usl=10, method="magic")
    c = spc.capability_nonnormal(x, usl=10.0)
    assert c.distribution in ("lognorm", "gamma", "weibull_min")
    assert np.isnan(c.pp) and np.isnan(c.ppl) and c.ppk == pytest.approx(c.ppu)
    assert "percentile method" in str(c)
    b = spc.capability_nonnormal(x, lsl=0.5, usl=10.0, method="boxcox")
    assert b.ppk == pytest.approx(min(b.ppl, b.ppu)) and "Box-Cox" in str(b)


# ---------------------------------------------------------------- attribute agreement
def test_attribute_agreement_perfect_and_structure():
    std = np.array(["pass", "fail"] * 10)
    ratings = np.repeat(np.repeat(std[:, None, None], 3, axis=1), 2, axis=2)   # 20 parts, 3 appraisers, 2 trials
    res = msa.attribute_agreement(ratings, std, appraisers=["Ann", "Ben", "Cho"])
    assert all(row[3] == 100 and row[6] == pytest.approx(1.0) for row in res.within)
    assert all(row[3] == 100 for row in res.vs_standard) and res.between[2] == 100
    assert res.all_vs_standard[0] == 20 and "Ann" in str(res)
    no_std = msa.attribute_agreement(ratings)
    assert no_std.vs_standard == [] and no_std.all_vs_standard == ()
    with pytest.raises(ValueError):
        msa.attribute_agreement(np.zeros((5, 2)))


def test_kappa_edge_cases():
    assert msa.cohen_kappa([1, 2, 1, 2], [1, 2, 1, 2]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        msa.fleiss_kappa([[2, 0], [1, 2]])
