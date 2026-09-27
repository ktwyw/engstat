import numpy as np
import pytest

from engstat import doe, msa, spc


def test_full_factorial_orthogonal():
    d = doe.full_factorial(4)
    assert d.shape == (16, 4) and np.allclose(d.T @ d, 16 * np.eye(4))


def test_fractional_alias():
    d = doe.fractional_factorial(4, {"D": "ABC"})
    assert d.shape == (8, 4) and np.allclose(d[:, 3], d[:, 0] * d[:, 1] * d[:, 2])
    d5 = doe.fractional_factorial(5, {"D": "AB", "E": "AC"})
    assert d5.shape == (8, 5)


def test_effects_with_replicates(rng):
    d = doe.full_factorial(3)
    y1 = 10 + 3 * d[:, 0] + rng.normal(0, 0.1, 8)
    y2 = 10 + 3 * d[:, 0] + rng.normal(0, 0.1, 8)
    e = doe.effects(d, np.concatenate([y1, y2]))
    assert e.effects["A"] == pytest.approx(6, abs=0.2) and "A" in e.significant()
    with pytest.raises(ValueError):
        doe.effects(d, np.ones(7))
    assert "Lenth" in str(e)


def test_ccd_and_bbd_sizes():
    assert doe.central_composite(2).shape == (4 + 4 + 4, 2)
    assert doe.central_composite(3, alpha="face", center=6).shape == (8 + 6 + 6, 3)
    assert np.isclose(np.abs(doe.central_composite(2)).max(), np.sqrt(2))
    assert doe.box_behnken(3).shape == (12 + 3, 3)
    with pytest.raises(ValueError):
        doe.box_behnken(2)


def test_response_surface_finds_maximum():
    X = doe.central_composite(2, center=5)
    y = 80 - 2 * (X[:, 0] - 0.3) ** 2 - 3 * (X[:, 1] + 0.2) ** 2
    rs = doe.response_surface(X, y)
    assert rs.nature == "maximum" and rs.stationary_point == pytest.approx([0.3, -0.2], abs=1e-8)
    assert rs.stationary_value == pytest.approx(80) and rs.predict([[0.3, -0.2]])[0] == pytest.approx(80)


def test_saddle_detected():
    X = doe.central_composite(2, center=3)
    rs = doe.response_surface(X, X[:, 0] ** 2 - X[:, 1] ** 2 + 0.01 * X[:, 0])
    assert rs.nature == "saddle point"


def test_ridge_warns():
    X = doe.central_composite(2, center=3)
    y = 70 + 4 * X[:, 0] + 4 * X[:, 1] + 6 * X[:, 0] * X[:, 1] - 3 * X[:, 0] ** 2 - 3 * X[:, 1] ** 2
    with pytest.warns(RuntimeWarning, match="RIDGE"):
        rs = doe.response_surface(X, y)
    assert rs.nature == "ridge" and np.all(np.abs(rs.stationary_point) < 10)


def test_to_natural():
    assert doe.to_natural([-1, 0, 1], 100, 200).tolist() == [100, 150, 200]


def test_xbar_r_in_control(rng):
    xc, rc = spc.xbar_r(rng.normal(50, 2, (25, 5)))
    assert xc.lcl[0] < 50 < xc.ucl[0] and rc.lcl[0] == 0 and xc.sigma == pytest.approx(2, rel=0.25)


def test_xbar_detects_shift(rng):
    data = rng.normal(50, 2, (30, 5))
    data[25:] += 5
    xc, _ = spc.xbar_r(data)
    assert set(xc.out_of_control) & set(range(25, 30))


def test_xbar_s_and_bad_shape(rng):
    xc, sc = spc.xbar_s(rng.normal(0, 1, (20, 12)))
    assert sc.lcl[0] > 0
    with pytest.raises(ValueError):
        spc.xbar_r([1, 2, 3])


def test_imr_phase_two_limits(rng):
    ic, mc = spc.imr(rng.normal(5, 1, 30), target=5.0, sigma=0.5)
    assert ic.ucl[0] == pytest.approx(6.5) and mc.center[0] == pytest.approx(spc.d2(2) * 0.5)


def test_imr_and_attribute_charts(rng):
    ic, mc = spc.imr(rng.normal(0, 1, 50))
    assert mc.points.size == 49 and "Individuals" in str(ic)
    p = spc.p_chart([3, 5, 2, 8], [100, 120, 90, 110])
    assert p.ucl.size == 4 and np.all(p.lcl >= 0)
    assert spc.np_chart([3, 5, 4], 100).center[0] == pytest.approx(4)
    assert spc.c_chart([2, 3, 4]).lcl[0] == 0
    assert spc.u_chart([4, 6], [2, 3]).center[0] == pytest.approx(2)


def test_ewma_and_cusum_detect_small_shift_faster_than_shewhart():
    """For a 0.75-sigma shift, EWMA and CUSUM should signal much sooner (on average) than an
    individuals chart - the reason they exist. Averaged over seeded simulations."""
    delays = {"ewma": [], "cusum": [], "shewhart": []}
    for i in range(150):
        r = np.random.default_rng(i)
        x = np.concatenate([r.normal(0, 1, 20), r.normal(0.75, 1, 400)])

        def first(idx):
            after = idx[idx >= 20]
            return (after[0] - 20) if after.size else 400

        delays["ewma"].append(first(spc.ewma(x, target=0, sigma=1).out_of_control))
        delays["cusum"].append(first(spc.cusum(x, target=0, sigma=1).extra["signals"]))
        delays["shewhart"].append(first(np.where(np.abs(x) > 3)[0]))
    m = {k: np.mean(v) for k, v in delays.items()}
    assert m["ewma"] < 0.5 * m["shewhart"] and m["cusum"] < 0.5 * m["shewhart"]


def test_ewma_no_false_alarm_before_large_shift(rng):
    x = np.concatenate([rng.normal(0, 1, 40), rng.normal(2.0, 1, 40)])
    e = spc.ewma(x, target=0, sigma=1)
    assert e.out_of_control.size and e.out_of_control.min() >= 40


def test_western_electric_rule4():
    v = spc.western_electric(np.full(10, 0.5), 0.0, 1.0)
    assert any("rule 4" in r for _, r in v)


def test_capability_known_process(rng):
    x = rng.normal(10, 1, 500)
    cap = spc.capability(x, 7, 13, sigma_within=1.0)
    assert cap.cp == pytest.approx(1.0) and cap.cp_ci[0] < 1 < cap.cp_ci[1]
    assert cap.cpk <= cap.cp and 1000 < cap.ppm_expected < 5000 and "Cpk" in str(cap)


def test_gauge_rr_pooling_and_verdict(rng):
    Y = rng.normal(0, 3, 10)[:, None, None] + rng.normal(0, 0.05, (10, 3, 2))
    g = msa.gauge_rr(Y, tolerance=30)
    assert g.interaction_pooled and g.percent_study_var["gauge R&R"] < 10 and "acceptable" in g.verdict()
    assert g.ndc >= 5 and g.percent_tolerance is not None and "ndc" in str(g)


def test_gauge_rr_bad_shape():
    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((5, 3)))
