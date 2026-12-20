import time

import numpy as np
import pytest

from engstat import doe, msa, spc


# ---------------------------------------------------------------------------- DOE
def test_full_factorial_orthogonal():
    d = doe.full_factorial(4)
    assert d.shape == (16, 4)
    assert np.allclose(d.T @ d, 16 * np.eye(4))


def test_fractional_alias():
    d = doe.fractional_factorial(4, {"D": "ABC"})
    assert d.shape == (8, 4)
    assert np.allclose(d[:, 3], d[:, 0] * d[:, 1] * d[:, 2])
    d5 = doe.fractional_factorial(5, {"D": "AB", "E": "AC"})
    assert d5.shape == (8, 5)


def test_fractional_factorial_effects_deduplication_and_lenth_m():
    # 2^(4-1) with I = +ABCD: 7 independent orthogonal contrasts, NOT 14
    d4 = doe.fractional_factorial(4, {"D": "ABC"})
    y4 = 20.0 + 5.0 * d4[:, 0] - 3.5 * d4[:, 2] + np.array([0.05, -0.04, 0.03, -0.02, -0.05, 0.04, -0.03, 0.02])
    eff4 = doe.effects(d4, y4)
    assert len(eff4.effects) == 7
    assert list(eff4.effects.keys()) == ["A", "B", "C", "D", "AB", "AC", "AD"]
    assert eff4.aliases["A"] == ["A", "+BCD"]
    assert eff4.aliases["B"] == ["B", "+ACD"]
    assert eff4.aliases["AB"] == ["AB", "+CD"]
    assert "A" in eff4.significant()
    assert "C" in eff4.significant()
    assert "alias chain" in eff4.summary()

    # Negative generator D = -ABC -> I = -ABCD
    d4_neg = doe.fractional_factorial(4, {"D": "-ABC"})
    eff4_neg = doe.effects(d4_neg, y4)
    assert len(eff4_neg.effects) == 7
    assert eff4_neg.aliases["A"] == ["A", "-BCD"]
    assert eff4_neg.aliases["AB"] == ["AB", "-CD"]

    # Saturated 2^(7-4) screening design (8 runs, 7 factors): exactly 7 main-effect contrasts (NOT 112)
    d7 = doe.fractional_factorial(7, {"D": "AB", "E": "AC", "F": "BC", "G": "ABC"})
    y7 = 10.0 + 4.0 * d7[:, 0] - 3.0 * d7[:, 5]
    eff7 = doe.effects(d7, y7)
    assert len(eff7.effects) == 7
    assert list(eff7.effects.keys()) == ["A", "B", "C", "D", "E", "F", "G"]
    assert eff7.pse == 0.0
    assert eff7.significant() == ["A", "F"]

    # Full factorial preserves aliases[k] == [k]
    d3 = doe.full_factorial(3)
    eff3 = doe.effects(d3, 1.0 + 2.0 * d3[:, 0])
    assert len(eff3.effects) == 7
    assert all(eff3.aliases[k] == [k] for k in eff3.effects)


def test_effects_with_replicates(rng):
    d = doe.full_factorial(3)
    y1 = 10 + 3 * d[:, 0] + rng.normal(0, 0.1, 8)
    y2 = 10 + 3 * d[:, 0] + rng.normal(0, 0.1, 8)
    e = doe.effects(d, np.concatenate([y1, y2]))
    assert e.effects["A"] == pytest.approx(6.0, abs=0.2)
    assert "A" in e.significant()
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
    assert rs.nature == "maximum"
    assert rs.stationary_point == pytest.approx([0.3, -0.2], abs=1e-8)
    assert rs.stationary_value == pytest.approx(80.0)
    assert rs.predict([[0.3, -0.2]])[0] == pytest.approx(80.0)
    assert "stationary point" in rs.summary()
    with pytest.raises(ValueError, match="columns"):
        rs.predict([[0.3, -0.2, 0.1]])
    with pytest.raises(ValueError, match="columns"):
        rs.predict([0.3])


def test_saddle_detected():
    X = doe.central_composite(2, center=3)
    rs = doe.response_surface(X, X[:, 0] ** 2 - X[:, 1] ** 2 + 0.01 * X[:, 0])
    assert rs.nature == "saddle point"


def test_ridge_warns():
    X = doe.central_composite(2, center=3)
    y = 70 + 4 * X[:, 0] + 4 * X[:, 1] + 6 * X[:, 0] * X[:, 1] - 3 * X[:, 0] ** 2 - 3 * X[:, 1] ** 2
    with pytest.warns(RuntimeWarning, match="RIDGE"):
        rs = doe.response_surface(X, y)
    assert rs.nature == "ridge"
    assert np.all(np.abs(rs.stationary_point) < 10)


def test_to_natural_and_to_coded():
    assert doe.to_natural([-1, 0, 1], 100, 200).tolist() == [100, 150, 200]
    assert doe.to_coded([100, 150, 200], 100, 200).tolist() == pytest.approx([-1.0, 0.0, 1.0])


# ---------------------------------------------------------------------------- SPC constants
def test_spc_constants_validation_and_asymptotics():
    funcs = (spc.d2, spc.d3, spc.c4, spc.A2, spc.A3, spc.D3, spc.D4, spc.B3, spc.B4)
    for fn in funcs:
        with pytest.raises(ValueError):
            fn(1)
        with pytest.raises(TypeError):
            fn(True)
        with pytest.raises(TypeError):
            fn(2.5)

    assert spc.d2(2) == pytest.approx(2.0 / np.sqrt(np.pi), rel=1e-12)
    assert spc.d3(2) == pytest.approx(np.sqrt(2.0 - 4.0 / np.pi), rel=1e-12)

    t0 = time.perf_counter()
    d2_500 = spc.d2(500)
    d3_500 = spc.d3(500)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert d2_500 > 6.0
    assert 0.4 < d3_500 < 0.6
    assert elapsed_ms < 50.0

    # Asymptotic c4, B3, B4 at n = 10_000 and n = 10**9 without cancellation or NaN
    assert spc.c4(10_000) == pytest.approx(1.0 - 0.25 / 10_000, rel=1e-7)
    n_big = 10**9
    expected_half = 3.0 / np.sqrt(2.0 * n_big)
    assert np.isfinite(spc.B3(n_big))
    assert np.isfinite(spc.B4(n_big))
    assert 1.0 - spc.B3(n_big) == pytest.approx(expected_half, rel=1e-6)
    assert spc.B4(n_big) - 1.0 == pytest.approx(expected_half, rel=1e-6)

    # Large-n multi-panel d2 and d3 accuracy at n = 1_000 and n = 100_000 (13+ digits)
    assert spc.d2(1_000) == pytest.approx(6.48287153826693, rel=1e-13)
    assert spc.d3(1_000) == pytest.approx(0.496735185782882, rel=1e-13)
    assert spc.d2(100_000) == pytest.approx(8.76863880621522, rel=1e-13)
    assert spc.d3(100_000) == pytest.approx(0.384470428964472, rel=1e-13)


# ---------------------------------------------------------------------------- SPC charts
def test_xbar_r_in_control(rng):
    xc, rc = spc.xbar_r(rng.normal(50, 2, (25, 5)))
    assert xc.lcl[0] < 50.0 < xc.ucl[0]
    assert rc.lcl[0] == 0.0
    assert xc.sigma == pytest.approx(2.0, rel=0.25)


def test_xbar_r_and_s_phase_two(rng):
    sub = rng.normal(10.0, 2.0, (15, 4))
    xc, rc = spc.xbar_r(sub, target=10.0, sigma=2.0)
    assert xc.center[0] == pytest.approx(10.0)
    assert xc.ucl[0] == pytest.approx(10.0 + 3.0 * 2.0 / 2.0)
    assert rc.center[0] == pytest.approx(spc.d2(4) * 2.0)

    xs, sc = spc.xbar_s(sub, target=10.0, sigma=2.0)
    assert xs.center[0] == pytest.approx(10.0)
    assert xs.ucl[0] == pytest.approx(10.0 + 3.0 * 2.0 / 2.0)
    assert sc.center[0] == pytest.approx(spc.c4(4) * 2.0)
    with pytest.raises(ValueError):
        spc.xbar_r(sub, sigma=0.0)
    with pytest.raises(ValueError):
        spc.xbar_s(sub, sigma=-1.0)


def test_xbar_detects_shift(rng):
    data = rng.normal(50, 2, (30, 5))
    data[25:] += 5
    xc, _ = spc.xbar_r(data)
    assert bool(set(xc.out_of_control) & set(range(25, 30)))


def test_xbar_s_and_bad_shape(rng):
    _, sc = spc.xbar_s(rng.normal(0, 1, (20, 12)))
    assert sc.lcl[0] > 0.0
    with pytest.raises(ValueError):
        spc.xbar_r([1, 2, 3])


def test_imr_phase_two_limits(rng):
    ic, mc = spc.imr(rng.normal(5, 1, 30), target=5.0, sigma=0.5)
    assert ic.ucl[0] == pytest.approx(6.5)
    assert mc.center[0] == pytest.approx(spc.d2(2) * 0.5)


def test_imr_and_attribute_charts(rng):
    ic, mc = spc.imr(rng.normal(0, 1, 50))
    assert mc.points.size == 49
    assert "Individuals" in str(ic)

    p = spc.p_chart([3, 5, 2, 8], [100, 120, 90, 110])
    assert p.ucl.size == 4
    assert np.all(p.lcl >= 0.0)
    assert np.all(p.ucl <= 1.0)

    # High-p clamping and Phase II p0, c0, u0
    p_hi = spc.p_chart([9, 10, 9], [10, 10, 10])
    assert np.all(p_hi.ucl <= 1.0)
    np_hi = spc.np_chart([9, 10, 9], 10)
    assert np.all(np_hi.ucl <= 10.0)

    assert spc.p_chart([3, 5], [100, 100], p0=0.05).center[0] == pytest.approx(0.05)
    assert spc.np_chart([3, 5, 4], 100, p0=0.06).center[0] == pytest.approx(6.0)
    assert spc.c_chart([2, 3, 4], c0=5.0).center[0] == pytest.approx(5.0)
    assert spc.u_chart([4, 6], [2, 3], u0=2.5).center[0] == pytest.approx(2.5)

    with pytest.raises(ValueError):
        spc.p_chart([2, 3], [10, 0])
    with pytest.raises(ValueError):
        spc.p_chart([12, 3], [10, 10])
    with pytest.raises(ValueError):
        spc.np_chart([-1, 2], 10)
    with pytest.raises(ValueError):
        spc.c_chart([1, -2, 3])
    with pytest.raises(ValueError):
        spc.u_chart([1, 2], [1.0, -1.0])

    # Time-series charts reject NaN and 2D arrays; attribute charts reject non-integer counts
    for fn in (spc.imr, spc.ewma, spc.cusum):
        with pytest.raises(ValueError, match="NaN"):
            fn([1.0, 2.0, np.nan, 4.0, 5.0])
        with pytest.raises(ValueError, match="1D"):
            fn(np.ones((4, 3)))
    with pytest.raises(ValueError, match="1D"):
        spc.capability(np.ones((5, 3)), lsl=0.0, usl=2.0)
    with pytest.raises(ValueError, match="integer"):
        spc.p_chart([1.5, 2.0], [10, 10])
    with pytest.raises(ValueError, match="integer"):
        spc.p_chart([1, 2], [10.5, 10.0])
    with pytest.raises(ValueError, match="integer"):
        spc.np_chart([1.2, 2.0], 10)
    with pytest.raises(ValueError, match="integer"):
        spc.c_chart([1.0, 2.5, 3.0])
    with pytest.raises(ValueError, match="integer"):
        spc.u_chart([1.5, 2.0], [1.0, 2.0])


def test_ewma_and_cusum_detect_small_shift_faster_than_shewhart():
    delays = {"ewma": [], "cusum": [], "shewhart": []}
    for i in range(150):
        r = np.random.default_rng(i)
        x = np.concatenate([r.normal(0, 1, 20), r.normal(0.75, 1, 400)])

        def first(idx):
            after = idx[idx >= 20]
            return (after[0] - 20) if after.size else 400

        delays["ewma"].append(first(spc.ewma(x, target=0, sigma=1).out_of_control))
        delays["cusum"].append(first(spc.cusum(x, target=0, sigma=1).out_of_control))
        delays["shewhart"].append(first(np.where(np.abs(x) > 3)[0]))
    m = {k: np.mean(v) for k, v in delays.items()}
    assert m["ewma"] < 0.5 * m["shewhart"]
    assert m["cusum"] < 0.5 * m["shewhart"]


def test_ewma_options_and_cusum_downward_out_of_control(rng):
    x = np.concatenate([rng.normal(0, 1, 40), rng.normal(2.0, 1, 40)])
    e_exact = spc.ewma(x, target=0, sigma=1, asymptotic=False)
    e_asym = spc.ewma(x, target=0, sigma=1, asymptotic=True)
    assert e_exact.out_of_control.size > 0
    assert e_exact.out_of_control.min() >= 40
    assert e_asym.ucl[0] == pytest.approx(e_asym.ucl[-1])
    assert e_exact.ucl[0] < e_asym.ucl[0]

    with pytest.raises(ValueError):
        spc.ewma(x, lam=0.0)
    with pytest.raises(ValueError):
        spc.ewma(x, lam=1.2)
    with pytest.raises(ValueError):
        spc.ewma(x, L=0.0)

    # Downward mean shift must be flagged in ControlChart.out_of_control
    x_down = np.concatenate([np.zeros(5), np.full(15, -2.5)])
    cu_down = spc.cusum(x_down, target=0.0, sigma=1.0, k=0.5, h=4.0)
    assert cu_down.out_of_control.size > 0
    assert np.array_equal(cu_down.out_of_control, cu_down.extra["signals"])

    with pytest.raises(ValueError):
        spc.cusum(x_down, k=-0.1)
    with pytest.raises(ValueError):
        spc.cusum(x_down, h=0.0)


def test_western_electric_windows_and_rule_guards(rng):
    # Rule 2 triggers on 2nd point (index 1); Rule 3 triggers on 4th point (index 3)
    v2 = spc.western_electric([2.2, 2.4], 0.0, 1.0)
    assert (1, "rule 2: 2 of 3 beyond 2 sigma") in v2

    v3 = spc.western_electric([1.2, 1.3, 1.1, 1.4], 0.0, 1.0)
    assert (3, "rule 3: 4 of 5 beyond 1 sigma") in v3

    v4 = spc.western_electric(np.full(10, 0.5), 0.0, 1.0)
    assert any("rule 4" in r for _, r in v4)

    with pytest.raises(ValueError):
        spc.western_electric([1.0, 2.0], 0.0, 0.0)

    # CUSUM and asymmetric R chart reject rule_violations()
    _, rc = spc.xbar_r(rng.normal(0, 1, (10, 4)))
    with pytest.raises(ValueError):
        rc.rule_violations()
    cu = spc.cusum(rng.normal(0, 1, 20), target=0.0, sigma=1.0)
    with pytest.raises(ValueError):
        cu.rule_violations()

    # EWMA with non-3 L divides half-width by extra['L']
    ew = spc.ewma([0.0, 0.0, 5.0], target=0.0, sigma=1.0, lam=0.5, L=2.5, asymptotic=True)
    viol = ew.rule_violations()
    assert any(idx == 2 and "rule 1" in msg for idx, msg in viol)


def test_arl_ewma_and_arl_cusum():
    assert spc.arl_ewma(0.0, lam=1.0, L=3.0) == pytest.approx(spc.arl_shewhart(0.0, L=3.0), rel=1e-12)
    assert spc.arl_ewma(0.0, lam=0.2, L=2.962) == pytest.approx(500.0, abs=0.5)
    assert spc.arl_ewma(1.0, lam=0.2, L=2.962) == pytest.approx(10.54, abs=0.06)

    arl_two = spc.arl_cusum(0.0, k=0.5, h=4.77, two_sided=True)
    arl_one = spc.arl_cusum(0.0, k=0.5, h=4.77, two_sided=False)
    assert arl_two == pytest.approx(368.6, abs=1.5)
    assert arl_one == pytest.approx(2.0 * arl_two, rel=1e-12)
    assert spc.arl_cusum(1.0, k=0.5, h=4.77, two_sided=True) == pytest.approx(9.92, abs=0.05)


# ---------------------------------------------------------------------------- capability
def test_capability_known_process_and_one_sided(rng):
    x = rng.normal(10, 1, 500)
    cap = spc.capability(x, 7, 13, sigma_within=1.0)
    assert cap.cp == pytest.approx(1.0)
    assert cap.cp_ci[0] < 1.0 < cap.cp_ci[1]
    assert cap.cpk <= cap.cp
    assert cap.pp_ci[0] < cap.pp < cap.pp_ci[1]
    assert cap.ppk_ci[0] < cap.ppk < cap.ppk_ci[1]
    assert 1000.0 < cap.ppm_expected < 5000.0
    assert "Cpk" in str(cap)

    # Cryer & Ryan default moving-range CI is wider than naive df = n - 1 CI
    cap_mr = spc.capability(x, 7, 13)
    cap_naive = spc.capability(x, 7, 13, sigma_within=cap_mr.sigma_within, dof_within=x.size - 1)
    assert (cap_mr.cp_ci[1] - cap_mr.cp_ci[0]) > (cap_naive.cp_ci[1] - cap_naive.cp_ci[0])

    # One-sided specs
    cap_hi = spc.capability(x, usl=13.0)
    assert np.isnan(cap_hi.cp)
    assert np.isnan(cap_hi.pp)
    assert cap_hi.cpk == pytest.approx(cap_hi.cpu)
    assert cap_hi.ppk == pytest.approx(cap_hi.ppu)

    cap_lo = spc.capability(x, lsl=7.0)
    assert np.isnan(cap_lo.cp)
    assert cap_lo.cpk == pytest.approx(cap_lo.cpl)

    with pytest.raises(ValueError):
        spc.capability(x)
    with pytest.raises(ValueError):
        spc.capability(x, lsl=13.0, usl=7.0)
    with pytest.raises(ValueError):
        spc.capability(np.ones(10), lsl=0.0, usl=2.0)


# ---------------------------------------------------------------------------- MSA gauge R&R
def test_gauge_rr_pooling_and_verdict(rng):
    Y = rng.normal(0, 3, 10)[:, None, None] + rng.normal(0, 0.05, (10, 3, 2))
    g = msa.gauge_rr(Y, tolerance=30, sigma_mult=6.0)
    assert g.interaction_pooled
    assert g.percent_study_var["gauge R&R"] < 10.0
    assert "acceptable" in g.verdict()
    assert g.ndc >= 5
    assert g.percent_tolerance is not None
    assert g.study_var["part"] == pytest.approx(6.0 * g.sd["part"])
    assert "ndc" in str(g)


def test_gauge_rr_zero_error_zero_total_and_validation():
    # Zero repeatability / zero gauge R&R: no ZeroDivisionError or OverflowError in ndc
    parts = np.arange(4, dtype=float)[:, None, None]
    Y_ideal = np.broadcast_to(parts, (4, 3, 2)).copy()
    g_ideal = msa.gauge_rr(Y_ideal)
    assert g_ideal.variance["gauge R&R"] == 0.0
    assert isinstance(g_ideal.ndc, int)
    assert g_ideal.ndc >= 5

    # Zero total variance: all readings identical
    Y_const = np.ones((3, 2, 2))
    g_const = msa.gauge_rr(Y_const)
    assert g_const.ndc == 1
    assert g_const.percent_contribution["total"] == 0.0
    assert g_const.percent_study_var["total"] == 0.0

    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((5, 3)))
    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((1, 2, 2)))
    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((2, 1, 2)))
    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((2, 2, 2)), tolerance=0.0)
    with pytest.raises(ValueError):
        msa.gauge_rr(np.ones((2, 2, 2)), pool_alpha=1.5)


def test_gauge_rr_offset_and_extreme_scale_invariance():
    Y_dyad = 0.25 * np.array(
        [
            [[4, 5], [3, 4], [5, 5]],
            [[12, 13], [11, 12], [12, 14]],
            [[20, 20], [19, 21], [20, 22]],
            [[28, 29], [27, 28], [29, 30]],
        ],
        dtype=float,
    )
    g0 = msa.gauge_rr(Y_dyad, tolerance=10.0, pool_alpha=0.0)
    g_off = msa.gauge_rr(float(2**38) + Y_dyad, tolerance=10.0, pool_alpha=0.0)
    for k in g0.variance:
        assert g_off.variance[k] == pytest.approx(g0.variance[k], rel=1e-12, abs=1e-15)
    assert g_off.ndc == g0.ndc

    # Extreme scale 1e160 * Y must not emit overflow warnings under -W error
    g_big = msa.gauge_rr(1e160 * Y_dyad, tolerance=10.0 * 1e160, pool_alpha=0.0)
    assert g_big.sd["gauge R&R"] == pytest.approx(g0.sd["gauge R&R"] * 1e160, rel=1e-12)
    assert g_big.percent_study_var["gauge R&R"] == pytest.approx(g0.percent_study_var["gauge R&R"], rel=1e-12)
    assert g_big.percent_tolerance["gauge R&R"] == pytest.approx(g0.percent_tolerance["gauge R&R"], rel=1e-12)
    assert g_big.ndc == g0.ndc
