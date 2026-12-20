from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from engstat import anova, datasets, doe
from engstat import distributions as dist
from engstat import regression as rg


def test_minimal_import_isolation():
    code = (
        "import sys, engstat; "
        "_ = (engstat.describe, engstat.distributions, engstat.hypothesis, "
        "engstat.regression, engstat.anova, engstat.doe, engstat.datasets); "
        "bad = [m for m in ('matplotlib', 'pandas', 'statsmodels') if m in sys.modules]; "
        "raise SystemExit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0


def test_data_files_available_and_readable():
    names = datasets.available()
    all_names = datasets.available(include_in_memory=True)
    assert datasets.list_datasets() == all_names
    assert len(datasets.list_datasets()) == 7
    assert "filtration" not in names
    assert "filtration" in all_names
    assert "Chapter 10" in datasets.info("filtration")
    assert "Chapters 10 and 16" not in datasets.info("filtration")
    for name in ("SiRstv.dat", "AtmWtAg.dat", "Norris.dat", "Chwirut2.dat", "tensile_tests_messy.csv"):
        assert name in names
        assert len(datasets.info(name)) > 10
    assert datasets.path("longley") == datasets.path("longley.csv")
    assert datasets.path("Norris") == datasets.path("Norris.dat")
    for stem in ("longley", "filtration", "Norris", "Chwirut2", "SiRstv", "AtmWtAg", "tensile_tests_messy"):
        loaded = datasets.load(stem)
        assert isinstance(loaded, dict) and len(loaded) > 0
    assert datasets.load("tensile_tests_messy")["specimen_id"].size == 92
    assert np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60).shape == (48, 2)
    assert np.loadtxt(datasets.path("Norris.dat"), skiprows=60).shape == (36, 2)
    with pytest.raises(KeyError):
        datasets.path("nope.csv")
    with pytest.raises(KeyError):
        datasets.info("nope.csv")


def test_read_nist_parser_and_certified_benchmarks():
    norris = datasets.read_nist("Norris.dat")
    assert norris["data"].shape == (36, 2)
    nfit = rg.linear(norris["x"], norris["y"])
    assert nfit.coef[0] == pytest.approx(-0.262323073774029, rel=1e-11)
    assert nfit.coef[1] == pytest.approx(1.00211681802045, rel=1e-12)
    assert nfit.r2 == pytest.approx(0.999993745883712, rel=1e-13)
    assert nfit.sigma == pytest.approx(0.884796396144373, rel=1e-11)

    sirstv = datasets.read_nist("SiRstv")
    groups_si = [sirstv["y"][sirstv["group"] == g] for g in np.unique(sirstv["group"])]
    res_si = anova.one_way(*groups_si)
    assert res_si.f_stat == pytest.approx(1.18046237440255, rel=1e-9)

    chwirut = datasets.read_nist("Chwirut2.dat")
    assert chwirut["data"].shape == (54, 2)
    assert "Chwirut" in chwirut["header"]
    model = lambda x, b1, b2, b3: np.exp(-b1 * x) / (b2 + b3 * x)
    for start in ([0.1, 0.01, 0.02], [0.15, 0.008, 0.010]):
        cfit = rg.nonlinear(model, chwirut["x"], chwirut["y"], p0=start)
        assert cfit.params[0] == pytest.approx(1.6657666537e-01, rel=1e-7)
        assert cfit.params[1] == pytest.approx(5.1653291286e-03, rel=1e-7)
        assert cfit.params[2] == pytest.approx(1.2150007096e-02, rel=1e-7)
        assert cfit.sigma == pytest.approx(3.1717133040, rel=1e-9)

    longley = datasets.load("longley")
    cols = ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]
    lfit = rg.ols(np.column_stack([longley[c] for c in cols]), longley["TOTEMP"], cols)
    assert lfit.coef[0] == pytest.approx(-3482258.63459582, rel=1e-11)
    assert lfit.coef[6] == pytest.approx(1829.15146461355, rel=1e-11)
    assert lfit.sigma == pytest.approx(304.854073561965, rel=1e-11)


def test_anova_accuracy_with_many_common_digits():
    d = datasets.read_nist("AtmWtAg.dat")
    res = anova.one_way(d["y"][d["group"] == 1], d["y"][d["group"] == 2])
    assert res.rows[0][2] == pytest.approx(3.638341875e-09, rel=1e-9)
    assert res.f_stat == pytest.approx(15.9467335677930, rel=1e-9)


def test_anova_reports_means_in_original_units():
    g1 = np.array([107.868, 107.869, 107.870])
    g2 = np.array([107.860, 107.861, 107.862])
    res = anova.one_way(g1, g2, labels=["a", "b"])
    assert res.extra["means"]["a"] == pytest.approx(107.869)
    assert res.extra["means"]["b"] == pytest.approx(107.861)


def test_two_way_invariant_to_offset():
    a = np.repeat([0, 1, 2], 6)
    b = np.tile(np.repeat([0, 1], 3), 3)
    # Use dyadic values so y + 1e10 incurs zero IEEE-754 input rounding before entering two_way
    y = 0.25 * np.array([1, -2, 3, 2, -1, 0, 5, 4, 6, 3, 2, 5, 9, 8, 10, 7, 9, 8], dtype=float)
    r0 = anova.two_way(y, a, b)
    r1 = anova.two_way(y + 1e10, a, b)
    for row0, row1 in zip(r0.rows, r1.rows):
        assert row0[2] == pytest.approx(row1[2], rel=1e-12, abs=1e-12)


def test_distributions_validation_and_loc_scale(rng):
    with pytest.raises(ValueError, match="constant"):
        dist.fit_best(np.full(10, 4.2))
    with pytest.raises(ValueError, match="constant"):
        dist.probability_plot_data(np.full(8, 3.0))
    with pytest.raises(ValueError, match="No candidate"):
        dist.fit_best([-2.0, -1.0, 0.5, 1.2, 2.3], candidates=["lognorm", "weibull_min"])
    with pytest.raises(ValueError):
        dist.comparison_table([])
    for pos_name in ("weibull_min", "lognorm", "expon", "gamma"):
        with pytest.raises(ValueError, match="positive"):
            dist.probability_plot_data([-1.0, 0.5, 1.0, 2.0], dist=pos_name)

    sample = rng.normal(loc=12.0, scale=3.0, size=200)
    osm, osr, (slope, intercept, r_val) = dist.probability_plot_data(sample, dist="norm", params=(12.0, 3.0))
    assert float(np.mean(osm)) == pytest.approx(12.0, abs=0.05)
    assert osr.shape == osm.shape
    assert slope == pytest.approx(1.0, rel=0.15)
    assert intercept == pytest.approx(0.0, abs=1.5)
    assert r_val > 0.98

    w_sample = 5.0 + stats.weibull_min.rvs(2.0, scale=50.0, size=150, random_state=rng)
    osm_w, _, (slope_w, _, r_w) = dist.probability_plot_data(w_sample, dist="weibull_min", params=(2.0, 5.0, 50.0))
    assert float(np.min(osm_w)) > 5.0
    assert slope_w == pytest.approx(1.0, rel=0.2)
    assert r_w > 0.97
    with pytest.raises(ValueError, match="greater than loc"):
        dist.probability_plot_data([4.0, 6.0, 8.0, 10.0], dist="weibull_min", params=(2.0, 5.0, 50.0))


def test_doe_validation_coding_and_bibd():
    with pytest.raises(ValueError):
        doe.full_factorial(0)
    with pytest.raises(ValueError):
        doe.full_factorial(21)
    with pytest.raises(TypeError):
        doe.full_factorial(True)

    d_pos = doe.fractional_factorial(4, {"D": "+ABC"})
    d_neg = doe.fractional_factorial(4, {"D": "-ABC"})
    assert np.allclose(d_pos[:, 3], d_pos[:, 0] * d_pos[:, 1] * d_pos[:, 2])
    assert np.allclose(d_neg[:, 3], -d_pos[:, 3])

    with pytest.raises(ValueError):
        doe.central_composite(1)
    with pytest.raises(ValueError):
        doe.central_composite(2, alpha=-1.0)
    with pytest.raises(ValueError):
        doe.central_composite(2, center=-1)
    assert doe.central_composite(2, center=0).shape == (8, 2)

    with pytest.raises(ValueError):
        doe.box_behnken(8)
    with pytest.raises(ValueError):
        doe.box_behnken(3, center=0)
    bbd6 = doe.box_behnken(6, center=6)
    bbd7 = doe.box_behnken(7, center=6)
    assert bbd6.shape == (54, 6)
    assert bbd7.shape == (62, 7)

    # Full quadratic response-surface estimability on Box-Behnken k=6 and k=7 BIBD templates
    rng = np.random.default_rng(42)
    rs6 = doe.response_surface(bbd6, 10.0 - np.sum(bbd6**2, axis=1) + rng.normal(0, 1e-4, 54))
    rs7 = doe.response_surface(bbd7, 10.0 - np.sum(bbd7**2, axis=1) + rng.normal(0, 1e-4, 62))
    assert rs6.nature == "maximum"
    assert rs7.nature == "maximum"

    nat = doe.to_natural([-1.0, 0.0, 1.0], [10.0], [30.0])
    coded = doe.to_coded(nat, [10.0], [30.0])
    assert np.allclose(coded, [-1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="greater than low"):
        doe.to_natural([-1.0, 1.0], 20.0, 10.0)
    with pytest.raises(ValueError, match="greater than low"):
        doe.to_coded([15.0], 20.0, 20.0)


def test_doe_effects_centers_uncoded_rejection_and_lenth_zero_s0():
    d_uncoded = np.array([[100.0, 10.0], [200.0, 10.0], [100.0, 20.0], [200.0, 20.0]])
    with pytest.raises(ValueError, match="coded"):
        doe.effects(d_uncoded, [1.0, 2.0, 3.0, 4.0])

    d3 = doe.full_factorial(3)
    y_fact = 50.0 + 4.0 * d3[:, 0]
    eff_noiseless = doe.effects(d3, y_fact)
    assert eff_noiseless.pse == 0.0
    assert eff_noiseless.me == 0.0
    assert eff_noiseless.sme == 0.0
    assert eff_noiseless.effects["A"] == pytest.approx(8.0)
    assert eff_noiseless.significant() == ["A"]

    # Adding center runs (0, 0, 0) must not shrink factorial contrast estimates
    d3_centers = np.vstack([d3, np.zeros((4, 3))])
    y_centers = np.concatenate([y_fact, np.full(4, 52.5)])
    eff_with_centers = doe.effects(d3_centers, y_centers)
    assert eff_with_centers.effects["A"] == pytest.approx(8.0)


def test_doe_response_surface_multiscale_natural_units_and_planar_ridge():
    X_coded = doe.central_composite(2, center=5)
    y_plane = 25.0 + 3.0 * X_coded[:, 0] - 1.5 * X_coded[:, 1]
    with pytest.warns(RuntimeWarning, match="RIDGE"):
        rs_plane = doe.response_surface(X_coded, y_plane)
    assert rs_plane.nature == "ridge"

    # Natural units: factor 1 in [1, 3] bar, factor 2 in [1e4, 3e4] Pa with true maximum at [2.3, 18000]
    X_nat = np.column_stack(
        [
            doe.to_natural(X_coded[:, 0], 1.0, 3.0),
            doe.to_natural(X_coded[:, 1], 1.0e4, 3.0e4),
        ]
    )
    y_nat = 92.0 - 4.0 * (X_nat[:, 0] - 2.3) ** 2 - 2.5e-7 * (X_nat[:, 1] - 18000.0) ** 2
    rs_nat = doe.response_surface(X_nat, y_nat)
    assert rs_nat.nature == "maximum"
    assert bool(np.all(rs_nat.eigenvalues < 0.0))
    assert rs_nat.stationary_point == pytest.approx([2.3, 18000.0], rel=1e-9)
    assert rs_nat.stationary_value == pytest.approx(92.0, rel=1e-9)
    assert rs_nat.predict([[2.3, 18000.0]])[0] == pytest.approx(92.0, rel=1e-9)
    assert rs_nat.quadratic[0, 0] == pytest.approx(-4.0, rel=1e-9)
    assert rs_nat.quadratic[1, 1] == pytest.approx(-2.5e-7, rel=1e-9)
    expected_intercept = 92.0 - 4.0 * (2.3**2) - 2.5e-7 * (18000.0**2)
    assert rs_nat.intercept == pytest.approx(expected_intercept, rel=1e-9)


def test_cross_volume_api_parity_exports_and_summaries():
    import importlib

    import engstat
    from engstat import describe, hypothesis, msa, reliability, sampling, spc, uncertainty

    assert engstat.__version__ == "1.2.0"
    assert "use_style" in engstat.__all__

    all_16_modules = (
        "engstat",
        "engstat._common",
        "engstat.describe",
        "engstat.distributions",
        "engstat.hypothesis",
        "engstat.regression",
        "engstat.anova",
        "engstat.doe",
        "engstat.spc",
        "engstat.msa",
        "engstat.sampling",
        "engstat.reliability",
        "engstat.uncertainty",
        "engstat.datasets",
    )
    lazy_viz_syms = {
        "plotting",
        "viz",
        "figure",
        "palette",
        "panel_label",
        "set_plot_style",
        "slope_triangle",
        "use_style",
    }
    for mod_name in all_16_modules:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "__all__") and len(mod.__all__) > 0
        for sym in mod.__all__:
            if mod_name == "engstat" and sym in lazy_viz_syms:
                continue
            assert hasattr(mod, sym), f"{mod_name} missing {sym}"

    if importlib.util.find_spec("matplotlib") is not None:
        for viz_mod_name in ("engstat.plotting", "engstat.viz"):
            vmod = importlib.import_module(viz_mod_name)
            assert hasattr(vmod, "__all__") and len(vmod.__all__) > 0
            for sym in vmod.__all__:
                assert hasattr(vmod, sym)
        assert callable(engstat.use_style)

    # Verify .summary() -> str and str(obj) == obj.summary() across all result classes
    rng = np.random.default_rng(123)
    x_pos = rng.lognormal(1.0, 0.3, 30)
    x_nl = np.linspace(0, 2, 8)
    instances = [
        describe.summary(x_pos),
        dist.fit_best(x_pos)[0],
        hypothesis.t_test_1samp(x_pos, 2.0),
        rg.linear(np.arange(10.0), 1.0 + 2.0 * np.arange(10.0) + rng.normal(0, 0.1, 10)),
        rg.Calibration([0.0, 1.0, 2.0, 4.0], [0.01, 1.02, 1.98, 4.01]),
        rg.nonlinear(lambda x, a, b: a * np.exp(-b * x), x_nl, np.exp(-x_nl) + rng.normal(0, 0.01, 8), [1.1, 0.9]),
        rg.deming([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.1, 3.9]),
        anova.one_way([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        doe.effects(doe.full_factorial(3), rng.normal(size=8)),
        doe.response_surface(doe.central_composite(2, center=3), rng.normal(size=11)),
        spc.imr(x_pos)[0],
        spc.capability(x_pos, lsl=0.5, usl=8.0),
        spc.capability_nonnormal(x_pos, usl=8.0),
        msa.gauge_rr(rng.normal(10.0, 1.0, (3, 2, 2))),
        msa.attribute_agreement(np.array([[["P", "P"], ["P", "P"]], [["F", "F"], ["F", "F"]]])),
        sampling.SamplingPlan(50, 1),
        sampling.VariablesPlan(15, 2.0),
        reliability.weibull_fit(x_pos),
        reliability.kaplan_meier(x_pos),
        uncertainty.propagate(lambda a, b: a + b, {"a": 1.0, "b": 2.0}, {"a": 0.1, "b": 0.2}),
        uncertainty.monte_carlo(lambda a: a, {"a": uncertainty.normal(1.0, 0.1)}, n=500, seed=1),
    ]
    for obj in instances:
        s = obj.summary()
        assert isinstance(s, str) and len(s) > 5
        assert str(obj) == s
