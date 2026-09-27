import numpy as np
import pytest

from engstat import anova, datasets


def test_data_files_available_and_readable():
    names = datasets.available()
    for name in ("SiRstv.dat", "AtmWtAg.dat", "Norris.dat", "Chwirut2.dat", "tensile_tests_messy.csv"):
        assert name in names and datasets.info(name)
    assert np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60).shape == (48, 2)
    assert np.loadtxt(datasets.path("Norris.dat"), skiprows=60).shape == (36, 2)
    with pytest.raises(KeyError):
        datasets.path("nope.csv")
    with pytest.raises(KeyError):
        datasets.info("nope.csv")


def test_anova_accuracy_with_many_common_digits():
    # NIST AtmWtAg: 7 constant leading digits; certified between-instrument SS 3.63834187500000E-09
    d = np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60)
    res = anova.one_way(d[d[:, 0] == 1, 1], d[d[:, 0] == 2, 1])
    assert res.rows[0][2] == pytest.approx(3.638341875e-09, rel=1e-9)
    assert res.f_stat == pytest.approx(15.9467335677930, rel=1e-9)


def test_anova_reports_means_in_original_units():
    g1, g2 = np.array([107.868, 107.869, 107.870]), np.array([107.860, 107.861, 107.862])
    res = anova.one_way(g1, g2, labels=["a", "b"])
    assert res.extra["means"]["a"] == pytest.approx(107.869)
    assert res.extra["means"]["b"] == pytest.approx(107.861)


def test_two_way_invariant_to_offset():
    rng = np.random.default_rng(0)
    a, b = np.repeat([0, 1, 2], 6), np.tile(np.repeat([0, 1], 3), 3)
    y = rng.normal(0, 1, 18) + a * 0.5
    r0, r1 = anova.two_way(y, a, b), anova.two_way(y + 1e6, a, b)
    for row0, row1 in zip(r0.rows, r1.rows):
        assert row0[2] == pytest.approx(row1[2], rel=1e-8, abs=1e-12)
