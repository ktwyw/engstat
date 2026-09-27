import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from engstat import doe, spc, viz  # noqa: E402
from engstat import regression as rg


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_all_plots_render(rng):
    viz.use_style("paper")
    viz.use_style("slides")
    xc, _ = spc.xbar_r(rng.normal(0, 1, (20, 5)))
    viz.control_chart(xc)
    viz.control_chart(spc.cusum(rng.normal(0, 1, 40)))
    viz.probability_plot(rng.normal(size=50))
    viz.weibull_plot(rng.weibull(2, 20) * 100)
    e = doe.effects(doe.full_factorial(4), rng.normal(size=16))
    viz.effects_pareto(e)
    viz.half_normal_plot(e)
    x = np.linspace(0, 1, 20)
    fit = rg.polynomial(x, x**2 + rng.normal(0, .05, 20), 2)
    viz.regression_plot(fit, x)
    viz.residual_plots(fit)
    viz.capability_plot(rng.normal(10, 1, 100), 6, 14)
    assert len(plt.get_fignums()) == 9
