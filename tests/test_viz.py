import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from engstat import doe, plotting, spc, viz  # noqa: E402
from engstat import regression as rg  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_palette_delegation_and_styles():
    assert viz.BLUE == plotting.COLORS["cobalt"]
    assert viz.RED == plotting.COLORS["crimson"]
    assert viz.GREEN == plotting.COLORS["cerulean"]
    assert viz.ORANGE == plotting.COLORS["coral"]
    assert len(viz.OKABE_ITO) == 8

    viz.use_style("paper")
    assert plt.rcParams["axes.spines.top"] is True
    assert plt.rcParams["xtick.direction"] == "in"

    viz.use_style("slides")
    assert plt.rcParams["font.size"] >= 14.0

    with pytest.raises(ValueError):
        viz.use_style("invalid")


def test_all_plots_render_and_visual_invariants(rng):
    viz.use_style("paper")
    xc, _ = spc.xbar_r(rng.normal(0, 1, (20, 5)))
    ax_xc = viz.control_chart(xc)
    assert f"{xc.ucl[-1]:.4g}" in ax_xc.get_title()

    # Downward CUSUM signal must be circled cleanly
    x_down = np.concatenate([np.zeros(5), np.full(15, -2.5)])
    cu = spc.cusum(x_down, target=0.0, sigma=1.0, k=0.5, h=4.0)
    ax_cu = viz.control_chart(cu)
    labels = [line.get_label() for line in ax_cu.get_lines()]
    assert "signal" in labels

    viz.probability_plot(rng.normal(size=50))
    ax_wb = viz.weibull_plot(rng.weibull(2, 20) * 100)
    for line in ax_wb.get_lines():
        assert np.all(np.isfinite(line.get_ydata()))

    e = doe.effects(doe.full_factorial(4), rng.normal(size=16))
    viz.effects_pareto(e)
    viz.half_normal_plot(e)

    x = np.linspace(0, 1, 20)
    fit = rg.polynomial(x, x**2 + rng.normal(0, 0.05, 20), 2)
    viz.regression_plot(fit, x)

    fig_res = viz.residual_plots(fit)
    titles = [a.get_title(loc="left") for a in fig_res.axes]
    assert titles[0].startswith("(a)")
    assert titles[3].startswith("(d)")

    ax_cap = viz.capability_plot(rng.normal(10, 1, 100), 6, 14)
    assert ax_cap.get_ylabel() == "Probability density"
    ann_texts = {t.get_text(): t for t in ax_cap.texts}
    assert "LSL" in ann_texts
    assert "USL" in ann_texts
    assert ann_texts["LSL"].xyann[0] > 0
    assert ann_texts["USL"].xyann[0] < 0

    assert len(plt.get_fignums()) == 9
