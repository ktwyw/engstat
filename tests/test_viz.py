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
    assert plotting.STYLE_RCPARAMS["legend.frameon"] is True
    assert plotting.STYLE_RCPARAMS["legend.facecolor"] == "#ffffff"
    assert plotting.STYLE_RCPARAMS["legend.edgecolor"] == "none"
    assert plotting.STYLE_RCPARAMS["legend.framealpha"] == pytest.approx(0.88)
    assert plt.rcParams["legend.frameon"] is True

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
    assert "$C_p =" in ax_cap.get_title()

    assert len(plt.get_fignums()) == 9


def test_viz_edge_cases_h_one_no_intercept_and_params(rng):
    # High-leverage observation h_ii == 1 (NaN standardized residual & Cook's D) renders cleanly
    X_lev = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]])
    y_lev = np.array([10.0, 2.1, 3.9, 6.1, 7.9])
    fit_lev = rg.ols(X_lev, y_lev)
    fig_lev = viz.residual_plots(fit_lev)
    assert len(fig_lev.axes) == 4

    # No-intercept regression_plot builds [x, ..., x^p] design rather than constant column
    x_ni = np.linspace(1.0, 5.0, 12)
    fit_ni = rg.ols(x_ni, 2.5 * x_ni + rng.normal(0.0, 0.1, 12), intercept=False)
    ax_ni = viz.regression_plot(fit_ni, x_ni)
    line_y = ax_ni.get_lines()[0].get_ydata()
    assert line_y[-1] > line_y[0] + 5.0

    # probability_plot accepts explicit params
    ax_pp = viz.probability_plot(rng.weibull(2.0, 40) * 10.0, dist="weibull_min", params=(2.0,))
    assert len(ax_pp.get_lines()) == 2

    # weibull_plot uses math hat labels and clamps fitted line within [1, 99]% unreliability
    ax_wb = viz.weibull_plot(rng.weibull(6.0, 25) * 50.0)
    fit_line = ax_wb.get_lines()[1]
    assert r"\hat{\beta}" in fit_line.get_label()
    y_lo_1 = float(np.log(-np.log1p(-0.01))) - 1e-9
    y_hi_99 = float(np.log(-np.log1p(-0.99))) + 1e-9
    assert float(np.min(fit_line.get_ydata())) >= y_lo_1
    assert float(np.max(fit_line.get_ydata())) <= y_hi_99
