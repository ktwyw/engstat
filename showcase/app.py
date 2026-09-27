"""engstat interactive toolkit - run with:  streamlit run showcase/app.py

Six practical calculators for everyday engineering statistics. Paste your own data or use the
built-in demo data.
"""
import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from engstat import hypothesis as ht
from engstat import regression as rg
from engstat import reliability as rel
from engstat import spc, viz
from engstat import uncertainty as unc

st.set_page_config(page_title="engstat toolkit", page_icon="📊", layout="wide")
st.title("📊 engstat - engineering statistics toolkit")
st.caption("Validated against NIST reference datasets and published tables. Paste data as numbers separated by "
           "spaces, commas or new lines.")


def parse(text: str) -> np.ndarray:
    try:
        return np.array([float(v) for v in text.replace(",", " ").replace(";", " ").split()])
    except ValueError:
        st.error("Could not read the data: use numbers separated by spaces, commas or new lines.")
        st.stop()


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


rng = np.random.default_rng(0)
tabs = st.tabs(["Sample size", "Capability", "Control charts", "Weibull life", "Calibration", "Uncertainty (MC)"])

with tabs[0]:
    st.subheader("How many samples do I need?")
    c1, c2 = st.columns(2)
    with c1:
        delta = st.number_input("smallest difference that matters", value=1.0, min_value=1e-6)
        sd = st.number_input("standard deviation", value=1.5, min_value=1e-6)
        kind = st.selectbox("design", ["two-sample", "paired", "one-sample"])
        alpha = st.select_slider("alpha", [0.01, 0.05, 0.10], value=0.05)
        power = st.slider("target power", 0.5, 0.99, 0.8)
        n = ht.sample_size_t(delta, sd, power, alpha, kind)
        st.metric("required n" + (" per group" if kind == "two-sample" else ""), n)
    with c2:
        ns = np.arange(2, max(3 * n, 20))
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(ns, [ht.power_t(k, delta, sd, alpha, kind) for k in ns], color=viz.BLUE)
        ax.axhline(power, color=viz.RED, ls=":")
        ax.axvline(n, color=viz.RED, ls=":")
        ax.set(xlabel="n", ylabel="power", ylim=(0, 1))
        show(fig)

with tabs[1]:
    st.subheader("Process capability with confidence intervals")
    demo = " ".join(f"{v:.4f}" for v in rng.normal(12.008, 0.011, 100))
    x = parse(st.text_area("measurements", demo, height=100, key="cap"))
    c1, c2 = st.columns(2)
    lsl = c1.number_input("LSL", value=11.95, format="%.4f")
    usl = c2.number_input("USL", value=12.05, format="%.4f")
    if x.size >= 5 and usl > lsl:
        cap = spc.capability(x, lsl, usl)
        m = st.columns(4)
        m[0].metric("Cp", f"{cap.cp:.2f}")
        m[1].metric("Cpk", f"{cap.cpk:.2f}", help="within-subgroup sigma from the moving range")
        m[2].metric("Cpk 95 % lower bound", f"{cap.cpk_ci[0]:.2f}")
        m[3].metric("expected ppm", f"{cap.ppm_expected:.0f}")
        fig, ax = plt.subplots(figsize=(7, 3.4))
        viz.capability_plot(x, lsl, usl, ax=ax)
        show(fig)

with tabs[2]:
    st.subheader("Control charts")
    chart = st.selectbox("chart", ["Individuals (I-MR)", "EWMA", "CUSUM"])
    demo = " ".join(f"{v:.3f}" for v in np.r_[rng.normal(10, 1, 30), rng.normal(10.8, 1, 20)])
    x = parse(st.text_area("observations in time order", demo, height=100, key="spc"))
    if x.size >= 5:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        if chart.startswith("Ind"):
            c = spc.imr(x)[0]
        elif chart == "EWMA":
            lam = st.slider("lambda", 0.05, 1.0, 0.2)
            c = spc.ewma(x, lam=lam)
        else:
            c = spc.cusum(x)
        viz.control_chart(c, ax=ax)
        show(fig)
        sig = c.extra["signals"] if chart == "CUSUM" else c.out_of_control
        st.write(f"Signals at samples: {[int(i) + 1 for i in sig] or 'none'}")
        st.caption("Limits are estimated from these data (Phase I). For monitoring, fix target and sigma.")

with tabs[3]:
    st.subheader("Weibull analysis with suspensions")
    t = parse(st.text_area("times", "1150 1620 1780 2050 2200 2400 2400 2640 2900 3100 3100 3500", key="wt"))
    f = parse(st.text_area("status: 1 = failed, 0 = suspended", "1 1 1 1 0 1 0 1 1 0 1 0", key="wf")).astype(bool)
    if t.size == f.size and f.sum() >= 2:
        w = rel.weibull_fit(t, f)
        m = st.columns(4)
        m[0].metric("shape beta", f"{w.beta:.2f}", help=f"95 % CI {w.beta_ci[0]:.2f} - {w.beta_ci[1]:.2f}")
        m[1].metric("scale eta", f"{w.eta:.4g}")
        m[2].metric("B10 life", f"{w.b_life(10):.4g}")
        m[3].metric("mean life", f"{w.mean_life:.4g}")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        viz.weibull_plot(t, f, fit=w, ax=ax)
        show(fig)
    else:
        st.warning("Enter the same number of times and status flags, with at least two failures.")

with tabs[4]:
    st.subheader("Calibration curve and inverse prediction")
    c1, c2 = st.columns(2)
    xc = parse(c1.text_area("standard concentrations", "0 0.5 1 2 4 6 8", key="cx"))
    yc = parse(c2.text_area("responses", "0.012 0.118 0.221 0.428 0.852 1.261 1.679", key="cy"))
    unk = parse(st.text_input("unknown sample readings", "0.842 0.851 0.838"))
    if xc.size == yc.size >= 3 and unk.size:
        cal = rg.Calibration(xc, yc)
        x0, lo, hi = cal.concentration(unk, replicates=unk.size)
        m = st.columns(4)
        m[0].metric("concentration", f"{x0:.4g}", help=f"95 % CI {lo:.4g} - {hi:.4g}")
        m[1].metric("R²", f"{cal.fit.r2:.5f}")
        m[2].metric("LOD", f"{cal.lod():.3g}")
        m[3].metric("LOQ", f"{cal.loq():.3g}")
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        viz.regression_plot(cal.fit, xc, ax=ax, xlabel="concentration", ylabel="response")
        show(fig)

with tabs[5]:
    st.subheader("Monte Carlo uncertainty: y = a * b^p / c")
    st.caption("Normal inputs; compare the GUM linear approximation with full Monte Carlo propagation.")
    cols = st.columns(3)
    a = cols[0].number_input("a", value=2.0)
    ua = cols[0].number_input("u(a)", value=0.05, min_value=0.0)
    b = cols[1].number_input("b", value=3.0)
    ub = cols[1].number_input("u(b)", value=0.6, min_value=0.0)
    c = cols[2].number_input("c", value=1.5)
    uc = cols[2].number_input("u(c)", value=0.05, min_value=0.0)
    p = st.slider("exponent p", -2.0, 3.0, 2.0, 0.5)
    model = lambda a, b, c: a * np.abs(b) ** p / c  # noqa: E731
    g = unc.propagate(model, {"a": a, "b": b, "c": c}, {"a": ua, "b": ub, "c": uc})
    mc = unc.monte_carlo(model, {"a": unc.normal(a, ua), "b": unc.normal(b, ub), "c": unc.normal(c, uc)}, 200_000)
    m = st.columns(3)
    m[0].metric("GUM: y ± U(95 %)", f"{g.value:.4g} ± {g.U:.3g}")
    m[1].metric("MC: 95 % interval", f"[{mc.interval[0]:.4g}, {mc.interval[1]:.4g}]")
    m[2].metric("largest contributor", max(g.percent, key=g.percent.get))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(mc.samples, bins=150, density=True, color=viz.BLUE, alpha=0.6)
    for v in (g.value - g.U, g.value + g.U):
        ax.axvline(v, color=viz.RED, ls="--")
    ax.set_xlabel("y")
    show(fig)
    buf = io.StringIO()
    buf.write(str(g))
    st.code(buf.getvalue())
