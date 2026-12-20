"""engstat - validated engineering statistics in Python for practising engineers and researchers.

Built on NumPy and SciPy, with optional Matplotlib publication plotting lazy-loaded on demand.

Modules:
describe       summaries, confidence and tolerance intervals, BCa/percentile bootstrap
hypothesis     t/F/chi-square/nonparametric tests, equivalence (TOST), power, sample size, outliers
regression     SVD-equilibrated OLS/WLS/polynomials, calibration (LOD/LOQ/Fieller), nonlinear, Deming
anova          one- and two-way ANOVA, Tukey-Kramer HSD
doe            factorial, fractional, central-composite and Box-Behnken designs; Lenth effects; RSM
spc            control charts (Shewhart, EWMA, CUSUM), ARLs, run rules, normal & non-normal capability
msa            crossed gauge R&R (ANOVA method) and attribute agreement (Cohen/Fleiss kappa)
sampling       attribute and variables acceptance sampling (exact hypergeometric & noncentral-t OC)
reliability    scale-invariant Weibull MLE with censoring, Fisher CIs, Kaplan-Meier, MTBF bounds
uncertainty    GUM propagation with PSD correlation checks, Welch-Satterthwaite, JCGM 101 Monte Carlo
distributions  distribution fitting, AIC model selection, probability-plot quantiles
datasets       bundled archival NIST StRD reference measurements and tagged synthetic teaching files
plotting, viz  publication-quality Matplotlib style and statistical charts (lazy-loaded)
"""

from __future__ import annotations

import importlib

from . import (
    anova,
    datasets,
    describe,
    distributions,
    doe,
    hypothesis,
    msa,
    regression,
    reliability,
    sampling,
    spc,
    uncertainty,
)

__version__ = "1.2.0"

_PLOTTING_HELPERS = {"figure", "palette", "panel_label", "set_plot_style", "slope_triangle", "use_style"}

__all__ = [
    "__version__",
    "anova",
    "datasets",
    "describe",
    "distributions",
    "doe",
    "figure",
    "hypothesis",
    "msa",
    "palette",
    "panel_label",
    "plotting",
    "regression",
    "reliability",
    "sampling",
    "set_plot_style",
    "slope_triangle",
    "spc",
    "uncertainty",
    "use_style",
    "viz",
]


def __getattr__(name: str):
    if name in ("plotting", "viz"):
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _PLOTTING_HELPERS:
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
