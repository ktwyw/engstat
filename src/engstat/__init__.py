"""engstat - engineering statistics for practising engineers and researchers.

Built on NumPy and SciPy. Modules:

describe      summaries, confidence and tolerance intervals, bootstrap
hypothesis    t/F/chi-square/nonparametric tests, equivalence (TOST), power, sample size, outliers
regression    linear models with full inference, calibration (LOD/LOQ), nonlinear fits, Deming
anova         one- and two-way ANOVA, Tukey HSD
doe           factorial, fractional, central-composite and Box-Behnken designs; effects; RSM
spc           control charts (Shewhart, EWMA, CUSUM), run rules, process capability
msa           gauge R&R (ANOVA method)
reliability   Weibull (with censoring), Kaplan-Meier, MTBF
uncertainty   GUM propagation, Welch-Satterthwaite, Monte Carlo (JCGM 101)
distributions distribution fitting and selection, probability plots
datasets      bundled reference data (NIST StRD Longley, ...)
viz           publication-quality plots (optional, needs matplotlib)
"""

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

__version__ = "0.1.0"
__all__ = ["anova", "datasets", "describe", "distributions", "doe", "hypothesis", "msa", "regression", "sampling",
           "reliability", "spc", "uncertainty", "__version__"]
