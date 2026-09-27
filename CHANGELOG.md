# Changelog

## 0.1.0 - 2026-09-26

First public release.

- **Library** (`engstat`): descriptive statistics and exact tolerance intervals, hypothesis tests with
  equivalence testing, power and sample size, regression with calibration and nonlinear fitting, ANOVA,
  design of experiments, statistical process control and capability, gauge R&R, reliability with
  censoring, measurement uncertainty (GUM and Monte Carlo), distribution fitting, plotting, and
  acceptance sampling (attribute and variables plans), non-normal capability, attribute agreement
  analysis, and `datasets` with bundled data files.
- **Course**: 19 executed Jupyter notebooks built on engineering questions, each with learning objectives,
  an "Inside the algorithm" section and exercises including an "Implement it yourself" task.
- **Solutions**: worked, executed solutions to all 57 exercises.
- **Data**: real NIST StRD reference measurements (SiRstv, AtmWtAg, Norris, Chwirut2, Longley; public
  domain) and a deliberately messy tensile-test file for practising data cleaning.
- **Validation**: 171 checks against NIST certified values (including real measurement data read from the
  bundled files), published tables, textbook examples, R and statsmodels, exact results and simulations.
  Testing against NIST's silver data led to a numerical-accuracy improvement in the ANOVA routines (data
  are shifted before sums of squares are computed).
- **Interactive toolkit**: a Streamlit app with six engineering calculators.
