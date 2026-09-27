<div align="center">

# engstat

**Validated engineering statistics in Python - for practising engineers and researchers.**

[![tests](https://github.com/ktwyw/engstat/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engstat/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-171%2F171%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-19%20%2B%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/ewma.gif" width="600" alt="EWMA chart detecting a small process shift">

</div>

`engstat` puts the statistics engineers actually use - control charts, capability, designed
experiments, calibration curves, gauge R&R, Weibull life analysis, measurement-uncertainty
budgets, tolerance intervals, equivalence tests and sample-size planning - behind a small, readable
API built on NumPy and SciPy. Every result comes with its uncertainty, and every method is checked
against an authoritative reference.

```python
from engstat import spc, regression, reliability, uncertainty

cap = spc.capability(diameters, lsl=11.95, usl=12.05)
print(cap)            # Cp, Cpk with 95 % confidence intervals, Pp, Ppk, expected ppm

cal = regression.Calibration(standards, responses)
cal.concentration([0.842, 0.851, 0.838], replicates=3)   # (value, lower, upper)
cal.lod(), cal.loq()

life = reliability.weibull_fit(hours, failed)   # suspensions handled correctly
life.b_life(10)                                 # B10 life

budget = uncertainty.propagate(lambda m, d, h: 4*m/(3.14159*d**2*h),
                               values, standard_uncertainties, dof={"m": 5})
print(budget)         # sensitivity coefficients, % contributions, nu_eff, k, U
```

## Why engstat?

- **Answers engineering questions, not just statistical ones.** Tolerance intervals for design
  allowables, TOST for "is the new method equivalent?", inverse prediction for calibration,
  censored Weibull for tests stopped before every unit fails.
- **Validated, not just tested.** 171 checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI:
  NIST StRD certified results (Longley linear regression to ~1e-11; Misra1a nonlinear to all
  certified digits of the residual SD; real measurement data - silicon resistivity, the atomic weight
  of silver, ozone-monitor and ultrasonic calibrations - read from the bundled files), control-chart
  constants computed by integration and compared
  with published tables, Montgomery's factorial example, statsmodels cross-checks, exact results and
  large simulations for interval coverage and estimator bias.
- **Honest about uncertainty.** Confidence intervals for Cpk, Weibull parameters, calibration
  results and regression predictions; warnings when assumptions are shaky (small expected counts,
  ridge systems in response surfaces).
- **Lightweight.** Only NumPy and SciPy are required; plotting and apps are optional extras.

## Install

```bash
pip install "engstat[viz] @ git+https://github.com/ktwyw/engstat"     # library + plotting
# or, for development:
git clone https://github.com/ktwyw/engstat && cd engstat && pip install -e ".[dev]"
```

## What's inside

| Module | Methods |
|---|---|
| `describe` | summaries (robust MAD/IQR), CIs for mean/variance/SD/proportion (Wilson, Clopper-Pearson), BCa bootstrap, **exact normal tolerance intervals** |
| `hypothesis` | t tests (Welch default), paired, F and Levene, chi-square, Shapiro-Wilk and Anderson-Darling, Mann-Whitney, Wilcoxon, **TOST equivalence**, power and **sample size**, Grubbs outliers |
| `regression` | OLS/WLS/polynomial with full inference, confidence and prediction bands, leverage, studentized residuals, Cook's D, VIF, Durbin-Watson; **calibration (inverse prediction, LOD, LOQ)**; nonlinear least squares with parameter CIs; **Deming regression** |
| `anova` | one-way with Tukey HSD, two-way with interaction |
| `doe` | 2^k and 2^(k-p) designs, effects with **Lenth's method**, central-composite and Box-Behnken designs, response surfaces with canonical analysis |
| `spc` | X-bar/R, X-bar/S, I-MR (Phase I and II), p, np, c, u, **EWMA**, **CUSUM**, Western Electric rules, ARL, **capability with CIs**, **non-normal capability** (percentile method, Box-Cox) |
| `msa` | crossed **gauge R&R** (ANOVA method, AIAG): variance components, %study variation, %tolerance, ndc; **attribute agreement** (within, between, vs standard; Cohen's and Fleiss' kappa) |
| `sampling` | **acceptance sampling**: OC curves (binomial and hypergeometric), single plans designed from AQL/LTPD and risks, AOQ/AOQL/ATI, **variables plans** (k-method) with exact OC |
| `reliability` | **Weibull MLE with censoring** and rank regression, B-lives, Kaplan-Meier with Greenwood limits, MTBF confidence limits |
| `uncertainty` | **GUM** propagation with correlation and Welch-Satterthwaite; **Monte Carlo (JCGM 101)** with shortest or symmetric coverage intervals |
| `distributions` | maximum-likelihood fitting and AIC ranking, probability-plot data |
| `datasets` | bundled data files - real NIST reference measurements and course data - with sources and licences |
| `viz` | control charts, probability and Weibull plots, effects Pareto and half-normal plots, regression bands, residual diagnostics, capability histograms |

## Gallery

| | |
|:-:|:-:|
| <img src="docs/images/control_charts.png" width="420"><br>A 0.9σ shift: invisible to the Shewhart chart, caught by EWMA | <img src="docs/images/doe_effects.png" width="420"><br>Unreplicated 2⁴ factorial: Lenth's method finds the active effects |
| <img src="docs/images/weibull.png" width="330"><br>Weibull plot with suspensions (adjusted ranks) | <img src="docs/images/capability.png" width="400"><br>Capability with within/overall sigma |
| <img src="docs/images/ci_coverage.gif" width="380"><br>What "95 % confidence" means | <img src="docs/images/clt.gif" width="380"><br>The central limit theorem |

## Learn: a 19-notebook course with worked solutions

Each executed notebook starts from a practical question, shows by simulation *why* a method works,
applies it to realistic engineering cases, writes the key algorithm out in plain Python ("Inside the
algorithm", checked against the library) and ends with exercises, including an "Implement it
yourself" task. Worked, verified solutions to all 57 exercises are in [`solutions/`](solutions).
Every notebook opens in Google Colab and installs `engstat` automatically.

| # | Notebook | Engineering cases |
|---|---|---|
| 00 | [Python, NumPy and pandas for statistics](notebooks/00_python_numpy_pandas.ipynb) | five probes on one silicon wafer (NIST) |
| 01 | [Describing data and checking it](notebooks/01_describing_data.ipynb) | robust statistics, outliers and normality |
| 02 | [Distributions and the central limit theorem](notebooks/02_distributions.ipynb) | fitting and comparing life and strength distributions |
| 03 | [Confidence, prediction and tolerance intervals](notebooks/03_confidence_and_tolerance_intervals.ipynb) | an A-basis strength allowable |
| 04 | [The bootstrap](notebooks/04_bootstrap.ipynb) | particle-size percentiles |
| 05 | [Hypothesis tests and p-values](notebooks/05_hypothesis_tests.ipynb) | do two instruments agree? atomic weight of silver (NIST) |
| 06 | [Power, sample size and equivalence](notebooks/06_power_and_equivalence.ipynb) | planning a test; method comparison with TOST and Deming regression |
| 07 | [Linear regression and diagnostics](notebooks/07_linear_regression.ipynb) | Longley collinearity; a heat-transfer correlation |
| 08 | [Calibration and nonlinear models](notebooks/08_calibration_and_nonlinear.ipynb) | HPLC with LOD/LOQ; Arrhenius; ozone-monitor and ultrasonic calibration (NIST) |
| 09 | [Analysis of variance](notebooks/09_anova.ipynb) | catalysts; machining; silicon probes (NIST) |
| 10 | [Design of experiments](notebooks/10_design_of_experiments.ipynb) | filtration-rate factorial; screening; reactor response surface |
| 11 | [Statistical process control and capability](notebooks/11_spc_and_capability.ipynb) | shaft diameters; EWMA/CUSUM; attribute charts; bore capability |
| 12 | [Measurement system analysis](notebooks/12_measurement_systems.ipynb) | gauge R&R |
| 13 | [Reliability and life data](notebooks/13_reliability.ipynb) | bearing life with suspensions; Kaplan-Meier; demonstration tests |
| 14 | [Measurement uncertainty](notebooks/14_measurement_uncertainty.ipynb) | density budget (GUM); orifice meter (Monte Carlo) |
| 15 | [From a messy data file to a decision](notebooks/15_messy_data_to_decision.ipynb) | cleaning supplier certificates, then a specification decision |
| 16 | [Acceptance sampling](notebooks/16_acceptance_sampling.ipynb) | incoming inspection of bolts: OC curves, AQL/LTPD plans, AOQL, variables plans |
| 17 | [Capability for non-normal data](notebooks/17_non_normal_capability.ipynb) | surface roughness: percentile method, Box-Cox, tail uncertainty |
| 18 | [Attribute agreement](notebooks/18_attribute_agreement.ipynb) | visual weld inspection: repeatability, reproducibility, kappa, error types |

## Real data included

`engstat.datasets` ships real, public-domain NIST reference measurements with certified results -
silicon resistivity from five probes (`SiRstv.dat`), the atomic weight of silver on two instruments
(`AtmWtAg.dat`), an ozone-monitor calibration (`Norris.dat`), an ultrasonic calibration
(`Chwirut2.dat`) and the Longley data - plus a deliberately messy tensile-test file for practising
data cleaning. Read them exactly as you would read your own files:

```python
import numpy as np
from engstat import datasets
data = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)
print(datasets.info("AtmWtAg.dat"))
```

## Apply

- [**Interactive toolkit**](showcase/app.py) - sample size, capability, control charts, Weibull,
  calibration and Monte Carlo uncertainty in the browser: `streamlit run showcase/app.py`.
- [**Methods and references**](docs/THEORY.md) - the formula and source behind every function.

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| NIST StRD Longley (higher difficulty) | 7 coefficients, SEs, residual SD, R², ANOVA | rel. error ≤ 1e-10 |
| NIST StRD Misra1a (nonlinear) | parameters from both NIST start points, SEs, residual SD | ≤ 1e-7 (SD 1e-9) |
| NIST StRD real data: SiRstv, AtmWtAg (ANOVA), Norris (regression), Chwirut2 (nonlinear) | sums of squares, F, R², coefficients, residual SD - read from the bundled files | ≤ 1e-9 (Chwirut2 ≤ 1e-7) |
| Montgomery, *SQC* tables | d2, d3, c4, A2, D3, D4 for n = 2-10 | all tabulated digits |
| Brute force, simulation, statsmodels | sampling plans (minimal n), AOQL, variables-plan OC; Box-Cox λ; Cohen's and Fleiss' kappa (incl. published example), Clopper-Pearson | exact / ≤ 1e-12 |
| Montgomery, *DAE* Ex. 6.2 | all 15 factorial effects; active set by Lenth | exact |
| Tolerance-factor tables + simulation | one-sided k; two-sided confidence achieved | ±0.0005; ±0.003 |
| R `power.t.test`, statsmodels | sample sizes, power, proportion CIs, diagnostics, two-way ANOVA | exact / ≤ 1e-10 |
| Exact results and simulation | GUM, Welch-Satterthwaite, Monte Carlo, gauge R&R bias, Cp CI coverage | within tolerance |

Run it yourself: `python docs/validate.py`.

## Citing

If `engstat` helps your work, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub shows a
"Cite this repository" button).

## Author

**Yanwei Wang** - personal open-source project.
[GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
wangyanwei@gmail.com

Also by the author: [fluidmech](https://github.com/ktwyw/fluidmech) - a validated fluid-mechanics
library and course.

## License

MIT - see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
