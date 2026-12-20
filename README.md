<div align="center">

# Engineering Statistics in Python

## Statistical inference, experimental design, process control, gauge R&R, acceptance sampling, censored reliability, and measurement uncertainty — learned by computing

**An open textbook of 38 executed Jupyter notebooks — 19 chapters and 19 worked-solution tutorials (57 exercises) — paired with `engstat`, a validated NumPy/SciPy statistical library benchmarked against 197 stratified checks, certified NIST StRD reference measurements, published tables, and `statsmodels`.**

[![book](https://github.com/ktwyw/engstat/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engstat/)
[![tests](https://github.com/ktwyw/engstat/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engstat/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-197%2F197%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-19%20chapters%20%2B%2019%20solutions-007ec6)](#chapters-and-worked-solutions)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="760" alt="Stratified 197-check verification pass counts across six engineering statistics domains alongside archival NIST StRD Chwirut2 ultrasonic nonlinear calibration bands">
</a>

<sub>Left: 197 automated reference checks across six statistical and metrological domains (<a href="docs/VALIDATION.md"><code>docs/VALIDATION.md</code></a>). Right: <code>engstat.regression.nonlinear</code> reproducing NIST StRD certified parameters, standard errors, and 95 % confidence/prediction bands on the archival <code>Chwirut2</code> ultrasonic reference-block calibration dataset (n = 54).</sub>

</div>

Engineering decisions turn finite, noisy, and often right-censored laboratory or production measurements into accountable specifications: certifying an A-basis material strength allowable, demonstrating instrument equivalence within an engineering tolerance, calibrating an analytical detector with inverse confidence intervals and detection limits, screening active factors in an unreplicated factorial experiment, catching a $0.8\sigma$ process shift before scrap accumulates, decomposing gauge R&R from part variation, sizing incoming lot inspection, fitting Weibull life models with suspended survivors, and reporting GUM or JCGM 101 Monte Carlo uncertainty budgets.

This project provides both a lightweight Python library (**`engstat`**, requiring only **NumPy** and **SciPy** at runtime, with **Matplotlib** lazy-loaded for publication visuals) and a complete **38-notebook open textbook** ([`myst.yml`](myst.yml)) paired with [Notation and Metrological Conventions](docs/notation.md), [Mathematical Formulations and Algorithms](docs/THEORY.md), [197 Stratified Validation Checks](docs/VALIDATION.md), and [73 Primary References](docs/references.md).

> **Status:** release `1.0.0`. All 19 chapters and 19 worked-solution notebooks (`57` exercises) are stored freshly executed at 180 DPI with quantitative `assert` checks and the Josey et al. (*Nature* **636**, 635–639, 2024) scientific color palette.

---

## Start in 60 Seconds

```bash
git clone https://github.com/ktwyw/engstat.git
cd engstat
pip install -e ".[notebooks]"
jupyter lab notebooks/00_python_numpy_pandas.ipynb
```

Or launch any chapter or worked-solution notebook directly in **Google Colab** using the badge at the top of each `.ipynb` file.

---

## Quick Start

```python
import numpy as np
from engstat import datasets, regression, reliability, spc, uncertainty

# 1. Process capability with Cryer-Ryan moving-range effective df and Bissell 95% CIs (Chapter 11)
rng = np.random.default_rng(42)
diameters = rng.normal(12.006, 0.011, 80)
cap = spc.capability(diameters, lsl=11.95, usl=12.05)
print(f"Cp = {cap.cp:.2f} | Cpk = {cap.cpk:.2f} (95% CI [{cap.cpk_ci[0]:.2f}, {cap.cpk_ci[1]:.2f}]) | ppm = {cap.ppm_expected:.1f}")
# -> Cp = 2.01 | Cpk = 1.76 (95% CI [1.40, 2.11]) | ppm = 0.1

# 2. Inverse analytical calibration with replicate unknowns and ICH Q2 LOD on NIST Norris.dat (Chapter 08)
norris = datasets.read_nist("Norris.dat")
cal = regression.Calibration(norris["x"], norris["y"])
x0, lo, hi = cal.concentration([200.1, 199.8, 200.4])
print(f"Ozone x0 = {x0:.3f} (95% CI [{lo:.3f}, {hi:.3f}]) | LOD = {cal.lod():.3f}")
# -> Ozone x0 = 199.939 (95% CI [198.844, 201.034]) | LOD = 2.914

# 3. Scale-invariant right-censored Weibull MLE and Fisher delta-method B10 CI (Chapter 13)
hours = [1150, 1620, 1780, 2050, 2200, 2400, 2400, 2640, 2900, 3100, 3100, 3500.0]
failed = [1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
life = reliability.weibull_fit(hours, failed)
b10_lo, b10_hi = life.b_life_ci(10)
print(f"Weibull beta = {life.beta:.2f}, eta = {life.eta:.0f} h | B10 = {life.b_life(10):.0f} h (95% CI [{b10_lo:.0f}, {b10_hi:.0f}])")
# -> Weibull beta = 3.36, eta = 2928 h | B10 = 1499 h (95% CI [982, 2287])

# 4. Metrological GUM uncertainty budget with Welch-Satterthwaite effective degrees of freedom (Chapter 14)
rho_fn = lambda m, d, h: 4.0 * m / (np.pi * d**2 * h)
budget = uncertainty.propagate(
    rho_fn,
    {"m": 78.54, "d": 2.000, "h": 3.200},
    {"m": 0.02, "d": 0.003, "h": 0.004},
    dof={"m": 8, "d": 12, "h": 12},
)
print(f"Density = {budget.value:.4f} +/- {budget.U:.4f} g/cm^3 (k = {budget.k:.2f}, nu_eff = {budget.dof_eff:.1f})")
# -> Density = 7.8125 +/- 0.0539 g/cm^3 (k = 2.12, nu_eff = 16.2)
```

---

## Stratified Reference Validation (`197/197` Checks)

Every push runs `python docs/validate.py --check` ([`docs/VALIDATION.md`](docs/VALIDATION.md)), verifying `engstat` against external archival standards, quadrature identities, and `statsmodels`:

| Domain / Reference Benchmark | Verified Observables | Checks | Agreement / Criterion |
|---|---|---:|---|
| **NIST StRD Linear & Nonlinear Archives** (`Longley`, `Norris`, `Misra1a`, `Chwirut2`, `SiRstv`, `AtmWtAg`) | 7 collinear Longley coefficients, SEs, $\hat\sigma$, $R^2$, ANOVA; `Misra1a` & `Chwirut2` from both NIST starting vectors; `SiRstv` & 7-leading-digit `AtmWtAg` ANOVA sums of squares | `43/43` | $\le 10^{-10}$ linear/ANOVA; $\le 10^{-7}$ nonlinear |
| **SPC Constants, Integral-Equation ARLs & Capability** (Montgomery *SQC*; Lucas & Saccucci 1990; Bissell 1990; Cryer & Ryan 1990; Box & Cox 1964) | Gauss–Legendre $d_2, d_3, c_4, A_2, A_3, D_3, D_4, B_3, B_4$ for $n = 2\dots 10$; Shewhart, Nyström EWMA & CUSUM ARLs; Western Electric rules 1–4; moving-range $C_p/C_{pk}$ CI coverage; ISO 22514-2 & Box–Cox skewed capability | `61/61` | All tabulated digits; Nyström ARL $\le 10^{-2}$ |
| **Intervals, Power, Diagnostics, ANOVA & DOE** (Odeh & Owen 1980; R `power.t.test`; `statsmodels`; Montgomery *DAE* Ex. 6.2) | Exact one- and two-sided normal tolerance factors $k_1, k_2$ + coverage; Wilson & Clopper–Pearson CIs; noncentral $t$ power & sample sizes; leverage, studentized residuals, Cook's $D_i$, VIF, Durbin–Watson; balanced two-way ANOVA; all 15 $2^4$ effects & Lenth PSE/ME/SME | `40/40` | Exact / $\le 10^{-10}$ vs. `statsmodels` & R |
| **Acceptance Sampling, Gauge R&R & Attribute Agreement** (ISO 2859-1; ISO 3951-1; AIAG MSA 4th ed.; Fleiss 1971) | Minimal $n$ single attribute plans vs. brute-force enumeration; finite-lot hypergeometric AOQL; exact noncentral $t$ unknown $\sigma$ variables plans; crossed Gauge R&R variance components; Cohen's & Fleiss' $\kappa$ (including Fleiss 1971 Table 2 where $\kappa = 0.430$ holds) | `28/28` | Exact / $\le 10^{-12}$ |
| **Censored Reliability & Metrological Uncertainty** (Meeker et al. 2022; Kaplan & Meier 1958; JCGM 100 & 101) | Scale-invariant right-censored Weibull profile MLE, observed Fisher covariance & $B_{10}$ CIs; Kaplan–Meier Greenwood log-log limits; Type I, Type II & zero-failure $\chi^2$ MTBF bounds; correlated GUM propagation, Welch–Satterthwaite $\nu_{\mathrm{eff}}$, & JCGM 101 shortest intervals | `25/25` | Exact analytical & Monte Carlo bounds |

---

## Statistical Concepts in Motion

<p align="center">
  <a href="docs/images/ewma.gif"><img src="docs/images/ewma.gif" width="700" alt="Animation: EWMA control chart detecting a +0.8 sigma process shift after sample 40"></a>
</p>
<p align="center"><sub><b>Chapter 11 (SPC):</b> Exponentially weighted moving average (EWMA, &lambda; = 0.2) tracking individual observations and signaling a +0.8&sigma; process-mean shift after sample 40 using exact time-varying control limits (<code>spc.ewma</code>).</sub></p>

| | |
|:-:|:-:|
| [<img src="docs/images/ci_coverage.gif" width="400" alt="Animation of 60 repeated 95% Student-t confidence intervals">](docs/images/ci_coverage.gif)<br><sub><b>Ch. 03 · Frequentist 95 % Coverage:</b> Repeated <i>n</i> = 8 Student <i>t</i> intervals around &mu; = 50 (<code>describe.mean_ci</code>)</sub> | [<img src="docs/images/clt.gif" width="400" alt="Animation of sample-mean histograms converging from exponential to Gaussian">](docs/images/clt.gif)<br><sub><b>Ch. 02 · Central Limit Theorem:</b> Averages of <i>n</i> = 1&ndash;30 exponential draws approaching <i>N</i>(1, 1/<i>n</i>)</sub> |

<p align="center">
  <a href="docs/images/weibull_shapes.gif"><img src="docs/images/weibull_shapes.gif" width="540" alt="Animation: Weibull probability density and hazard function across infant-mortality, random, and wear-out shape parameters"></a>
</p>
<p align="center"><sub><b>Chapter 13 (Reliability):</b> Weibull probability density and hazard rate <i>h</i>(<i>t</i>) = (&beta;/&eta;)(<i>t</i>/&eta;)<sup>&beta;&minus;1</sup> sweeping across infant-mortality (&beta; &lt; 1), random (&beta; = 1), and wear-out (&beta; &gt; 1) regimes (<code>reliability.WeibullFit</code>).</sub></p>

---

## Publication Figure Gallery

Every static figure is generated at 200 DPI by [`showcase/make_gallery.py`](showcase/make_gallery.py) using [`engstat.plotting`](src/engstat/plotting.py):

| | |
|:-:|:-:|
| [<img src="docs/images/control_charts.png" width="420" alt="Individuals Shewhart chart versus EWMA chart under a 0.9 sigma shift">](docs/images/control_charts.png)<br><sub><b>Ch. 11 · Small-Shift Detection:</b> A +0.9&sigma; mean shift missed by an Individuals Shewhart chart is caught by EWMA</sub> | [<img src="docs/images/doe_effects.png" width="420" alt="Half-normal plot and Lenth Pareto chart of an unreplicated 2^4 factorial">](docs/images/doe_effects.png)<br><sub><b>Ch. 10 · Unreplicated 2<sup>4</sup> Factorial:</b> Daniel half-normal plot and Lenth ME/SME thresholds on Montgomery's filtration study</sub> |
| [<img src="docs/images/regression_bands.png" width="420" alt="Quadratic calibration curve with 95% confidence and prediction bands">](docs/images/regression_bands.png)<br><sub><b>Ch. 07–08 · Calibration Bands:</b> Mean-response 95 % confidence band vs. single-reading 95 % prediction band</sub> | [<img src="docs/images/capability.png" width="420" alt="Process capability histogram comparing within-subgroup and overall normal curves">](docs/images/capability.png)<br><sub><b>Ch. 11 · Process Capability:</b> Bore-diameter distribution against [LSL, USL] with within- and overall-&sigma; densities</sub> |
| [<img src="docs/images/weibull.png" width="420" alt="Weibull probability plot with Johnson adjusted median ranks for right-censored bearing life data">](docs/images/weibull.png)<br><sub><b>Ch. 13 · Right-Censored Weibull Analysis:</b> Bearing failures plotted at Johnson adjusted median ranks alongside scale-invariant MLE</sub> | [<img src="docs/images/checks_overview.png" width="420" alt="Stratified 197-check summary and NIST Chwirut2 nonlinear calibration">](docs/images/checks_overview.png)<br><sub><b>Ch. 08 & Validation · NIST StRD Benchmarks:</b> 197 stratified reference checks and `Chwirut2` ultrasonic nonlinear regression</sub> |

---

<a id="chapters-and-worked-solutions"></a>

## Course Curriculum (19 Chapters + 19 Worked Solutions)

Every chapter follows the six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Statistical Formulation*, *Inside the Algorithm* with *Statistical and Numerical Watch-Outs*, *Engineering Case Studies and 180-DPI Figures*, *Conceptual Exploration and `<details>` Self-Check Cards*, and graded `[Verify]` / `[Diagnose]` / `[Extend]` *Exercises*), paired 1-to-1 with self-verifying worked solutions in [`solutions/`](solutions/):

| Ch | Chapter Notebook | Worked Solutions | Engineering Case Studies & Statistical Methods |
|:---:|---|:-:|---|
| **Part&nbsp;I** | **Exploratory Data, Distributions & Statistical Intervals** | | |
| `00` | [Python, NumPy, and pandas for Engineering Data](notebooks/00_python_numpy_pandas.ipynb) | [S00](solutions/00_solutions.ipynb) | Five four-point probes on one silicon wafer (NIST `SiRstv.dat`), `ddof=1`, boolean masks, seeded Monte Carlo |
| `01` | [Robust Summaries, Outlier Screening, and Normality](notebooks/01_describing_data.ipynb) | [S01](solutions/01_solutions.ipynb) | Breakdown of mean/SD vs. median/MAD, Grubbs' test and two-outlier masking, Shapiro–Wilk & Anderson–Darling |
| `02` | [Engineering Distributions and the Central Limit Theorem](notebooks/02_distributions.ipynb) | [S02](solutions/02_solutions.ipynb) | Normal, lognormal, and Weibull life/strength models, Filliben probability plots, MLE & AIC ranking |
| `03` | [Confidence, Prediction, and Exact Tolerance Intervals](notebooks/03_confidence_and_tolerance_intervals.ipynb) | [S03](solutions/03_solutions.ipynb) | Frequentist CI vs. future-draw PI vs. noncentral $t$ / Odeh–Owen exact normal A-basis strength allowables |
| `04` | [Nonparametric and BCa Bootstrap Inference](notebooks/04_bootstrap.ipynb) | [S04](solutions/04_solutions.ipynb) | Skewed powder particle-size percentiles $D_{50}$ and $D_{90}$, percentile vs. Efron BCa jackknife acceleration |
| **Part&nbsp;II** | **Hypothesis Testing, Equivalence, Regression & Calibration** | | |
| `05` | [Parametric and Nonparametric Hypothesis Tests](notebooks/05_hypothesis_tests.ipynb) | [S05](solutions/05_solutions.ipynb) | Welch $t$, Mann–Whitney, Wilcoxon, multiple-testing false alarms, NIST `AtmWtAg.dat` silver mass spectrometers |
| `06` | [Statistical Power, Sample Size, and TOST Equivalence](notebooks/06_power_and_equivalence.ipynb) | [S06](solutions/06_solutions.ipynb) | Exact noncentral $t$ test sizing, Schuirmann TOST equivalence, Bland–Altman & cancellation-free Deming regression |
| `07` | [Linear Regression, Collinearity, and Influence Diagnostics](notebooks/07_linear_regression.ipynb) | [S07](solutions/07_solutions.ipynb) | Column-equilibrated SVD WLS, leverage $h_i$, studentized residuals, Cook's $D_i$, VIF on NIST `Longley`, Dittus–Boelter correlation |
| `08` | [Analytical Calibration, Inverse Prediction, and Nonlinear Fits](notebooks/08_calibration_and_nonlinear.ipynb) | [S08](solutions/08_solutions.ipynb) | Inverse concentration CIs (delta & Fieller), ICH Q2 LOD/LOQ, Arrhenius kinetics, NIST `Norris.dat` & `Chwirut2.dat` |
| **Part&nbsp;III** | **Analysis of Variance & Design of Experiments** | | |
| `09` | [One-Way and Two-Way ANOVA with Tukey–Kramer Comparisons](notebooks/09_anova.ipynb) | [S09](solutions/09_solutions.ipynb) | Median-shifted orthogonal sums of squares, Tukey–Kramer HSD, catalyst yields, two-way machining, NIST `SiRstv.dat` |
| `10` | [Factorial Screening, Lenth's Method, and Response Surfaces](notebooks/10_design_of_experiments.ipynb) | [S10](solutions/10_solutions.ipynb) | Failure of OFAT, $2^4$ Montgomery filtration & Lenth PSE/ME/SME, $2^{7-4}$ screening, coded CCD canonical RSM |
| **Part&nbsp;IV** | **Statistical Process Control, Capability, MSA & Sampling** | | |
| `11` | [Shewhart, EWMA, CUSUM Control Charts, and Capability](notebooks/11_spc_and_capability.ipynb) | [S11](solutions/11_solutions.ipynb) | $\bar{X}$ and $R$, $\bar{X}$ and $S$, I-MR, $p/np/c/u$, EWMA & CUSUM Nyström ARLs, Western Electric rules, $C_p/C_{pk}$ CIs |
| `12` | [Measurement System Analysis and Crossed Gauge R&R](notebooks/12_measurement_systems.ipynb) | [S12](solutions/12_solutions.ipynb) | Parts $\times$ operators $\times$ replicates random-effects ANOVA, interaction pooling, percent GRR, AIAG $\mathrm{ndc}$ |
| `16` | [Attribute and Variables Acceptance Sampling Plans](notebooks/16_acceptance_sampling.ipynb) | [S16](solutions/16_solutions.ipynb) | Binomial & hypergeometric OC curves, AQL/LTPD synthesis, $c = 0$ producer-risk trap, AOQL/ATI, exact noncentral $t$ variables plans |
| `17` | [Process Capability for Skewed and Non-Normal Data](notebooks/17_non_normal_capability.ipynb) | [S17](solutions/17_solutions.ipynb) | Turned-shaft roughness $R_a$, failure of normal tail ppm, ISO 22514-2 quantiles, Box–Cox MLE, bootstrap $P_{pu}$ CIs |
| `18` | [Attribute Agreement, Repeatability, and Kappa Statistics](notebooks/18_attribute_agreement.ipynb) | [S18](solutions/18_solutions.ipynb) | Visual weld inspection, within/between/vs-standard Clopper–Pearson rates, Cohen & Fleiss $\kappa$, false rejects vs. escapes |
| **Part&nbsp;V** | **Reliability, Measurement Uncertainty & Data QA/QC** | | |
| `13` | [Censored Weibull Life Analysis, Kaplan–Meier, and MTBF](notebooks/13_reliability.ipynb) | [S13](solutions/13_solutions.ipynb) | Scale-invariant right-censored Weibull profile MLE, Fisher $B_{10}$ CIs, Johnson ranks, Kaplan–Meier, zero-failure $\chi^2$ tests |
| `14` | [GUM Error Propagation and JCGM 101 Monte Carlo Budgets](notebooks/14_measurement_uncertainty.ipynb) | [S14](solutions/14_solutions.ipynb) | Correlated first-order GUM sensitivity budgets, Welch–Satterthwaite $\nu_{\mathrm{eff}}$, nonlinear orifice JCGM 101 Monte Carlo |
| `15` | [Capstone: From Messy Supplier Certificates to a Decision](notebooks/15_messy_data_to_decision.ipynb) | [S15](solutions/15_solutions.ipynb) | Auditable cleaning of `tensile_tests_messy.csv` (duplicates, `ksi`/`MPa`, MAD outlier) to 99 %/95 % S355 steel conformance |

---

## Package Architecture (`src/engstat/`)

| Module | Core Capabilities |
|---|---|
| `describe` | Scale-safe `summary` (robust MAD/IQR), `mean_ci`, `variance_ci`, `std_ci`, `proportion_ci` (Wilson & Clopper–Pearson), BCa/percentile `bootstrap_ci`, exact one- and two-sided normal `tolerance_factor` & `tolerance_interval` |
| `distributions` | Parametric MLE `fit_best` with AIC ranking and `comparison_table`, Filliben `probability_plot_data` |
| `hypothesis` | Paired-`NaN`-safe `t_test_1samp`, Welch `t_test_2samp`, `t_test_paired`, `f_test_variances`, Brown–Forsythe `levene`, `chi2_independence`, `normality` (Shapiro–Wilk & Anderson–Darling), `mann_whitney`, `wilcoxon_signed_rank`, Schuirmann `tost`, signed noncentral $t$ `power_t` & `sample_size_t`, zero-variance-safe `grubbs` |
| `regression` | Column-equilibrated SVD `ols`, `linear`, `polynomial` (`predict`, `conf_int`, leverage, standardized/studentized residuals, Cook's $D_i$, `vif`, Durbin–Watson), weighted inverse `Calibration` (`concentration` delta/Fieller, `lod`, `loq`), weighted `nonlinear` (`NonlinearFit`), cancellation-free `deming` |
| `anova` | Median-shifted `one_way` with studentized-range Tukey–Kramer HSD (`tukey_table`) and balanced orthogonal `two_way` |
| `doe` | `full_factorial`, signed `fractional_factorial`, `central_composite`, Box–Behnken (`k = 3\dots 7`), `to_natural` & `to_coded`, center-point-safe `effects` with Lenth PSE/ME/SME, dimensionless coded `response_surface` canonical & ridge analysis |
| `spc` | 128-node Gauss–Legendre & asymptotic constants (`d2, d3, c4, A2, A3, D3, D4, B3, B4`), Phase I/II `xbar_r`, `xbar_s`, `imr`, `p_chart`, `np_chart`, `c_chart`, `u_chart`, `ewma`, `cusum`, `western_electric`, `arl_shewhart`, Nyström `arl_ewma` & `arl_cusum`, `capability`, ISO 22514-2 / Box–Cox `capability_nonnormal` |
| `msa` | Crossed random-effects ANOVA `gauge_rr` (interaction pooling, percent SV, percent Tolerance, AIAG `ndc`) and `attribute_agreement` (`cohen_kappa`, `fleiss_kappa`, Clopper–Pearson CIs) |
| `sampling` | Binomial & hypergeometric `oc_attributes`, minimal $n$ `design_single`, rectifying `SamplingPlan` (`aoq, ati, aoql`), exact noncentral $t$ `design_variables` (`VariablesPlan`) |
| `reliability` | Scale-invariant 1D profile-MLE & Bénard/Johnson rank-regression `weibull_fit` (`WeibullFit`, Fisher `b_life_ci`), `median_ranks`, `adjusted_ranks`, Greenwood log-log `kaplan_meier`, Type I/II & zero-failure `mtbf_ci` |
| `uncertainty` | PSD-checked correlated GUM `propagate` with Welch–Satterthwaite $\nu_{\mathrm{eff}}$ and JCGM 101 `monte_carlo` (`normal, rectangular, triangular, student_t`) |
| `datasets` | Archival NIST StRD files (`longley.csv`, `SiRstv.dat`, `AtmWtAg.dat`, `Norris.dat`, `Chwirut2.dat`), dynamic `read_nist`, Montgomery `filtration`, and `[SYNTHETIC TEACHING DATASET]` `tensile_tests_messy.csv` |
| `plotting`, `viz` | Lazy-loaded Josey et al. (*Nature* 2024) 14-stop palette, 4-spine boxed axes, `figure`, `panel_label`, `slope_triangle`, `control_chart`, `probability_plot`, `weibull_plot`, `half_normal_plot`, `effects_pareto`, `regression_plot`, `residual_plots`, `capability_plot` |

---

## Repository Layout

```text
engstat/
├── src/engstat/          # 14 Python modules + data/ (5 archival NIST StRD + 1 tagged synthetic CSV)
├── notebooks/            # 19 executed chapter notebooks (.ipynb) + modular generator (_chapters_*.py)
├── solutions/            # 19 executed worked-solution notebooks (.ipynb) + modular generator (_solutions_*.py)
├── showcase/             # 200-DPI gallery & 130-DPI GIF builder (make_gallery.py) + Streamlit app (app.py)
├── docs/                 # intro, notation, THEORY, VALIDATION (197 checks), references (73 sources), validate.py
├── tools/                # make_course_data.py and prepare_myst_book.py
├── tests/                # atomic pytest suites: unit, falsifiability/invariance, viz, and 38-notebook hygiene
└── myst.yml              # Jupyter Book 2 / MyST 43-page online textbook configuration
```

---

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .                 # minimal NumPy + SciPy statistical core only
pip install -e ".[viz]"          # plus Matplotlib publication plotting
pip install -e ".[notebooks]"    # plus pandas, Pillow, and JupyterLab execution tools
pip install -e ".[apps]"         # plus Streamlit interactive calculator (streamlit run showcase/app.py)
pip install -e ".[dev,book]"     # plus pytest, ruff, statsmodels, and Jupyter Book 2 (MyST)
pytest -W error -q
python docs/validate.py --check
```

---

## Scope and Limitations

- **Balanced fixed-effects ANOVA and crossed Gauge R&R.** `anova.two_way` and `msa.gauge_rr` require balanced replicate counts per cell so orthogonal sums of squares and Cornfield–Tukey variance components remain exact; unbalanced mixed-effects designs, split-plots, BIBDs, and Scheffé mixture experiments are developed in [`engdoe`](https://github.com/ktwyw/engdoe).
- **Parametric tail sensitivity in capability and variables sampling.** High-conformance ppm estimates (`spc.capability`, `spc.capability_nonnormal`) and variables $k$ plans (`sampling.design_variables`) extrapolate distributional tails; Chapter 17 quantifies sensitivity across Weibull, lognormal, and Box–Cox models and pairs point indices with nonparametric bootstrap intervals.
- **First-order GUM vs. strongly curved measurement equations.** `uncertainty.propagate` linearizes $y = f(\mathbf{x})$ locally (issuing warnings when first-order sensitivities vanish at an extremum or when finite degrees of freedom are combined with correlated inputs); curved or asymmetric models should be cross-checked with `uncertainty.monte_carlo` (JCGM 101, Chapter 14) or [`error-analysis`](https://github.com/ktwyw/error-analysis).

---

## Companion Open Textbooks

- [`engdoe`](https://github.com/ktwyw/engdoe) — Design of Experiments from Scratch in Pure NumPy (20 chapters + 20 worked solutions).
- [`engregress`](https://github.com/ktwyw/engregress) and [`error-analysis`](https://github.com/ktwyw/error-analysis) — Regression Analysis from Scratch (OLS, robust, GLM, mixed, PLS, Bayesian) and Multi-Disciplinary Error Analysis.
- [`engstoch`](https://github.com/ktwyw/engstoch) and [`engbayesopt`](https://github.com/ktwyw/engbayesopt) — Stochastic Processes, Monte Carlo Simulation, and Bayesian Optimization.
- [`numerical-methods-101`](https://github.com/ktwyw/numerical-methods-101), [`engmath`](https://github.com/ktwyw/engmath), and [`engnumeric`](https://github.com/ktwyw/engnumeric) — Elementary, Applied, and Pure-NumPy Numerical Computing Series.
- [`rheology-constitutive-laws`](https://github.com/ktwyw/rheology-constitutive-laws), [`rheometry-by-computing`](https://github.com/ktwyw/rheometry-by-computing), [`rheology-complex-fluids`](https://github.com/ktwyw/rheology-complex-fluids), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Computational Rheology and Macosko Companion Trilogies.

---

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

---

## Citing

If you use this book or `engstat` in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{Wang2026engstat,
  author  = {Wang, Yanwei},
  title   = {Engineering Statistics in Python --- Learning by Computing},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/engstat}
}
```

---

## License

- **Code** (`src/engstat/*.py`, `tests/`, `tools/`, `showcase/`, notebook/solution generators): [MIT License](LICENSE).
- **Original text, figures, animations, notebook outputs, and `[SYNTHETIC TEACHING DATASET]` CSVs**: [CC BY 4.0](DATA_LICENSE.md); bundled archival NIST StRD files are public domain and third-party benchmark vectors remain under their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
