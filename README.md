<div align="center">

# Engineering Statistics in Python

## Volume I · From everyday lab measurements to defensible engineering decisions — learned step by step in Python

**Volume I of the two-volume *Engineering Statistics in Python* open-textbook series: 38 executed Jupyter notebooks — 19 chapters and 19 worked-solution tutorials (57 exercises) — paired with `engstat`, a lightweight NumPy/SciPy library verified against archival NIST datasets and published statistical tables.**

[![Read the Online Book](https://img.shields.io/badge/read%20online-ktwyw.github.io%2Fengstat-0a66c2)](https://ktwyw.github.io/engstat/)
[![companion](https://img.shields.io/badge/Volume%20II-ktwyw%2Fengstat--advanced-5c2d91)](https://github.com/ktwyw/engstat-advanced)
[![book](https://github.com/ktwyw/engstat/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engstat/)
[![tests](https://github.com/ktwyw/engstat/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engstat/actions/workflows/tests.yml)
[![notebooks](https://img.shields.io/badge/notebooks-19%20chapters%20%2B%2019%20solutions-007ec6)](#chapters-and-worked-solutions)
[![validation](https://img.shields.io/badge/verified-207%2F207%20reference%20checks-brightgreen)](docs/VALIDATION.md)
[![python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

</div>

| | |
|:-:|:-:|
| [<img src="docs/images/ci_coverage.gif" width="410" alt="Animation of 60 repeated 95% Student-t confidence intervals">](https://ktwyw.github.io/engstat/notebooks/confidence-and-tolerance-intervals)<br><sub><b>What "95 % confidence" actually means (Ch. 03):</b> Repeat an 8-part test 60 times; roughly 57 of the 60 intervals capture the true mean &mu; = 50, while ~3 miss by chance.</sub> | [<img src="docs/images/clt.gif" width="410" alt="Animation of sample-mean histograms converging from exponential to bell-shaped">](https://ktwyw.github.io/engstat/notebooks/distributions)<br><sub><b>Why averages become bell-shaped (Ch. 02):</b> Even when individual waiting times are strongly skewed (<i>n</i> = 1), averages of <i>n</i> = 5 to 30 readings rapidly settle into a normal curve.</sub> |

Every experiment and shop-floor measurement has random scatter. Test ten steel bars from the same batch and no two break at the exact same load; measure one silicon wafer five times and the last digits bounce. Engineers rarely have thousands of data points — usually we have **5 to 30 noisy measurements** and still need an honest answer: *Is that one high reading a typo? Did the new catalyst really boost yield? What concentration did my sensor just read, plus or minus what? Are my machined parts staying in spec?*

This book and accompanying Python package (**`engstat`**) teach those everyday methods without jargon walls or black boxes. Every chapter follows the same clear progression:

1. **Start with a concrete engineering question** from a lab bench, test rig, or production line.
2. **Build plain-English intuition first**, explaining what each piece of a formula measures before writing equations.
3. **Compute it in ~10 lines of plain NumPy** so you can trace every degree of freedom and step yourself.
4. **Cross-check in one line with `engstat`** and inspect clear, annotated 180-DPI figures.
5. **Practice with self-check cards and 3 graded exercises**, each backed by a complete worked-solution notebook.

> **Looking for Volume II?** When measurements become autocorrelated, multivariate, interval-censored, accelerated, extreme-valued, or Bayesian and sequential, continue directly to **Volume II — [`engstat-advanced`](https://github.com/ktwyw/engstat-advanced) ([Read Online](https://ktwyw.github.io/engstat-advanced/))**.

---

## Read Online or Run in 60 Seconds

- **Read in your browser (zero install):** [**https://ktwyw.github.io/engstat/**](https://ktwyw.github.io/engstat/) — all 19 chapters, 19 worked solutions, glossary, and figures are pre-rendered online.
- **Run in Google Colab (zero install):** Open any notebook in [`notebooks/`](notebooks/) or [`solutions/`](solutions/) and click **Open in Colab** at the top.
- **Run locally on your machine:**

```bash
git clone https://github.com/ktwyw/engstat.git
cd engstat
pip install -e ".[notebooks]"
jupyter lab notebooks/00_python_numpy_pandas.ipynb
```

---

## Which Chapter Answers My Question?

| Everyday Engineering Question | Go To |
| :--- | :--- |
| *"How do I load lab data in Python, group repeats, and avoid the `n` vs. `n - 1` standard-deviation trap?"* | [**Ch. 00**](notebooks/00_python_numpy_pandas.ipynb) |
| *"One reading in my logbook looks suspicious — how do I summarize the data safely and check for an outlier?"* | [**Ch. 01**](notebooks/01_describing_data.ipynb) |
| *"When should I use a normal, lognormal, or Weibull curve — and why do averages look normal even when parts don't?"* | [**Ch. 02**](notebooks/02_distributions.ipynb) |
| *"What is the difference between a confidence interval, a prediction interval, and a 99 %/95 % tolerance bound?"* | [**Ch. 03**](notebooks/03_confidence_and_tolerance_intervals.ipynb) · [**Ch. 04**](notebooks/04_bootstrap.ipynb) (bootstrap) |
| *"Did changing the process actually improve the result, how many runs do I need, or do two instruments agree?"* | [**Ch. 05**](notebooks/05_hypothesis_tests.ipynb) · [**Ch. 06**](notebooks/06_power_and_equivalence.ipynb) (sample size & equivalence) |
| *"I fit a straight line or calibration curve — how sure am I about an unknown sample's concentration and detection limit?"* | [**Ch. 07**](notebooks/07_linear_regression.ipynb) · [**Ch. 08**](notebooks/08_calibration_and_nonlinear.ipynb) |
| *"I have 4 to 7 process knobs (temperature, pressure, time...) — how do I find which ones matter without hundreds of runs?"* | [**Ch. 09**](notebooks/09_anova.ipynb) (3+ groups) · [**Ch. 10**](notebooks/10_design_of_experiments.ipynb) (DOE) |
| *"Is my production machine drifting over time, and do the finished parts fit customer drawing tolerances?"* | [**Ch. 11**](notebooks/11_spc_and_capability.ipynb) · [**Ch. 17**](notebooks/17_non_normal_capability.ipynb) (skewed specs) |
| *"How much of my measured scatter comes from the parts versus my caliper or pass/fail visual inspectors?"* | [**Ch. 12**](notebooks/12_measurement_systems.ipynb) (Gauge R&R) · [**Ch. 18**](notebooks/18_attribute_agreement.ipynb) |
| *"Twelve bearings ran for 3 500 hours and four haven't failed yet — how do I estimate lifetime without throwing survivors away?"* | [**Ch. 13**](notebooks/13_reliability.ipynb) |
| *"Mass, diameter, and height each have a small measurement error — how do they combine into cylinder density uncertainty?"* | [**Ch. 14**](notebooks/14_measurement_uncertainty.ipynb) |
| *"How do I clean a messy supplier spreadsheet (mixed `ksi`/`MPa` units, duplicates, typos) or size incoming lot sampling?"* | [**Ch. 15**](notebooks/15_messy_data_to_decision.ipynb) · [**Ch. 16**](notebooks/16_acceptance_sampling.ipynb) |

---

## Quick Start in Python

`engstat` requires only **NumPy** and **SciPy** (`Matplotlib` loads automatically only when you plot):

```python
import numpy as np
from engstat import datasets, describe, hypothesis, regression, spc

# 1. Summarize 8 weld coupons when one reading (12.4 MPa) looks suspicious (Chapter 01)
coupons = [10.1, 9.8, 10.3, 10.0, 9.9, 10.2, 10.1, 12.4]
s = describe.summary(coupons)
g = hypothesis.grubbs(coupons)
print(f"Mean = {s.mean:.2f} (SD = {s.std:.2f}) vs Median = {s.median:.2f} (MAD = {s.mad:.2f}) MPa | Grubbs p = {g.p_value:.4f}")
# -> Mean = 10.35 (SD = 0.84) vs Median = 10.10 (MAD = 0.22) MPa | Grubbs p = 0.0001

# 2. Bound the true average (95% CI) vs. bound 99% of all future steel bars (Chapter 03)
bars = [412, 418, 409, 415, 421, 414, 417, 411, 416, 419.0]
ci_lo, ci_hi = describe.mean_ci(bars, conf=0.95)
ti_lo, ti_hi = describe.tolerance_interval(bars, coverage=0.99, conf=0.95)
print(f"95% CI for mean: [{ci_lo:.1f}, {ci_hi:.1f}] MPa | 99%/95% tolerance bounds: [{ti_lo:.1f}, {ti_hi:.1f}] MPa")
# -> 95% CI for mean: [412.5, 417.9] MPa | 99%/95% tolerance bounds: [398.5, 431.9] MPa

# 3. Did a modified catalyst really raise reactor yield (%)? (Chapter 05)
t_res = hypothesis.t_test_2samp([83.4, 84.1, 82.9, 83.7, 83.9], [81.2, 82.0, 80.7, 81.5, 81.8])
print(f"Yield gain: t = {t_res.statistic:.2f}, p = {t_res.p_value:.4f} (95% CI [+{t_res.ci[0]:.2f}, +{t_res.ci[1]:.2f}] %)")
# -> Yield gain: t = 6.95, p = 0.0001 (95% CI [+1.44, +2.88] %)

# 4. Calibrate an ozone sensor and estimate an unknown sample from 3 repeat readings (Chapter 08)
norris = datasets.read_nist("Norris.dat")
cal = regression.Calibration(norris["x"], norris["y"])
x0, lo, hi = cal.concentration([200.1, 199.8, 200.4])
print(f"Unknown ozone = {x0:.2f} (95% CI [{lo:.2f}, {hi:.2f}]) ppm | Detection limit LOD = {cal.lod():.2f} ppm")
# -> Unknown ozone = 199.94 (95% CI [198.84, 201.03]) ppm | Detection limit LOD = 2.91 ppm

# 5. Check whether turned shafts meet 12.00 +/- 0.05 mm drawing tolerances (Chapter 11)
diameters = np.random.default_rng(42).normal(12.006, 0.011, 80)
cap = spc.capability(diameters, lsl=11.95, usl=12.05)
print(f"Cpk = {cap.cpk:.2f} (95% CI [{cap.cpk_ci[0]:.2f}, {cap.cpk_ci[1]:.2f}]) | Expected out-of-spec = {cap.ppm_expected:.1f} ppm")
# -> Cpk = 1.76 (95% CI [1.40, 2.11]) | Expected out-of-spec = 0.1 ppm
```

---

## Visual Tour of Key Ideas

<p align="center">
  <a href="https://ktwyw.github.io/engstat/notebooks/spc-and-capability"><img src="docs/images/ewma.gif" width="680" alt="Animation: EWMA control chart catching a gentle +0.8 sigma drift after sample 40"></a>
</p>
<p align="center"><sub><b>Catching gentle machine drift early (Ch. 11):</b> Individual readings bounce too much for a single-point 3&sigma; limit to spot a +0.8&sigma; shift quickly, whereas an exponentially weighted moving average (EWMA) blends recent readings to ring the alarm within ~15 parts.</sub></p>

| | |
|:-:|:-:|
| [<img src="docs/images/regression_bands.png" width="415" alt="Calibration curve showing narrow confidence band for the mean curve versus wider prediction band for a single reading">](https://ktwyw.github.io/engstat/notebooks/linear-regression)<br><sub><b>Ch. 07–08 · Mean Curve vs. Next Reading:</b> The inner band bounds the average curve; the wider outer band bounds where one new reading can fall.</sub> | [<img src="docs/images/doe_effects.png" width="415" alt="Half-normal plot and Pareto chart separating 5 active factorial effects from 10 background-noise terms">](https://ktwyw.github.io/engstat/notebooks/design-of-experiments)<br><sub><b>Ch. 10 · Testing 4 Factors in 16 Runs:</b> Inactive knobs line up along the noise line; active factors and interactions stand clearly off the line.</sub> |
| [<img src="docs/images/capability.png" width="415" alt="Histogram of machined bore diameters inside LSL and USL specification limits">](https://ktwyw.github.io/engstat/notebooks/spc-and-capability)<br><sub><b>Ch. 11 · Do Parts Fit the Drawing?:</b> Process capability compares the 6&sigma; spread and centering of parts against customer limits [LSL, USL].</sub> | [<img src="docs/images/weibull.png" width="415" alt="Weibull probability plot for bearing lifetimes when some bearings are still running">](https://ktwyw.github.io/engstat/notebooks/reliability)<br><sub><b>Ch. 13 · Lifetimes with Unfailed Survivors:</b> Weibull fit properly crediting bearings still running when the test stopped.</sub> |

---

<a id="chapters-and-worked-solutions"></a>

## Chapters and Worked Solutions (`00`–`18`)

> [!TIP]
> **Suggested 10-Chapter First-Course Path:** If you are new to engineering statistics, start with **`00` → `01` → `02` → `03` → `05` → `07` → `09` → `10` → `11` → `14`**. Those ten chapters cover 90 % of everyday lab and plant questions; the remaining nine chapters are self-contained modules you can pick up whenever a project calls for them.

| Ch | Chapter Notebook | Worked Solutions | What You Learn to Solve |
|:---:|---|:-:|---|
| **Part&nbsp;I** | **Summarizing Data, Distributions & Intervals** | | |
| `00` | [Python, NumPy, and pandas for Engineering Data](notebooks/00_python_numpy_pandas.ipynb) | [S00](solutions/00_solutions.ipynb) | Load lab files (NIST `SiRstv.dat` wafer probes), group repeats, avoid the `n` vs. `n - 1` trap, and see why $\mathrm{SE} = s/\sqrt{n}$ |
| `01` | [Summarizing Data, Outliers, and Bell-Curve Checks](notebooks/01_describing_data.ipynb) | [S01](solutions/01_solutions.ipynb) | Why one logbook typo wrecks mean & SD while median & MAD stay steady; Grubbs' outlier check and Q-Q normality plots |
| `02` | [Common Distributions and Why Averages Become Normal](notebooks/02_distributions.ipynb) | [S02](solutions/02_solutions.ipynb) | Normal vs. lognormal vs. Weibull physical mechanisms, probability plots, AIC curve ranking, and the Central Limit Theorem |
| `03` | [Confidence, Prediction, and Tolerance Intervals](notebooks/03_confidence_and_tolerance_intervals.ipynb) | [S03](solutions/03_solutions.ipynb) | Tell apart intervals for the *average* (CI), the *next single part* (PI), and *99 % of all future parts* (tolerance bounds) |
| `04` | [Bootstrap Intervals When Formulas Fall Short](notebooks/04_bootstrap.ipynb) | [S04](solutions/04_solutions.ipynb) | Resample your data in a simple Python loop to get honest uncertainty bounds on medians, ratios, and skewed powder percentiles |
| **Part&nbsp;II** | **Comparing Groups, Fitting Lines & Calibrating Sensors** | | |
| `05` | [Comparing Groups with Hypothesis Tests](notebooks/05_hypothesis_tests.ipynb) | [S05](solutions/05_solutions.ipynb) | Two-sample and paired $t$ tests, rank tests for skewed data, what a $p$ value really means, and multiple-comparison false alarms |
| `06` | [Sample Size, Power, and Proving Equivalence](notebooks/06_power_and_equivalence.ipynb) | [S06](solutions/06_solutions.ipynb) | How many runs to collect *before* testing, why $p > 0.05$ never proves equality, TOST equivalence, and two-instrument comparison |
| `07` | [Fitting Lines and Checking Regression Diagnostics](notebooks/07_linear_regression.ipynb) | [S07](solutions/07_solutions.ipynb) | Fit lines and curves safely, spot high-influence data points and correlated predictors, and separate confidence vs. prediction bands |
| `08` | [Sensor Calibration and Nonlinear Curve Fitting](notebooks/08_calibration_and_nonlinear.ipynb) | [S08](solutions/08_solutions.ipynb) | Estimate unknown sample concentration + 95 % bounds from sensor signals, find detection limits (LOD/LOQ), and fit Arrhenius kinetics |
| **Part&nbsp;III** | **Comparing Many Groups & Designing Experiments** | | |
| `09` | [Comparing Three or More Groups (ANOVA)](notebooks/09_anova.ipynb) | [S09](solutions/09_solutions.ipynb) | Compare 3+ catalysts, machines, or operators at once without inflating false alarms; Tukey–Kramer all-pairs intervals |
| `10` | [Designing Experiments: Factorials and Response Surfaces](notebooks/10_design_of_experiments.ipynb) | [S10](solutions/10_solutions.ipynb) | Why changing one knob at a time misses diagonal optima; $2^k$ corner designs, fractional screening of 7 knobs in 8 runs, and response surfaces |
| **Part&nbsp;IV** | **Process Control, Gauge R&R, Reliability & Uncertainty** | | |
| `11` | [Control Charts and Process Capability](notebooks/11_spc_and_capability.ipynb) | [S11](solutions/11_solutions.ipynb) | Separate *"is my machine drifting?"* — $\bar{X}\text{–}R$, EWMA, CUSUM charts — from *"do parts fit specs?"* via $C_p$ and $C_{pk}$ with 95 % bounds |
| `12` | [Gauge R&R: Separating Part Scatter from Instrument Noise](notebooks/12_measurement_systems.ipynb) | [S12](solutions/12_solutions.ipynb) | Design a parts $\times$ operators $\times$ repeats study to find whether measurement scatter comes from the parts, the gauge, or the operator |
| `13` | [Reliability and Lifetimes with Unfailed Survivors](notebooks/13_reliability.ipynb) | [S13](solutions/13_solutions.ipynb) | Fit Weibull life curves (with $B_{10}$ life) and Kaplan–Meier survival curves when several test units are still running at test end |
| `14` | [Propagating Measurement Uncertainty Through Formulas](notebooks/14_measurement_uncertainty.ipynb) | [S14](solutions/14_solutions.ipynb) | Combine input measurement errors through physical equations (GUM sensitivity budgets and Monte Carlo checks for curved formulas) |
| `15` | [Putting It Together: From Messy Lab Sheet to Decision](notebooks/15_messy_data_to_decision.ipynb) | [S15](solutions/15_solutions.ipynb) | Clean an untidy supplier CSV (`ksi` vs. `MPa`, duplicates, decimal typo) with an auditable log to accept or reject steel lots |
| **Part&nbsp;V** | **Lot Sampling, Skewed Capability & Pass/Fail Inspection** | | |
| `16` | [Lot Acceptance Sampling Plans](notebooks/16_acceptance_sampling.ipynb) | [S16](solutions/16_solutions.ipynb) | Choose sample size $n$ and acceptance cutoff $c$ for incoming shipments, balancing supplier and buyer risk |
| `17` | [Process Capability When Data Are Skewed](notebooks/17_non_normal_capability.ipynb) | [S17](solutions/17_solutions.ipynb) | Assess capability on naturally skewed measurements like surface roughness $R_a$ using quantile and Box–Cox methods |
| `18` | [Pass/Fail Inspector Agreement](notebooks/18_attribute_agreement.ipynb) | [S18](solutions/18_solutions.ipynb) | Measure repeatability and chance-corrected agreement — Cohen's and Fleiss' $\kappa$ — across visual Go/No-Go inspectors |

---

## What Is Inside `engstat` — and How It Is Verified

Although the chapters introduce every method from plain intuition and 10-line NumPy code, the `engstat` library under [`src/engstat/`](src/engstat/) handles edge cases, numerical conditioning, and exact distributions cleanly so you can also use it directly in lab and coursework projects:

- **14 focused modules:** `describe` (summaries, intervals, bootstrap), `distributions` (curve fitting & probability plots), `hypothesis` (Student $t$, rank, normality, outlier, power, equivalence), `regression` (linear, polynomial, calibration, nonlinear, Deming), `anova` (one- and two-way + Tukey–Kramer), `doe` (factorials, fractions, response surfaces), `spc` (Shewhart, EWMA, CUSUM, capability), `msa` (Gauge R&R & inspector kappa), `sampling` (lot sampling plans), `reliability` (censored Weibull, Kaplan–Meier, MTBF), `uncertainty` (GUM & Monte Carlo budgets), `datasets` (real NIST data + course datasets), and lazy-loaded `plotting` / `viz`.
- **207 automated reference checks ([`docs/VALIDATION.md`](docs/VALIDATION.md)):** Every push runs `python docs/validate.py --check`, verifying `engstat` against certified **NIST Statistical Reference Datasets** (`Longley`, `Norris`, `Misra1a`, `Chwirut2`, `SiRstv`, `AtmWtAg`), published quality/reliability tables, and `statsmodels`. Full mathematical details live in [`docs/THEORY.md`](docs/THEORY.md), symbol definitions and a plain-English glossary in [`docs/notation.md`](docs/notation.md), and 74 primary sources in [`docs/references.md`](docs/references.md).

```text
engstat/
├── notebooks/        # 19 executed chapter notebooks (.ipynb)
├── solutions/        # 19 executed worked-solution notebooks (.ipynb, 57 solved exercises)
├── src/engstat/      # Lightweight NumPy/SciPy statistical package + bundled NIST datasets
├── docs/             # Study guide, plain-English glossary, theory appendix, 207-check report, references
├── showcase/         # Gallery/animation script (make_gallery.py) + interactive Streamlit calculator (app.py)
├── tests/            # Automated unit, edge-case, plotting, and notebook verification tests
└── myst.yml          # Online textbook configuration (https://ktwyw.github.io/engstat/)
```

### Installation Options

Requires Python 3.10 or newer:

```bash
pip install -e .                 # minimal NumPy + SciPy library only
pip install -e ".[viz]"          # plus Matplotlib plotting helpers
pip install -e ".[notebooks]"    # plus pandas, Pillow, and JupyterLab for all 38 notebooks
pip install -e ".[apps]"         # plus interactive Streamlit calculator (streamlit run showcase/app.py)
pip install -e ".[dev,book]"     # plus pytest, ruff, statsmodels, and Jupyter Book 2
```

---

## Companion Open Textbooks

- **Volume II — [`engstat-advanced`](https://github.com/ktwyw/engstat-advanced) ([Live Book](https://ktwyw.github.io/engstat-advanced/))** — *Advanced Engineering Statistics in Python*: Autocorrelated & Multivariate Process Monitoring (PCA $T^2 + Q$, Functional Profiles), Accelerated Life Testing & Degradation RUL, Extreme Values (GEV/GPD), FORM/SORM Structural Reliability, FDR & Conformal Prediction, MCMC Calibration, Hierarchical Multi-Lot Pooling, and Sequential Testing (Wald SPRT).
- [`numerical-methods-101`](https://github.com/ktwyw/numerical-methods-101), [`engmath`](https://github.com/ktwyw/engmath), and [`engnumeric`](https://github.com/ktwyw/engnumeric) — Elementary, Applied, and From-Scratch Numerical Methods in Python.
- [`engdoe`](https://github.com/ktwyw/engdoe), [`engregress`](https://github.com/ktwyw/engregress), and [`error-analysis`](https://github.com/ktwyw/error-analysis) — Dedicated follow-on courses in Design of Experiments, Regression Modeling, and Multi-Disciplinary Error Analysis.
- [`engstoch`](https://github.com/ktwyw/engstoch) and [`engbayesopt`](https://github.com/ktwyw/engbayesopt) — Stochastic Simulation and Bayesian Optimization in Python.
- [`rheology-constitutive-laws`](https://github.com/ktwyw/rheology-constitutive-laws), [`rheometry-by-computing`](https://github.com/ktwyw/rheometry-by-computing), [`rheology-complex-fluids`](https://github.com/ktwyw/rheology-complex-fluids), [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Computational Rheology Open-Book Series.

---

## Author, Citation, and License

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

If you use this book or `engstat` in teaching or research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{Wang2026engstat,
  author  = {Wang, Yanwei},
  title   = {Engineering Statistics in Python --- Learning by Computing},
  version = {1.2.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/engstat}
}
```

- **Code** (`src/engstat/`, `tests/`, `tools/`, `showcase/`, notebook/solution builders): [MIT License](LICENSE).
- **Text, figures, animations, notebook outputs, and synthetic teaching CSVs**: [CC BY 4.0](DATA_LICENSE.md); bundled archival NIST datasets are public domain (see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
