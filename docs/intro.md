# Engineering Statistics in Python

## Scope and Companion Open Textbooks

Engineering decisions convert finite, noisy, and occasionally censored laboratory or plant measurements into quantitative specifications: certifying a material A-basis strength allowable, qualifying a replacement analytical instrument, detecting a $0.8\sigma$ process drift before out-of-tolerance scrap accumulates, separating gauge variation from part-to-part variation, sizing a right-censored bearing life test, or constructing a metrological GUM uncertainty budget. This open textbook develops those methods across **19 executed chapters and 19 executed worked-solution tutorials** (`57` graded exercises), paired with **`engstat`**, a lightweight NumPy/SciPy library benchmarked against certified **NIST Statistical Reference Datasets (StRD)**, published tabular constants, exact integral equations, and `statsmodels`.

![Stratified verification pass counts across statistical domains alongside NIST StRD Chwirut2 ultrasonic calibration](images/checks_overview.png)

> [!TIP]
> **Related books in the applied statistics, optimization, and numerical computing series:**
> - **`engstat` (this book)** — Integrated engineering statistics workflow: exact tolerance intervals, BCa bootstrap, TOST equivalence and Deming method comparison, SVD-equilibrated regression and inverse calibration (LOD/LOQ/Fieller), ANOVA and factorial/RSM screening, Shewhart/EWMA/CUSUM charts and capability, crossed Gauge R&R and attribute agreement, acceptance sampling, right-censored Weibull/Kaplan–Meier reliability, and GUM/JCGM 101 uncertainty budgets.
> - [**`engdoe`**](https://github.com/ktwyw/engdoe) — Pure-NumPy deep dive into Design of Experiments (20 chapters: minimum-aberration fractions, Definitive Screening Designs, Hoerl–Draper spectral ridge analysis, D-, A-, I-, and G-optimal exchange, Scheffé mixtures, split-plots, and space-filling computer experiments).
> - [**`engregress`**](https://github.com/ktwyw/engregress) and [**`error-analysis`**](https://github.com/ktwyw/error-analysis) — Specialized monographs on generalized, mixed, partial-least-squares, and Bayesian regression, and multi-disciplinary error propagation.
> - [**`engstoch`**](https://github.com/ktwyw/engstoch) and [**`engbayesopt`**](https://github.com/ktwyw/engbayesopt) — Stochastic processes, rare-event Monte Carlo simulation, and Gaussian-process Bayesian optimization.
> - [**`numerical-methods-101`**](https://github.com/ktwyw/numerical-methods-101), [**`engmath`**](https://github.com/ktwyw/engmath), and [**`engnumeric`**](https://github.com/ktwyw/engnumeric) — Elementary, applied, and pure-NumPy numerical analysis and PDE/FEM computing.

---

## Engineering Question to Chapter Decision Map

```mermaid
flowchart TD
    A["Engineering Statistical Problem"] --> B{"Primary Decision Type?"}
    B -->|"Characterize a sample or set design bounds"| C{"Distributional Form?"}
    C -->|"Clean or outlier-prone batch"| D["Ch 00-02: Robust MAD/IQR, Grubbs, AIC Fit & CLT"]
    C -->|"Normal mean, future draw, or A/B-basis allowable"| E["Ch 03 & Ch 15: CI, PI, Exact Odeh-Owen TI & Messy Certificates"]
    C -->|"Skewed percentile without parametric formula"| F["Ch 04: Nonparametric & BCa Bootstrap"]
    B -->|"Compare groups, instruments, or process settings"| G{"Study Design?"}
    G -->|"Two groups or before/after test"| H["Ch 05-06: Welch t, Nonparametric, Power, TOST & Deming"]
    G -->|"3+ groups or factorial/response-surface runs"| I["Ch 09-10: One/Two-Way ANOVA, Tukey-Kramer, Lenth & RSM"]
    B -->|"Fit a physical curve or analytical calibration"| J["Ch 07-08: SVD WLS, Cook/VIF, Inverse Calibration (LOD/LOQ) & Nonlinear Fit"]
    B -->|"Monitor production, qualify gauges, or inspect lots"| K{"Quality Task?"}
    K -->|"On-line stability & specification capability"| L["Ch 11 & Ch 17: Shewhart, EWMA/CUSUM ARL & Normal/Box-Cox Capability"]
    K -->|"Gauge precision or visual pass/fail inspectors"| M["Ch 12 & Ch 18: Crossed Gauge R&R (ndc) & Attribute Kappa"]
    K -->|"Incoming lot acceptance by attributes or variables"| N["Ch 16: Binomial/Hypergeometric & Noncentral-t Sampling Plans"]
    B -->|"Quantify lifetime with suspensions or metrological U"| O["Ch 13-14: Right-Censored Weibull/KM/MTBF & GUM/JCGM 101 Uncertainty"]
```

---

## Statistical Concepts in Motion

![EWMA control chart detecting a +0.8 sigma mean shift after sample 40](images/ewma.gif)

![Repeated 95 percent Student-t confidence intervals demonstrating long-run frequentist coverage](images/ci_coverage.gif)

![Central limit theorem convergence of sample means drawn from an exponential parent population](images/clt.gif)

![Weibull probability density and hazard rate across infant-mortality, random, and wear-out shape regimes](images/weibull_shapes.gif)

---

## Four Guided Study Pathways

| Pathway | Target Engineering Role | Recommended Chapter Sequence |
| :--- | :--- | :--- |
| **Core Undergraduate / Graduate Engineering Statistics** | Foundations from exploratory analysis, intervals, and tests through regression, ANOVA, DOE, SPC, reliability, and GUM budgets | `00` → `01` → `02` → `03` → `05` → `06` → `07` → `09` → `10` → `11` → `13` → `14` |
| **Manufacturing Quality, SPC, Metrology & Six Sigma** | Control charts, EWMA/CUSUM ARLs, normal and skewed capability, Gauge R&R, attribute agreement, lot sampling, and supplier QA/QC | `01` → `03` → `11` → `12` → `15` → `16` → `17` → `18` |
| **Analytical Chemistry, Sensor Calibration & Metrology** | Instrument equivalence (TOST and Deming), weighted inverse calibration (LOD/LOQ and Fieller), nonlinear kinetics, and GUM/Monte Carlo budgets | `01` → `03` → `05` → `06` → `07` → `08` → `12` → `14` |
| **Materials Testing, Allowables & Reliability Engineering** | Weibull/lognormal selection, exact normal A/B-basis tolerance bounds, BCa percentiles, censored Weibull MLE, Kaplan–Meier, and zero-failure MTBF | `01` → `02` → `03` → `04` → `13` → `14` → `15` |

---

## Data Provenance: Archival NIST Benchmarks vs. Synthetic Teaching Logs

> [!NOTE]
> Every dataset shipped in `src/engstat/data/` and `engstat.datasets` carries explicit provenance metadata (`datasets.info(name)` and `DATA_LICENSE.md`):
> - **Archival public-domain NIST StRD measurements (`5` files):** `longley.csv` (with $N = 16$ collinear observations), `SiRstv.dat` (with $N = 25$ five-probe silicon resistivity readings), `AtmWtAg.dat` (with $N = 48$ two-spectrometer silver measurements), `Norris.dat` (with $N = 36$ ozone-monitor calibration pairs), and `Chwirut2.dat` (with $N = 54$ ultrasonic nonlinear calibration pairs).
> - **Published DOE benchmark (`1` in-memory table):** `filtration` (with $N = 16$ unreplicated $2^4$ filtration-rate runs from Montgomery, *Design and Analysis of Experiments*, Example 6.2).
> - **Deterministic synthetic QA/QC teaching log (`1` file):** `tensile_tests_messy.csv` (92 rows with mixed `MPa`/`ksi` units, inconsistent supplier strings, a decimal-point typo, duplicate rows, and missing readings, generated reproducibly by `tools/make_course_data.py` with `seed=15` and tagged `# [SYNTHETIC TEACHING DATASET]`).

---

## Quick Start

All 38 notebooks are stored fully executed at 180 DPI so they can be read directly online or on GitHub. To run or modify them locally:

```bash
git clone https://github.com/ktwyw/engstat.git
cd engstat
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

Every chapter and worked-solution notebook also runs standalone in **Google Colab** via the badge at its top; the setup cell detects missing local checkouts via `importlib.util.find_spec("engstat")` and installs `engstat` automatically.
