# Engineering Statistics in Python

## Why Engineers Use Statistics

Every laboratory experiment and shop-floor inspection produces numbers that vary. Pull ten steel bars from the same production heat and no two break at the exact same load. Measure the same silicon wafer five times with a four-point probe and the fifth digit shifts from reading to reading. Engineering statistics is the practical craft of turning a small, noisy set of measurements into a clear, defensible answer to questions like these:

- **One reading looks strange:** Seven weld coupons break near $10.0$ MPa, while the eighth records $12.4$ MPa. Is that eighth number normal random scatter, or should you inspect the test fixture and logbook? *(Chapter 01)*
- **How wide a safety margin do we need:** From ten tensile tests, where does the true *average* strength lie, where will the *next single bar* land, and what lower bound safely covers *99 % of all future bars* with 95 % confidence? *(Chapter 03)*
- **Did a change actually improve the process:** A modified catalyst yields $83.6$ % across five runs versus $81.4$ % before. Could day-to-day noise explain a $2.2$ % gap, and how many runs should you plan before starting the test? *(Chapters 05–06)*
- **How accurate is a calibrated sensor:** After fitting a straight line to calibration standards, you measure an unknown gas sample three times. What is the concentration, what are its 95 % uncertainty bounds, and what is the smallest concentration the sensor can reliably detect? *(Chapters 07–08)*
- **Which process knobs matter:** When temperature, pressure, concentration, and stirring speed all affect filtration rate, why does changing one knob at a time miss the best operating point — and how do 16 corner runs test all four factors at once? *(Chapters 09–10)*
- **Is the machine drifting, or is the gauge noisy:** How do you catch a gentle drift on a filling line before scrap piles up, tell real part-to-part variation apart from caliper noise, estimate bearing life when several test bearings have not failed yet, and combine mass, diameter, and height uncertainties into density? *(Chapters 11–18)*

This open textbook (**Volume I** of the two-volume *Engineering Statistics in Python* series) teaches each topic step by step across **19 executed chapters** and **19 worked-solution notebooks** (`57` exercises). Every chapter starts with a concrete engineering question, explains the physical and statistical idea in plain words before introducing equations, shows a short 10-line calculation in plain NumPy so there are no black boxes, and then compares it with a one-line call to **`engstat`**. When your project moves beyond independent univariate samples into autocorrelated or multivariate sensor streams, accelerated life testing, extreme-value return levels, or Bayesian and sequential qualification, continue directly to **Volume II — [`engstat-advanced`](https://ktwyw.github.io/engstat-advanced/)** ([GitHub](https://github.com/ktwyw/engstat-advanced)).

---

## Three Core Ideas to Keep in Mind

### 1. Part-to-Part Scatter $s$ vs. Uncertainty of an Average $s / \sqrt{n}$

Taking more measurements does **not** make individual manufactured parts more uniform: the sample standard deviation $s$ estimates the natural spread $\sigma$ of single readings and settles around $\sigma$ as $n$ grows. What shrinks as you collect $n$ readings is the random bounce of the *average* $\bar{x}$, whose standard error is $\mathrm{SE}(\bar{x}) = s / \sqrt{n}$. To cut the uncertainty of an average in half, you need four times as many independent measurements.

![Central limit theorem convergence of sample means drawn from an exponential parent population](images/clt.gif)

### 2. Three Intervals That Answer Three Different Questions

One of the most common mistakes in engineering reports is using a confidence interval for the mean when the specification actually concerns individual parts:

| Interval | Plain-English Question Answered | What Happens as Sample Size $n \to \infty$? |
| :--- | :--- | :--- |
| **Confidence Interval (CI)** | Where is the true **population average** $\mu$? | Shrinks to zero width around $\mu$ |
| **Prediction Interval (PI)** | Where will **one new measurement** land? | Settles to the natural single-part spread (with $\mu \pm 1.96\sigma$ for 95 %) |
| **Tolerance Interval (TI)** | What bounds cover **at least 99 % of all future parts** with 95 % confidence? | Settles to the population tail bounds (with $\mu \pm 2.576\sigma$ for 99 %) |

![Repeated 95 percent Student-t confidence intervals demonstrating long-run frequentist coverage](images/ci_coverage.gif)

### 3. Statistical Significance $p$ Values vs. Practical Engineering Importance

A $p$ value answers one narrow question: *if there were truly zero difference between two groups, how often would random sampling noise alone produce a gap at least as large as the one we observed?* With huge sample sizes or ultra-precise instruments, a tiny difference that makes zero practical difference on the shop floor can produce $p < 0.001$. Conversely, with only $n = 4$ noisy runs, getting $p = 0.25$ does **not** prove two instruments agree — it often just means the sample was too small to tell. Always pair $p$ values with a confidence interval in physical units or an explicit equivalence tolerance (Chapter 06).

---

## Which Chapter Answers My Question?

```mermaid
flowchart TD
    A["What engineering question do you have?"] --> B{"Type of task"}
    B -->|"Summarize one batch of numbers"| C{"What is the data like?"}
    C -->|"Check spread, outliers, or bell-curve shape"| D["Ch 00-02: NumPy/pandas, Median/MAD, Outliers & Distributions"]
    C -->|"Bound the mean, next reading, or 99% of parts"| E["Ch 03 & Ch 15: Confidence, Prediction & Tolerance Bounds"]
    C -->|"Skewed data or percentiles without a formula"| F["Ch 04: Bootstrap Resampling Intervals"]
    B -->|"Compare groups or plan an experiment"| G{"How many factors or groups?"}
    G -->|"Two groups, sample size, or instrument agreement"| H["Ch 05-06: Two-Sample Tests, Power & Equivalence (TOST)"]
    G -->|"Three or more groups, or multi-knob experiments"| I["Ch 09-10: ANOVA, Factorial Screening & Response Surfaces"]
    B -->|"Fit a line/curve or calibrate a sensor"| J["Ch 07-08: Linear Regression, Calibration (LOD/LOQ) & Nonlinear Fits"]
    B -->|"Monitor quality, gauges, or incoming lots"| K{"Shop-floor / QA task"}
    K -->|"Track process drift & specification capability"| L["Ch 11 & Ch 17: Control Charts (Shewhart/EWMA/CUSUM) & Capability"]
    K -->|"Check gauge noise or pass/fail inspectors"| M["Ch 12 & Ch 18: Gauge R&R and Inspector Agreement (Kappa)"]
    K -->|"Size incoming lot inspection plans"| N["Ch 16: Attribute & Variables Acceptance Sampling"]
    B -->|"Estimate lifetime or combine measurement errors"| O["Ch 13-14: Weibull Life with Survivors & Uncertainty Propagation"]
```

---

## Visualizing Process Monitoring and Lifetime Shapes

![EWMA control chart detecting a +0.8 sigma mean shift after sample 40](images/ewma.gif)

An individual-measurement $3\sigma$ chart looks at only one point at a time, so a gentle $+0.8\sigma$ drift in fill volume can hide inside the limits for dozens of parts. An Exponentially Weighted Moving Average (EWMA, Chapter 11) blends each new reading with recent history, smoothing out point-to-point chatter so sustained drift stands out clearly.

![Weibull probability density and hazard rate across infant-mortality, random, and wear-out shape regimes](images/weibull_shapes.gif)

In component life testing (Chapter 13), the Weibull shape parameter $\beta$ tells an immediate physical story: $\beta < 1$ reflects early manufacturing defects (*infant mortality*, decreasing failure rate), $\beta = 1$ reflects random external shocks (constant failure rate), and $\beta > 1$ reflects cumulative fatigue, corrosion, or mechanical wear-out (rising failure rate).

---

## Suggested Reading Paths

You do not need to read all 19 chapters straight through. Pick the path that matches your goal:

| Reading Path | Best For | Recommended Sequence |
| :--- | :--- | :--- |
| **First Course in Engineering Statistics (10 Chapters)** | Building solid intuition from scratch: summarizing data, intervals, two-group tests, fitting lines, ANOVA, factorial experiments, control charts, and measurement uncertainty | `00` → `01` → `02` → `03` → `05` → `07` → `09` → `10` → `11` → `14` |
| **Lab Measurements, Sensors & Uncertainty** | Calibrating instruments, comparing two sensors, nonlinear kinetics, gauge repeatability, and propagating measurement errors | `00` → `01` → `03` → `05` → `06` → `07` → `08` → `12` → `14` |
| **Manufacturing Quality, SPC & Inspection** | Control charts, process capability (bell-curve and skewed), Gauge R&R, cleaning supplier certificates, lot sampling, and visual inspection | `01` → `03` → `11` → `12` → `15` → `16` → `17` → `18` |
| **Materials Testing & Component Reliability** | Strength distributions, 99 %/95 % tolerance bounds, bootstrap percentiles, Weibull life tests with unfailed survivors, and uncertainty budgets | `01` → `02` → `03` → `04` → `13` → `14` → `15` |

> [!TIP]
> **Where to go next for deeper dives — Volume II (`engstat-advanced`) & Companion Courses:**
> - **Volume II — [`engstat-advanced`](https://ktwyw.github.io/engstat-advanced/)** ([GitHub](https://github.com/ktwyw/engstat-advanced)) extends Volume I across four advanced pillars (`16` chapters + `16` worked solutions):
>   1. **Pillar I · Autocorrelated & Multivariate Process Monitoring (Vol. II Chs. 01–04):** ARMA innovation charts for continuous reactors, Hotelling $T^2$ / MEWMA / MCUSUM, PCA latent-space $T^2 + Q$ monitoring with sensor fault isolation, and rheological flow-curve profile monitoring *(extending Vol. I Chs. 11 & 17)*.
>   2. **Pillar II · Accelerated Life, Degradation & Repairable Systems (Vol. II Chs. 05–08):** Interval censoring and competing risks, Arrhenius / Eyring / power-law accelerated life testing, Wiener / gamma degradation-path remaining useful life, and Crow–AMSAA repairable fleets *(extending Vol. I Ch. 13)*.
>   3. **Pillar III · Extreme Values, Structural Risk & Modern Screening (Vol. II Chs. 09–12):** Block maxima (GEV) return levels, peaks over threshold (GPD) pitting-corrosion upscaling, FORM / SORM / importance-sampling limit states, and Benjamini–Hochberg FDR plus distribution-free conformal prediction *(extending Vol. I Chs. 02, 04–10, and 14)*.
>   4. **Pillar IV · Bayesian Calibration, Pooling & Sequential Decisions (Vol. II Chs. 13–16):** Zero-failure Weibayes and beta-binomial qualification, MCMC physical kinetics calibration, hierarchical multi-lot partial pooling and model discrepancy, and Wald SPRT / group-sequential interim stopping *(extending Vol. I Chs. 05–10, 13–14, and 16)*.
> - [**`numerical-methods-101`**](https://github.com/ktwyw/numerical-methods-101) and [**`engmath`**](https://github.com/ktwyw/engmath) — Step-by-step numerical methods and applied engineering mathematics in Python.
> - [**`engdoe`**](https://github.com/ktwyw/engdoe) — Full 20-chapter course dedicated to Design of Experiments (fractional designs, optimal designs, mixture experiments, and split-plots).
> - [**`engregress`**](https://github.com/ktwyw/engregress) and [**`error-analysis`**](https://github.com/ktwyw/error-analysis) — Dedicated courses on advanced regression modeling and multi-disciplinary error analysis.

---

## Real Lab Data and Transparent Verification

> [!NOTE]
> **Where the datasets come from (`engstat.datasets`):**
> - **Real archival NIST measurements (`5` public-domain files):** `SiRstv.dat` (25 silicon wafer resistivity readings across $5$ probes), `AtmWtAg.dat` (48 silver atomic-weight determinations on $2$ mass spectrometers), `Norris.dat` (36 ozone-monitor calibration pairs), `Chwirut2.dat` (54 ultrasonic reference-block measurements), and `longley.csv` (16 strongly correlated regression observations).
> - **Published filtration experiment (`1` table):** `filtration` (16-run $2^4$ chemical pilot-plant factorial from Montgomery, *Design and Analysis of Experiments*, Example 6.2).
> - **Synthetic data-cleaning exercise (`1` CSV):** `tensile_tests_messy.csv` (92 rows with mixed `MPa`/`ksi` units, duplicate rows, and a misplaced decimal point, generated reproducibly by `tools/make_course_data.py` and labeled `# [SYNTHETIC TEACHING DATASET]`).

Behind the scenes, every function in `engstat` is checked automatically on every commit against **207 reference benchmarks** from NIST, published statistical tables, and `statsmodels` (summarized in the *Reference Validation Report* appendix).

![Stratified verification pass counts across statistical domains alongside NIST StRD Chwirut2 ultrasonic calibration](images/checks_overview.png)

---

## Running the Notebooks

All 38 notebooks are pre-executed with figures rendered at 180 DPI, so you can read the entire book directly in your browser without installing anything. When you are ready to run or modify the code yourself:

- **In Google Colab (zero installation):** Open any chapter or worked-solution notebook and click the **Open in Colab** badge at the top; the first code cell installs `engstat` automatically.
- **On your computer:**

```bash
git clone https://github.com/ktwyw/engstat.git
cd engstat
pip install -e ".[notebooks]"
jupyter lab notebooks/00_python_numpy_pandas.ipynb
```
