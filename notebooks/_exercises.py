"""Canonical, GFM-safe 3-part exercise prompts for all 19 chapters (57 exercises total)."""

from __future__ import annotations

EXERCISES: dict[str, list[str]] = {
    '00_python_numpy_pandas': [
        '**[Verify]** For each of the five probes in `SiRstv.dat`, use pandas (`median` and `quantile`) to compute the median and interquartile range (IQR) of silicon resistivity. Compare how much the IQR jumps from probe to probe versus the sample standard deviation $s$ when each probe only has $n = 5$ readings.',
        '**[Diagnose]** Write a short function `standard_error(x)` that returns $s / \\sqrt{n}$ using `ddof=1`, and apply it to each probe with `groupby(...).agg(standard_error)`. Then repeat with `ddof=0` (NumPy\'s default) and compute the percentage by which dividing by $n$ understates the standard error at $n = 5$.',
        '**[Extend — Implement It Yourself]** Write `my_summary(x)` in plain NumPy to return a dictionary containing `n`, `mean`, `std`, `se`, `median`, and `iqr`, and check that all six numbers match `describe.summary` on `SiRstv.dat`.',
    ],
    '01_describing_data': [
        '**[Diagnose]** Start with $n = 20$ clean normal measurements and append one typo equal to $10$ times the median (a misplaced decimal point). Compare the percentage jump in the mean and standard deviation $s$ against the median and scaled median absolute deviation (`mad`).',
        "**[Diagnose]** Grubbs' test looks for *one* outlier at a time. Append *two* equally high readings at $+5\\sigma$ above the mean to $n = 20$ normal measurements, run `hypothesis.grubbs`, and explain why the two bad points hide (*mask*) each other.",
        '**[Extend — Implement It Yourself]** Write a 10 % trimmed mean function that sorts the data, drops the lowest $\\lfloor 0.10 n \\rfloor$ and highest $\\lfloor 0.10 n \\rfloor$ values, and averages the rest. Verify that your result matches `scipy.stats.trim_mean`.',
    ],
    '02_distributions': [
        '**[Verify]** Draw many repeated samples of sizes $n \\in \\{2, 5, 30\\}$ from a strongly right-skewed exponential distribution, compute the average of each sample, and check that the skewness of the sample averages shrinks in proportion to $1 / \\sqrt{n}$.',
        '**[Diagnose]** Simulate $n = 20$ lifetimes from a Weibull distribution with shape $\\beta = 2$, fit normal, lognormal, and Weibull curves with `distributions.fit_best`, and check whether AIC can reliably tell Weibull apart from lognormal. Repeat at $n = 200$ to see how sample size sharpens model selection.',
        '**[Extend — Implement It Yourself]** Fit a normal distribution directly from formulas using $\\hat\\mu = \\bar{x}$ and $\\hat\\sigma_{\\mathrm{MLE}}$ with divisor $n$ in the variance, compute $\\mathrm{AIC} = 2k - 2\\ln L$ with $k = 2$ parameters, and verify agreement with `distributions.fit_best`.',
    ],
    '03_confidence_and_tolerance_intervals': [
        '**[Diagnose]** Draw thousands of small samples of size $n = 8$ from a right-skewed exponential distribution, build a nominal 95 % Student $t$ confidence interval for each sample, and measure what fraction actually captures the true mean $\\mu = 1$. Explain why skewness lowers the true capture rate below 95 %.',
        '**[Verify]** Compute and plot the two-sided normal tolerance factor $k_2(n, 0.99, 0.95)$ (covering 99 % of parts with 95 % confidence) for sample sizes $n$ from $5$ to $200$, and confirm that it gradually approaches the large-sample normal cutoff $z_{0.995} = 2.5758$.',
        '**[Extend — Implement It Yourself]** Compute the one-sided 99 %/95 % normal tolerance factor directly from the noncentral $t$ distribution via `scipy.stats.nct.ppf`, $k_1 = t_{0.95}^{\\prime}(n - 1, z_{0.99}\\sqrt{n})/\\sqrt{n}$, and verify agreement with `describe.tolerance_factor(n, 0.99, 0.95, sides=1)`.',
    ],
    '04_bootstrap': [
        '**[Verify]** Use bootstrap resampling to compute 95 % confidence intervals for the median of a skewed lognormal distribution at $n = 15$ and at $n = 60$, and check that quadrupling the sample size cuts the interval width roughly in half.',
        '**[Diagnose]** On a right-skewed lognormal sample, compare three 95 % confidence intervals for the mean: the symmetric Student $t$ interval, the simple percentile bootstrap interval, and the bias-corrected (BCa) bootstrap interval. Note how each handles the long upper tail.',
        '**[Extend — Implement It Yourself]** Write a two-sample bootstrap loop that resamples two independent groups separately to build a 95 % confidence interval for the *ratio* of their population means, $\\mu_1 / \\mu_2$.',
    ],
    '05_hypothesis_tests': [
        '**[Verify]** Run 10 000 simulated two-sample Welch $t$ tests (with $n = 20$ per group) first when the two populations have the same mean for $\\Delta = 0$ and then when they differ by $\\Delta = 0.5\\sigma$. Plot histograms of the $p$ values in both cases and check the false-alarm rate and detection rate at $\\alpha = 0.05$.',
        '**[Diagnose]** The two NIST mass spectrometers in `AtmWtAg.dat` show a statistically detectable difference for $p < 0.01$. Use `hypothesis.tost` to test whether the difference between them is nevertheless smaller than $\\pm 0.5$ parts per million of silver\'s atomic weight — a practical engineering tolerance.',
        "**[Extend — Implement It Yourself]** Write a 10 000-shuffle permutation test (randomly reassigning instrument labels) for the difference in means on `AtmWtAg.dat` and compare your shuffled $p$ value against Welch's $t$ test.",
    ],
    '06_power_and_equivalence': [
        '**[Verify]** Use `hypothesis.sample_size_t` to find how many measurements per group are needed to catch a shift of $\\Delta = 0.5\\sigma$ with 90 % power at $\\alpha = 0.05$, then confirm by Monte Carlo simulation that this sample size delivers 90 % detection.',
        "**[Diagnose]** Each silicon probe in NIST `SiRstv.dat` has only $n = 5$ readings with repeatability $\\hat\\sigma \\approx 0.104$ $\\Omega\\cdot\\mathrm{cm}$. Find the smallest true difference between two probes that an $n = 5$ test could reliably catch with 80 % power at $\\alpha = 0.05$.",
        '**[Extend — Implement It Yourself]** Simulate the detection rate (power curve) of Welch\'s two-sample $t$ test across shifts $\\Delta/\\sigma \\in [0, 1.5]$ using 10 000 trials per grid point, and compare your curve against `hypothesis.power_t`.',
    ],
    '07_linear_regression': [
        "**[Verify]** Fit a straight line to NIST `Norris.dat` ozone calibration data, inspect each point's leverage $h_i$ and Cook's influence score $D_i$, and check how much the fitted slope changes if the single most influential point is removed.",
        '**[Diagnose]** Compute Variance Inflation Factors (`fit.vif()`) on the correlated predictors in NIST `Longley`. Drop the predictor with the highest VIF, refit the model, and observe how dramatically the coefficient standard errors shrink.',
        '**[Extend — Implement It Yourself]** Verify the shortcut formula for leave-one-out prediction error, $e_{(i)} = e_i / (1 - h_i)$, by refitting the straight line $n$ separate times (leaving out one data point each time) and comparing the errors.',
    ],
    '08_calibration_and_nonlinear': [
        "**[Verify]** Using the `Norris.dat` ozone calibration line, estimate the unknown concentration at a sensor signal of $y_0 = 200$ from $1$ reading versus the average of $3$ replicate readings, comparing the standard delta-method 95 % interval against Fieller's exact interval.",
        "**[Diagnose]** In NIST `Chwirut2.dat` ultrasonic measurements, noise grows at larger echo amplitudes. Refit the nonlinear decay curve with proportional weights (`sigma=` proportional to $\\hat y_i$ in `regression.nonlinear`) and compare the weighted residuals and parameter uncertainties against an unweighted fit.",
        '**[Extend — Implement It Yourself]** Compute the analytical limit of detection $\\mathrm{LOD} = 3.3 s / \\lvert b_1\\rvert$ and limit of quantitation $\\mathrm{LOQ} = 10 s / \\lvert b_1\\rvert$ directly from the calibration residual scatter $s$ and slope $b_1$, and check agreement with `Calibration.lod()` and `Calibration.loq()`.',
    ],
    '09_anova': [
        "**[Verify]** Run one-way ANOVA, Tukey–Kramer all-pairs intervals, and Levene's equal-spread check across the five probes in NIST `SiRstv.dat` (5 readings per probe) to decide whether any pair of probes reads systematically higher or lower than another.",
        '**[Diagnose]** On NIST `AtmWtAg.dat` (where silver atomic-weight values agree to five leading digits), compute the between-group sum of squares using the textbook shortcut $\\sum n_i \\bar x_i^2 - N\\bar{x}^2$ in standard floating-point arithmetic, and count how many digits of accuracy are lost compared with NIST\'s certified value $3.638341875 \\times 10^{-9}$.',
        '**[Extend — Implement It Yourself]** Write a 10 000-shuffle permutation $F$ test for one-way ANOVA on `SiRstv.dat` and compare its empirical $p$ value against the standard $F$ table result.',
    ],
    '10_design_of_experiments': [
        "**[Verify]** Identify the active factors and interactions in Montgomery's 16-run $2^4$ `filtration` experiment using Lenth's threshold, build a simplified regression model keeping only those active terms, and find which corner in $[-1, +1]^4$ maximizes filtration rate.",
        '**[Diagnose]** Build an 8-run $2^{4-1}$ fractional factorial with $D = AB$, where main effects are tangled (*aliased*) with two-factor interactions. Add a second 8-run block with all signs flipped (*fold-over*), and check via $\\mathbf{X}^{\\mathsf{T}}\\mathbf{X}$ that all four main effects become cleanly separated from two-factor interactions; contrast this with $D = ABC$.',
        "**[Extend — Implement It Yourself]** Implement Lenth's two-step median noise estimate from scratch — $s_0 = 1.5\\mathrm{median}\\lvert c_j\\rvert$ followed by $\\mathrm{PSE} = 1.5\\mathrm{median}\\{\\lvert c_j\\rvert \\colon \\lvert c_j\\rvert < 2.5 s_0\\}$ — and verify agreement with `doe.effects(...).pse`.",
    ],
    '11_spc_and_capability': [
        '**[Verify]** Calculate how many subgroups it takes on average (Average Run Length) for an $n = 5$ $\\bar{X}$ chart to catch a $1\\sigma$ mean shift (`spc.arl_shewhart`), compare it against EWMA and CUSUM charts on individual parts, and verify by Monte Carlo simulation.',
        '**[Diagnose]** Compare the width of the 95 % confidence interval on $\\hat C_{pk}$ when capability is estimated from $n = 30$ parts versus $n = 100$ parts for a process with true $C_{pk} = 1.33$, showing why small-sample capability checks often misclassify good lines.',
        '**[Extend — Implement It Yourself]** Write a plain Python loop for the EWMA smoothed average $z_i = \\lambda x_i + (1 - \\lambda)z_{i-1}$ together with its step-by-step control limits, and verify exact agreement with `spc.ewma`.',
    ],
    '12_measurement_systems': [
        '**[Verify]** In a $10\\text{ parts} \\times 3\\text{ operators} \\times 2\\text{ repeats}$ Gauge R&R study, add a steady $+0.15$ unit reading offset to Operator 3 and observe how operator reproducibility, percent GRR, and the number of distinct categories (`ndc`) change.',
        '**[Diagnose]** Suppose a gauge consumes 25 % of the tolerance band for $6\\sigma_{\\mathrm{GRR}} = 0.25(\\mathrm{USL} - \\mathrm{LSL})$. Simulate parts spread across $[\\mathrm{LSL}, \\mathrm{USL}]$ and count how often gauge noise falsely rejects a good part or falsely passes an out-of-spec part.',
        '**[Extend — Implement It Yourself]** Compute the two-way ANOVA mean squares $\\mathrm{MS}\\mathstrut_P, \\mathrm{MS}\\mathstrut_O, \\mathrm{MS}\\mathstrut_{PO}, \\mathrm{MS}\\mathstrut_E$ and Gauge R&R variance components in plain NumPy — pooling the interaction when $p > 0.25$ holds — and check exact agreement with `msa.gauge_rr`.',
    ],
    '13_reliability': [
        '**[Verify]** Stop the bearing life test earlier so that more surviving bearings are right-censored, refit the Weibull model, and observe how having fewer observed failures widens the 95 % confidence interval on the $B_{10}$ life (`b_life_ci(10)`).',
        '**[Diagnose]** Fit a constant-failure-rate exponential model (with $\\beta = 1$ fixed) to bearings that actually fail by mechanical wear-out for $\\beta > 3$, and measure how badly the exponential assumption underestimates early $B_{10}$ life.',
        "**[Extend — Implement It Yourself]** On a complete set of failure times, compute Bénard's median plotting ranks $F_i = (i - 0.3)/(n + 0.4)$, fit a straight line of $\\ln t_i$ against $\\ln[-\\ln(1 - F_i)]$, and verify agreement with `reliability.weibull_fit(..., method='rank_regression')`.",
    ],
    '14_measurement_uncertainty': [
        '**[Verify]** For cylinder density $\\rho = 4m / (\\pi d^2 h)$, calculate what percentage of the total uncertainty variance comes from mass $m$, diameter $d$, and height $h$, and compare cutting the dominant uncertainty in half versus cutting a minor uncertainty in half.',
        '**[Diagnose]** Propagate a noisy input $x \\sim N(0.1, 0.1^2)$ through the curved formula $y = x^2$ using both linear slope propagation (`uncertainty.propagate`) and Monte Carlo sampling (`uncertainty.monte_carlo`), explaining why linear propagation misses the skewed upper tail near $x = 0$.',
        '**[Extend — Implement It Yourself]** Write a Monte Carlo uncertainty propagation loop with `M = 200_000` random draws, find the narrowest interval containing 95 % of the sorted output values (with $\\lfloor 0.95 M + 0.5\\rfloor$ points), and verify agreement with `uncertainty.monte_carlo`.',
    ],
    '15_messy_data_to_decision': [
        "**[Diagnose]** Row `TS-008` in the messy tensile dataset has a tenfold decimal-point typo. Compare Supplier A's 99 %/95 % lower strength bound if you drop `TS-008` versus if you divide it by $10$, showing why raw-data edits must always be verified against lab notebooks.",
        "**[Verify]** Check Supplier C's cleaned yield-strength measurements for bell-curve normality (`hypothesis.normality`), and compare the normal-theory 99 %/95 % lower tolerance bound against a distribution-free bound based only on the minimum observed strength.",
        '**[Extend — Implement It Yourself]** Wrap the full data-cleaning workflow into a single reusable function `clean_certificates(raw_df)` returning `(clean_df, audit_log)` and assert that it reproduces all three cleaned supplier counts, means, and standard deviations.',
    ],
    '16_acceptance_sampling': [
        '**[Verify]** For the attribute sampling plan $(n = 132, c = 3)$, compare the exact finite-lot acceptance curve (`sampling.oc_attributes` with `lot_size=200` and `lot_size=5000`) against the large-lot binomial curve to see when sampling without replacement noticeably tightens inspection.',
        '**[Diagnose]** Under rectifying inspection (where rejected lots of $N = 5000$ bolts are 100 % screened) with plan $(n = 132, c = 3)$, calculate how much the lot rejection rate and Average Total Inspection (`plan.ati`) drop when a supplier improves its defect rate from 1.0 % to 0.3 %.',
        '**[Extend — Implement It Yourself]** Compute the Average Outgoing Quality curve $\\mathrm{AOQ}(p) = p P_a(p)(N - n)/N$ across defect rates $p$ for $(n = 132, c = 3, N = 5000)$, find its worst-case peak (AOQL), and check agreement with `SamplingPlan(132, 3, lot_size=5000).aoql()`.',
    ],
    '17_non_normal_capability': [
        '**[Diagnose]** Simulate 300 separate samples of $n = 30$ parts from a right-skewed surface-roughness process, compute the percentile capability index $\\hat P_{pu}$ and estimated defect ppm on each sample, and measure how widely small-sample tail estimates bounce.',
        "**[Diagnose]** Fit both a Weibull curve (`dist='weibull_min'`) and a lognormal curve (`dist='lognorm'`) to the same $n = 150$ surface-roughness readings and compare how sensitive $\\hat P_{pu}$ and predicted defect ppm are to the chosen tail shape.",
        "**[Extend — Implement It Yourself]** Find the Box–Cox power exponent $\\lambda$ that maximizes `scipy.stats.boxcox_llf`, transform both the data and the upper spec limit $\\mathrm{USL}$, compute normal $P_{pu}$ on the transformed scale, and verify exact agreement with `spc.capability_nonnormal(..., method='boxcox')`.",
    ],
    '18_attribute_agreement': [
        '**[Diagnose]** Simulate two inspectors grading 100 parts when 95 % of parts are good and both inspectors pass roughly 95 % of parts independently by chance. Compare their raw percentage agreement (~90 %) against `msa.cohen_kappa` (~0) to see why raw agreement can be misleading when defects are rare.',
        '**[Verify]** Find the smallest number of test parts $n$ an inspector must grade so that an observed 90 % accuracy has a two-sided 95 % Clopper–Pearson confidence interval no wider than $0.20$ (with $\\pm 10$ percentage points).',
        "**[Extend — Implement It Yourself]** Build the $30 \\times 2$ table counting how many of the $6$ inspection trials called each weld *pass* versus *fail*, compute multi-rater Fleiss' $\\kappa$ directly from its formula, and verify agreement with `msa.fleiss_kappa`.",
    ],
}
