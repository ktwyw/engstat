"""Canonical, GFM-safe 3-part exercise prompts for all 19 chapters (57 exercises total)."""

from __future__ import annotations

EXERCISES: dict[str, list[str]] = {
    '00_python_numpy_pandas': [
        '**[Verify]** Compute the median and the interquartile range of silicon resistivity per probe with pandas (`median` and `quantile`). Compare their probe-to-probe spread against the group means and sample standard deviations on these $n = 5$ replicate subgroups.',
        '**[Diagnose]** Write a function `standard_error(x)` returning $s/\\sqrt{n}$ with `ddof=1`, apply it to each probe via `groupby(...).agg(standard_error)`, and quantify the relative downward bias introduced when `ddof=0` is used instead at $n = 5$.',
        '**[Extend — Implement It Yourself]** Implement `my_summary(x)` returning a dictionary with `n`, `mean`, `std`, `se`, `median`, and `iqr`, and verify all six quantities against `describe.summary` on `SiRstv.dat`.',
    ],
    '01_describing_data': [
        '**[Diagnose]** Append a single gross recording error equal to ten times the median to a sample of $n = 20$ normal measurements. Quantify the relative shift in the sample mean and standard deviation versus the sample median and normal-consistent MAD.',
        "**[Diagnose]** Grubbs' test targets a single outlier. Append two equally large outliers at $+5\\sigma$ above the mean to $n = 20$ normal observations, apply `hypothesis.grubbs`, and explain the resulting *masking* mechanism.",
        '**[Extend — Implement It Yourself]** Implement a 10 % trimmed mean (dropping the lowest and highest $\\lfloor 0.10 n \\rfloor$ observations of the sorted sample) and verify exact numerical agreement against `scipy.stats.trim_mean`.',
    ],
    '02_distributions': [
        '**[Verify]** Simulate sample means of sizes $n \\in \\{2, 5, 30\\}$ drawn from an exponential distribution, track the sample skewness of the means across $n$, and verify the $O(n^{-1/2})$ skewness decay predicted by the central limit theorem.',
        '**[Diagnose]** Draw $n = 20$ observations from a Weibull distribution with shape $\\beta = 2$, fit normal, lognormal, and Weibull candidates, and inspect AIC rankings; repeat at $n = 200$ to quantify sample-size identifiability.',
        '**[Extend — Implement It Yourself]** Fit a normal distribution by maximum likelihood using $\\hat\\mu = \\bar{x}$ and $\\hat\\sigma_{\\mathrm{MLE}}$ with divisor $n$, evaluate $\\mathrm{AIC} = 2k - 2\\ln L$ from first principles, and verify agreement with `distributions.fit_best`.',
    ],
    '03_confidence_and_tolerance_intervals': [
        '**[Diagnose]** Simulate empirical coverage of the nominal 95 % Student $t$ confidence interval on samples of size $n = 8$ drawn from a unit exponential population, and diagnose why asymmetric skewness degrades nominal coverage.',
        '**[Verify]** Evaluate and plot the exact two-sided 99 %/95 % normal tolerance factor $k_2(n, 0.99, 0.95)$ across $n \\in [5, 200]$, verifying monotone convergence toward the known-parameter limit $z_{0.995} = 2.5758$.',
        '**[Extend — Implement It Yourself]** Compute the exact one-sided 99 %/95 % normal tolerance factor from the noncentral $t$ quantile $k_1 = t_{0.95}^{\\prime}(n - 1, z_{0.99}\\sqrt{n})/\\sqrt{n}$ via `scipy.stats.nct.ppf` and verify machine-precision agreement with `describe.tolerance_factor(n, 0.99, 0.95, sides=1)`.',
    ],
    '04_bootstrap': [
        '**[Verify]** Compute 95 % bootstrap confidence intervals for the sample median at $n = 15$ and $n = 60$ from the same lognormal distribution and verify approximately $n^{-1/2}$ interval-width scaling.',
        '**[Diagnose]** On a right-skewed lognormal sample, compare the symmetric Student $t$ interval, the percentile bootstrap interval, and the BCa bootstrap interval for the mean, explaining why BCa shifts the upper tail.',
        '**[Extend — Implement It Yourself]** Implement a two-sample nonparametric bootstrap 95 % confidence interval for the ratio of two independent population means $\\mu_1 / \\mu_2$ by resampling each sample independently.',
    ],
    '05_hypothesis_tests': [
        '**[Verify]** Simulate 10 000 two-sample Welch $t$ tests under $H_0$ where $\\Delta = 0$ and under $H_1$ where $\\Delta = 0.5\\sigma$ with $n = 20$ per group, plot the resulting $p$ value histograms, and verify empirical Type-I error and power.',
        '**[Diagnose]** The two NIST silver mass spectrometers (`AtmWtAg.dat`) differ significantly with $p < 0.01$. Test whether they are nevertheless practically equivalent within $\\pm 0.5$ parts per million of the mean atomic weight using `hypothesis.tost`.',
        "**[Extend — Implement It Yourself]** Implement a two-sided label-permutation test (10 000 random shuffles) for the difference in means on NIST `AtmWtAg.dat` and compare its empirical $p$ value against Welch's $t$ test.",
    ],
    '06_power_and_equivalence': [
        '**[Verify]** Compute the per-group sample size required for a two-sample $t$ test to detect $\\Delta = 0.5\\sigma$ at $\\alpha = 0.05$ with 90 % power using `hypothesis.sample_size_t`, and confirm empirical power by Monte Carlo simulation.',
        "**[Diagnose]** NIST's five-probe silicon study (`SiRstv.dat`) used $n = 5$ replicates per probe with within-probe $\\hat\\sigma \\approx 0.104$ $\\Omega\\cdot\\mathrm{cm}$. Determine the minimum pairwise difference detectable with 80 % power at $\\alpha = 0.05$.",
        '**[Extend — Implement It Yourself]** Estimate the power curve of the two-sample Welch $t$ test across $\\Delta/\\sigma \\in [0, 1.5]$ via 10 000 Monte Carlo experiments per point and verify agreement with `hypothesis.power_t`.',
    ],
    '07_linear_regression': [
        "**[Verify]** Fit NIST's `Norris.dat` ozone calibration dataset, compute hat leverages $h_i$ and Cook's distances $D_i$, and quantify the slope shift when the highest-influence observation is omitted.",
        '**[Diagnose]** Compute Variance Inflation Factors (`fit.vif()`) on NIST `Longley`, drop the single predictor with the largest VIF, refit, and quantify the collapse in coefficient standard errors.',
        '**[Extend — Implement It Yourself]** Compute exact leave-one-out PRESS residuals via the Sherman–Morrison hat identity $e_{(i)} = e_i / (1 - h_i)$ and verify machine-precision agreement against $n$ explicit leave-one-out refits.',
    ],
    '08_calibration_and_nonlinear': [
        "**[Verify]** Invert NIST's `Norris.dat` ozone-monitor calibration curve at an unknown reading $y_0 = 200$ (`replicates=1` and `replicates=3`), comparing delta-method and Fieller 95 % inverse confidence intervals.",
        "**[Diagnose]** Refit NIST's `Chwirut2.dat` ultrasonic dataset using heteroscedastic weights $\\sigma_i \\propto \\hat y_i$ (`sigma=` in `regression.nonlinear`) and compare weighted studentized residuals and parameter uncertainties against the unweighted OLS fit.",
        '**[Extend — Implement It Yourself]** Compute the ICH Q2 limit of detection $\\mathrm{LOD} = 3.3 s / \\lvert b_1\\rvert$ and limit of quantitation $\\mathrm{LOQ} = 10 s / \\lvert b_1\\rvert$ from first principles and verify exact agreement with `Calibration.lod()` and `Calibration.loq()`.',
    ],
    '09_anova': [
        "**[Verify]** Perform one-way ANOVA, Tukey–Kramer pairwise intervals, and Levene's variance test on NIST `SiRstv.dat` (`5` probes, `5` replicates each) and verify whether any probe pair differs significantly.",
        '**[Diagnose]** Evaluate the between-instrument sum of squares on raw NIST `AtmWtAg.dat` values using the naive textbook one-pass formula $\\sum n_i \\bar x_i^2 - N\\bar{x}^2$ and count how many significant digits are lost relative to the NIST certified value $3.638341875 \\times 10^{-9}$.',
        '**[Extend — Implement It Yourself]** Implement a 10 000-shuffle permutation $F$ test for one-way ANOVA on NIST `SiRstv.dat` and compare its empirical $p$ value against the parametric $F$ distribution.',
    ],
    '10_design_of_experiments': [
        "**[Verify]** Extract Lenth-active effects on Montgomery's $2^4$ `filtration` dataset, construct the reduced coded prediction equation, and determine the coded factor settings within $[-1, +1]^4$ that maximize predicted filtration rate.",
        '**[Diagnose]** Construct the $2^{4-1}$ Resolution-III fraction with $D = AB$, augment it with a full sign-reversed fold-over block, and prove via $\\mathbf{X}^{\\mathsf{T}}\\mathbf{X}$ orthogonality that all four main effects decouple from two-factor interactions, contrasting with $D = ABC$.',
        "**[Extend — Implement It Yourself]** Implement Lenth's two-stage trimmed pseudo standard error using $s_0 = 1.5\\mathrm{median}\\lvert c_j\\rvert$ and $\\mathrm{PSE} = 1.5\\mathrm{median}\\{\\lvert c_j\\rvert \\colon \\lvert c_j\\rvert < 2.5 s_0\\}$ from scratch and verify exact agreement with `doe.effects(...).pse`.",
    ],
    '11_spc_and_capability': [
        '**[Verify]** Compute the theoretical Average Run Length of a subgroup $n = 5$ Shewhart $\\bar{X}$ chart under a $1\\sigma$ process-mean shift using `spc.arl_shewhart`, compare it with `spc.arl_ewma` and `spc.arl_cusum`, and confirm by Monte Carlo run-length simulation.',
        '**[Diagnose]** Quantify the 95 % Bissell confidence-interval width on $\\hat C_{pk}$ at sample sizes $n = 30$ versus $n = 100$ when true $C_{pk} = 1.33$, diagnosing why small-sample capability pass/fail gates suffer high decision risk.',
        '**[Extend — Implement It Yourself]** Implement the EWMA recursion $z_i = \\lambda x_i + (1 - \\lambda)z_{i-1}$ and exact time-varying control limits from scratch and verify machine-precision agreement with `spc.ewma`.',
    ],
    '12_measurement_systems': [
        '**[Verify]** Inject a systematic $+0.15$ unit bias on Operator 3 in a $10 \\times 3 \\times 2$ crossed Gauge R&R study and quantify the resulting jump in operator reproducibility variance, percent GRR, and $\\mathrm{ndc}$.',
        '**[Diagnose]** For a marginal gauge whose $6\\sigma_{\\mathrm{GRR}}$ consumes 25 % of the specification width, simulate measurement classification of parts uniformly distributed across $[\\mathrm{LSL}, \\mathrm{USL}]$ and compute false-reject and false-accept rates.',
        '**[Extend — Implement It Yourself]** Compute the two-way crossed ANOVA mean squares $\\mathrm{MS}\\mathstrut_P, \\mathrm{MS}\\mathstrut_O, \\mathrm{MS}\\mathstrut_{PO}, \\mathrm{MS}\\mathstrut_E$ and variance components from scratch (including interaction pooling when $p > 0.25$ holds) and verify exact agreement with `msa.gauge_rr`.',
    ],
    '13_reliability': [
        '**[Verify]** Increase right-censoring on the bearing life dataset by suspending additional surviving units at an earlier truncation time and quantify how the $B_{10}$ point estimate and Fisher delta-method 95 % confidence interval (`b_life_ci(10)`) widen.',
        '**[Diagnose]** Fit an exponential model with fixed $\\beta = 1$ (constant hazard) to wear-out bearing failures where $\\beta > 3$ and quantify the severe underestimation of $B_{10}$ life caused by ignoring increasing hazard.',
        "**[Extend — Implement It Yourself]** Implement Bénard median-rank Weibull regression with $F_i = (i - 0.3)/(n + 0.4)$, regressing $\\ln t_i$ on $\\ln[-\\ln(1 - F_i)]$ on complete failure data, and verify exact agreement with `reliability.weibull_fit(..., method='rank_regression')`.",
    ],
    '14_measurement_uncertainty': [
        '**[Verify]** Decompose variance shares in the cylindrical specimen density GUM budget for $\\rho = 4m / (\\pi d^2 h)$ and compare the combined uncertainty reduction achieved by halving the dominant input uncertainty versus halving a minor input uncertainty.',
        '**[Diagnose]** Propagate $x \\sim N(0.1, 0.1^2)$ through the strongly curved quadratic model $y = x^2$ using first-order `uncertainty.propagate` versus JCGM 101 `uncertainty.monte_carlo`, explaining why linear Taylor propagation underestimates both the mean and upper tail.',
        '**[Extend — Implement It Yourself]** Implement an $M = 200{,}000$ draw JCGM 101 Monte Carlo uncertainty propagation (using `M = 200_000`) with shortest 95 % coverage interval of span $\\lfloor 0.95 M + 0.5\\rfloor$ from scratch and verify agreement with `uncertainty.monte_carlo`.',
    ],
    '15_messy_data_to_decision': [
        "**[Diagnose]** Compare excluding the transcription outlier (`TS-008`, decimal point shifted tenfold) versus dividing it by 10 on Supplier A's 99 %/95 % lower tolerance bound, quantifying sensitivity of the conformance verdict to unverified data edits.",
        "**[Verify]** Test Supplier C's cleaned yield-strength sample for normality (`hypothesis.normality`) and compare the parametric normal 99 %/95 % lower tolerance bound against a nonparametric order-statistic lower bound.",
        '**[Extend — Implement It Yourself]** Encapsulate the complete deterministic QA/QC pipeline into `clean_certificates(raw_df)` returning `(clean_df, audit_log)` and assert exact reproduction of all three cleaned supplier sample sizes, means, and standard deviations.',
    ],
    '16_acceptance_sampling': [
        '**[Verify]** For the single-sampling attribute plan $(n = 132, c = 3)$, compare finite-lot hypergeometric OC curves at lot sizes $N = 200$ and $N = 5000$ against the binomial limit (`sampling.oc_attributes`), quantifying when finite-lot depletion matters.',
        '**[Diagnose]** Under rectifying inspection of lots of $N = 5000$ bolts with $(n = 132, c = 3)$, quantify the drop in lot rejection rate and Average Total Inspection (`plan.ati`) when a supplier improves fraction defective from 1.0 % to 0.3 %.',
        '**[Extend — Implement It Yourself]** Evaluate the binomial rectifying Average Outgoing Quality curve $\\mathrm{AOQ}(p) = p P_a(p)(N - n)/N$ from scratch for $(n = 132, c = 3, N = 5000)$, maximize it numerically, and verify agreement with `SamplingPlan(132, 3, lot_size=5000).aoql()`.',
    ],
    '17_non_normal_capability': [
        '**[Diagnose]** Draw 300 independent samples of size $n = 30$ from the right-skewed lognormal surface-roughness process and quantify the sampling dispersion (IQR and 95 % range) of ISO 22514-2 percentile $\\hat P_{pu}$ and estimated tail ppm.',
        "**[Diagnose]** Fit a Weibull model (`dist='weibull_min'`) versus a lognormal model (`dist='lognorm'`) to the $n = 150$ roughness dataset and quantify how parametric tail-model choice alters $\\hat P_{pu}$ and extrapolated nonconforming ppm.",
        "**[Extend — Implement It Yourself]** Maximize the Box–Cox profile log-likelihood (`scipy.stats.boxcox_llf`) over $\\lambda$, transform observations and $\\mathrm{USL}$, compute transformed $P_{pu}$, and verify exact agreement with `spc.capability_nonnormal(..., method='boxcox')`.",
    ],
    '18_attribute_agreement': [
        '**[Diagnose]** Simulate *the kappa paradox*: two visual inspectors classify 100 parts where 95 % are conforming and achieve approximately 95 % raw agreement under nearly independent marginal pass rates. Compute raw agreement versus `msa.cohen_kappa` and explain why high base-rate prevalence depresses $\\kappa$.',
        '**[Verify]** Determine the minimum number of inspected parts $n$ required so that the exact two-sided 95 % Clopper–Pearson confidence interval width around an observed 90 % inspector accuracy does not exceed $0.20$ (plus or minus 10 percentage points).',
        "**[Extend — Implement It Yourself]** Construct the $30 \\times 2$ category-count matrix of pass/fail verdicts across the six trials per weld, compute multi-rater Fleiss' $\\kappa$ from first principles, and verify exact agreement with `msa.fleiss_kappa`.",
    ],
}
