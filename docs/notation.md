# Glossary, Notation, and Conventions

This appendix opens with a plain-English glossary of the statistical terms that cause the most confusion in engineering work, followed by a compact reference table of mathematical symbols used across Chapters `00`–`18` and `engstat`.

---

## Plain-English Glossary of Core Terms

- **Population vs. Sample:** The *population* is the entire stream of parts, batches, or repeat readings a process could produce; a *sample* is the small batch of $n$ numbers you actually measured today. Unknown population truths are written with Greek letters such as $\mu$ for true mean and $\sigma$ for true standard deviation, while numbers computed from your sample use Latin letters such as $\bar{x}$ and $s$.
- **Mean $\bar{x}$ vs. Median $\tilde{x}$:** The mean adds all values and divides by $n$ — it uses every reading efficiently when noise is bell-shaped, but a single decimal-point typo pulls it far off target. The median is the middle value after sorting — up to half of the dataset can go wild before the median breaks down.
- **Standard Deviation $s$ vs. Standard Error $s / \sqrt{n}$:** The sample standard deviation $s$ measures how widely *individual readings* scatter around the average; collecting more data does **not** make $s$ shrink toward zero. The standard error $\mathrm{SE}(\bar{x}) = s / \sqrt{n}$ measures how much the *sample average* $\bar{x}$ would bounce if you repeated the whole $n$ point experiment; it shrinks with $\sqrt{n}$.
- **Degrees of Freedom $\nu = n - 1$:** To measure spread $s$, you first have to compute $\bar{x}$ from the same $n$ numbers. Because the deviations $(x_i - \bar{x})$ are forced to add up to zero, once $n - 1$ deviations are known, the last one is fixed automatically — leaving $n - 1$ independent pieces of information about spread. (In NumPy, always pass `ddof=1` for sample standard deviation.)
- **MAD — Scaled Median Absolute Deviation $\mathrm{MAD}\mathstrut_{\sigma}$:** A typo-resistant version of standard deviation. Take each point's distance from the median, find the median of those distances, and multiply by $1.4826$ so that on clean bell-shaped data it estimates the exact same $\sigma$ as $s$.
- **$p$ Value:** Assuming nothing changed (so the null hypothesis $H_0$ is true), the $p$ value is the probability that random sampling scatter alone would produce a difference at least as extreme as the one observed. A small $p$ value such as $p < 0.05$ means random noise is an unlikely explanation; it does **not** automatically mean the difference is large enough to matter physically. Conversely, $p > 0.05$ means *"inconclusive at this sample size,"* **not** *"we proved the difference is zero."*
- **Confidence vs. Prediction vs. Tolerance Interval:** A 95 % *confidence interval* bounds the unknown **average** $\mu$. A 95 % *prediction interval* bounds **one future part**. A 99 %/95 % *tolerance interval* bounds **at least 99 % of all future parts** with 95 % confidence.
- **Right-Censoring (Unfailed Survivors):** In a life test stopped at 3 500 hours, any bearing still running is *right-censored*: we know its true lifetime is *greater than* 3 500 hours. Ignoring survivors underestimates lifetime; treating them as failures at 3 500 hours also underestimates lifetime. Likelihood and Kaplan–Meier methods credit their survival time properly.

---

## 1. Sample Summaries, Distributions, and Intervals (`describe`, `distributions`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $n$, $N$ | Sample size $n$; finite lot size or total experiment runs $N$ | $n \ge 1$; $N \ge n$ in lot sampling | dimensionless |
| $\bar{x}$, $\tilde{x}$ | Sample average (mean) and middle sorted value (median) | $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ | unit of $x$ |
| $s$, $s^2$ | Sample standard deviation and sample variance (`ddof=1`) | $s^2 = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2$, $\nu = n - 1$ | $(\text{unit of }x)$, $(\text{unit of }x)^2$ |
| $\mathrm{MAD}_{\sigma}$ | Typo-resistant standard deviation estimate from median distance | $1.4826\mathrm{median}\mathstrut_i \lvert x_i - \tilde{x}\rvert$ | unit of $x$ |
| $\mathrm{IQR}$ | Interquartile range (middle 50 % span) | $Q_{0.75} - Q_{0.25}$ | unit of $x$ |
| $\gamma$, $\alpha$ | Confidence level and false-alarm significance level | $\gamma = 1 - \alpha \in (0, 1)$, typically $\gamma = 0.95$, $\alpha = 0.05$ | dimensionless |
| $\Phi(z)$, $\phi(z)$, $z_q$ | Standard normal bell-curve cumulative area, height, and quantile | $z_q = \Phi^{-1}(q)$ | dimensionless |
| $t_{q,\nu}$, $t^{\prime}_{q}(\nu,\delta)$ | Student $t$ and shifted (noncentral) Student $t$ quantiles | $\nu$ degrees of freedom, shift parameter $\delta$ | dimensionless |
| $\chi^2_{q,\nu}$, $F_{q,\nu_1,\nu_2}$ | Chi-square (variance) and $F$ (variance-ratio) quantiles | $\nu, \nu_1, \nu_2 > 0$ | dimensionless |
| $k_1(n, p, \gamma)$, $k_2(n, p, \gamma)$ | One-sided and two-sided normal tolerance multipliers in $\bar{x} \pm k s$ | Covers fraction $p$ of normal parts at confidence $\gamma$ | dimensionless |
| $\hat{z}_0$, $\hat{a}$ | Bootstrap bias and skewness adjustments (BCa method) | Adjusts bootstrap percentile cutoffs on skewed samples | dimensionless |

---

## 2. Hypothesis Tests, Regression, Calibration, and Experiments (`hypothesis`, `regression`, `anova`, `doe`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $\Delta$, $[L, U]$ | True group difference and practical equivalence window | TOST confirms equivalence inside $(L, U)$ when $p = \max(p_L, p_U) < \alpha$ | unit of $x$ |
| $A^2$, $W$, $G$ | Bell-curve checks $A^2, W$ and single-outlier score $G$ | $G = \max\lvert x_i-\bar{x}\rvert/s$ | dimensionless |
| $\mathbf{X}$, $\mathbf{W}$, $\hat{\mathbf{b}}$ | Predictor matrix of shape $n \times p$, observation weights, and fitted coefficients | Fitted via numerically stable SVD least squares | problem-specific |
| $h_i$, $r_i$, $t_i$, $D_i$ | Point leverage $h_i$, scaled residuals $r_i, t_i$, and Cook's influence $D_i$ | $D_i = \frac{r_i^2}{p}\frac{h_i}{1 - h_i}$ flags points that pull the fit | dimensionless |
| $\mathrm{VIF}_j$ | Variance inflation factor (how strongly predictor $j$ overlaps others) | $\mathrm{VIF}\mathstrut_j > 5\text{–}10$ warns of redundant predictors | dimensionless |
| $\hat x_0$, $s_{x_0}$ | Estimated concentration of an unknown sample and its standard error | $\hat x_0 = (\bar y_0 - a)/b$ from $m$ repeat readings of the unknown | concentration unit |
| $\mathrm{LOD}$, $\mathrm{LOQ}$ | Lowest detectable and lowest quantifiable concentrations (ICH Q2) | $3.3 s/\lvert b\rvert$ and $10 s/\lvert b\rvert$ | concentration unit |
| $\lambda_{\mathrm{Dem}}$ | Deming noise-variance ratio when *both* instruments have noise | $\sigma_{\varepsilon_y}^2 / \sigma_{\varepsilon_x}^2 > 0$ | $(y\text{ unit}/x\text{ unit})^2$ |
| $\mathrm{PSE}$, $\mathrm{ME}$, $\mathrm{SME}$ | Lenth noise scale and cutoffs for unreplicated factorial experiments | Flags active factors without repeat runs | unit of $y$ |
| $\tilde{\mathbf{x}}$, $\mathbf{x}_s$ | Dimensionless coded knob settings in $[-1, +1]^k$ and surface peak/valley | Maps physical settings to $[-1, +1]$ so factors compare fairly | dimensionless / natural |

---

## 3. Process Control, Gauges, Sampling, Reliability, and Uncertainty (`spc`, `msa`, `sampling`, `reliability`, `uncertainty`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $d_2(n)$, $d_3(n)$, $c_4(n)$ | Unbiasing factors converting subgroup range $R$ or $s$ into $\hat\sigma$ | $\hat\sigma_w = \bar{R} / d_2(n)$ or $\bar{s} / c_4(n)$ | dimensionless |
| $A_2, A_3, D_3, D_4, B_3, B_4$ | Standard $3\sigma$ Shewhart control-chart multipliers | Montgomery (2019) Appendix VI conventions | dimensionless |
| $\lambda$, $L$; $k$, $h$ | EWMA smoothing weight & limit width; CUSUM slack & alarm threshold | Typical defaults: $(\lambda, L) = (0.2, 3)$, $(k, h) = (0.5, 5)$ | dimensionless |
| $\mathrm{ARL}(\delta)$ | Average Run Length: average samples until alarm at shift $\delta\sigma$ | Long when on target at $\delta = 0$, short when shifted to $\delta \ne 0$ | samples (runs) |
| $\mathrm{LSL}$, $\mathrm{USL}$ | Customer drawing lower and upper specification limits | Two-sided for $\mathrm{LSL} < \mathrm{USL}$ or one-sided | unit of $x$ |
| $C_p, C_{pk}$; $P_p, P_{pk}$ | Process capability ratios comparing spec width to $6\sigma$ process spread | $C_{pk} \ge 1.33$ means the nearer spec limit sits $\ge 4\sigma$ away | dimensionless |
| $\hat\sigma_{\mathrm{GRR}}$, $\mathrm{ndc}$ | Combined gauge+operator noise SD and number of distinct categories | AIAG rule of thumb: percent GRR $< 10$ % good, $\mathrm{ndc} \ge 5$ | unit of $x$; count |
| $\kappa$ | Chance-corrected pass/fail agreement across 2 (Cohen) or $3+$ (Fleiss) raters | $(P_o - P_e)/(1 - P_e)$, where $0$ = pure chance, $1$ = complete agreement | dimensionless |
| $\mathrm{AQL}$, $\mathrm{LTPD}$, $P_a(p)$ | Good-lot defect level, bad-lot defect level, and lot acceptance probability | Balances false rejection of good lots vs. false acceptance of bad lots | fraction defective |
| $\mathrm{AOQ}$, $\mathrm{AOQL}$, $\mathrm{ATI}$ | Outgoing defect rate after screening rejected lots, its worst peak, and total items inspected | Rectifying inspection of finite lots of size $N$ | fraction; items |
| $\beta$, $\eta$, $B_p$ | Weibull failure-rate shape $\beta$, characteristic life $\eta$, and $p$ % failure life $B_p$ | $R(t) = \exp[-(t/\eta)^{\beta}]$; $B_{10}$ = time by which 10 % fail | dimensionless; time |
| $\hat{S}(t)$, $\mathrm{MTBF}$ | Nonparametric survival curve and exponential mean time between failures | Handles unfailed survivors properly | dimensionless; time |
| $c_i$, $u_c(y)$, $\nu_{\mathrm{eff}}$, $k$, $U$ | Formula sensitivity $\partial f/\partial x_i$, combined standard uncertainty, effective df, multiplier $k$, and expanded uncertainty $\pm U$ | $U = k u_c(y)$ (typically $k \approx 2$ for ~95 % coverage) | $y\text{ unit}$ |
