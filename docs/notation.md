# Mathematical Notation and Metrological Conventions

This notation table standardizes symbols, estimators, degrees of freedom, and units across all 19 chapters, 19 worked-solution notebooks, and `src/engstat/`.

---

## 1. Sample Summaries, Distributions, and Intervals (`describe`, `distributions`)

| Symbol | Definition | Formula / Convention | Units |
|---|---|---|---|
| $n$, $N$ | Sample size; finite lot size (or total DOE runs) | $n \ge 1$; $N \ge n$ in finite-lot sampling | dimensionless |
| $\bar{x}$, $\tilde{x}$ | Sample arithmetic mean and sample median | $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$ | unit of $x$ |
| $s$, $s^2$ | Unbiased sample standard deviation and variance | $s^2 = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2$, $\nu = n - 1$ | $(\text{unit of }x)$, $(\text{unit of }x)^2$ |
| $\mathrm{MAD}_{\sigma}$ | Normal-consistent median absolute deviation | $1.4826\mathrm{median}\mathstrut_i \lvert x_i - \tilde{x}\rvert$ | unit of $x$ |
| $\mathrm{IQR}$ | Interquartile range | $Q_{0.75} - Q_{0.25}$ | unit of $x$ |
| $\gamma$, $\alpha$ | Confidence level and two-sided significance level | $\gamma = 1 - \alpha \in (0, 1)$, default $\gamma = 0.95$ | dimensionless |
| $\Phi(z)$, $\phi(z)$, $z_q$ | Standard normal CDF, PDF, and lower $q$ quantile | $z_q = \Phi^{-1}(q)$ | dimensionless |
| $t_{q,\nu}$, $t^{\prime}_{q}(\nu,\delta)$ | Central and noncentral Student $t$ lower $q$ quantiles | $\nu$ degrees of freedom, noncentrality $\delta$ | dimensionless |
| $\chi^2_{q,\nu}$, $F_{q,\nu_1,\nu_2}$ | Chi-square and Fisher–Snedecor $F$ lower $q$ quantiles | $\nu, \nu_1, \nu_2 > 0$ | dimensionless |
| $k_1(n, p, \gamma)$, $k_2(n, p, \gamma)$ | One-sided and two-sided exact normal tolerance factors | Covers proportion $p$ of $N(\mu,\sigma^2)$ at confidence $\gamma$ | dimensionless |
| $\hat{z}_0$, $\hat{a}$ | BCa bootstrap bias-correction and jackknife acceleration | Efron (1987) adjusted percentiles | dimensionless |

---

## 2. Hypothesis Testing, Regression, Calibration, and DOE (`hypothesis`, `regression`, `anova`, `doe`)

| Symbol | Definition | Formula / Convention | Units |
|---|---|---|---|
| $\Delta$, $[L, U]$ | Effect difference and equivalence acceptance bounds | TOST rejects outside $(L, U)$ when $p = \max(p_L, p_U) < \alpha$ | unit of $x$ |
| $A^2$, $W$, $G$ | Anderson–Darling, Shapiro–Wilk, and Grubbs statistics | Normality tests $A^2, W$ and single-outlier test $G = \max\lvert x_i-\bar{x}\rvert/s$ | dimensionless |
| $\mathbf{X}$, $\mathbf{W}$, $\hat{\mathbf{b}}$ | Design matrix of shape $n \times p$, weight matrix, and WLS estimate | Solved via column-equilibrated SVD of $\mathbf{W}^{1/2}\mathbf{X}$ | problem-specific |
| $h_i$, $r_i$, $t_i$, $D_i$ | Hat leverage, internally/externally studentized residuals, Cook's distance | $h_i = (\mathbf{U}\mathbf{U}^{\mathsf{T}})\mathstrut_{ii}$; $D_i = \frac{r_i^2}{p}\frac{h_i}{1 - h_i}$ | dimensionless |
| $\mathrm{VIF}_j$ | Variance inflation factor of predictor $j$ | Diagonal of $\mathbf{R}_{XX}^{-1}$ | dimensionless |
| $\hat x_0$, $s_{x_0}$ | Inverse-predicted analyte concentration and standard error | $\hat x_0 = (\bar y_0 - a)/b$ from $m$ unknown replicates | concentration unit |
| $\mathrm{LOD}$, $\mathrm{LOQ}$ | Limits of detection and quantitation (ICH Q2) | $3.3 s/\lvert b\rvert$ and $10 s/\lvert b\rvert$ | concentration unit |
| $\lambda_{\mathrm{Dem}}$ | Deming regression error-variance ratio (`error_ratio`) | $\sigma_{\varepsilon_y}^2 / \sigma_{\varepsilon_x}^2 > 0$ where $\lambda_{\mathrm{Dem}} \to \infty$ gives OLS | $(y\text{ unit}/x\text{ unit})^2$ |
| $\mathrm{PSE}$, $\mathrm{ME}$, $\mathrm{SME}$ | Lenth pseudo-SE, margin of error, simultaneous margin | Unreplicated $2^k$ / $2^{k-p}$ active-effect thresholds | unit of $y$ |
| $\tilde{\mathbf{x}}$, $\mathbf{x}_s$ | Coded DOE vector in $[-1, +1]^k$ and RSM stationary point | $\tilde{x}_j = (x_j - m_j)/h_j$; $\tilde{\mathbf{x}}_s = -\frac{1}{2}\tilde{\mathbf{B}}^{+}\tilde{\mathbf{b}}$ | dimensionless / natural |

---

## 3. Process Control, Capability, MSA, Sampling, Reliability, and Uncertainty (`spc`, `msa`, `sampling`, `reliability`, `uncertainty`)

| Symbol | Definition | Formula / Convention | Units |
|---|---|---|---|
| $d_2(n)$, $d_3(n)$, $c_4(n)$ | Subgroup range mean/SD factors and sample-SD bias factor | $\mathbb{E}[W/\sigma] = d_2$, $\mathrm{SD}(W/\sigma) = d_3$, $\mathbb{E}[s/\sigma] = c_4$ | dimensionless |
| $A_2, A_3, D_3, D_4, B_3, B_4$ | Shewhart $3\sigma$ control-limit multipliers | Montgomery (2019) Appendix VI conventions | dimensionless |
| $\lambda$, $L$; $k$, $h$ | EWMA weight and width; tabular CUSUM slack and decision interval | Standard choices: $(\lambda, L) = (0.2, 3)$, $(k, h) = (0.5, 5)$ | dimensionless |
| $\mathrm{ARL}(\delta)$ | Average run length at mean shift $\delta = (\mu - \mu_0)/\sigma$ | Solved via Gauss–Legendre Nyström integral equation | samples (runs) |
| $\mathrm{LSL}$, $\mathrm{USL}$ | Lower and upper engineering specification limits | Two-sided with $\mathrm{LSL} < \mathrm{USL}$ or one-sided | unit of $x$ |
| $C_p, C_{pk}$; $P_p, P_{pk}$ | Potential and centered within-subgroup $\hat\sigma_w$ vs. overall $s$ capability | $\nu_w = 0.62(n-1)$ when $\hat\sigma_w = \overline{\mathrm{MR}}/d_2(2)$ | dimensionless |
| $\hat\sigma_{\mathrm{GRR}}$, $\mathrm{ndc}$ | Combined gauge repeatability & reproducibility SD and distinct categories | $\mathrm{ndc} = \max\bigl(1, \lfloor 1.41\hat\sigma_{\mathrm{part}}/\hat\sigma_{\mathrm{GRR}}\rfloor\bigr)$ | unit of $x$; count |
| $\kappa$ | Cohen's two-rater or Fleiss' multi-rater chance-corrected agreement | $(P_o - P_e)/(1 - P_e)$, `nan` if $P_e = 1$ | dimensionless |
| $\mathrm{AQL}$, $\mathrm{LTPD}$, $P_a(p)$ | Acceptance quality limit, lot tolerance fraction defective, acceptance probability | Producer risk $\alpha$ at AQL; consumer risk $\beta$ at LTPD | fraction defective |
| $\mathrm{AOQ}$, $\mathrm{AOQL}$, $\mathrm{ATI}$ | Average outgoing quality, its maximum, and average total inspection | Rectifying inspection of finite lots of size $N$ | fraction; items |
| $\beta$, $\eta$, $B_p$ | Weibull shape, characteristic life at 63.2 % unreliability, and $p$ % failure life | $R(t) = \exp[-(t/\eta)^{\beta}]$, $B_p = \eta[-\ln(1 - p/100)]^{1/\beta}$ | dimensionless; time |
| $\hat{S}(t)$, $\mathrm{MTBF}$ | Kaplan–Meier survival estimate and exponential mean time between failures | Log-log Greenwood CI; $\chi^2$ Type I / Type II bounds | dimensionless; time |
| $c_i$, $u_c(y)$, $\nu_{\mathrm{eff}}$, $k$, $U$ | GUM sensitivity $\partial f/\partial x_i$, combined SD, effective df, coverage factor, expanded uncertainty | $U = k u_c(y)$ (JCGM 100:2008; Monte Carlo per JCGM 101:2008) | $y\text{ unit}$ |
