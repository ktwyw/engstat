# Mathematical Formulations and Algorithms

This appendix documents the exact statistical definitions, quadrature equations, and numerical safeguards implemented in `src/engstat/`. Throughout, $n$ denotes sample size, $\bar{x}$ the sample mean, $s$ the sample standard deviation with $\nu = n - 1$ degrees of freedom, $\alpha = 1 - \gamma$ the two-sided significance level corresponding to confidence level $\gamma$, and $t_{q,\nu}$, $\chi^2_{q,\nu}$, and $z_q = \Phi^{-1}(q)$ the lower $q$ quantiles of Student's $t$, $\chi^2$, and standard normal distributions.

---

## 1. Descriptive Statistics, Bootstrap, and Tolerance Intervals (`describe`)

- **Scale-safe centered moments:** To prevent catastrophic cancellation on shifted measurements such as $10^{16} + x_i$ and float64 overflow/underflow across $[10^{-200}, 10^{200}]$, sample moments are evaluated on median-centered, maximum-deviation-scaled residuals $u_i = (x_i - \tilde{x}) / d_{\max}$.
- **Parametric confidence intervals:**

$$\begin{aligned}
\mathrm{CI}_{1-\alpha}(\mu) &= \bar{x} \pm t_{1-\alpha/2,\nu}\frac{s}{\sqrt{n}}, \\[4pt]
\mathrm{CI}_{1-\alpha}(\sigma^2) &= \bigl[\nu s^2 / \chi^2_{1-\alpha/2,\nu}, \\[2pt]
&\quad \nu s^2 / \chi^2_{\alpha/2,\nu}\bigr].
\end{aligned}$$

- **Binomial proportion intervals:** The default Wilson (1927) score interval solves $(\hat{p} - p)^2 = z_{1-\alpha/2}^2 p(1-p)/n$ in closed form with exact boundary pinning at $k \in \{0, n\}$; the exact Clopper–Pearson (1934) interval uses incomplete-beta quantiles $\mathrm{Beta}(\alpha/2; k, n - k + 1)$ and $\mathrm{Beta}(1 - \alpha/2; k + 1, n - k)$.
- **BCa bootstrap** (Efron 1987; Efron and Tibshirani 1993): Bias-corrected and accelerated percentiles via jackknife acceleration $\hat{a}$, falling back cleanly to the percentile interval with a `RuntimeWarning` when tied or discrete samples yield zero jackknife variance.
- **Exact normal tolerance intervals:**
  - *One-sided* $(p, \gamma)$ tolerance factor via the noncentral $t$ quantile $t^{\prime}_{\gamma}(\nu, \delta)$ with $\nu = n - 1$ and noncentrality $\delta = z_p\sqrt{n}$:

$$k_1(n, p, \gamma) = \frac{1}{\sqrt{n}}\,t^{\prime}_{\gamma}\!\left(n - 1,\; z_p\sqrt{n}\right).$$

  - *Two-sided* $(p, \gamma)$ tolerance factor (Odeh and Owen 1980; Krishnamoorthy and Mathew 2009), solving the exact integral equation around Howe's (1969) starting approximation:

$$\begin{aligned}
\gamma &= \int_{-\infty}^{\infty} \sqrt{n}\,\phi(\sqrt{n}\,z)\,
\mathbb{P}\!\left[\chi^2_{n-1} > \frac{(n - 1)\,r(z)^2}{k_2^2}\right]\mathrm{d}z, \\[4pt]
p &= \Phi\bigl(z + r(z)\bigr) - \Phi\bigl(z - r(z)\bigr).
\end{aligned}$$

---

## 2. Hypothesis Tests, Equivalence, and Power (`hypothesis`)

- **Welch two-sample $t$ test** (Welch 1947; Satterthwaite 1946): With $v_1 = s_1^2 / n_1$ and $v_2 = s_2^2 / n_2$,

$$\begin{aligned}
t &= \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{v_1 + v_2}}, \\[4pt]
\nu &= \frac{(v_1 + v_2)^2}{v_1^2/(n_1 - 1) + v_2^2/(n_2 - 1)}.
\end{aligned}$$

- **Two One-Sided Tests (TOST) for equivalence** (Schuirmann 1987): Tests $H_0\colon \Delta \le L \text{ or } \Delta \ge U$ against $H_1\colon L < \Delta < U$ via $t_L = (\hat{\Delta} - L)/\mathrm{SE}$ and $t_U = (U - \hat{\Delta})/\mathrm{SE}$, with overall $p = \max(p_L, p_U)$. Equivalence at level $\alpha = 1 - \gamma$ holds if and only if the $(1 - 2\alpha)$ confidence interval lies strictly inside $(L, U)$.
- **Exact noncentral $t$ power and sample size:** With signed noncentrality $\delta\sqrt{n}/\sigma$ (for one-sample or paired designs where $\nu = n - 1$ holds) or $\delta\sqrt{n/2}/\sigma$ (for equal $n$ two-sample designs where $\nu = 2n - 2$ holds), directional alternatives `"greater"` and `"less"` integrate the corresponding signed tail of the noncentral $t$ distribution without taking $|\delta|$.
- **Normality and outlier tests:** Shapiro–Wilk (1965) and case-3 Anderson–Darling $A^2$ (D'Agostino and Stephens 1986) on median-centered standardized residuals; Grubbs (1969) maximum studentized deviation $G = \max_i |x_i - \bar{x}|/s$ with exact Student $t$ critical threshold at $\alpha/(2n)$ and zero-variance protection (giving $G = 0, p = 1$ on constant arrays).

---

## 3. Regression, Calibration, and Deming Estimation (`regression`)

- **Column-equilibrated SVD weighted least squares:** Given weights $w_i \ge 0$ with $W = \mathrm{diag}(w)$ and $\mathbf X_w = W^{1/2}\mathbf X$, columns are equilibrated by $\mathbf s_c = \lVert\mathbf X_{w,:,j}\rVert_2$ prior to thin SVD $\mathbf X_w\mathbf D^{-1} = \mathbf U\boldsymbol{\Sigma}\mathbf V^{\mathsf{T}}$, preventing artificial rank loss across unit scales $[10^{-200}, 10^{200}]$. Hat leverages are $h_i = \sum_{j=1}^p U_{ij}^2$.
- **Residual and influence diagnostics** (Cook 1977; Allen 1974; Durbin and Watson 1950):

$$\begin{aligned}
r_i &= \frac{\sqrt{w_i}\,e_i}{s\sqrt{1 - h_i}}, \qquad
t_i = r_i\sqrt{\frac{\nu - 1}{\nu - r_i^2}} \quad (\nu = n - p > 1), \\[4pt]
D_i &= \frac{r_i^2}{p}\frac{h_i}{1 - h_i}.
\end{aligned}$$

- **Weighted inverse calibration, LOD/LOQ, and Fieller intervals** (Miller and Miller 2018; ICH Q2 2023; Fieller 1940): Given weighted calibration totals $W_{\mathrm{tot}} = \sum w_i$, $\bar x_w$, $\bar y_w$, $S_{xx,w} = \sum w_i(x_i - \bar x_w)^2$, and $m$ replicate readings of an unknown with mean $\bar y_0$ and weight $w_0$,

$$\begin{aligned}
\hat{x}_0 &= \frac{\bar y_0 - a}{b}, \\[4pt]
s_{x_0}^2 &= \frac{s^2}{b^2}\left[\frac{1}{w_0 m} + \frac{1}{W_{\mathrm{tot}}}\right. \\[2pt]
&\quad \left. + \frac{(\bar y_0 - \bar y_w)^2}{b^2 S_{xx,w}}\right], \\[4pt]
\mathrm{LOD} &= \frac{3.3\,s}{|b|}, \qquad
\mathrm{LOQ} = \frac{10\,s}{|b|}.
\end{aligned}$$

  When $g = (t_{1-\alpha/2,\nu}\mathrm{SE}(b)/b)^2$ is non-negligible, `method="fieller"` evaluates the exact quadratic Fieller confidence region (raising or warning when $g \ge 1$ occurs).
- **Cancellation-free Deming regression** (Deming 1943; Linnet 1990): With error-variance ratio $\lambda = \sigma_{\varepsilon_y}^2 / \sigma_{\varepsilon_x}^2 > 0$, $u = s_{yy} - \lambda s_{xx}$, and $d = \sqrt{u^2 + 4\lambda s_{xy}^2}$,

$$\hat{b} = \begin{cases}
(u + d)/(2 s_{xy}), & u \ge 0, \\[4pt]
(2\lambda s_{xy})/(-u + d), & u < 0,
\end{cases}$$

  converging smoothly to the OLS slope $s_{xy}/s_{xx}$ as $\lambda \to \infty$, with delete-1 jackknife standard errors.

---

## 4. ANOVA and Design of Experiments (`anova`, `doe`)

- **One-way and balanced two-way ANOVA:** Sums of squares are evaluated from median-shifted orthogonal contrasts (avoiding `SS_cells - SS_A - SS_B` subtraction cancellation), paired with Tukey–Kramer studentized-range pairwise intervals (Tukey 1949) for arbitrary group sizes $n_i \ge 1$.
- **Unreplicated two-level factorials and Lenth's method** (Daniel 1959; Lenth 1989): For $m$ orthogonal contrasts $c_j$, initial scale $s_0 = 1.5\mathrm{median}\mathstrut_j \lvert c_j\rvert$ and pseudo standard error $\mathrm{PSE} = 1.5\mathrm{median}\{\lvert c_j\rvert \colon \lvert c_j\rvert < 2.5 s_0\}$ (with $\mathrm{PSE} = 0$ when $s_0 = 0$ holds), margin of error $\mathrm{ME} = t_{1-\alpha/2,m/3}\mathrm{PSE}$, and simultaneous margin $\mathrm{SME} = t_{\gamma_S,m/3}\mathrm{PSE}$ with $\gamma_S = \tfrac{1}{2}[1 + (1 - \alpha)^{1/m}]$.
- **Response surfaces and canonical analysis** (Box and Hunter 1957; Box and Behnken 1960; Box and Draper 2007): Fits $\hat{y} = \tilde{b}_0 + \tilde{\mathbf{x}}^{\mathsf{T}}\tilde{\mathbf{b}} + \tilde{\mathbf{x}}^{\mathsf{T}}\tilde{\mathbf{B}}\tilde{\mathbf{x}}$ in dimensionless coded coordinates $\tilde{x}_j = (x_j - m_j)/h_j \in [-1, 1]$ so ridge/planar detection and minimum-norm stationary points $\tilde{\mathbf{x}}_s = -\tfrac{1}{2}\tilde{\mathbf{B}}^{+}\tilde{\mathbf{b}}$ remain invariant under physical unit transformations before mapping back to natural coordinates.

---

## 5. Statistical Process Control and Process Capability (`spc`)

- **Exact Gauss–Legendre and asymptotic control-chart constants:** Subgroup range moments $d_2(n)$ and $d_3(n)$ are integrated on quantile-adapted intervals via 128-node Gauss–Legendre quadrature, while bias factor $c_4(n) = \sqrt{2/(n-1)}\Gamma(n/2)/\Gamma((n-1)/2)$ switches at $n \ge 10^4$ to its fourth-order asymptotic expansion so $1 - c_4(n)^2 > 0$ holds to machine precision in $B_3(n)$ and $B_4(n)$.
- **EWMA and tabular CUSUM charts and Nyström ARL solvers** (Roberts 1959; Page 1954; Lucas and Saccucci 1990):

$$\begin{aligned}
z_i &= \lambda x_i + (1 - \lambda)z_{i-1}, \qquad
\mathrm{CL}_i = \mu_0 \pm L\sigma\sqrt{\frac{\lambda}{2 - \lambda}\bigl[1 - (1 - \lambda)^{2i}\bigr]}, \\[4pt]
C_i^{+} &= \max\bigl(0,\; x_i - \mu_0 - k\sigma + C_{i-1}^{+}\bigr), \qquad
C_i^{-} = \max\bigl(0,\; \mu_0 - x_i - k\sigma + C_{i-1}^{-}\bigr).
\end{aligned}$$

  In-control and shifted average run lengths (`arl_ewma`, `arl_cusum`) solve the Fredholm second-kind integral equation $g(u) = 1 + \int K(u, v) g(v)\mathrm{d}v$ via Gauss–Legendre Nyström collocation.
- **Normal and non-normal capability** (Bissell 1990; Cryer and Ryan 1990; Clements 1989; Box and Cox 1964; ISO 22514-2 2017):
  - When within-subgroup spread $\hat\sigma_w = \overline{\mathrm{MR}}/d_2(2)$ is estimated from span-2 moving ranges, effective degrees of freedom $\nu_w = 0.62(n - 1)$ calibrate $\chi^2$ intervals for $C_p$ and Bissell's (1990) delta-method standard error for $C_{pk}$:

$$\mathrm{SE}(\hat{C}_{pk}) = \sqrt{\frac{1}{9n} + \frac{\hat{C}_{pk}^2}{2\nu_w}}.$$

  - Non-normal processes are evaluated either via AIC-selected parametric quantiles $(x_{0.00135}, x_{0.50}, x_{0.99865})$ or maximum-likelihood Box–Cox transformation $y^{(\lambda)} = (\exp(\lambda\ln x) - 1)/\lambda$.

---

## 6. Measurement Systems and Acceptance Sampling (`msa`, `sampling`)

- **Crossed Gauge R&R** (AIAG 2010): Two-way parts $\times$ operators random-effects ANOVA with interaction pooling at $p > \alpha_{\mathrm{pool}}$ (default 0.25), non-negative variance clamping, study variation $k_{\mathrm{SV}}\hat{\sigma}$ (with default $k_{\mathrm{SV}} = 6.0$ multiplier), and truncated number of distinct categories $\mathrm{ndc} = \max\bigl(1, \lfloor 1.41\hat\sigma_{\mathrm{part}} / \hat\sigma_{\mathrm{GRR}}\rfloor\bigr)$.
- **Attribute agreement:** Exact Clopper–Pearson proportions alongside chance-corrected Cohen's $\kappa$ (Cohen 1960) and multi-rater Fleiss' $\kappa$ (Fleiss 1971), returning `nan` when $P_e = 1$.
- **Attribute and variables acceptance sampling** (Wallis 1947; Schilling and Neubauer 2017; ISO 2859-1; ISO 3951-1):
  - Single attribute plans $(n, c)$ evaluate exact binomial or finite-lot hypergeometric OC curves (using $D = \lfloor Np + 0.5\rfloor$ defectives) and rectifying AOQ, AOQL, and ATI.
  - Unknown $\sigma$ variables plans (`sigma_known=False`) refine Wallis' normal seed using exact noncentral $t$ root finding so both $P_a(\mathrm{AQL}) \ge 1 - \alpha$ and $P_a(\mathrm{LTPD}) \le \beta$ hold strictly under $P_a(p) = \mathbb{P}\bigl(T^{\prime}\mathstrut_{n-1,z_{1-p}\sqrt{n}} \ge k\sqrt{n}\bigr)$.

---

## 7. Reliability and Measurement Uncertainty (`reliability`, `uncertainty`)

- **Scale-invariant right-censored Weibull MLE and Fisher covariance** (Weibull 1951; Bénard and Bos-Levenbach 1953; Johnson 1964; Meeker, Escobar and Pascual 2022): Normalizing observed failure and suspension times by $t_{\max} = \max_i t_i$ via $u_i = \ln(t_i / t_{\max}) \le 0$ keeps $\exp(\beta u_i) \in (0, 1]$ free of floating-point overflow across all physical time scales. The profile score equation for $\hat\beta$ with $r$ uncensored failures $F$,

$$\begin{aligned}
g(\beta) &= \frac{1}{\beta} + \frac{1}{r}\sum_{i \in F} u_i \\[2pt]
&\quad - \frac{\sum_{i=1}^n u_i e^{\beta u_i}}{\sum_{i=1}^n e^{\beta u_i}} = 0, \\[4pt]
\hat\eta &= t_{\max}\left(\frac{1}{r}\sum_{i=1}^n e^{\hat\beta u_i}\right)^{1/\hat\beta},
\end{aligned}$$

  is solved by safeguarded Brent root finding, and confidence intervals for $\beta$, $\eta$, and $B_p$ life $t_p = \eta[-\ln(1 - p/100)]^{1/\beta}$ follow from the analytical $2 \times 2$ observed Fisher information matrix with respect to $(\ln\beta, \ln\eta)$, including the $\mathrm{Cov}(\ln\hat\beta, \ln\hat\eta)$ cross-term.
- **Kaplan–Meier and exponential MTBF bounds** (Kaplan and Meier 1958; Greenwood 1926): Product-limit survival $\hat{S}(t)$ with log-log Greenwood intervals bounded in $[0, 1]$; $\chi^2$ exponential MTBF limits for Type I tests (having $2r + 2$ lower df, and one-sided $1 - \alpha$ bound $2T/\chi^2_{1-\alpha,2}$ when $r = 0$ holds) and Type II tests (having $2r$ lower df for $r \ge 1$ failures).
- **GUM first-order propagation and JCGM 101 Monte Carlo** (JCGM 100:2008; JCGM 101:2008): With sensitivity vector $c_i = \partial f / \partial x_i$ computed using central differences with local argument-scaled step $h_i = \epsilon_{\mathrm{mach}}^{1/3}|x_i|$ (falling back to $\epsilon_{\mathrm{mach}}^{1/3} u(x_i)$, or $\epsilon_{\mathrm{mach}}^{1/3}$ when $u(x_i) = 0$ holds, only when $x_i = 0$ holds), vector $q_i = c_i u(x_i)$, and symmetric positive-semidefinite correlation matrix $\mathbf{R}$,

$$u_c^2(y) = \mathbf{q}^{\mathsf{T}}\mathbf{R}\mathbf{q}, \qquad
\nu_{\mathrm{eff}} = \frac{u_c^4(y)}{\sum_{i=1}^m q_i^4 / \nu_i} \quad (\mathbf{R} = \mathbf{I}).$$

  Monte Carlo propagation (`uncertainty.monte_carlo`) propagates $M$ draws directly through nonlinear models and extracts shortest (of span $\lfloor \gamma M + 0.5\rfloor$, JCGM 101 §7.7.2) or probabilistically symmetric (§7.7.1) coverage intervals.
