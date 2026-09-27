# Methods and references

The formula behind each `engstat` function, with its source. Notation: n sample size, x̄ mean,
s sample standard deviation (n − 1), t<sub>p,ν</sub> and χ²<sub>p,ν</sub> quantiles.

## Intervals (`describe`)

- **Mean:** x̄ ± t<sub>1−α/2,n−1</sub> s/√n. **Variance:** [(n−1)s²/χ²<sub>1−α/2</sub>, (n−1)s²/χ²<sub>α/2</sub>].
- **Proportion:** Wilson score interval (recommended); Clopper-Pearson exact (beta quantiles).
- **Bootstrap:** bias-corrected and accelerated (BCa) percentile interval (Efron & Tibshirani 1993), via `scipy.stats.bootstrap`.
- **Normal tolerance interval** x̄ ± k s covering a proportion p with confidence γ.
  One-sided: k = t′<sub>γ</sub>(n−1, z<sub>p</sub>√n)/√n (noncentral t, exact).
  Two-sided: exact (Odeh & Owen 1980), solving γ = ∫ φ(z; 0, 1/n) P[χ²<sub>n−1</sub> > (n−1) r(z)²/k²] dz,
  where Φ(z + r) − Φ(z − r) = p. Equivalent to published tables (e.g. Krishnamoorthy & Mathew 2009).

## Tests and planning (`hypothesis`)

- **Welch t test:** ν = (v₁ + v₂)² / (v₁²/(n₁−1) + v₂²/(n₂−1)), vᵢ = sᵢ²/nᵢ.
- **TOST equivalence** (Schuirmann 1987): H₀: Δ ≤ L or Δ ≥ U; p = max of the two one-sided p-values;
  equivalence at level α ⇔ the (1 − 2α) CI lies inside [L, U].
- **Power:** exact noncentral t, noncentrality δ√(n/2)/σ (two-sample) or δ√n/σ (one-sample/paired);
  sample size is the smallest integer n reaching the target (matches R `power.t.test`).
- **Anderson-Darling:** A² from its definition; p-value from D'Agostino & Stephens (1986), case 3.
- **Grubbs:** G = max|xᵢ − x̄|/s; critical value from t<sub>α/(2n), n−2</sub>.

## Regression (`regression`)

- Least squares by the SVD of X (weighted: √w X), giving b, Cov(b) = s²(XᵀWX)⁻¹ and hat values
  hᵢ = Σ U²ᵢⱼ. Prediction variance: x₀ᵀCov(b)x₀ (+ s² for a new observation).
- Studentized residuals rᵢ = eᵢ/(s√(1−hᵢ)); external tᵢ = rᵢ√((n−p−1)/(n−p−rᵢ²));
  Cook's Dᵢ = rᵢ² hᵢ / (p(1 − hᵢ)); VIF = diagonal of the inverse predictor correlation matrix.
- **Calibration inverse prediction:** x̂₀ = (ȳ₀ − a)/b,
  s<sub>x₀</sub> = (s/|b|) √(1/m + 1/n + (ȳ₀ − ȳ)²/(b² S<sub>xx</sub>)) (Miller & Miller, *Statistics and
  Chemometrics for Analytical Chemistry*). **LOD** = 3.3 s/b, **LOQ** = 10 s/b (ICH Q2).
- **Nonlinear least squares:** trust-region/Levenberg-Marquardt (`scipy.optimize.curve_fit`);
  Cov = s²(JᵀJ)⁻¹; bands by the delta method.
- **Deming regression** with error-variance ratio λ: b = [s<sub>yy</sub> − λs<sub>xx</sub> + √((s<sub>yy</sub> − λs<sub>xx</sub>)² + 4λs<sub>xy</sub>²)]/(2s<sub>xy</sub>);
  jackknife CIs (Linnet 1990).

## ANOVA and DOE (`anova`, `doe`)

- One-way F = MS<sub>between</sub>/MS<sub>within</sub>; Tukey HSD via the studentized range (`scipy.stats.tukey_hsd`).
- Two-way balanced ANOVA with interaction (fixed effects), F against MS<sub>error</sub>.
- Two-level effects: effect = 2·mean(contrast × y). **Lenth (1989):** s₀ = 1.5·median|e|,
  PSE = 1.5·median{|e| : |e| < 2.5s₀}, ME = t<sub>1−α/2, m/3</sub>·PSE, SME = t<sub>γ, m/3</sub>·PSE with γ = (1 + (1−α)^{1/m})/2.
- Response surface: ŷ = b₀ + xᵀb + xᵀBx; stationary point x<sub>s</sub> = −½B⁻¹b; nature from the
  eigenvalues of B (all negative: maximum; mixed: saddle; near zero: ridge - a warning is issued).
- CCD rotatable α = (2<sup>k</sup>)<sup>1/4</sup> (Box & Hunter 1957); Box-Behnken (1960).

## SPC and capability (`spc`)

- d₂(n) = ∫[1 − Φⁿ(x) − (1 − Φ(x))ⁿ]dx; d₃ from E[W²] by double integration;
  c₄ = √(2/(n−1)) Γ(n/2)/Γ((n−1)/2). A₂ = 3/(d₂√n), D₃,₄ = 1 ∓ 3d₃/d₂, A₃ = 3/(c₄√n),
  B₃,₄ = 1 ∓ 3√(1−c₄²)/c₄ (lower factors truncated at 0).
- **EWMA:** zᵢ = λxᵢ + (1−λ)zᵢ₋₁, limits μ ± Lσ√(λ/(2−λ)·[1 − (1−λ)^{2i}]).
- **CUSUM:** C⁺ᵢ = max(0, xᵢ − μ − kσ + C⁺ᵢ₋₁), C⁻ similarly; signal when above hσ.
- Shewhart ARL = 1/P(signal). Western Electric rules 1-4.
- **Capability:** Cp = (USL − LSL)/6σ<sub>w</sub>, Cpk = min(USL − μ, μ − LSL)/3σ<sub>w</sub>, with σ<sub>w</sub> = MR̄/d₂(2);
  Pp, Ppk use the overall s. Cp CI exact (χ²); Cpk CI by Bissell (1990):
  SE = √(1/(9n) + Cpk²/(2(n−1))).

## Acceptance sampling (`sampling`)

- **OC curve** of a single attribute plan $(n, c)$: $P_a(p) = \sum_{k \le c}\binom nk p^k(1-p)^{n-k}$ (binomial,
  large lots) or the hypergeometric distribution with $D = pN$ defectives in a lot of $N$.
- **Plan design** from producer's risk $\alpha$ at the AQL and consumer's risk $\beta$ at the LTPD: for each
  $c$ the smallest $n$ with $P_a(\text{LTPD}) \le \beta$; the first $c$ whose plan also gives
  $P_a(\text{AQL}) \ge 1 - \alpha$ yields the smallest sample (Montgomery, *Introduction to Statistical
  Quality Control*, ch. 15; Schilling & Neubauer, *Acceptance Sampling in Quality Control*).
- **Rectifying inspection:** AOQ $= p\,P_a(p)(N - n)/N$, ATI $= n + (1 - P_a)(N - n)$; AOQL = max AOQ (for a
  finite lot, over $p = D/N$).
- **Variables plans** (k-method, one limit): $k = (z_{AQL}z_\beta + z_{LTPD}z_\alpha)/(z_\alpha + z_\beta)$,
  $n = ((z_\alpha + z_\beta)/(z_{AQL} - z_{LTPD}))^2$, times $(1 + k^2/2)$ when $\sigma$ is estimated (Wallis'
  approximation). Exact OC with estimated $\sigma$: $P_a = P(T' \ge k\sqrt n)$, $T'$ noncentral $t$ with
  $n - 1$ degrees of freedom and noncentrality $z_p\sqrt n$. Standardised tables: ISO 2859-1 (attributes),
  ISO 3951-1 (variables).

## Non-normal capability (`spc.capability_nonnormal`)

- **Percentile method** (ISO 22514-2; Clements, *Quality Progress* 22 (1989)): replace the normal
  $\pm 3\sigma$ by the fitted distribution's quantiles at $\Phi(\mp 3)$ (0.135 %, 99.865 %), measured from the
  median: $P_{pu} = (USL - x_{50})/(x_{99.865} - x_{50})$, $P_{pl} = (x_{50} - LSL)/(x_{50} - x_{0.135})$. The
  distribution is chosen by AIC among lognormal, Weibull, gamma and normal, or specified.
- **Box-Cox transformation** (Box & Cox, *JRSS B* 26 (1964)): maximum-likelihood $\lambda$, limits
  transformed with the same $\lambda$, normal indices on the transformed scale.

## Measurement systems (`msa`)

Crossed parts × operators × replicates ANOVA (AIAG MSA, 4th ed.). Variance components:
σ²<sub>e</sub> = MS<sub>E</sub>, σ²<sub>PO</sub> = (MS<sub>PO</sub> − MS<sub>E</sub>)/r, σ²<sub>O</sub> = (MS<sub>O</sub> − MS<sub>PO</sub>)/(pr),
σ²<sub>P</sub> = (MS<sub>P</sub> − MS<sub>PO</sub>)/(or); negatives set to 0; interaction pooled when p > 0.25.
ndc = ⌊1.41 σ<sub>P</sub>/σ<sub>GRR</sub>⌋.

- **Attribute agreement** (AIAG, *Measurement Systems Analysis*, 4th ed.): percent of parts on which an
  appraiser's trials agree (within), agree with the standard, and on which all ratings agree (between),
  with exact Clopper-Pearson intervals; Cohen's kappa (Cohen, *Educ. Psychol. Meas.* 20 (1960)) for an
  appraiser against the standard, Fleiss' kappa (Fleiss, *Psychol. Bull.* 76 (1971)) for several ratings
  per part.

## Reliability (`reliability`)

- Weibull log-likelihood with right censoring: Σ<sub>failures</sub>[ln β − ln η + (β−1) ln(t/η)] − Σ<sub>all</sub>(t/η)^β,
  maximised over (ln β, ln η); Wald CIs on the log scale from the observed information.
  (Wald CIs are slightly liberal for small n: ~94 % coverage at n = 30 for a nominal 95 %.)
- Rank regression: Benard median ranks (i − 0.3)/(n + 0.4) with Johnson's adjusted ranks for
  suspensions; regression of ln t on ln(−ln(1 − F)).
- Kaplan-Meier with Greenwood variance and log-log transformed limits.
- MTBF (exponential): 2T/χ²<sub>1−α/2, 2r+2</sub> ≤ MTBF ≤ 2T/χ²<sub>α/2, 2r</sub> (time-terminated).

## Measurement uncertainty (`uncertainty`)

- **GUM** (JCGM 100:2008): u²(y) = cᵀRc with cᵢ = (∂f/∂xᵢ)u(xᵢ) by central differences and
  correlation matrix R; **Welch-Satterthwaite** ν<sub>eff</sub> = u⁴(y)/Σ(cᵢu(xᵢ))⁴/νᵢ; k = t<sub>0.975, ν_eff</sub>.
- **Monte Carlo** (JCGM 101:2008): propagate samples of the input distributions; shortest
  (7.7.2) or probabilistically symmetric (7.7.1) coverage interval.

## Key references

AIAG, *Measurement Systems Analysis*, 4th ed. (2010) · Bissell, *J. Quality Technology* 22 (1990) ·
Box & Draper, *Response Surfaces, Mixtures and Ridge Analyses* (2007) · JCGM 100:2008 (GUM) and
JCGM 101:2008 · Krishnamoorthy & Mathew, *Statistical Tolerance Regions* (2009) · Lenth,
*Technometrics* 31 (1989) · Meeker & Escobar, *Statistical Methods for Reliability Data* (1998) ·
Montgomery, *Design and Analysis of Experiments* and *Introduction to Statistical Quality Control* ·
NIST/SEMATECH *e-Handbook of Statistical Methods* · NIST Statistical Reference Datasets ·
Schuirmann, *J. Pharmacokinetics and Biopharmaceutics* 15 (1987).
