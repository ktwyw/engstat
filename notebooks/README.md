# Chapter Notebooks (`notebooks/`)

Nineteen executed 180-DPI chapters built around engineering decisions, archival NIST StRD measurements, and self-verifying computations. Every chapter follows the six-part *Learning by Computing* structure (*Learning Objectives*, *Physical Principles and Statistical Formulation*, *Inside the Algorithm* with *Statistical and Numerical Watch-Outs*, *Engineering Case Studies and Publication Figures*, *Conceptual Exploration and `<details>` Self-Check Questions*, and three graded *Exercises*) and pairs 1-to-1 with a worked-solution notebook in [`../solutions/`](../solutions/).

| Ch | Chapter Notebook | Worked Solutions | Study Time | Prerequisites |
|:---:|---|---|:---:|---|
| `00` | [Python, NumPy, and pandas for Engineering Data](00_python_numpy_pandas.ipynb) | [S00](../solutions/00_solutions.ipynb) | 45 min | Basic Python syntax (variables, loops, functions) |
| `01` | [Robust Summaries, Outlier Screening, and Normality](01_describing_data.ipynb) | [S01](../solutions/01_solutions.ipynb) | 45 min | Chapter 00 |
| `02` | [Engineering Distributions and the Central Limit Theorem](02_distributions.ipynb) | [S02](../solutions/02_solutions.ipynb) | 60 min | Chapters 00–01 |
| `03` | [Confidence, Prediction, and Exact Tolerance Intervals](03_confidence_and_tolerance_intervals.ipynb) | [S03](../solutions/03_solutions.ipynb) | 60 min | Chapters 01–02 |
| `04` | [Nonparametric and BCa Bootstrap Inference](04_bootstrap.ipynb) | [S04](../solutions/04_solutions.ipynb) | 45 min | Chapters 01–03 |
| `05` | [Parametric and Nonparametric Hypothesis Tests](05_hypothesis_tests.ipynb) | [S05](../solutions/05_solutions.ipynb) | 60 min | Chapters 01–03 |
| `06` | [Statistical Power, Sample Size, and TOST Equivalence](06_power_and_equivalence.ipynb) | [S06](../solutions/06_solutions.ipynb) | 60 min | Chapters 03 and 05 |
| `07` | [Linear Regression, Collinearity, and Influence Diagnostics](07_linear_regression.ipynb) | [S07](../solutions/07_solutions.ipynb) | 60–75 min | Chapters 03 and 05; elementary matrix algebra |
| `08` | [Analytical Calibration, Inverse Prediction, and Nonlinear Fits](08_calibration_and_nonlinear.ipynb) | [S08](../solutions/08_solutions.ipynb) | 60–75 min | Chapters 03 and 07 |
| `09` | [One-Way and Two-Way ANOVA with Tukey–Kramer Comparisons](09_anova.ipynb) | [S09](../solutions/09_solutions.ipynb) | 60 min | Chapters 05–06 |
| `10` | [Factorial Screening, Lenth's Method, and Response Surfaces](10_design_of_experiments.ipynb) | [S10](../solutions/10_solutions.ipynb) | 75 min | Chapters 07 and 09 |
| `11` | [Shewhart, EWMA, CUSUM Control Charts, and Capability](11_spc_and_capability.ipynb) | [S11](../solutions/11_solutions.ipynb) | 75–90 min | Chapters 01–03 |
| `12` | [Measurement System Analysis and Crossed Gauge R&R](12_measurement_systems.ipynb) | [S12](../solutions/12_solutions.ipynb) | 45–60 min | Chapters 09 and 11 |
| `13` | [Censored Weibull Life Analysis, Kaplan–Meier, and MTBF](13_reliability.ipynb) | [S13](../solutions/13_solutions.ipynb) | 60–75 min | Chapters 02–03 |
| `14` | [GUM Error Propagation and JCGM 101 Monte Carlo Budgets](14_measurement_uncertainty.ipynb) | [S14](../solutions/14_solutions.ipynb) | 60 min | Chapters 02–03 |
| `15` | [Capstone: From Messy Supplier Certificates to a Decision](15_messy_data_to_decision.ipynb) | [S15](../solutions/15_solutions.ipynb) | 60–75 min | Chapters 00, 01, 03, 09, and 11 |
| `16` | [Attribute and Variables Acceptance Sampling Plans](16_acceptance_sampling.ipynb) | [S16](../solutions/16_solutions.ipynb) | 60 min | Chapters 02 and 05 |
| `17` | [Process Capability for Skewed and Non-Normal Data](17_non_normal_capability.ipynb) | [S17](../solutions/17_solutions.ipynb) | 60 min | Chapters 02, 04, and 11 |
| `18` | [Attribute Agreement, Repeatability, and Kappa Statistics](18_attribute_agreement.ipynb) | [S18](../solutions/18_solutions.ipynb) | 45–60 min | Chapters 05 and 12 |

## Running and Rebuilding

- **Google Colab:** Click the *Open In Colab* badge at the top of any notebook; the setup cell installs `engstat` automatically when opened outside a local checkout.
- **Local JupyterLab:** `pip install -e ".[notebooks]"` followed by `jupyter lab`.
- **Rebuilding from modular sources (`_chapters_00_09.py`, `_chapters_10_18.py`, `_exercises.py`, `_helpers.py`):**

```bash
python notebooks/build_notebooks.py            # rebuild and execute all 19 chapters
python notebooks/build_notebooks.py 05 13      # rebuild selected chapters only
python notebooks/build_notebooks.py --check    # verify stored .ipynb files match generator sources
```
