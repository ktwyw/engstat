# Chapter Notebooks (`notebooks/`)

Nineteen executed 180-DPI chapters (`00`–`18`) forming **Volume I** of *Engineering Statistics in Python*: each chapter opens with a concrete lab or shop-floor question, builds plain-English intuition before introducing equations, walks through a short ~10-line plain-NumPy calculation, cross-checks with `engstat` and annotated figures, and concludes with `<details>` self-check cards, forward links into **Volume II ([`engstat-advanced`](https://ktwyw.github.io/engstat-advanced/))**, and three graded exercises paired 1-to-1 with [`../solutions/`](../solutions/).

| Ch | Chapter Notebook | Worked Solutions | Study Time | Prerequisites |
|:---:|---|---|:---:|---|
| `00` | [Python, NumPy, and pandas for Engineering Data](00_python_numpy_pandas.ipynb) | [S00](../solutions/00_solutions.ipynb) | 45 min | Basic Python syntax (variables, loops, functions) |
| `01` | [Summarizing Data, Outliers, and Bell-Curve Checks](01_describing_data.ipynb) | [S01](../solutions/01_solutions.ipynb) | 45 min | Chapter 00 |
| `02` | [Common Distributions and Why Averages Become Normal](02_distributions.ipynb) | [S02](../solutions/02_solutions.ipynb) | 60 min | Chapters 00–01 |
| `03` | [Confidence, Prediction, and Tolerance Intervals](03_confidence_and_tolerance_intervals.ipynb) | [S03](../solutions/03_solutions.ipynb) | 60 min | Chapters 01–02 |
| `04` | [Bootstrap Intervals When Formulas Fall Short](04_bootstrap.ipynb) | [S04](../solutions/04_solutions.ipynb) | 45 min | Chapters 01–03 |
| `05` | [Comparing Groups with Hypothesis Tests](05_hypothesis_tests.ipynb) | [S05](../solutions/05_solutions.ipynb) | 60 min | Chapters 01–03 |
| `06` | [Sample Size, Power, and Proving Equivalence](06_power_and_equivalence.ipynb) | [S06](../solutions/06_solutions.ipynb) | 60 min | Chapters 03 and 05 |
| `07` | [Fitting Lines and Checking Regression Diagnostics](07_linear_regression.ipynb) | [S07](../solutions/07_solutions.ipynb) | 60 min | Chapters 03 and 05 |
| `08` | [Sensor Calibration and Nonlinear Curve Fitting](08_calibration_and_nonlinear.ipynb) | [S08](../solutions/08_solutions.ipynb) | 60 min | Chapters 03 and 07 |
| `09` | [Comparing Three or More Groups (ANOVA)](09_anova.ipynb) | [S09](../solutions/09_solutions.ipynb) | 60 min | Chapters 05–06 |
| `10` | [Designing Experiments: Factorials and Response Surfaces](10_design_of_experiments.ipynb) | [S10](../solutions/10_solutions.ipynb) | 75 min | Chapters 07 and 09 |
| `11` | [Control Charts and Process Capability](11_spc_and_capability.ipynb) | [S11](../solutions/11_solutions.ipynb) | 75 min | Chapters 01–03 |
| `12` | [Gauge R&R: Separating Part Scatter from Instrument Noise](12_measurement_systems.ipynb) | [S12](../solutions/12_solutions.ipynb) | 45–60 min | Chapters 09 and 11 |
| `13` | [Reliability and Lifetimes with Unfailed Survivors](13_reliability.ipynb) | [S13](../solutions/13_solutions.ipynb) | 60 min | Chapters 02–03 |
| `14` | [Propagating Measurement Uncertainty Through Formulas](14_measurement_uncertainty.ipynb) | [S14](../solutions/14_solutions.ipynb) | 60 min | Chapters 02–03 |
| `15` | [Putting It Together: From Messy Lab Sheet to Decision](15_messy_data_to_decision.ipynb) | [S15](../solutions/15_solutions.ipynb) | 60 min | Chapters 00, 01, 03, 09, and 11 |
| `16` | [Lot Acceptance Sampling Plans](16_acceptance_sampling.ipynb) | [S16](../solutions/16_solutions.ipynb) | 60 min | Chapters 02 and 05 |
| `17` | [Process Capability When Data Are Skewed](17_non_normal_capability.ipynb) | [S17](../solutions/17_solutions.ipynb) | 60 min | Chapters 02, 04, and 11 |
| `18` | [Pass/Fail Inspector Agreement](18_attribute_agreement.ipynb) | [S18](../solutions/18_solutions.ipynb) | 45–60 min | Chapters 05 and 12 |

## Running and Rebuilding

- **Online textbook:** [`https://ktwyw.github.io/engstat/`](https://ktwyw.github.io/engstat/)
- **Google Colab:** Click the *Open In Colab* badge at the top of any `.ipynb` file; the setup cell installs `engstat` automatically.
- **Local JupyterLab:** `pip install -e ".[notebooks]"` followed by `jupyter lab`.
- **Rebuilding from modular sources (`_chapters_00_09.py`, `_chapters_10_18.py`, `_exercises.py`, `_helpers.py`):**

```bash
python notebooks/build_notebooks.py            # rebuild and execute all 19 chapters
python notebooks/build_notebooks.py 05 13      # rebuild selected chapters only
python notebooks/build_notebooks.py --check    # verify stored .ipynb files match generator sources
```
