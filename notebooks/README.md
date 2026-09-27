# Course notebooks

Nineteen executed notebooks, each built around engineering questions and real or realistic data. Every
notebook states its learning objectives, prerequisites and study time, explains the key algorithm in
plain Python ("Inside the algorithm", checked against the library), and ends with exercises including an
"Implement it yourself" task. Worked solutions are in [`../solutions`](../solutions) - try the exercises
first.

| # | Notebook | Time | Before you start |
|---|---|---|---|
| [00](00_python_numpy_pandas.ipynb) | Python, NumPy and pandas for statistics | 45 min | basic Python (variables, lists, loops, functions) |
| [01](01_describing_data.ipynb) | Describing data and checking it | 45 min | notebook 00 |
| [02](02_distributions.ipynb) | Distributions and the central limit theorem | 60 min | notebooks 00-01 |
| [03](03_confidence_and_tolerance_intervals.ipynb) | Confidence, prediction and tolerance intervals | 60 min | notebooks 01-02 |
| [04](04_bootstrap.ipynb) | The bootstrap | 45 min | notebooks 01-03 |
| [05](05_hypothesis_tests.ipynb) | Hypothesis tests and p-values | 60 min | notebooks 01-03 |
| [06](06_power_and_equivalence.ipynb) | Power, sample size and equivalence | 60 min | notebooks 03 and 05 |
| [07](07_linear_regression.ipynb) | Linear regression and diagnostics | 60-75 min | notebooks 03 and 05; basic matrix algebra |
| [08](08_calibration_and_nonlinear.ipynb) | Calibration and nonlinear models | 60-75 min | notebooks 03 and 07 |
| [09](09_anova.ipynb) | Analysis of variance | 60 min | notebooks 05-06 |
| [10](10_design_of_experiments.ipynb) | Design of experiments | 75 min | notebooks 07 and 09 |
| [11](11_spc_and_capability.ipynb) | Statistical process control and capability | 75-90 min | notebooks 01-03 |
| [12](12_measurement_systems.ipynb) | Measurement system analysis | 45-60 min | notebooks 09 and 11 |
| [13](13_reliability.ipynb) | Reliability and life data | 60-75 min | notebooks 02-03 |
| [14](14_measurement_uncertainty.ipynb) | Measurement uncertainty | 60 min | notebooks 02-03 |
| [15](15_messy_data_to_decision.ipynb) | From a messy data file to a decision | 60-75 min | notebooks 00, 01, 03, 09 and 11 |
| [16](16_acceptance_sampling.ipynb) | Acceptance sampling: incoming inspection | 60 min | notebooks 02 (binomial distribution) and 05 (error types) |
| [17](17_non_normal_capability.ipynb) | Capability for non-normal data | 60 min | notebooks 02 (distribution fitting), 04 (bootstrap) and 11 (capability) |
| [18](18_attribute_agreement.ipynb) | Attribute agreement: can the inspectors be trusted? | 45-60 min | notebooks 05 and 12 |

Total: roughly 19-21 hours of study. Suggested paths: *measurement and quality* 00, 01, 03, 05,
09, 11, 12, 14, 16, 17, 18; *experimentation and modelling* 00, 02, 06, 07, 08, 10; *reliability* 00, 02, 03, 13.

## Running the notebooks

- **Google Colab:** open any notebook from GitHub in Colab (e.g.
  `https://colab.research.google.com/github/ktwyw/engstat/blob/main/notebooks/05_hypothesis_tests.ipynb`);
  the first cell installs `engstat` automatically.
- **Locally:** `pip install -e ".[notebooks]"`, then `jupyter lab`.

The notebooks are generated from `build_notebooks.py` (with the converted lesson content in
`_content.py`): edit those files, then run `python notebooks/build_notebooks.py` to rebuild and execute
them.
