# Content, Figures, and Data Licensing (`engstat`)

## 1. Software Source Code — MIT License

All Python source modules (`src/engstat/*.py`), test suites (`tests/*.py`), build and validation scripts (`tools/*.py`, `docs/validate.py`, `notebooks/build_notebooks.py`, `notebooks/_chapters_*.py`, `notebooks/_exercises.py`, `notebooks/_helpers.py`, `solutions/build_solutions.py`, `solutions/_solutions_*.py`), and interactive showcase scripts (`showcase/*.py`) are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

## 2. Original Textbook Prose, Figures, Animations, Notebook Outputs, and Synthetic Teaching Datasets — CC BY 4.0

All original textbook exposition, mathematical derivations, publication figures and animations (`docs/images/*`), executed Jupyter notebook text and outputs (`notebooks/*.ipynb`, `solutions/*.ipynb`), companion documentation (`docs/*.md`), and the deterministic synthetic QA/QC teaching dataset tagged `[SYNTHETIC TEACHING DATASET]` (`src/engstat/data/tensile_tests_messy.csv`, generated reproducibly by `tools/make_course_data.py` with `seed=15`) are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (https://creativecommons.org/licenses/by/4.0/).

When attributing this work, please cite:

> Yanwei Wang (2026). *Engineering Statistics in Python — Learning by Computing* (`engstat`, v1.2.0). School of Engineering, Nazarbayev University, Astana, Kazakhstan. https://github.com/ktwyw/engstat

## 3. Third-Party Public-Domain Archival Data and Published Benchmark Vectors (Excluded from Author CC BY 4.0 Claim)

The following third-party archival datasets and published benchmark tables are redistributed with full provenance attribution for scientific verification and are explicitly excluded from the author's original copyright claim:

1. **Archival NIST Statistical Reference Datasets (StRD)** (`src/engstat/data/`) — Information Technology Laboratory, National Institute of Standards and Technology (U.S. Department of Commerce). Public domain pursuant to 17 U.S.C. § 105 (United States Government work):
   - `longley.csv`: Longley, J. W. (1967), six-predictor U.S. macroeconomic linear regression benchmark (`N = 16`).
   - `SiRstv.dat`: Ehrstein, J., & Croarkin, M. C., five-probe silicon wafer resistivity one-way ANOVA benchmark (`N = 25`).
   - `AtmWtAg.dat`: Powell, L. J., Murphy, T. J., & Gramlich, J. W. (1982), two-instrument atomic weight of silver one-way ANOVA benchmark (`N = 48`).
   - `Norris.dat`: Norris, J., ozone-monitor linear calibration benchmark (`N = 36`).
   - `Chwirut2.dat`: Chwirut, D. J. (1979), ultrasonic reference-block nonlinear calibration benchmark (`N = 54`).
2. **Published Textbook Benchmark Examples:**
   - `FILTRATION` in `src/engstat/datasets.py` (`16` scalar response values from Example 6.2 of Montgomery, D. C., *Design and Analysis of Experiments*, 9th ed., Wiley, 2017) and Table 2 of Fleiss, J. L. (*Psychological Bulletin* **76**, 378–382, 1971) in `docs/validate.py` remain under the terms of their respective publishers and are included solely for quantitative solver verification.
3. **Scientific Color Palette Attribution:**
   - The 14-stop diverging color set in `src/engstat/plotting.py` is adapted from Josey, S. A. et al., *"Record-low Antarctic sea ice in 2023 increased ocean heat loss and storms"*, *Nature* **636**, 635–639 (2024), https://doi.org/10.1038/s41586-024-08368-y.
