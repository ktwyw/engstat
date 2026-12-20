# Worked Solutions (`solutions/`)

Nineteen executed 180-DPI worked-solution notebooks covering all **57 graded exercises** (`3` per chapter: `[Verify]`, `[Diagnose]`, and `[Extend — Implement It Yourself]`). Exercise prompts are imported directly from [`../notebooks/_exercises.py`](../notebooks/_exercises.py) so chapter exercises and worked solutions stay synchronized 1-to-1.

Every worked exercise outlines its **Step-by-Step Plan** in plain English before the calculation, verifies the result via quantitative `assert` checks, and closes with a practical **Engineering Takeaway**; each solution notebook also includes 180-DPI diagnostic plots accompanied by a **How to Read the Figure** panel walkthrough. Companion advanced worked solutions (`S01`–`S16` covering 48 exercises in multivariate SPC, accelerated reliability, extreme-value analysis, and Bayesian/sequential inference) are available in **Volume II — [`engstat-advanced`](https://github.com/ktwyw/engstat-advanced)** ([Read Online](https://ktwyw.github.io/engstat-advanced/)).

**Try each exercise on your own first before reading the worked solution.**

## Rebuilding and Checking Synchronization

```bash
python solutions/build_solutions.py            # rebuild and execute all 19 solution notebooks
python solutions/build_solutions.py 05 12      # rebuild selected solution notebooks
python solutions/build_solutions.py --check    # verify stored .ipynb files match generator sources
```
