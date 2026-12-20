# Worked Solutions (`solutions/`)

Nineteen executed 180-DPI worked-solution notebooks covering all **57 graded exercises** (`3` per chapter: `[Verify]`, `[Diagnose]`, and `[Extend — Implement It Yourself]`). Exercise prompts are imported directly from [`../notebooks/_exercises.py`](../notebooks/_exercises.py) so chapter exercises and worked solutions stay synchronized 1-to-1.

Every worked exercise states its **Mathematical Strategy** before code, verifies its calculation programmatically via non-vacuous `assert` checks, includes diagnostic visualization at 180 DPI, and concludes with an **Engineering Interpretation**.

**Attempt each exercise independently before reading its worked solution.**

## Rebuilding and Checking Synchronization

```bash
python solutions/build_solutions.py            # rebuild and execute all 19 solution notebooks
python solutions/build_solutions.py 05 12      # rebuild selected solution notebooks
python solutions/build_solutions.py --check    # verify stored .ipynb files match generator sources
```
