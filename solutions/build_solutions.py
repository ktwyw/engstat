"""Generate, execute, or verify sync for all 19 engstat worked-solution notebooks (57 exercises).

Exercise prompts are imported directly from ``../notebooks/_exercises.py`` so chapter prompts and
worked solutions remain locked 1-to-1.

Usage:
    python solutions/build_solutions.py              # build and execute all 19 solution notebooks
    python solutions/build_solutions.py 05 12        # build and execute selected prefixes
    python solutions/build_solutions.py --no-run     # write without executing
    python solutions/build_solutions.py --check      # verify stored .ipynb files match generator
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / "notebooks"
for p in (str(HERE), str(NB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _exercises import EXERCISES  # noqa: E402
from _helpers import (  # noqa: E402
    code,
    colab_badge,
    execute_and_write,
    md,
    setup_cell,
    verify_notebook_sync,
)
from _solutions_00_09 import SOLUTIONS_00_09  # noqa: E402
from _solutions_10_18 import SOLUTIONS_10_18  # noqa: E402

SOLUTIONS: dict[str, dict] = dict(sorted({**SOLUTIONS_00_09, **SOLUTIONS_10_18}.items()))


def notebook_cells(name: str) -> list:
    entry = SOLUTIONS[name]
    ex_list = EXERCISES[name]
    if len(ex_list) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex_list)} exercises but {len(entry['answers'])} solutions.")
    num = name[:2]
    rel_sol = f"solutions/{num}_solutions.ipynb"
    badge = colab_badge(rel_sol)
    header = md(
        f"{badge}\n\n"
        f"# Worked Solutions · {entry['title']}\n\n"
        f"Self-verifying worked solutions to the three graded exercises of "
        f"[Chapter {num}](../notebooks/{name}.ipynb). Attempt each problem independently before "
        f"consulting the derivation, code, and quantitative `assert` checks below."
    )
    cells = [header, setup_cell(entry["imports"])]
    if entry.get("setup"):
        cells.append(code(entry["setup"]))
    for i, (prompt, answer_cells) in enumerate(zip(ex_list, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{prompt}"))
        cells.extend(c.copy() for c in answer_cells)
    return cells


def write_all(*, run: bool = True, check: bool = False, only=()) -> None:
    prefixes = tuple(only)
    for name in SOLUTIONS:
        if prefixes and not name.startswith(prefixes):
            continue
        cells = notebook_cells(name)
        num = name[:2]
        out_path = HERE / f"{num}_solutions.ipynb"
        id_prefix = f"sol{num}"
        if check:
            verify_notebook_sync(cells, out_path, id_prefix)
        else:
            execute_and_write(cells, out_path, id_prefix, run=run)
    if check:
        print(f"OK: verified {len(SOLUTIONS) if not prefixes else len(prefixes)} solution notebook(s) in sync.")


if __name__ == "__main__":
    args = sys.argv[1:]
    write_all(
        run="--no-run" not in args,
        check="--check" in args,
        only=[a for a in args if not a.startswith("--")],
    )
