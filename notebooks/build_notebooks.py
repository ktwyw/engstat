"""Generate, execute, or verify sync for all 19 engstat chapter notebooks.

Usage:
    python notebooks/build_notebooks.py              # build and execute all 19 chapter notebooks
    python notebooks/build_notebooks.py 03 11        # build and execute selected prefixes
    python notebooks/build_notebooks.py --no-run     # write without executing
    python notebooks/build_notebooks.py --check      # verify stored .ipynb files match generator
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _chapters_00_09 import CHAPTERS_00_09  # noqa: E402
from _chapters_10_18 import CHAPTERS_10_18  # noqa: E402
from _exercises import EXERCISES  # noqa: E402
from _helpers import colab_badge, execute_and_write, md, setup_cell, verify_notebook_sync  # noqa: E402,F401

NOTEBOOKS: dict[str, list] = dict(sorted({**CHAPTERS_00_09, **CHAPTERS_10_18}.items()))


def build_chapter_cells(name: str) -> list:
    """Return a fresh copy of the cells for chapter ``name``."""
    if name not in NOTEBOOKS:
        raise KeyError(f"Unknown chapter {name!r}.")
    if name not in EXERCISES or len(EXERCISES[name]) != 3:
        raise ValueError(f"Chapter {name!r} must have 3 canonical exercises in _exercises.py.")
    return [c.copy() for c in NOTEBOOKS[name]]


def write_all(*, run: bool = True, check: bool = False, only=()) -> None:
    prefixes = tuple(only)
    for name in NOTEBOOKS:
        if prefixes and not name.startswith(prefixes):
            continue
        cells = build_chapter_cells(name)
        out_path = HERE / f"{name}.ipynb"
        id_prefix = f"ch{name[:2]}"
        if check:
            verify_notebook_sync(cells, out_path, id_prefix)
        else:
            execute_and_write(cells, out_path, id_prefix, run=run)
    if check:
        print(f"OK: verified {len(NOTEBOOKS) if not prefixes else len(prefixes)} chapter notebook(s) in sync.")


if __name__ == "__main__":
    args = sys.argv[1:]
    write_all(
        run="--no-run" not in args,
        check="--check" in args,
        only=[a for a in args if not a.startswith("--")],
    )
