"""Shared helpers: input validation and pretty tables."""

from __future__ import annotations

import numpy as np


def as_1d(x, name: str = "x", min_n: int = 1) -> np.ndarray:
    """Convert to a 1D float array, dropping NaNs, and check its length."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    if arr.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} non-missing values, got {arr.size}.")
    return arr


def check_conf(conf: float) -> float:
    if not 0.0 < conf < 1.0:
        raise ValueError("Confidence level must be between 0 and 1 (e.g. 0.95).")
    return float(conf)


def table(headers, rows, floatfmt: str = ".4g") -> str:
    """Format rows as a plain-text table (right-aligned numbers)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(str(h)), *(len(c[i]) for c in cells)) if cells else len(str(h)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    out = [line, "-" * len(line)]
    out += ["  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in cells]
    return "\n".join(out)
