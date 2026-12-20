"""Shared helpers: strict numeric input validation, paired NaN masking, and pretty tables."""

from __future__ import annotations

import numbers

import numpy as np

__all__ = [
    "as_1d",
    "as_2d",
    "as_int_param",
    "as_paired_1d",
    "as_real_float",
    "check_alpha",
    "check_conf",
    "table",
]


def _reject_bool_complex(raw: np.ndarray, name: str) -> None:
    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError(f"{name} must be numeric, not boolean.")
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued, not complex.")
    if raw.dtype == object and any(isinstance(v, (bool, np.bool_, complex)) for v in raw.ravel()):
        raise TypeError(f"{name} must contain real numeric values, not boolean or complex elements.")


def as_real_float(val, name: str = "value") -> float:
    """Validate and return a finite real scalar float (rejecting booleans, complex values, NaN, and inf)."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not boolean.")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex.")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number.") from exc
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return 0.0 if f == 0.0 else f


def as_int_param(val, name: str = "n", min_val: int | None = None) -> int:
    """Validate an integer parameter (rejecting booleans and non-integral floats)."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not boolean.")
    if isinstance(val, numbers.Integral):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        if not np.isfinite(val) or float(val) != int(val):
            raise TypeError(f"{name} must be an exact integer, got {val!r}.")
        iv = int(val)
    else:
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}.")
    return iv


def as_1d(x, name: str = "x", min_n: int = 1, *, allow_nan: bool = True) -> np.ndarray:
    """Convert to a 1D float64 array, rejecting bool/complex/inf, optionally dropping NaNs, and checking length."""
    raw = np.asarray(x)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float).ravel()
    if np.isinf(arr).any():
        raise ValueError(f"{name} must not contain infinite values.")
    if allow_nan:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        raise ValueError(f"{name} must not contain NaN values.")
    if arr.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} non-missing values, got {arr.size}.")
    return arr


def as_paired_1d(
    x,
    y,
    x_name: str = "x",
    y_name: str = "y",
    min_n: int = 2,
    weights=None,
):
    """Convert paired 1D arrays, dropping rows where either value (or weight) is NaN without row misalignment."""
    rx = np.asarray(x)
    ry = np.asarray(y)
    _reject_bool_complex(rx, x_name)
    _reject_bool_complex(ry, y_name)
    ax = np.asarray(rx, dtype=float).ravel()
    ay = np.asarray(ry, dtype=float).ravel()
    if ax.size != ay.size:
        raise ValueError(f"{x_name} and {y_name} must have the same length ({ax.size} != {ay.size}).")
    if np.isinf(ax).any() or np.isinf(ay).any():
        raise ValueError(f"{x_name} and {y_name} must not contain infinite values.")
    mask = ~(np.isnan(ax) | np.isnan(ay))
    if weights is not None:
        rw = np.asarray(weights)
        _reject_bool_complex(rw, "weights")
        aw = np.asarray(rw, dtype=float).ravel()
        if aw.size != ax.size:
            raise ValueError(f"weights must have the same length as {x_name} ({aw.size} != {ax.size}).")
        if np.isinf(aw).any():
            raise ValueError("weights must not contain infinite values.")
        mask &= ~np.isnan(aw)
        ax, ay, aw = ax[mask], ay[mask], aw[mask]
        if ax.size < min_n:
            raise ValueError(f"Paired ({x_name}, {y_name}) needs at least {min_n} complete pairs, got {ax.size}.")
        return ax, ay, aw
    ax, ay = ax[mask], ay[mask]
    if ax.size < min_n:
        raise ValueError(f"Paired ({x_name}, {y_name}) needs at least {min_n} complete pairs, got {ax.size}.")
    return ax, ay


def as_2d(X, name: str = "X", *, min_rows: int = 1, min_cols: int = 1) -> np.ndarray:
    """Convert to a finite 2D float64 array, rejecting booleans, complex values, NaN, and inf."""
    raw = np.asarray(X)
    _reject_bool_complex(raw, name)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got {arr.ndim}D.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite numeric values.")
    if arr.shape[0] < min_rows or arr.shape[1] < min_cols:
        raise ValueError(
            f"{name} must have shape >= ({min_rows}, {min_cols}), got {arr.shape}."
        )
    return arr


def check_conf(conf: float) -> float:
    c = as_real_float(conf, "conf")
    if not 0.0 < c < 1.0:
        raise ValueError("Confidence level must be strictly between 0 and 1 (e.g. 0.95).")
    return c


def check_alpha(alpha: float, name: str = "alpha") -> float:
    a = as_real_float(alpha, name)
    if not 0.0 < a < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1 (e.g. 0.05).")
    return a


def table(headers, rows, floatfmt: str = ".4g") -> str:
    """Format rows as a plain-text table (right-aligned numbers, eliminating negative zero)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "nan"
            fv = 0.0 if float(v) == 0.0 else float(v)
            s = format(fv, floatfmt)
            return s[1:] if s.startswith("-0") and float(s) == 0.0 else s
        return str(v)

    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(str(h)), *(len(c[i]) for c in cells)) if cells else len(str(h)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).rjust(w) for h, w in zip(headers, widths))
    out = [line, "-" * len(line)]
    out += ["  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in cells]
    return "\n".join(out)
