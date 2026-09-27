"""Design of experiments: factorial, fractional-factorial and response-surface designs and analysis.

Coded units: low = -1, high = +1. Runs are in standard (Yates) order: the first factor
alternates fastest.

>>> from engstat import doe
>>> d = doe.full_factorial(3)
>>> d.shape
(8, 3)
>>> doe.fractional_factorial(4, {"D": "ABC"})[:, 3].tolist()
[-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0]
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._common import table
from .regression import ols

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 'I' is skipped: it denotes the identity in defining relations


def full_factorial(k: int) -> np.ndarray:
    """2^k full factorial in coded units, standard order."""
    runs = np.array(list(itertools.product([-1.0, 1.0], repeat=k)))
    return runs[:, ::-1]  # make the first factor alternate fastest


def fractional_factorial(k: int, generators: dict[str, str]) -> np.ndarray:
    """2^(k-p) fraction. ``generators`` define the added factors, e.g. {"D": "ABC"} gives D = ABC
    (resolution IV for k = 4). The base factors are the first k - p letters."""
    p = len(generators)
    base = full_factorial(k - p)
    cols = {LETTERS[i]: base[:, i] for i in range(k - p)}
    for new, word in generators.items():
        col = np.ones(base.shape[0])
        for ch in word.upper():
            col = col * cols[ch]
        cols[new.upper()] = col
    return np.column_stack([cols[LETTERS[i]] for i in range(k)])


def interaction_columns(design: np.ndarray, names=None, max_order: int | None = None) -> dict[str, np.ndarray]:
    """All main-effect and interaction contrast columns of a two-level design."""
    k = design.shape[1]
    names = list(names) if names is not None else list(LETTERS[:k])
    max_order = max_order or k
    cols = {}
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(range(k), order):
            cols["".join(names[i] for i in combo)] = np.prod(design[:, combo], axis=1)
    return cols


@dataclass
class EffectsResult:
    effects: dict[str, float]
    pse: float  # Lenth's pseudo standard error
    me: float  # margin of error (individual)
    sme: float  # simultaneous margin of error

    def significant(self, simultaneous: bool = False) -> list[str]:
        limit = self.sme if simultaneous else self.me
        return [k for k, v in self.effects.items() if abs(v) > limit]

    def __str__(self) -> str:
        rows = sorted(((k, v, "*" if abs(v) > self.me else "") for k, v in self.effects.items()),
                      key=lambda r: -abs(r[1]))
        return (table(["effect", "estimate", f"|est| > ME ({self.me:.3g})"], rows)
                + f"\nLenth PSE = {self.pse:.4g}, ME = {self.me:.4g}, SME = {self.sme:.4g}")


def effects(design: np.ndarray, y, names=None, alpha: float = 0.05) -> EffectsResult:
    """Effect estimates (high mean - low mean) of a two-level design, with Lenth's method for
    unreplicated experiments: PSE, margin of error ME and simultaneous margin of error SME."""
    y = np.asarray(y, dtype=float).ravel()
    n = design.shape[0]
    if y.size % n:
        raise ValueError("Length of y must be a multiple of the number of runs (replicates stacked).")
    reps = y.size // n
    D = np.tile(design, (reps, 1))
    est = {name: float(2 * np.mean(col * y)) for name, col in interaction_columns(D, names).items()}
    vals = np.abs(np.array(list(est.values())))
    s0 = 1.5 * np.median(vals)
    pse = 1.5 * np.median(vals[vals < 2.5 * s0])
    m = len(est)
    d = m / 3
    me = stats.t.ppf(1 - alpha / 2, d) * pse
    gamma = (1 + (1 - alpha) ** (1 / m)) / 2
    sme = stats.t.ppf(gamma, d) * pse
    return EffectsResult(est, float(pse), float(me), float(sme))


def central_composite(k: int, alpha: str | float = "rotatable", center: int = 4, face: bool = False) -> np.ndarray:
    """Central composite design: 2^k factorial + 2k axial points + ``center`` centre points.
    ``alpha`` = 'rotatable' ((2^k)^(1/4)), 'face' (1.0) or a number."""
    a = 1.0 if (face or alpha == "face") else ((2**k) ** 0.25 if alpha == "rotatable" else float(alpha))
    axial = np.vstack([s * a * np.eye(k)[i] for i in range(k) for s in (-1, 1)])
    return np.vstack([full_factorial(k), axial, np.zeros((center, k))])


def box_behnken(k: int, center: int = 3) -> np.ndarray:
    """Box-Behnken design (k >= 3): +/-1 on each pair of factors with the others at 0."""
    if k < 3:
        raise ValueError("Box-Behnken designs need at least 3 factors.")
    runs = []
    for i, j in itertools.combinations(range(k), 2):
        for si, sj in itertools.product((-1, 1), repeat=2):
            r = np.zeros(k)
            r[i], r[j] = si, sj
            runs.append(r)
    return np.vstack([np.array(runs), np.zeros((center, k))])


@dataclass
class ResponseSurface:
    fit: object
    names: list
    b: np.ndarray  # linear coefficients
    B: np.ndarray  # symmetric matrix of quadratic coefficients
    stationary_point: np.ndarray
    stationary_value: float
    eigenvalues: np.ndarray

    @property
    def nature(self) -> str:
        scale = max(np.max(np.abs(self.eigenvalues)), 1e-300)
        if np.min(np.abs(self.eigenvalues)) <= 1e-6 * scale:
            return "ridge"
        if np.all(self.eigenvalues < 0):
            return "maximum"
        if np.all(self.eigenvalues > 0):
            return "minimum"
        return "saddle point"

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.fit.predict(_quadratic_terms(X)[0])


def _quadratic_terms(X):
    k = X.shape[1]
    cols, names = [], []
    for i in range(k):
        cols.append(X[:, i])
        names.append(f"x{i + 1}")
    for i in range(k):
        cols.append(X[:, i] ** 2)
        names.append(f"x{i + 1}^2")
    for i, j in itertools.combinations(range(k), 2):
        cols.append(X[:, i] * X[:, j])
        names.append(f"x{i + 1}*x{j + 1}")
    return np.column_stack([np.ones(X.shape[0]), *cols]), ["intercept", *names]


def response_surface(X, y) -> ResponseSurface:
    """Fit a full second-order model and locate/classify its stationary point (canonical analysis)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    k = X.shape[1]
    Z, names = _quadratic_terms(X)
    fit = ols(Z[:, 1:], y, names[1:])
    c = fit.coef
    b = c[1 : k + 1]
    B = np.diag(c[k + 1 : 2 * k + 1])
    for idx, (i, j) in enumerate(itertools.combinations(range(k), 2)):
        B[i, j] = B[j, i] = c[2 * k + 1 + idx] / 2
    eig = np.linalg.eigvalsh(B)
    if np.min(np.abs(eig)) <= 1e-6 * max(np.max(np.abs(eig)), 1e-300):
        warnings.warn("The quadratic surface is a (near) stationary RIDGE: the optimum is not a single point. "
                      "Returning the stationary point closest to the design centre; explore along the ridge.",
                      RuntimeWarning, stacklevel=2)
        xs = -0.5 * np.linalg.lstsq(B, b, rcond=1e-6)[0]
    else:
        xs = -0.5 * np.linalg.solve(B, b)
    ys = float(c[0] + 0.5 * xs @ b)
    return ResponseSurface(fit, names, b, B, xs, ys, eig)


def to_natural(coded, low, high):
    """Convert coded units (-1..+1) to natural units given the low and high levels."""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return (low + high) / 2 + np.asarray(coded, dtype=float) * (high - low) / 2
