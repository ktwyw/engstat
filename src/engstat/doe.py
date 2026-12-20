"""Design of experiments: factorial, fractional-factorial, and response-surface designs and analysis.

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
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._common import _reject_bool_complex, as_1d, as_2d, as_int_param, as_real_float, check_alpha, table
from .regression import _compute_t_and_p, ols

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 'I' is skipped: it denotes the identity in defining relations

__all__ = [
    "EffectsResult",
    "LETTERS",
    "ResponseSurface",
    "box_behnken",
    "central_composite",
    "effects",
    "fractional_factorial",
    "full_factorial",
    "interaction_columns",
    "response_surface",
    "to_coded",
    "to_natural",
]

# Box and Behnken (1960, Technometrics 2(4), 455-475) three-factor block templates for k = 6 (Table 5,
# 48 factorial runs) and k = 7 (Table 6, 56 factorial runs).
_BBD_BLOCKS_6 = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5))
_BBD_BLOCKS_7 = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (0, 4, 5), (1, 5, 6), (0, 2, 6))


def full_factorial(k: int) -> np.ndarray:
    """2^k full factorial in coded units (-1, +1), standard Yates order."""
    k_int = as_int_param(k, "k", min_val=1)
    if k_int > 20:
        raise ValueError("k must be <= 20 to avoid excessive memory allocation (2^k runs).")
    runs = np.array(list(itertools.product([-1.0, 1.0], repeat=k_int)), dtype=float)
    return runs[:, ::-1]


def fractional_factorial(k: int, generators: dict[str, str]) -> np.ndarray:
    """2^(k-p) fractional factorial. ``generators`` define the added factors, e.g. ``{"D": "ABC"}``
    or ``{"D": "-ABC"}`` (resolution IV for k = 4). Base factors are the first k - p letters.
    """
    k_int = as_int_param(k, "k", min_val=2)
    if k_int > len(LETTERS):
        raise ValueError(f"k must be <= {len(LETTERS)}.")
    if not isinstance(generators, dict) or len(generators) == 0:
        raise ValueError("generators must be a non-empty dictionary mapping added factors to base words.")
    p = len(generators)
    if p >= k_int:
        raise ValueError("Number of generators p must be strictly less than total factors k.")
    n_base = k_int - p
    if n_base > 20:
        raise ValueError("Base factorial size k - p must be <= 20.")

    base_letters = set(LETTERS[:n_base])
    expected_added = set(LETTERS[n_base:k_int])
    norm_gens: dict[str, str] = {}
    for raw_key, raw_word in generators.items():
        if not isinstance(raw_key, str) or not isinstance(raw_word, str):
            raise ValueError("Generator factor names and defining words must be strings.")
        key = raw_key.strip().upper()
        norm_gens[key] = raw_word.strip()

    if set(norm_gens.keys()) != expected_added:
        exp_str = ", ".join(sorted(expected_added))
        raise ValueError(f"generators keys must define the added factors {{{exp_str}}}.")

    base = full_factorial(n_base)
    cols = {LETTERS[i]: base[:, i] for i in range(n_base)}
    for new, word in norm_gens.items():
        sign = 1.0
        body = word
        if body.startswith("-"):
            sign = -1.0
            body = body[1:].strip()
        elif body.startswith("+"):
            body = body[1:].strip()
        body = body.upper()
        if not body:
            raise ValueError(f"Generator word for factor '{new}' must not be empty.")
        col = np.full(base.shape[0], sign, dtype=float)
        for ch in body:
            if ch not in base_letters:
                base_str = ", ".join(LETTERS[:n_base])
                raise ValueError(
                    f"Generator '{new} = {word}' references '{ch}', which is not among base factors ({base_str})."
                )
            col = col * cols[ch]
        cols[new] = col
    return np.column_stack([cols[LETTERS[i]] for i in range(k_int)])


def interaction_columns(design: np.ndarray, names=None, max_order: int | None = None) -> dict[str, np.ndarray]:
    """All main-effect and interaction contrast columns of a two-level design."""
    D = as_2d(design, "design", min_rows=2, min_cols=1)
    k = D.shape[1]
    if names is None:
        if k > len(LETTERS):
            raise ValueError(f"Provide explicit factor names when k > {len(LETTERS)}.")
        names_list = list(LETTERS[:k])
    else:
        names_list = [str(nm) for nm in names]
        if len(names_list) != k:
            raise ValueError(f"names length ({len(names_list)}) must match design columns ({k}).")
    order_lim = k if max_order is None else as_int_param(max_order, "max_order", min_val=1)
    order_lim = min(order_lim, k)
    cols = {}
    for order in range(1, order_lim + 1):
        for combo in itertools.combinations(range(k), order):
            cols["".join(names_list[i] for i in combo)] = np.prod(D[:, combo], axis=1)
    return cols


@dataclass
class EffectsResult:
    effects: dict[str, float]
    pse: float  # Lenth's pseudo standard error
    me: float  # margin of error (individual)
    sme: float  # simultaneous margin of error
    aliases: dict[str, list[str]] = field(default_factory=dict)

    def significant(self, simultaneous: bool = False) -> list[str]:
        limit = self.sme if simultaneous else self.me
        return [k for k, v in self.effects.items() if abs(v) > limit]

    def summary(self) -> str:
        has_aliases = any(len(v) > 1 for v in self.aliases.values())
        if has_aliases:
            rows = sorted(
                (
                    (k, " ".join(self.aliases.get(k, [k])), v, "*" if abs(v) > self.me else "")
                    for k, v in self.effects.items()
                ),
                key=lambda r: -abs(r[2]),
            )
            headers = ["effect", "alias chain", "estimate", f"|est| > ME ({self.me:.3g})"]
        else:
            rows = sorted(
                ((k, v, "*" if abs(v) > self.me else "") for k, v in self.effects.items()),
                key=lambda r: -abs(r[1]),
            )
            headers = ["effect", "estimate", f"|est| > ME ({self.me:.3g})"]
        return (
            table(headers, rows)
            + f"\nLenth PSE = {self.pse:.4g}, ME = {self.me:.4g}, SME = {self.sme:.4g}"
        )

    def __str__(self) -> str:
        return self.summary()


def _validate_coded_two_level(design: np.ndarray) -> np.ndarray:
    """Validate that design consists of coded {-1, +1} orthogonal factorial runs plus optional (0, ..., 0) centers."""
    D = as_2d(design, "design", min_rows=2, min_cols=1)
    rounded = np.round(D)
    if not np.all(np.isclose(D, rounded, atol=1e-12)) or not np.all(np.isin(rounded, [-1.0, 0.0, 1.0])):
        raise ValueError(
            "effects requires a coded two-level factorial design in {-1, 0, +1}; "
            "convert natural units with doe.to_coded first."
        )
    D_clean = rounded.astype(float)
    is_center = np.all(D_clean == 0.0, axis=1)
    is_corner = np.all(np.abs(D_clean) == 1.0, axis=1)
    if not np.all(is_center | is_corner):
        raise ValueError(
            "Every run in effects must be either a coded two-level corner point (+/-1, ..., +/-1) "
            "or a center point (0, ..., 0)."
        )
    corners = D_clean[is_corner]
    n_fact = corners.shape[0]
    if n_fact < 2:
        raise ValueError("Design must contain at least two factorial corner runs.")
    if not np.all(np.sum(corners, axis=0) == 0.0):
        raise ValueError("Coded factorial columns must be balanced (equal numbers of -1 and +1 runs).")
    k = D_clean.shape[1]
    if not np.allclose(corners.T @ corners, n_fact * np.eye(k)):
        raise ValueError("Main-effect columns of the factorial design must be mutually orthogonal.")
    return D_clean


def effects(
    design: np.ndarray,
    y,
    names=None,
    alpha: float = 0.05,
    *,
    factor_names=None,
) -> EffectsResult:
    """Effect estimates (high mean - low mean) of a coded two-level design, with Lenth's method for
    unreplicated experiments: PSE, margin of error ME, and simultaneous margin of error SME.

    In fractional-factorial designs, aliased contrast columns (identical up to sign on corner runs)
    are deduplicated onto their lowest-order canonical contrast and recorded in ``aliases`` so that
    Lenth's ``m``, ``d = m / 3``, ``PSE``, ``ME``, and ``SME`` use only independent contrasts.
    """
    if names is not None and factor_names is not None:
        raise ValueError("Pass either names or factor_names, not both.")
    eff_names = factor_names if names is None else names
    alpha_f = check_alpha(alpha)
    D_clean = _validate_coded_two_level(design)
    y_arr = as_1d(y, "y", min_n=D_clean.shape[0], allow_nan=False)
    n = D_clean.shape[0]
    if y_arr.size % n != 0:
        raise ValueError("Length of y must be a multiple of the number of runs (replicates stacked).")
    reps = y_arr.size // n

    y_med = float(np.median(y_arr))
    y_shifted = y_arr - y_med

    is_corner_clean = np.all(np.abs(D_clean) == 1.0, axis=1)
    est: dict[str, float] = {}
    aliases: dict[str, list[str]] = {}
    seen_corners: list[tuple[str, np.ndarray]] = []

    for name, col_clean in interaction_columns(D_clean, eff_names).items():
        col_corners = col_clean[is_corner_clean]
        # Skip interaction columns aliased with +/-I (non-zero corner sum) or zero norm.
        if col_corners.size == 0 or abs(float(np.sum(col_corners))) > 0.5:
            continue
        matched_key: str | None = None
        for canon_name, prev_corners in seen_corners:
            if np.allclose(col_corners, prev_corners):
                aliases[canon_name].append(f"+{name}")
                matched_key = canon_name
                break
            if np.allclose(col_corners, -prev_corners):
                aliases[canon_name].append(f"-{name}")
                matched_key = canon_name
                break
        if matched_key is not None:
            continue

        seen_corners.append((name, col_corners))
        aliases[name] = [name]
        col = np.tile(col_clean, reps) if reps > 1 else col_clean
        denom = float(col @ col)
        if denom == 0.0:
            continue
        est[name] = float(2.0 * float(col @ y_shifted) / denom)

    if not est:
        raise ValueError("Design yields no estimable zero-sum factorial contrasts.")

    vals = np.abs(np.array(list(est.values()), dtype=float))
    s0 = float(1.5 * np.median(vals))
    if s0 == 0.0:
        pse = 0.0
    else:
        trimmed = vals[vals < 2.5 * s0]
        pse = float(1.5 * np.median(trimmed)) if trimmed.size > 0 else s0
    m = len(est)
    d = m / 3.0
    me = float(stats.t.isf(alpha_f / 2.0, d)) * pse
    gamma = (1.0 + (1.0 - alpha_f) ** (1.0 / m)) / 2.0
    sme = float(stats.t.ppf(gamma, d)) * pse
    return EffectsResult(est, float(pse), float(me), float(sme), aliases=aliases)


def central_composite(
    k: int,
    alpha: str | float = "rotatable",
    center: int = 4,
    face: bool = False,
) -> np.ndarray:
    """Central composite design: 2^k factorial + 2k axial points + ``center`` centre points.

    ``alpha`` = 'rotatable' ((2^k)^(1/4)), 'face' (1.0), or a positive number.
    """
    k_int = as_int_param(k, "k", min_val=2)
    if k_int > 20:
        raise ValueError("k must be <= 20.")
    c_int = as_int_param(center, "center", min_val=0)
    if not isinstance(face, (bool, np.bool_)):
        raise TypeError("face must be a boolean.")

    if face or (isinstance(alpha, str) and alpha.lower() == "face"):
        a = 1.0
    elif isinstance(alpha, str):
        if alpha.lower() == "rotatable":
            a = float((2**k_int) ** 0.25)
        else:
            raise ValueError("alpha must be 'rotatable', 'face', or a positive real number.")
    else:
        a = as_real_float(alpha, "alpha")
        if a <= 0.0:
            raise ValueError("alpha must be strictly positive.")

    axial = np.vstack([s * a * np.eye(k_int)[i] for i in range(k_int) for s in (-1.0, 1.0)])
    parts = [full_factorial(k_int), axial]
    if c_int > 0:
        parts.append(np.zeros((c_int, k_int), dtype=float))
    return np.vstack(parts)


def box_behnken(k: int, center: int = 3) -> np.ndarray:
    """Box-Behnken design (3 <= k <= 7, Box and Behnken 1960): three-level incomplete factorial + center runs."""
    k_int = as_int_param(k, "k")
    if not 3 <= k_int <= 7:
        raise ValueError("Box-Behnken designs are supported for 3 <= k <= 7 factors.")
    c_int = as_int_param(center, "center", min_val=1)

    runs = []
    if k_int <= 5:
        for i, j in itertools.combinations(range(k_int), 2):
            for si, sj in itertools.product((-1.0, 1.0), repeat=2):
                r = np.zeros(k_int, dtype=float)
                r[i], r[j] = si, sj
                runs.append(r)
    else:
        blocks = _BBD_BLOCKS_6 if k_int == 6 else _BBD_BLOCKS_7
        cube = full_factorial(3)
        for triplet in blocks:
            for corner in cube:
                r = np.zeros(k_int, dtype=float)
                r[list(triplet)] = corner
                runs.append(r)

    return np.vstack([np.array(runs, dtype=float), np.zeros((c_int, k_int), dtype=float)])


@dataclass
class ResponseSurface:
    fit: object
    names: list
    b: np.ndarray  # linear coefficients in X's units
    B: np.ndarray  # symmetric matrix of quadratic coefficients in X's units
    stationary_point: np.ndarray
    stationary_value: float
    eigenvalues: np.ndarray
    _ridge_tol: float = 0.0
    _code_transform: tuple | None = None

    @property
    def intercept(self) -> float:
        return float(self.fit.coef[0])

    @property
    def linear(self) -> np.ndarray:
        return self.b

    @property
    def quadratic(self) -> np.ndarray:
        return self.B

    @property
    def nature(self) -> str:
        tol = (
            self._ridge_tol
            if self._ridge_tol > 0.0
            else 1e-6 * max(float(np.max(np.abs(self.eigenvalues))), 1e-300)
        )
        if float(np.min(np.abs(self.eigenvalues))) <= tol:
            return "ridge"
        if np.all(self.eigenvalues < 0.0):
            return "maximum"
        if np.all(self.eigenvalues > 0.0):
            return "minimum"
        return "saddle point"

    def predict(self, X):
        raw = np.asarray(X)
        _reject_bool_complex(raw, "X")
        arr = np.asarray(raw, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("X must contain only finite numeric values.")
        if arr.ndim > 2:
            raise ValueError(f"X must be a 1D or 2D array, got {arr.ndim}D.")
        X_2d = np.atleast_2d(arr)
        if X_2d.shape[1] != self.b.size:
            raise ValueError(
                f"X must have {self.b.size} columns matching the fitted factors, got {X_2d.shape[1]}."
            )
        if self._code_transform is not None:
            m, h, coef_u = self._code_transform
            U_new = (X_2d - m[None, :]) / h[None, :]
            return _quadratic_terms(U_new)[0] @ coef_u
        return self.fit.predict(_quadratic_terms(X_2d)[0])

    def summary(self) -> str:
        pts = ", ".join(f"{v:.4g}" for v in self.stationary_point)
        eigs = ", ".join(f"{v:.4g}" for v in self.eigenvalues)
        head = (
            f"Second-order response surface ({self.nature})\n"
            f"  stationary point = [{pts}], predicted response = {self.stationary_value:.6g}\n"
            f"  canonical eigenvalues = [{eigs}]"
        )
        fit_summary = self.fit.summary() if hasattr(self.fit, "summary") else str(self.fit)
        return f"{head}\n\n{fit_summary}"

    def __str__(self) -> str:
        return self.summary()


def _quadratic_terms(X: np.ndarray):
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
    return np.column_stack([np.ones(X.shape[0], dtype=float), *cols]), ["intercept", *names]


def response_surface(X, y) -> ResponseSurface:
    """Fit a full second-order model and locate/classify its stationary point (canonical analysis)."""
    X_arr = as_2d(X, "X", min_rows=1, min_cols=1)
    y_arr = as_1d(y, "y", min_n=1, allow_nan=False)
    if X_arr.shape[0] != y_arr.size:
        raise ValueError("X and y have different numbers of rows.")
    k = X_arr.shape[1]
    p = 1 + 2 * k + (k * (k - 1)) // 2
    if X_arr.shape[0] <= p:
        raise ValueError(f"Need more runs ({X_arr.shape[0]}) than second-order parameters ({p}).")

    x_min = np.min(X_arr, axis=0)
    x_max = np.max(X_arr, axis=0)
    m_raw = 0.5 * (x_min + x_max)
    h_raw = 0.5 * (x_max - x_min)
    if np.any(h_raw <= 0.0):
        raise ValueError("Every factor column in X must vary across at least two distinct levels.")

    # Keep exact coded units if X is already a centered dimensionless design; otherwise code to [-1, +1].
    already_coded = bool(np.all(np.abs(m_raw) <= 1e-12) and np.all((h_raw >= 0.5) & (h_raw <= 4.0)))
    if already_coded:
        m = np.zeros(k, dtype=float)
        h = np.ones(k, dtype=float)
        U = X_arr
    else:
        m = m_raw
        h = h_raw
        U = (X_arr - m[None, :]) / h[None, :]

    Z_u, names = _quadratic_terms(U)
    fit = ols(Z_u[:, 1:], y_arr, names[1:])
    coef_u = fit.coef.copy()
    cov_u = fit.cov.copy()

    b_u = coef_u[1 : k + 1]
    B_u = np.diag(coef_u[k + 1 : 2 * k + 1]).astype(float)
    for idx, (i, j) in enumerate(itertools.combinations(range(k), 2)):
        B_u[i, j] = B_u[j, i] = 0.5 * coef_u[2 * k + 1 + idx]

    eig_u = np.linalg.eigvalsh(B_u)
    y_med = float(np.median(y_arr))
    dy = y_arr - y_med
    dy_max = float(np.max(np.abs(dy)))
    if dy_max == 0.0:
        y_sd = 0.0
    else:
        u_dy = dy / dy_max
        y_sd = float(dy_max * np.sqrt(np.sum((u_dy - np.mean(u_dy)) ** 2) / (y_arr.size - 1)))

    ref_scale = max(
        float(np.max(np.abs(eig_u))),
        float(np.linalg.norm(b_u)),
        y_sd,
        1e-12 * max(abs(float(coef_u[0])), 1.0),
    )
    ridge_tol = 1e-6 * ref_scale

    if float(np.min(np.abs(eig_u))) <= ridge_tol:
        warnings.warn(
            "The quadratic surface is a (near) stationary RIDGE: the optimum is not a single point. "
            "Returning the stationary point closest to the design centre; explore along the ridge.",
            RuntimeWarning,
            stacklevel=2,
        )
        u_s = -0.5 * np.linalg.lstsq(B_u, b_u, rcond=1e-6)[0]
    else:
        u_s = -0.5 * np.linalg.solve(B_u, b_u)

    ys = float(coef_u[0] + u_s @ b_u + u_s @ B_u @ u_s)
    xs = m + h * u_s

    if already_coded:
        b_x = b_u
        B_x = B_u
    else:
        B_x = B_u / np.outer(h, h)
        B_x = 0.5 * (B_x + B_x.T)
        b_x = (b_u / h) - 2.0 * (B_x @ m)

        # Map LinearFit coefficients and covariance back to natural quadratic basis [1, x_i, x_i^2, x_i*x_j]
        fit._center_info = None
        with np.errstate(over="ignore", invalid="ignore"):
            Z_x, _ = _quadratic_terms(X_arr)
            T = np.zeros((p, p), dtype=float)
            T[0, 0] = 1.0
            for i in range(k):
                T[0, 1 + i] = -m[i] / h[i]
                T[1 + i, 1 + i] = 1.0 / h[i]

                T[0, 1 + k + i] = (m[i] / h[i]) ** 2
                T[1 + i, 1 + k + i] = -2.0 * m[i] / (h[i] ** 2)
                T[1 + k + i, 1 + k + i] = 1.0 / (h[i] ** 2)

            for idx, (i, j) in enumerate(itertools.combinations(range(k), 2)):
                col = 1 + 2 * k + idx
                denom = h[i] * h[j]
                T[0, col] = (m[i] * m[j]) / denom
                T[1 + i, col] = -m[j] / denom
                T[1 + j, col] = -m[i] / denom
                T[col, col] = 1.0 / denom

        if np.isfinite(Z_x).all() and np.isfinite(T).all():
            with np.errstate(over="ignore", invalid="ignore"):
                coef_x = T @ coef_u
                cov_x = T @ cov_u @ T.T
                xtx_inv_x = T @ fit._xtx_inv @ T.T
            if np.isfinite(coef_x).all() and np.isfinite(cov_x).all():
                fit.X = Z_x
                fit.coef = coef_x
                fit.cov = 0.5 * (cov_x + cov_x.T)
                if np.isfinite(xtx_inv_x).all():
                    fit._xtx_inv = 0.5 * (xtx_inv_x + xtx_inv_x.T)
                fit.se = np.sqrt(np.maximum(0.0, np.diag(fit.cov)))
                fit.t, fit.p_values = _compute_t_and_p(fit.coef, fit.se, fit.df_resid)

    return ResponseSurface(
        fit=fit,
        names=names,
        b=b_x,
        B=B_x,
        stationary_point=xs,
        stationary_value=ys,
        eigenvalues=eig_u,
        _ridge_tol=ridge_tol,
        _code_transform=(m, h, coef_u),
    )


def _check_level_bounds(arr, low, high, arr_name: str):
    r_arr = np.asarray(arr)
    r_low = np.asarray(low)
    r_high = np.asarray(high)
    _reject_bool_complex(r_arr, arr_name)
    _reject_bool_complex(r_low, "low")
    _reject_bool_complex(r_high, "high")
    f_arr = np.asarray(r_arr, dtype=float)
    f_low = np.asarray(r_low, dtype=float)
    f_high = np.asarray(r_high, dtype=float)
    if not (np.isfinite(f_arr).all() and np.isfinite(f_low).all() and np.isfinite(f_high).all()):
        raise ValueError(f"{arr_name}, low, and high must contain only finite numeric values.")
    if np.any(f_high <= f_low):
        raise ValueError("high must be strictly greater than low.")
    return f_arr, f_low, f_high


def to_natural(coded, low, high):
    """Convert coded units (-1..+1) to natural units given the low and high factor levels."""
    f_coded, f_low, f_high = _check_level_bounds(coded, low, high, "coded")
    return 0.5 * (f_low + f_high) + f_coded * (0.5 * (f_high - f_low))


def to_coded(natural, low, high):
    """Convert natural factor units to dimensionless coded units (-1 at ``low``, +1 at ``high``)."""
    f_nat, f_low, f_high = _check_level_bounds(natural, low, high, "natural")
    return (f_nat - 0.5 * (f_low + f_high)) / (0.5 * (f_high - f_low))
