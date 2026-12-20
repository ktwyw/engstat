"""Linear and nonlinear regression with full statistical inference.

* :func:`ols` / :func:`linear` / :func:`polynomial` return a :class:`LinearFit` with coefficients,
  standard errors, t and p values, confidence intervals, the ANOVA table, R^2, confidence and
  prediction bands, and diagnostics (leverage, studentized residuals, Cook's distance, VIF,
  Durbin-Watson). Solved by equilibrated SVD, reproducing NIST StRD Longley certified values.
* :class:`Calibration` - calibration curves with inverse prediction (delta and Fieller), LOD and LOQ (ICH Q2).
* :func:`nonlinear` - nonlinear least squares with parameter confidence intervals and bands.
* :func:`deming` - Deming regression for comparing two measurement methods (errors in x and y).

>>> from engstat import regression as rg
>>> fit = rg.linear([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1])
>>> fit.coef.round(3).tolist()
[0.05, 1.99]
>>> round(fit.r2, 4)
0.9973
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from ._common import _reject_bool_complex, as_1d, as_2d, as_int_param, as_paired_1d, as_real_float, check_conf, table

__all__ = [
    "Calibration",
    "DemingFit",
    "LinearFit",
    "NonlinearFit",
    "deming",
    "linear",
    "nonlinear",
    "ols",
    "polynomial",
]


def _safe_col_equilibrate(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale columns of A to unit Euclidean norm without overflow or underflow across 1e-200..1e200."""
    col_max = np.max(np.abs(A), axis=0)
    if np.any(col_max == 0.0):
        raise np.linalg.LinAlgError("Design matrix is rank deficient (zero or constant column).")
    A_unit_max = A / col_max[None, :]
    col_unit_norm = np.sqrt(np.sum(A_unit_max * A_unit_max, axis=0))
    if np.any(col_unit_norm == 0.0):
        raise np.linalg.LinAlgError("Design matrix is rank deficient.")
    A_eq = A_unit_max / col_unit_norm[None, :]
    col_scale = col_max * col_unit_norm
    return A_eq, col_scale


def _compute_t_and_p(coef: np.ndarray, se: np.ndarray, df_resid: int) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        t_vals = np.where(
            se > 0.0,
            coef / se,
            np.where(coef > 0.0, np.inf, np.where(coef < 0.0, -np.inf, 0.0)),
        )
    p_vals = np.where(
        se > 0.0,
        2.0 * stats.t.sf(np.abs(t_vals), df_resid),
        np.where(coef != 0.0, 0.0, 1.0),
    )
    return np.asarray(t_vals, dtype=float), np.asarray(p_vals, dtype=float)


class LinearFit:
    """Weighted or ordinary least-squares fit of y = X b (X already contains any intercept column)."""

    def __init__(self, X, y, names=None, weights=None, has_intercept: bool = True):
        X_raw = np.asarray(X)
        _reject_bool_complex(X_raw, "X")
        if X_raw.ndim == 1:
            X_arr = as_2d(X_raw[None, :], "X")
        else:
            X_arr = as_2d(X_raw, "X")
        y_arr = as_1d(y, "y", min_n=1, allow_nan=False)
        if X_arr.shape[0] != y_arr.size:
            raise ValueError("X and y have different numbers of rows.")

        self.X, self.y = X_arr, y_arr
        self.n, self.p = X_arr.shape
        if self.n <= self.p:
            raise ValueError("Need more observations than parameters.")
        if names is None:
            self.names = [f"b{i}" for i in range(self.p)]
        else:
            self.names = list(names)
            if len(self.names) != self.p:
                raise ValueError(f"names length ({len(self.names)}) must match number of columns ({self.p}).")

        if weights is None:
            self.w = np.ones(self.n, dtype=float)
        else:
            self.w = as_1d(weights, "weights", min_n=self.n, allow_nan=False)
            if self.w.size != self.n:
                raise ValueError("weights must have the same length as y.")
            if np.any(self.w < 0.0):
                raise ValueError("weights must be non-negative.")

        n_pos = int(np.sum(self.w > 0.0))
        if n_pos <= self.p:
            raise ValueError("Need more positively weighted observations than parameters.")

        if not isinstance(has_intercept, (bool, np.bool_)):
            raise TypeError("has_intercept must be a boolean.")
        pos_mask = self.w > 0.0
        ones_cols = [j for j in range(self.p) if bool(np.all(X_arr[pos_mask, j] == 1.0))]
        self.has_intercept = bool(has_intercept) and len(ones_cols) > 0
        self._intercept_col: int | None = ones_cols[0] if self.has_intercept else None
        self.df_resid = self.n - self.p
        self._center_info: tuple | None = None
        self._poly_u: tuple | None = None

        w_max = float(np.max(self.w))
        w_norm = self.w / w_max
        sw_norm = np.sqrt(w_norm)
        sw = np.sqrt(self.w)
        eps = float(np.finfo(float).eps)

        use_centered = self.has_intercept and self.p >= 1 and bool(np.all(X_arr[:, 0] == 1.0))

        if use_centered:
            wn_sum = float(np.sum(w_norm))
            w_sum = float(np.sum(self.w))
            y_med = float(np.median(y_arr))
            dy = y_arr - y_med
            dy_bar = float(np.sum(w_norm * dy) / wn_sum)
            ybar = float(y_med + dy_bar)
            yc = dy - dy_bar

            if self.p == 1:
                self.coef = np.array([ybar], dtype=float)
                self.fitted = np.full(self.n, ybar, dtype=float)
                self.residuals = yc.copy()
                self.leverage = w_norm / wn_sum
                rw = sw * self.residuals
                r_max = float(np.max(np.abs(rw)))
                if r_max == 0.0:
                    self.sigma = 0.0
                    self.sse = 0.0
                else:
                    r_sq = float(np.sum((rw / r_max) ** 2))
                    self.sigma = float(r_max * np.sqrt(r_sq / self.df_resid))
                    with np.errstate(over="ignore", under="ignore"):
                        self.sse = float((r_max * np.sqrt(r_sq)) ** 2)
                self._xtx_inv = np.array([[1.0 / w_sum]], dtype=float)
                self.se = np.array([self.sigma / np.sqrt(w_sum)], dtype=float)
                self.cov = np.array([[self.se[0] ** 2]], dtype=float)
                self._center_info = (np.empty(0, dtype=float), ybar, w_sum, np.zeros((0, 0), dtype=float))
            else:
                X1 = X_arr[:, 1:]
                x_med = np.median(X1, axis=0)
                dX = X1 - x_med[None, :]
                dX_bar = (w_norm[:, None] * dX).sum(axis=0) / wn_sum
                xbar = x_med + dX_bar
                Xc = dX - dX_bar[None, :]

                Xcw = Xc * sw_norm[:, None]
                Xcw_eq, col_scale = _safe_col_equilibrate(Xcw)
                U, S, Vt = np.linalg.svd(Xcw_eq, full_matrices=False)
                if S.min() <= max(self.n, self.p) * eps * S[0]:
                    raise np.linalg.LinAlgError("Design matrix is (numerically) rank deficient.")

                ycw = yc * sw_norm
                y_scale = float(np.max(np.abs(ycw)))
                if y_scale == 0.0:
                    beta1 = np.zeros(self.p - 1, dtype=float)
                    fitted_c = np.zeros(self.n, dtype=float)
                else:
                    ycw_s = ycw / y_scale
                    beta1_eq = Vt.T @ ((U.T @ ycw_s) / S)
                    beta1 = beta1_eq * (y_scale / col_scale)
                    fitted_c = Xc @ beta1

                beta0 = float((y_med - float(x_med @ beta1)) + (dy_bar - float(dX_bar @ beta1)))
                self.coef = np.concatenate([[beta0], beta1])
                self.fitted = ybar + fitted_c
                self.residuals = yc - fitted_c
                self.leverage = (w_norm / wn_sum) + np.sum(U * U, axis=1)

                rw = sw * self.residuals
                r_max = float(np.max(np.abs(rw)))
                if r_max == 0.0:
                    self.sigma = 0.0
                    self.sse = 0.0
                else:
                    r_sq = float(np.sum((rw / r_max) ** 2))
                    self.sigma = float(r_max * np.sqrt(r_sq / self.df_resid))
                    with np.errstate(over="ignore", under="ignore"):
                        self.sse = float((r_max * np.sqrt(r_sq)) ** 2)

                # Scale-safe covariance and (X^T W X)^{-1} via orthogonal block decomposition
                sw_max = np.sqrt(w_max)
                full_col_scale = col_scale * sw_max
                G1 = (Vt.T / S[None, :]) * (self.sigma / full_col_scale)[:, None]
                g0 = xbar @ G1
                g0_vec = np.append(g0, self.sigma / np.sqrt(w_sum))
                g0_max = float(np.max(np.abs(g0_vec)))
                se0 = 0.0 if g0_max == 0.0 else float(g0_max * np.sqrt(np.sum((g0_vec / g0_max) ** 2)))
                g1_max = np.max(np.abs(G1), axis=1)
                g1_den = np.where(g1_max == 0.0, 1.0, g1_max)[:, None]
                se1 = np.where(g1_max == 0.0, 0.0, g1_max * np.sqrt(np.sum((G1 / g1_den) ** 2, axis=1)))
                self.se = np.concatenate([[se0], se1])

                with np.errstate(over="ignore", under="ignore"):
                    cov1 = G1 @ G1.T
                    var0 = se0 * se0
                    cov01 = -(xbar @ cov1)
                    self.cov = np.empty((self.p, self.p), dtype=float)
                    self.cov[0, 0] = var0
                    self.cov[0, 1:] = cov01
                    self.cov[1:, 0] = cov01
                    self.cov[1:, 1:] = cov1

                    H1 = (Vt.T / S[None, :]) / full_col_scale[:, None]
                    c1_inv = H1 @ H1.T
                    h0 = xbar @ H1
                    inv00 = 1.0 / w_sum + float(h0 @ h0)
                    inv01 = -(xbar @ c1_inv)
                    self._xtx_inv = np.empty((self.p, self.p), dtype=float)
                    self._xtx_inv[0, 0] = inv00
                    self._xtx_inv[0, 1:] = inv01
                    self._xtx_inv[1:, 0] = inv01
                    self._xtx_inv[1:, 1:] = c1_inv

                self._center_info = (xbar, ybar, w_sum, G1)
        else:
            Xw_norm = X_arr * sw_norm[:, None]
            Xw_eq, col_scale_norm = _safe_col_equilibrate(Xw_norm)
            U, S, Vt = np.linalg.svd(Xw_eq, full_matrices=False)
            if S.min() <= max(self.n, self.p) * eps * S[0]:
                raise np.linalg.LinAlgError("Design matrix is (numerically) rank deficient.")

            yw_norm = y_arr * sw_norm
            y_scale = float(np.max(np.abs(yw_norm)))
            if y_scale == 0.0:
                self.coef = np.zeros(self.p, dtype=float)
            else:
                coef_eq = Vt.T @ ((U.T @ (yw_norm / y_scale)) / S)
                self.coef = coef_eq * (y_scale / col_scale_norm)

            self.fitted = X_arr @ self.coef
            self.residuals = y_arr - self.fitted
            self.leverage = np.sum(U * U, axis=1)

            rw = sw * self.residuals
            r_max = float(np.max(np.abs(rw)))
            if r_max == 0.0:
                self.sigma = 0.0
                self.sse = 0.0
            else:
                r_sq = float(np.sum((rw / r_max) ** 2))
                self.sigma = float(r_max * np.sqrt(r_sq / self.df_resid))
                with np.errstate(over="ignore", under="ignore"):
                    self.sse = float((r_max * np.sqrt(r_sq)) ** 2)

            full_col_scale = col_scale_norm * np.sqrt(w_max)
            G = (Vt.T / S[None, :]) * (self.sigma / full_col_scale)[:, None]
            g_max = np.max(np.abs(G), axis=1)
            g_den = np.where(g_max == 0.0, 1.0, g_max)[:, None]
            self.se = np.where(g_max == 0.0, 0.0, g_max * np.sqrt(np.sum((G / g_den) ** 2, axis=1)))
            with np.errstate(over="ignore", under="ignore"):
                self.cov = G @ G.T
                H = (Vt.T / S[None, :]) / full_col_scale[:, None]
                self._xtx_inv = H @ H.T

        self.t, self.p_values = _compute_t_and_p(self.coef, self.se, self.df_resid)

        # Sums of squares, R^2, adjusted R^2, and F test (scale-safe and sst==0 guarded)
        if self.has_intercept:
            wn_sum = float(np.sum(w_norm))
            y_med = float(np.median(y_arr))
            dy = y_arr - y_med
            dy_bar = float(np.sum(w_norm * dy) / wn_sum)
            yc_tot = dy - dy_bar
            self.df_model = self.p - 1
        else:
            yc_tot = y_arr
            self.df_model = self.p

        wyc = sw * yc_tot
        wyc_max = float(np.max(np.abs(wyc)))
        rw = sw * self.residuals
        r_max = float(np.max(np.abs(rw)))
        scale_ss = max(wyc_max, r_max)

        if wyc_max == 0.0 or scale_ss == 0.0:
            self.sst = 0.0
            self.ssr = 0.0
            self.r2 = 1.0 if r_max == 0.0 else float(np.nan)
            self.adj_r2 = 1.0 if r_max == 0.0 else float(np.nan)
            self.f_stat = float(np.nan)
            self.f_p = float(np.nan)
        else:
            sst_s = float(np.sum((wyc / scale_ss) ** 2))
            sse_s = float(np.sum((rw / scale_ss) ** 2))
            ssr_s = max(0.0, sst_s - sse_s)
            with np.errstate(over="ignore", under="ignore"):
                self.sst = float((sst_s * scale_ss) * scale_ss)
                if np.isfinite(self.sst) and np.isfinite(self.sse):
                    self.ssr = float(max(0.0, self.sst - self.sse))
                else:
                    self.ssr = float((ssr_s * scale_ss) * scale_ss)
            self.r2 = float(min(1.0, max(0.0, ssr_s / sst_s)))
            df_tot = self.n - 1 if self.has_intercept else self.n
            self.adj_r2 = float(1.0 - (1.0 - self.r2) * df_tot / self.df_resid)
            if self.df_model > 0:
                if sse_s == 0.0:
                    self.f_stat = float(np.inf) if ssr_s > 0.0 else float(np.nan)
                    self.f_p = 0.0 if ssr_s > 0.0 else float(np.nan)
                else:
                    self.f_stat = float((ssr_s / self.df_model) / (sse_s / self.df_resid))
                    self.f_p = float(stats.f.sf(self.f_stat, self.df_model, self.df_resid))
            else:
                self.f_stat = float(np.nan)
                self.f_p = float(np.nan)

    # ------------------------------------------------------------------ inference
    def conf_int(self, conf: float = 0.95) -> np.ndarray:
        """Confidence intervals for the coefficients, shape (p, 2)."""
        h = float(stats.t.isf((1.0 - check_conf(conf)) / 2.0, self.df_resid)) * self.se
        return np.column_stack([self.coef - h, self.coef + h])

    def predict(self, X_new, interval: str | None = None, conf: float = 0.95, weights_new=None):
        """Predictions; with interval='confidence' (mean response) or 'prediction' (new observation)
        returns (mean, lower, upper). Optional ``weights_new`` specifies inverse-variance weights for
        new observations in weighted prediction intervals.
        """
        raw = np.asarray(X_new)
        _reject_bool_complex(raw, "X_new")
        arr = np.asarray(raw, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("X_new must contain only finite numeric values.")
        Xn = np.atleast_2d(arr)
        if Xn.ndim != 2 or Xn.shape[1] != self.p:
            raise ValueError(f"X_new must have {self.p} columns matching the fitted design matrix, got {Xn.shape}.")

        w_new_val: np.ndarray | float | None = None
        if weights_new is not None:
            rw_new = np.asarray(weights_new)
            _reject_bool_complex(rw_new, "weights_new")
            wn_arr = np.asarray(rw_new, dtype=float)
            if not np.isfinite(wn_arr).all() or np.any(wn_arr <= 0.0):
                raise ValueError("weights_new must contain finite, strictly positive numeric values.")
            if wn_arr.ndim == 0:
                w_new_val = float(wn_arr)
            elif wn_arr.ndim == 1 and wn_arr.size == Xn.shape[0]:
                w_new_val = wn_arr
            else:
                raise ValueError(
                    f"weights_new must be a positive scalar or 1D array of length {Xn.shape[0]}, "
                    f"got shape {wn_arr.shape}."
                )

        def _prediction_noise_sd() -> np.ndarray | float:
            if w_new_val is not None:
                return self.sigma / np.sqrt(w_new_val)
            if self.w is not None:
                w_pos = self.w[self.w > 0.0]
                w_eff = float(w_pos[0]) if (w_pos.size > 0 and np.allclose(w_pos, w_pos[0])) else 1.0
                return self.sigma / np.sqrt(w_eff)
            return self.sigma

        use_poly = False
        if self._poly_u is not None and self.p >= 2 and np.all(Xn[:, 0] == 1.0):
            x1 = Xn[:, 1]
            use_poly = True
            for k in range(2, self.p):
                with np.errstate(over="ignore"):
                    xk = x1**k
                if not (np.isfinite(xk).all() and np.allclose(Xn[:, k], xk, rtol=1e-7, atol=1e-12)):
                    use_poly = False
                    break

        if use_poly:
            x_mean, x_scale, coef_u, cov_u = self._poly_u
            u_new = (Xn[:, 1] - x_mean) / x_scale
            Un = np.column_stack([u_new**k for k in range(self.p)])
            mean = Un @ coef_u
            if interval is None:
                return mean
            var_mean = np.maximum(0.0, np.einsum("ij,jk,ik->i", Un, cov_u, Un))
        elif self._center_info is not None and np.all(Xn[:, 0] == 1.0):
            xbar, ybar, w_sum, G1 = self._center_info
            if self.p == 1:
                mean = np.full(Xn.shape[0], ybar, dtype=float)
                if interval is None:
                    return mean
                se_mean = np.full(Xn.shape[0], self.sigma / np.sqrt(w_sum), dtype=float)
            else:
                Xc_new = Xn[:, 1:] - xbar[None, :]
                mean = ybar + Xc_new @ self.coef[1:]
                if interval is None:
                    return mean
                proj = Xc_new @ G1
                p_max = np.maximum(np.max(np.abs(proj), axis=1), self.sigma / np.sqrt(w_sum))
                se_mean = np.where(
                    p_max == 0.0,
                    0.0,
                    p_max
                    * np.sqrt(
                        ((self.sigma / np.sqrt(w_sum)) / np.where(p_max == 0.0, 1.0, p_max)) ** 2
                        + np.sum((proj / np.where(p_max == 0.0, 1.0, p_max)[:, None]) ** 2, axis=1)
                    ),
                )
            if interval == "confidence":
                se = se_mean
            elif interval == "prediction":
                se = np.hypot(se_mean, _prediction_noise_sd())
            else:
                raise ValueError("interval must be None, 'confidence', or 'prediction'.")
            h = float(stats.t.isf((1.0 - check_conf(conf)) / 2.0, self.df_resid)) * se
            return mean, mean - h, mean + h
        else:
            mean = Xn @ self.coef
            if interval is None:
                return mean
            var_mean = np.maximum(0.0, np.einsum("ij,jk,ik->i", Xn, self.cov, Xn))

        if interval == "confidence":
            se = np.sqrt(var_mean)
        elif interval == "prediction":
            se = np.hypot(np.sqrt(var_mean), _prediction_noise_sd())
        else:
            raise ValueError("interval must be None, 'confidence', or 'prediction'.")
        h = float(stats.t.isf((1.0 - check_conf(conf)) / 2.0, self.df_resid)) * se
        return mean, mean - h, mean + h

    # ------------------------------------------------------------------ diagnostics
    @property
    def standardized_residuals(self) -> np.ndarray:
        """Internally studentized residuals e_i sqrt(w_i) / (s sqrt(1 - h_i))."""
        if self.sigma == 0.0:
            return np.full(self.n, np.nan, dtype=float)
        one_minus_h = 1.0 - self.leverage
        out = np.full(self.n, np.nan, dtype=float)
        ok = one_minus_h > 1e-12
        out[ok] = (self.residuals[ok] / self.sigma) * np.sqrt(self.w[ok] / one_minus_h[ok])
        return out

    @property
    def studentized_residuals(self) -> np.ndarray:
        """Externally studentized residuals (compare with t, df = n - p - 1): flag |t| > 3."""
        if self.df_resid <= 1 or self.sigma == 0.0:
            return np.full(self.n, np.nan, dtype=float)
        r = self.standardized_residuals
        out = np.full(self.n, np.nan, dtype=float)
        ok = np.isfinite(r)
        if not np.any(ok):
            return out
        r_ok = r[ok]
        denom = self.df_resid - r_ok * r_ok
        idx = np.flatnonzero(ok)
        pos = denom > 1e-12
        out[idx[pos]] = r_ok[pos] * np.sqrt((self.df_resid - 1) / denom[pos])
        out[idx[~pos]] = np.sign(r_ok[~pos]) * np.inf
        return out

    @property
    def cooks_distance(self) -> np.ndarray:
        """Cook's distance: influence of each point on the whole fit (values > ~4/n deserve inspection)."""
        if self.sigma == 0.0:
            return np.full(self.n, np.nan, dtype=float)
        r = self.standardized_residuals
        one_minus_h = 1.0 - self.leverage
        out = np.full(self.n, np.nan, dtype=float)
        ok = np.isfinite(r) & (one_minus_h > 1e-12)
        out[ok] = (r[ok] ** 2) * self.leverage[ok] / (self.p * one_minus_h[ok])
        return out

    @property
    def durbin_watson(self) -> float:
        """Durbin-Watson statistic (~2 for uncorrelated residuals; < 1.5 suggests positive autocorrelation)."""
        e = self.residuals
        e_max = float(np.max(np.abs(e)))
        if e_max == 0.0 or self.sse == 0.0:
            return float(np.nan)
        es = e / e_max
        denom = float(np.sum(es * es))
        return float(np.sum(np.diff(es) ** 2) / denom) if denom > 0.0 else float(np.nan)

    def vif(self) -> dict[str, float]:
        """Variance inflation factors of the predictors (> 10 indicates serious multicollinearity)."""
        if self.has_intercept:
            ic = 0 if getattr(self, "_intercept_col", None) is None else int(self._intercept_col)
            pred_idx = [j for j in range(self.p) if j != ic]
        else:
            pred_idx = list(range(self.p))
        if len(pred_idx) < 2:
            return {self.names[pred_idx[0]]: 1.0} if len(pred_idx) == 1 else {}
        pred_names = [self.names[j] for j in pred_idx]
        pos = (self.w > 0.0) if self.w is not None else np.ones(self.n, dtype=bool)
        Z = self.X[pos][:, pred_idx]
        w_pos = self.w[pos] if self.w is not None else np.ones(Z.shape[0], dtype=float)
        wn = w_pos / float(np.max(w_pos))
        wn_sum = float(np.sum(wn))
        swn = np.sqrt(wn)

        d = Z - np.median(Z, axis=0)[None, :]
        d_max = np.max(np.abs(d), axis=0)
        if np.any(d_max == 0.0):
            return {nm: float(np.inf) for nm in pred_names}
        u = d / d_max[None, :]
        u_bar = (wn[:, None] * u).sum(axis=0) / wn_sum
        uc = u - u_bar[None, :]
        uw = uc * swn[:, None]
        uw_norm = np.sqrt(np.sum(uw * uw, axis=0))
        if np.any(uw_norm == 0.0):
            return {nm: float(np.inf) for nm in pred_names}
        Q = uw / uw_norm[None, :]
        _, Sq, Vqt = np.linalg.svd(Q, full_matrices=False)
        if Sq[-1] <= max(Q.shape) * float(np.finfo(float).eps) * Sq[0]:
            return {nm: float(np.inf) for nm in pred_names}
        vifs = np.sum((Vqt.T / Sq[None, :]) ** 2, axis=1)
        return {nm: float(v) for nm, v in zip(pred_names, vifs)}

    def anova_table(self) -> str:
        rows = [
            (
                "Regression",
                self.df_model,
                self.ssr,
                self.ssr / self.df_model if self.df_model else np.nan,
                self.f_stat,
                self.f_p,
            ),
            ("Residual", self.df_resid, self.sse, self.sse / self.df_resid, np.nan, np.nan),
            ("Total", self.df_model + self.df_resid, self.sst, np.nan, np.nan, np.nan),
        ]
        return table(["Source", "df", "SS", "MS", "F", "p"], rows)

    def summary(self, conf: float = 0.95) -> str:
        ci = self.conf_int(conf)
        rows = [
            (nm, b, s, t, p, lo, hi)
            for nm, b, s, t, p, (lo, hi) in zip(self.names, self.coef, self.se, self.t, self.p_values, ci)
        ]
        pct = f"{conf:.0%}"
        coef_tab = table(["term", "estimate", "std.err", "t", "p", f"{pct} low", f"{pct} high"], rows)
        head = (
            f"n = {self.n}, parameters = {self.p}, residual s = {self.sigma:.6g}, "
            f"R^2 = {self.r2:.6f}, adj. R^2 = {self.adj_r2:.6f}"
        )
        return "\n".join([head, "", coef_tab, "", self.anova_table()])

    def __str__(self) -> str:
        return self.summary()


def ols(X, y, names=None, intercept: bool = True, weights=None) -> LinearFit:
    """Multiple linear regression. ``X`` has one column per predictor; an intercept is added unless
    ``intercept=False``. ``weights`` are inverse variances (weighted least squares).
    """
    if not isinstance(intercept, (bool, np.bool_)):
        raise TypeError("intercept must be a boolean.")
    raw = np.asarray(X)
    _reject_bool_complex(raw, "X")
    X_arr = np.asarray(raw, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    X_arr = as_2d(X_arr, "X")
    col_names = list(names) if names is not None else [f"x{i + 1}" for i in range(X_arr.shape[1])]
    if len(col_names) != X_arr.shape[1]:
        raise ValueError(f"names length ({len(col_names)}) must match predictor columns ({X_arr.shape[1]}).")
    if intercept:
        X_arr = np.column_stack([np.ones(X_arr.shape[0], dtype=float), X_arr])
        col_names = ["intercept", *col_names]
    return LinearFit(X_arr, y, col_names, weights, has_intercept=bool(intercept))


def linear(x, y, weights=None) -> LinearFit:
    """Straight line y = b0 + b1 x."""
    x_arr = as_1d(x, "x", min_n=1, allow_nan=False)
    return ols(x_arr[:, None], y, ["slope"], weights=weights)


def polynomial(x, y, degree: int = 2, weights=None) -> LinearFit:
    """Polynomial y = b0 + b1 x + ... + b_d x^d solved via shifted/scaled basis for numerical stability."""
    deg = as_int_param(degree, "degree", min_val=1)
    x_arr = as_1d(x, "x", min_n=1, allow_nan=False)
    y_arr = as_1d(y, "y", min_n=1, allow_nan=False)
    if x_arr.size != y_arr.size:
        raise ValueError("x and y have different numbers of observations.")
    if x_arr.size <= deg + 1:
        raise ValueError("Need more observations than polynomial parameters.")

    x_med = float(np.median(x_arr))
    dx = x_arr - x_med
    x_mean = float(x_med + np.mean(dx))
    dx_c = x_arr - x_mean
    x_scale = float(np.max(np.abs(dx_c)))
    if x_scale == 0.0:
        raise np.linalg.LinAlgError("Polynomial predictor x is constant (design matrix is rank deficient).")

    term_names = [f"x^{k}" if k > 1 else "x" for k in range(1, deg + 1)]
    u = dx_c / x_scale
    U_pred = np.column_stack([u**k for k in range(1, deg + 1)])
    fit = ols(U_pred, y_arr, term_names, intercept=True, weights=weights)

    coef_u = fit.coef.copy()
    cov_u = fit.cov.copy()
    fit._poly_u = (x_mean, x_scale, coef_u, cov_u)
    fit._center_info = None

    # Transform (coef, _xtx_inv, cov) back to natural powers [1, x, x^2, ..., x^d] when representable.
    p = deg + 1
    with np.errstate(over="ignore", invalid="ignore"):
        X_raw = np.column_stack([np.ones(x_arr.size, dtype=float), *[x_arr**k for k in range(1, p)]])
        T = np.zeros((p, p), dtype=float)
        for j in range(p):
            inv_sj = x_scale ** (-j)
            for k in range(j + 1):
                T[k, j] = math.comb(j, k) * ((-x_mean) ** (j - k)) * inv_sj

    if np.isfinite(X_raw).all() and np.isfinite(T).all():
        with np.errstate(over="ignore", invalid="ignore"):
            coef_x = T @ coef_u
            cov_x = T @ cov_u @ T.T
            xtx_inv_x = T @ fit._xtx_inv @ T.T
        if np.isfinite(coef_x).all() and np.isfinite(cov_x).all():
            fit.X = X_raw
            fit.coef = coef_x
            fit.cov = 0.5 * (cov_x + cov_x.T)
            if np.isfinite(xtx_inv_x).all():
                fit._xtx_inv = 0.5 * (xtx_inv_x + xtx_inv_x.T)
            fit.se = np.sqrt(np.maximum(0.0, np.diag(fit.cov)))
            fit.t, fit.p_values = _compute_t_and_p(fit.coef, fit.se, fit.df_resid)

    return fit


# ---------------------------------------------------------------------------- calibration
class Calibration:
    """Linear calibration curve signal = a + b * concentration, with inverse prediction.

    >>> cal = Calibration([0, 1, 2, 4, 8], [0.02, 0.21, 0.40, 0.81, 1.60])
    >>> round(cal.concentration(0.5)[0], 3)
    2.455
    """

    def __init__(self, concentration, signal, weights=None):
        if weights is None:
            self.x, self.y = as_paired_1d(concentration, signal, "concentration", "signal", min_n=3)
            w = np.ones(self.x.size, dtype=float)
            self.weights = None
        else:
            self.x, self.y, w = as_paired_1d(
                concentration, signal, "concentration", "signal", min_n=3, weights=weights
            )
            if np.any(w < 0.0):
                raise ValueError("weights must be non-negative.")
            if int(np.sum(w > 0.0)) < 3:
                raise ValueError("Calibration requires at least 3 positively weighted standards.")
            self.weights = w

        self.fit = linear(self.x, self.y, weights=self.weights)
        self.intercept = float(self.fit.coef[0])
        self.slope = float(self.fit.coef[1])

        self.w_sum = float(np.sum(w))
        w_max = float(np.max(w))
        wn = w / w_max
        wn_sum = float(np.sum(wn))

        x_med = float(np.median(self.x))
        dx = self.x - x_med
        self._x_scale = float(np.max(np.abs(dx)))
        ux = dx / self._x_scale
        ux_bar = float(np.sum(wn * ux) / wn_sum)
        self.xbar = float(x_med + self._x_scale * ux_bar)
        uc = ux - ux_bar
        self._w_max = w_max
        self._suu_wn = float(np.sum(wn * (uc * uc)))
        self._sqrt_sxx = float(self._x_scale * np.sqrt(w_max * self._suu_wn))

        y_med = float(np.median(self.y))
        dy = self.y - y_med
        dy_scale = float(np.max(np.abs(dy)))
        if dy_scale == 0.0:
            self.ybar = y_med
        else:
            uy_bar = float(np.sum(wn * (dy / dy_scale)) / wn_sum)
            self.ybar = float(y_med + dy_scale * uy_bar)
        self.sxx = float(self._sqrt_sxx * self._sqrt_sxx)

    def concentration(
        self,
        signal,
        replicates: int | None = None,
        conf: float = 0.95,
        unknown_weight: float = 1.0,
        method: str = "delta",
    ) -> tuple[float, float, float]:
        """Concentration from a measured signal (or array of replicate signals): (x0, low, high).

        Supports ``method='delta'`` (weighted Miller and Miller approximation) and ``method='fieller'``
        (exact Fieller inverse confidence limits).
        """
        if np.ndim(signal) == 0:
            y0 = as_real_float(signal, "signal")
            sig_n = 1
        else:
            sig = as_1d(signal, "signal", min_n=1, allow_nan=False)
            sig_n = int(sig.size)
            s_med = float(np.median(sig))
            y0 = float(s_med + np.mean(sig - s_med))

        if replicates is None:
            m = sig_n
        else:
            m = as_int_param(replicates, "replicates", min_val=1)
            if sig_n > 1 and m != sig_n:
                raise ValueError(
                    f"Explicit replicates={m} conflicts with the number of supplied signal readings ({sig_n})."
                )

        c = check_conf(conf)
        w0 = as_real_float(unknown_weight, "unknown_weight")
        if w0 <= 0.0:
            raise ValueError("unknown_weight must be strictly positive.")
        if not isinstance(method, str) or method.lower() not in ("delta", "fieller"):
            raise ValueError("method must be 'delta' or 'fieller'.")
        meth = method.lower()

        if self.slope == 0.0:
            raise ValueError("Calibration slope is zero; inverse concentration prediction is undefined.")

        f = self.fit
        d0 = (y0 - self.ybar) / self.slope
        x0 = float(self.xbar + d0)
        if f.sigma == 0.0:
            return x0, x0, x0

        t_crit = float(stats.t.isf((1.0 - c) / 2.0, f.df_resid))
        sqrt_sxx = self._sqrt_sxx
        ratio_b = f.sigma / (abs(self.slope) * sqrt_sxx)
        g = float((t_crit * ratio_b) ** 2)
        v0 = 1.0 / (m * w0) + 1.0 / self.w_sum
        sigma_over_b = f.sigma / abs(self.slope)
        u_d0 = d0 / sqrt_sxx

        if meth == "fieller":
            if g >= 1.0:
                raise ValueError(
                    "Calibration slope is not significantly non-zero at this confidence level "
                    "(Fieller g >= 1; confidence region is unbounded)."
                )
            rad = (t_crit * sigma_over_b) * float(np.hypot(np.sqrt((1.0 - g) * v0), u_d0))
            lo = float(self.xbar + (d0 - rad) / (1.0 - g))
            hi = float(self.xbar + (d0 + rad) / (1.0 - g))
            return x0, lo, hi

        if g >= 1.0:
            warnings.warn(
                "Calibration slope is not significantly non-zero at this confidence level (Fieller g >= 1); "
                "delta-method confidence bounds are unreliable.",
                RuntimeWarning,
                stacklevel=2,
            )
        s_x0 = sigma_over_b * float(np.hypot(np.sqrt(v0), u_d0))
        h = t_crit * s_x0
        return x0, float(x0 - h), float(x0 + h)

    def lod(self) -> float:
        """Limit of detection 3.3 s / |b|, with s the residual standard deviation (ICH Q2)."""
        if self.slope == 0.0:
            raise ValueError("Calibration slope is zero; LOD is undefined.")
        return float(3.3 * self.fit.sigma / abs(self.slope))

    def loq(self) -> float:
        """Limit of quantitation 10 s / |b| (ICH Q2)."""
        if self.slope == 0.0:
            raise ValueError("Calibration slope is zero; LOQ is undefined.")
        return float(10.0 * self.fit.sigma / abs(self.slope))

    def summary(self) -> str:
        lod_s = f"{self.lod():.4g}" if self.slope != 0.0 else "undef"
        loq_s = f"{self.loq():.4g}" if self.slope != 0.0 else "undef"
        return (
            f"Calibration curve (n = {self.x.size}): signal = {self.intercept:.6g} + {self.slope:.6g} * concentration\n"
            f"  R^2 = {self.fit.r2:.6f}, residual s = {self.fit.sigma:.6g}, LOD = {lod_s}, LOQ = {loq_s}"
        )

    def __str__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------- nonlinear
@dataclass
class NonlinearFit:
    """Result of :func:`nonlinear`."""

    func: object
    names: list
    params: np.ndarray
    cov: np.ndarray
    se: np.ndarray
    sigma: float
    df_resid: int
    r2: float
    x: np.ndarray
    y: np.ndarray
    _s_reduced: float | None = field(default=None, repr=False)
    _pred_sigma: float | None = field(default=None, repr=False)

    def conf_int(self, conf: float = 0.95) -> np.ndarray:
        h = float(stats.t.isf((1.0 - check_conf(conf)) / 2.0, self.df_resid)) * self.se
        return np.column_stack([self.params - h, self.params + h])

    def predict(self, x_new, interval: str | None = None, conf: float = 0.95, sigma_new=None):
        """Predictions; confidence/prediction bands from the delta method (linearised model).

        For weighted fits (``nonlinear(..., sigma=...)``), ``sigma_new`` optionally specifies the
        prior uncertainty scale at ``x_new`` so the new-observation variance is
        ``(s_reduced * sigma_new) ** 2`` in physical ``y^2`` units.
        """
        is_scalar = np.ndim(x_new) == 0
        if is_scalar:
            xv = as_real_float(x_new, "x_new")
            x_eval = np.asarray([xv], dtype=float)
        else:
            rx = np.asarray(x_new)
            _reject_bool_complex(rx, "x_new")
            x_eval = np.asarray(rx, dtype=float)
            if not np.isfinite(x_eval).all():
                raise ValueError("x_new must contain only finite numeric values.")

        mean_arr = np.asarray(self.func(x_eval, *self.params), dtype=float)
        mean_flat = mean_arr.ravel()

        sig_new_flat: np.ndarray | float | None = None
        if sigma_new is not None:
            rs_new = np.asarray(sigma_new)
            _reject_bool_complex(rs_new, "sigma_new")
            sn_arr = np.asarray(rs_new, dtype=float)
            if not np.isfinite(sn_arr).all() or np.any(sn_arr <= 0.0):
                raise ValueError("sigma_new must contain finite, strictly positive numeric values.")
            if sn_arr.ndim == 0:
                sig_new_flat = float(sn_arr)
            elif sn_arr.size == mean_flat.size:
                sig_new_flat = sn_arr.ravel()
            else:
                raise ValueError(
                    f"sigma_new must be a positive scalar or match prediction count ({mean_flat.size}), "
                    f"got shape {sn_arr.shape}."
                )

        if interval is None:
            return float(mean_flat[0]) if is_scalar else mean_arr

        J = np.empty((mean_flat.size, self.params.size), dtype=float)
        for j, p_val in enumerate(self.params):
            step = 1e-6 * max(abs(float(p_val)), 1e-8)
            up, dn = self.params.copy(), self.params.copy()
            up[j] += step
            dn[j] -= step
            f_up = np.asarray(self.func(x_eval, *up), dtype=float).ravel()
            f_dn = np.asarray(self.func(x_eval, *dn), dtype=float).ravel()
            J[:, j] = (f_up - f_dn) / (2.0 * step)

        var = np.maximum(0.0, np.einsum("ij,jk,ik->i", J, self.cov, J))
        if interval == "prediction":
            if sig_new_flat is not None:
                scale_factor = 1.0 if self._s_reduced is None else self._s_reduced
                obs_sd = scale_factor * sig_new_flat
            else:
                obs_sd = self.sigma if self._pred_sigma is None else self._pred_sigma
            se_vec = np.hypot(np.sqrt(var), obs_sd)
        elif interval == "confidence":
            se_vec = np.sqrt(var)
        else:
            raise ValueError("interval must be None, 'confidence', or 'prediction'.")
        h = float(stats.t.isf((1.0 - check_conf(conf)) / 2.0, self.df_resid)) * se_vec

        if is_scalar:
            m0 = float(mean_flat[0])
            h0 = float(h[0])
            return m0, float(m0 - h0), float(m0 + h0)
        h_shaped = h.reshape(mean_arr.shape)
        return mean_arr, mean_arr - h_shaped, mean_arr + h_shaped

    def summary(self, conf: float = 0.95) -> str:
        ci = self.conf_int(conf)
        rows = [(n, p, s, lo, hi) for n, p, s, (lo, hi) in zip(self.names, self.params, self.se, ci)]
        return (
            f"residual s = {self.sigma:.6g} (df = {self.df_resid}), R^2 = {self.r2:.6f}\n\n"
            + table(["parameter", "estimate", "std.err", f"{conf:.0%} low", f"{conf:.0%} high"], rows)
        )

    def __str__(self) -> str:
        return self.summary()


def nonlinear(func, x, y, p0, names=None, sigma=None, bounds=(-np.inf, np.inf)) -> NonlinearFit:
    """Nonlinear least squares y = func(x, *params) with parameter standard errors and CIs.

    Standard errors come from the Jacobian at the optimum scaled by the residual variance
    (as in standard statistical packages). ``x`` may be an array of several predictors.
    """
    rx = np.asarray(x)
    _reject_bool_complex(rx, "x")
    x_arr = np.asarray(rx, dtype=float)
    if x_arr.ndim == 0 or not np.isfinite(x_arr).all():
        raise ValueError("x must be a finite numeric array.")

    y_arr = as_1d(y, "y", min_n=2, allow_nan=False)
    if x_arr.ndim == 1 and x_arr.size != y_arr.size:
        raise ValueError(f"x and y must have the same length ({x_arr.size} != {y_arr.size}).")
    p0_arr = as_1d(p0, "p0", min_n=1, allow_nan=False)
    if y_arr.size <= p0_arr.size:
        raise ValueError("Need more observations than parameters (len(y) > len(p0)).")

    if names is not None:
        names_list = list(names)
        if len(names_list) != p0_arr.size:
            raise ValueError(f"names length ({len(names_list)}) must match parameter count ({p0_arr.size}).")
    else:
        names_list = [f"p{i}" for i in range(p0_arr.size)]

    if sigma is None:
        sig_arg = None
        sig_scalar: float | None = None
        w = np.ones(y_arr.size, dtype=float)
    elif np.ndim(sigma) == 0:
        sig_val = as_real_float(sigma, "sigma")
        if sig_val <= 0.0:
            raise ValueError("sigma must be strictly positive.")
        sig_scalar = sig_val
        sig_arg = np.full(y_arr.size, sig_val, dtype=float)
        w = 1.0 / (sig_arg * sig_arg)
    else:
        sig_scalar = None
        sig_arg = as_1d(sigma, "sigma", min_n=y_arr.size, allow_nan=False)
        if sig_arg.size != y_arr.size:
            raise ValueError("sigma must have the same length as y.")
        if np.any(sig_arg <= 0.0):
            raise ValueError("sigma must contain strictly positive values.")
        w = 1.0 / (sig_arg * sig_arg)

    caught_opt_warn = False
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", optimize.OptimizeWarning)
        popt, pcov = optimize.curve_fit(
            func,
            x_arr,
            y_arr,
            p0=p0_arr,
            sigma=sig_arg,
            absolute_sigma=False,
            bounds=bounds,
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
            maxfev=50000,
        )
        caught_opt_warn = len(rec) > 0

    popt = np.asarray(popt, dtype=float)
    pcov = np.asarray(pcov, dtype=float)
    diag = np.diag(pcov)
    ill_cond = caught_opt_warn or (not np.isfinite(pcov).all()) or bool(np.any(diag <= 0.0))
    if not ill_cond and popt.size > 1:
        d = np.sqrt(diag)
        corr = pcov / np.outer(d, d)
        svals = np.linalg.svd(corr, compute_uv=False)
        if svals[-1] <= 1e-12 * svals[0]:
            ill_cond = True
    if ill_cond:
        warnings.warn(
            "Nonlinear fit covariance matrix pcov is singular or severely ill-conditioned; "
            "parameter standard errors may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    se = np.where(np.isfinite(diag) & (diag >= 0.0), np.sqrt(np.maximum(0.0, diag)), np.nan)
    resid = y_arr - np.asarray(func(x_arr, *popt), dtype=float).ravel()
    df = int(y_arr.size - popt.size)
    sse = float(np.sum(w * resid * resid))
    s_red = float(np.sqrt(sse / df))
    if sig_arg is None:
        s_out = s_red
        s_reduced_attr = None
        pred_sigma = s_red
    elif sig_scalar is not None:
        s_phys = float(s_red * sig_scalar)
        s_out = s_phys
        s_reduced_attr = s_red
        pred_sigma = s_phys
    else:
        s_out = s_red
        s_reduced_attr = s_red
        pred_sigma = float(s_red * float(np.median(sig_arg)))

    w_sum = float(np.sum(w))
    y_med = float(np.median(y_arr))
    dy = y_arr - y_med
    dy_bar = float(np.sum(w * dy) / w_sum)
    sst = float(np.sum(w * (dy - dy_bar) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0.0 else (1.0 if sse == 0.0 else float(np.nan))

    return NonlinearFit(
        func,
        names_list,
        popt,
        pcov,
        se,
        s_out,
        df,
        r2,
        x_arr,
        y_arr,
        _s_reduced=s_reduced_attr,
        _pred_sigma=pred_sigma,
    )


# ---------------------------------------------------------------------------- Deming
@dataclass(frozen=True)
class DemingFit:
    intercept: float
    slope: float
    intercept_ci: tuple[float, float]
    slope_ci: tuple[float, float]

    def summary(self) -> str:
        return (
            f"Deming regression:\n"
            f"  intercept = {self.intercept:.6g}  [{self.intercept_ci[0]:.6g}, {self.intercept_ci[1]:.6g}]\n"
            f"  slope     = {self.slope:.6g}  [{self.slope_ci[0]:.6g}, {self.slope_ci[1]:.6g}]"
        )

    def __str__(self) -> str:
        return self.summary()


def _scaled_std_1d(v: np.ndarray) -> float:
    med = float(np.median(v))
    d = v - med
    sc = float(np.max(np.abs(d)))
    if sc == 0.0:
        return 0.0
    u = d / sc
    c = u - float(np.mean(u))
    return float(sc * np.sqrt(np.sum(c * c) / (v.size - 1)))


def deming(x, y, error_ratio: float = 1.0, conf: float = 0.95) -> DemingFit:
    """Deming regression for method comparison, when both x and y carry measurement error.

    ``error_ratio`` = var(error in y) / var(error in x) (1 for two similar methods).
    Confidence intervals by the jackknife (Linnet 1990).
    """
    lam = as_real_float(error_ratio, "error_ratio")
    if lam <= 0.0:
        raise ValueError("error_ratio must be strictly positive.")
    c = check_conf(conf)
    ax, ay = as_paired_1d(x, y, "x", "y", min_n=3)

    def estimate(xx: np.ndarray, yy: np.ndarray) -> tuple[float, float]:
        mx = float(np.median(xx))
        my = float(np.median(yy))
        dx = xx - mx
        dy = yy - my
        sx = float(np.max(np.abs(dx)))
        sy = float(np.max(np.abs(dy)))
        if sx == 0.0:
            raise ValueError("Deming regression requires non-constant x values.")
        if sy == 0.0:
            return my, 0.0

        ux = dx / sx
        uy = dy / sy
        ux_bar = float(np.mean(ux))
        uy_bar = float(np.mean(uy))
        cx = ux - ux_bar
        cy = uy - uy_bar

        sxx = float(np.sum(cx * cx))
        syy = float(np.sum(cy * cy))
        sxy = float(np.sum(cx * cy))

        with np.errstate(over="ignore", under="ignore"):
            lam_tilde = lam * ((sx / sy) ** 2)

        if not np.isfinite(lam_tilde):
            b_tilde = sxy / sxx
        elif lam_tilde == 0.0:
            if sxy == 0.0:
                raise ValueError("Deming regression slope is undefined (uncorrelated x and y at zero error_ratio).")
            b_tilde = syy / sxy
        else:
            u = syy - lam_tilde * sxx
            if sxy == 0.0:
                if u < 0.0:
                    b_tilde = 0.0
                else:
                    raise ValueError("Deming regression slope is undefined (vertical line with sxy == 0).")
            elif u >= 0.0:
                r = float(np.hypot(u, 2.0 * np.sqrt(lam_tilde) * sxy))
                b_tilde = (u + r) / (2.0 * sxy)
            else:
                # Cancellation-free root when u < 0 (converges smoothly to OLS sxy/sxx as error_ratio -> inf)
                r = float(np.hypot(u, 2.0 * np.sqrt(lam_tilde) * sxy))
                b_tilde = (2.0 * lam_tilde * sxy) / (-u + r)

        b_val = float(b_tilde * (sy / sx))
        a_val = float((my - b_val * mx) + (sy * uy_bar - b_val * sx * ux_bar))
        return a_val, b_val

    a, b = estimate(ax, ay)
    n = int(ax.size)
    jack = np.array([estimate(np.delete(ax, i), np.delete(ay, i)) for i in range(n)], dtype=float)
    pseudo_a = a + (n - 1) * (a - jack[:, 0])
    pseudo_b = b + (n - 1) * (b - jack[:, 1])
    se_a = _scaled_std_1d(pseudo_a) / np.sqrt(n)
    se_b = _scaled_std_1d(pseudo_b) / np.sqrt(n)
    t_crit = float(stats.t.isf((1.0 - c) / 2.0, n - 1))
    ha = t_crit * se_a
    hb = t_crit * se_b
    return DemingFit(float(a), float(b), (float(a - ha), float(a + ha)), (float(b - hb), float(b + hb)))
