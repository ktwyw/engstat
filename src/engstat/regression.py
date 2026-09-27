"""Linear and nonlinear regression with full statistical inference.

* :func:`ols` / :func:`linear` / :func:`polynomial` return a :class:`LinearFit` with coefficients,
  standard errors, t and p values, confidence intervals, the ANOVA table, R^2, confidence and
  prediction bands, and diagnostics (leverage, studentized residuals, Cook's distance, VIF,
  Durbin-Watson). Solved by SVD, which reproduces the NIST StRD Longley results to ~1e-11.
* :class:`Calibration` - calibration curves with inverse prediction, LOD and LOQ (ICH Q2).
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

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from ._common import as_1d, check_conf, table


class LinearFit:
    """Weighted or ordinary least-squares fit of y = X b (X already contains any intercept column)."""

    def __init__(self, X, y, names=None, weights=None, has_intercept: bool = True):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different numbers of rows.")
        self.X, self.y = X, y
        self.n, self.p = X.shape
        if self.n <= self.p:
            raise ValueError("Need more observations than parameters.")
        self.names = list(names) if names is not None else [f"b{i}" for i in range(self.p)]
        self.w = np.ones(self.n) if weights is None else np.asarray(weights, dtype=float).ravel()
        self.has_intercept = has_intercept
        sw = np.sqrt(self.w)
        Xw, yw = X * sw[:, None], y * sw
        U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
        if S.min() <= S.max() * 1e-14:
            raise np.linalg.LinAlgError("Design matrix is (numerically) rank deficient.")
        self.coef = Vt.T @ ((U.T @ yw) / S)
        self.fitted = X @ self.coef
        self.residuals = y - self.fitted
        self.df_resid = self.n - self.p
        self.sse = float(np.sum(self.w * self.residuals**2))
        self.sigma = float(np.sqrt(self.sse / self.df_resid))  # residual standard deviation
        self._xtx_inv = (Vt.T / S**2) @ Vt
        self.cov = self.sigma**2 * self._xtx_inv
        self.se = np.sqrt(np.diag(self.cov))
        self.t = self.coef / self.se
        self.p_values = 2 * stats.t.sf(np.abs(self.t), self.df_resid)
        self.leverage = np.sum(U**2, axis=1)  # diagonal of the hat matrix
        if has_intercept:
            ybar = np.sum(self.w * y) / np.sum(self.w)
            self.sst = float(np.sum(self.w * (y - ybar) ** 2))
            self.df_model = self.p - 1
        else:
            self.sst = float(np.sum(self.w * y**2))
            self.df_model = self.p
        self.ssr = self.sst - self.sse
        self.r2 = float(self.ssr / self.sst)
        df_tot = self.n - 1 if has_intercept else self.n
        self.adj_r2 = float(1 - (1 - self.r2) * df_tot / self.df_resid)
        self.f_stat = float((self.ssr / self.df_model) / (self.sse / self.df_resid)) if self.df_model else np.nan
        self.f_p = float(stats.f.sf(self.f_stat, self.df_model, self.df_resid)) if self.df_model else np.nan

    # ------------------------------------------------------------------ inference
    def conf_int(self, conf: float = 0.95) -> np.ndarray:
        """Confidence intervals for the coefficients, shape (p, 2)."""
        h = stats.t.ppf(0.5 + check_conf(conf) / 2, self.df_resid) * self.se
        return np.column_stack([self.coef - h, self.coef + h])

    def predict(self, X_new, interval: str | None = None, conf: float = 0.95):
        """Predictions; with interval='confidence' (mean response) or 'prediction' (new observation)
        returns (mean, lower, upper)."""
        Xn = np.atleast_2d(np.asarray(X_new, dtype=float))
        mean = Xn @ self.coef
        if interval is None:
            return mean
        var_mean = np.einsum("ij,jk,ik->i", Xn, self.cov, Xn)
        if interval == "confidence":
            se = np.sqrt(var_mean)
        elif interval == "prediction":
            se = np.sqrt(var_mean + self.sigma**2)
        else:
            raise ValueError("interval must be None, 'confidence' or 'prediction'.")
        h = stats.t.ppf(0.5 + check_conf(conf) / 2, self.df_resid) * se
        return mean, mean - h, mean + h

    # ------------------------------------------------------------------ diagnostics
    @property
    def standardized_residuals(self) -> np.ndarray:
        """Internally studentized residuals e_i sqrt(w_i) / (s sqrt(1 - h_i))."""
        return self.residuals * np.sqrt(self.w) / (self.sigma * np.sqrt(1 - self.leverage))

    @property
    def studentized_residuals(self) -> np.ndarray:
        """Externally studentized residuals (compare with t, df = n - p - 1): flag |t| > 3."""
        r = self.standardized_residuals
        return r * np.sqrt((self.df_resid - 1) / np.maximum(self.df_resid - r**2, 1e-12))

    @property
    def cooks_distance(self) -> np.ndarray:
        """Cook's distance: influence of each point on the whole fit (values > ~4/n deserve a look)."""
        r, h = self.standardized_residuals, self.leverage
        return r**2 * h / (self.p * (1 - h))

    @property
    def durbin_watson(self) -> float:
        """Durbin-Watson statistic (~2 for uncorrelated residuals; < 1.5 suggests positive autocorrelation)."""
        e = self.residuals
        return float(np.sum(np.diff(e) ** 2) / np.sum(e**2))

    def vif(self) -> dict[str, float]:
        """Variance inflation factors of the predictors (> 10 indicates serious multicollinearity)."""
        start = 1 if self.has_intercept else 0
        Z = self.X[:, start:]
        if Z.shape[1] < 2:
            return {self.names[start]: 1.0} if Z.shape[1] == 1 else {}
        corr_inv = np.linalg.inv(np.corrcoef(Z, rowvar=False))
        return {n: float(v) for n, v in zip(self.names[start:], np.diag(corr_inv))}

    def anova_table(self) -> str:
        rows = [("Regression", self.df_model, self.ssr, self.ssr / self.df_model if self.df_model else np.nan,
                 self.f_stat, self.f_p),
                ("Residual", self.df_resid, self.sse, self.sse / self.df_resid, np.nan, np.nan),
                ("Total", self.df_model + self.df_resid, self.sst, np.nan, np.nan, np.nan)]
        return table(["Source", "df", "SS", "MS", "F", "p"], rows)

    def summary(self, conf: float = 0.95) -> str:
        ci = self.conf_int(conf)
        rows = [(nm, b, s, t, p, lo, hi) for nm, b, s, t, p, (lo, hi) in
                zip(self.names, self.coef, self.se, self.t, self.p_values, ci)]
        pct = f"{conf:.0%}"
        coef_tab = table(["term", "estimate", "std.err", "t", "p", f"{pct} low", f"{pct} high"], rows)
        head = (f"n = {self.n}, parameters = {self.p}, residual s = {self.sigma:.6g}, "
                f"R^2 = {self.r2:.6f}, adj. R^2 = {self.adj_r2:.6f}")
        return "\n".join([head, "", coef_tab, "", self.anova_table()])

    def __str__(self) -> str:
        return self.summary()


def ols(X, y, names=None, intercept: bool = True, weights=None) -> LinearFit:
    """Multiple linear regression. ``X`` has one column per predictor; an intercept is added unless
    ``intercept=False``. ``weights`` are inverse variances (weighted least squares)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    names = list(names) if names is not None else [f"x{i + 1}" for i in range(X.shape[1])]
    if intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
        names = ["intercept", *names]
    return LinearFit(X, y, names, weights, has_intercept=intercept)


def linear(x, y, weights=None) -> LinearFit:
    """Straight line y = b0 + b1 x."""
    return ols(np.asarray(x, dtype=float)[:, None], y, ["slope"], weights=weights)


def polynomial(x, y, degree: int = 2, weights=None) -> LinearFit:
    """Polynomial y = b0 + b1 x + ... + b_d x^d."""
    x = np.asarray(x, dtype=float)
    X = np.column_stack([x**k for k in range(1, degree + 1)])
    return ols(X, y, [f"x^{k}" if k > 1 else "x" for k in range(1, degree + 1)], weights=weights)


# ---------------------------------------------------------------------------- calibration
class Calibration:
    """Linear calibration curve signal = a + b * concentration, with inverse prediction.

    >>> cal = Calibration([0, 1, 2, 4, 8], [0.02, 0.21, 0.40, 0.81, 1.60])
    >>> round(cal.concentration(0.5)[0], 3)
    2.455
    """

    def __init__(self, concentration, signal, weights=None):
        self.x = as_1d(concentration, "concentration", 3)
        self.y = as_1d(signal, "signal", 3)
        self.fit = linear(self.x, self.y, weights)
        self.intercept, self.slope = self.fit.coef
        self.sxx = float(np.sum((self.x - self.x.mean()) ** 2))

    def concentration(self, signal, replicates: int = 1, conf: float = 0.95) -> tuple[float, float, float]:
        """Concentration from a measured signal (mean of ``replicates`` readings): (x0, low, high).

        s_x0 = (s / b) sqrt(1/m + 1/n + (y0 - ybar)^2 / (b^2 Sxx))   (e.g. Miller & Miller)."""
        f = self.fit
        y0 = float(np.mean(signal))
        x0 = (y0 - self.intercept) / self.slope
        s_x0 = f.sigma / abs(self.slope) * np.sqrt(
            1 / replicates + 1 / f.n + (y0 - self.y.mean()) ** 2 / (self.slope**2 * self.sxx))
        h = stats.t.ppf(0.5 + check_conf(conf) / 2, f.df_resid) * s_x0
        return float(x0), float(x0 - h), float(x0 + h)

    def lod(self) -> float:
        """Limit of detection 3.3 s / b, with s the residual standard deviation (ICH Q2)."""
        return float(3.3 * self.fit.sigma / self.slope)

    def loq(self) -> float:
        """Limit of quantitation 10 s / b (ICH Q2)."""
        return float(10.0 * self.fit.sigma / self.slope)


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

    def conf_int(self, conf: float = 0.95) -> np.ndarray:
        h = stats.t.ppf(0.5 + check_conf(conf) / 2, self.df_resid) * self.se
        return np.column_stack([self.params - h, self.params + h])

    def predict(self, x_new, interval: str | None = None, conf: float = 0.95):
        """Predictions; confidence/prediction bands from the delta method (linearised model)."""
        x_new = np.asarray(x_new, dtype=float)
        mean = np.asarray(self.func(x_new, *self.params), dtype=float)
        if interval is None:
            return mean
        J = np.empty((mean.size, self.params.size))  # d f / d p by central differences
        for j, p in enumerate(self.params):
            h = 1e-6 * max(abs(p), 1e-8)
            up, dn = self.params.copy(), self.params.copy()
            up[j] += h
            dn[j] -= h
            J[:, j] = (np.asarray(self.func(x_new, *up)) - np.asarray(self.func(x_new, *dn))).ravel() / (2 * h)
        var = np.einsum("ij,jk,ik->i", J, self.cov, J)
        if interval == "prediction":
            var = var + self.sigma**2
        elif interval != "confidence":
            raise ValueError("interval must be None, 'confidence' or 'prediction'.")
        h = stats.t.ppf(0.5 + check_conf(conf) / 2, self.df_resid) * np.sqrt(var)
        return mean, mean - h, mean + h

    def summary(self, conf: float = 0.95) -> str:
        ci = self.conf_int(conf)
        rows = [(n, p, s, lo, hi) for n, p, s, (lo, hi) in zip(self.names, self.params, self.se, ci)]
        return (f"residual s = {self.sigma:.6g} (df = {self.df_resid}), R^2 = {self.r2:.6f}\n\n"
                + table(["parameter", "estimate", "std.err", f"{conf:.0%} low", f"{conf:.0%} high"], rows))

    def __str__(self) -> str:
        return self.summary()


def nonlinear(func, x, y, p0, names=None, sigma=None, bounds=(-np.inf, np.inf)) -> NonlinearFit:
    """Nonlinear least squares y = func(x, *params) with parameter standard errors and CIs.

    Standard errors come from the Jacobian at the optimum scaled by the residual variance
    (as in most statistics packages). ``x`` may be an array of several predictors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    popt, pcov = optimize.curve_fit(func, x, y, p0=p0, sigma=sigma, absolute_sigma=False, bounds=bounds,
                                    ftol=1e-14, xtol=1e-14, gtol=1e-14, maxfev=50000)
    resid = y - np.asarray(func(x, *popt)).ravel()
    df = y.size - popt.size
    w = 1.0 if sigma is None else 1 / np.asarray(sigma, dtype=float) ** 2
    s = float(np.sqrt(np.sum(w * resid**2) / df))
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean()) ** 2)
    names = list(names) if names is not None else [f"p{i}" for i in range(popt.size)]
    return NonlinearFit(func, names, popt, pcov, np.sqrt(np.diag(pcov)), s, df, float(r2), x, y)


# ---------------------------------------------------------------------------- Deming
@dataclass(frozen=True)
class DemingFit:
    intercept: float
    slope: float
    intercept_ci: tuple[float, float]
    slope_ci: tuple[float, float]


def deming(x, y, error_ratio: float = 1.0, conf: float = 0.95) -> DemingFit:
    """Deming regression for method comparison, when BOTH x and y carry measurement error.

    ``error_ratio`` = var(error in y) / var(error in x) (1 for two similar methods).
    Confidence intervals by the jackknife (Linnet 1990)."""
    x, y = as_1d(x, "x", 3), as_1d(y, "y", 3)
    if x.size != y.size:
        raise ValueError("x and y must have the same length.")

    def estimate(xx, yy):
        sxx, syy = np.var(xx, ddof=1), np.var(yy, ddof=1)
        sxy = np.cov(xx, yy, ddof=1)[0, 1]
        lam = error_ratio
        b = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (2 * sxy)
        return yy.mean() - b * xx.mean(), b

    a, b = estimate(x, y)
    n = x.size
    jack = np.array([estimate(np.delete(x, i), np.delete(y, i)) for i in range(n)])
    pseudo = n * np.array([a, b]) - (n - 1) * jack  # jackknife pseudo-values
    se = pseudo.std(axis=0, ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + check_conf(conf) / 2, n - 1) * se
    return DemingFit(float(a), float(b), (a - h[0], a + h[0]), (b - h[1], b + h[1]))
