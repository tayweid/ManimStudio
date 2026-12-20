"""The statistics a plot draws, with numpy alone.

manimstudio's dependency list has no scipy (DECISIONS.md, "The dependency
trim"), and a plot must not bring it back, so the least-squares line and
the one distribution quantile its band needs are written here and held to
scipy's numbers in tests/test_plotting.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz's evaluation of the continued fraction for the incomplete
    beta function (Numerical Recipes, betacf)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - _log_beta(a, b))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Student's t distribution function."""
    tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """The t value below which a fraction `p` of Student's t with `df`
    degrees of freedom lies."""
    if not 0.0 < p < 1.0:
        raise ValueError("a quantile's probability lies strictly between 0 and 1")
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    low, high = 0.0, 1.0
    while t_cdf(high, df) < p:
        low, high = high, high * 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if t_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
        if high - low <= 1e-13 * max(1.0, high):
            break
    return 0.5 * (low + high)


@dataclass(frozen=True)
class LinearFit:
    """A least-squares line through (x, y)."""
    intercept: float
    slope: float
    n: int
    x_mean: float
    sxx: float              # the sum of squared deviations of x
    residual_variance: float   # with n - 2 degrees of freedom

    def predict(self, x) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(x, dtype=float)

    def mean_interval(self, x, level: float = 0.95):
        """The interval for the line's own height at `x` (the confidence
        band of the mean, not of a new observation)."""
        x = np.asarray(x, dtype=float)
        centre = self.predict(x)
        if self.n <= 2:
            return centre, centre
        t = t_quantile(0.5 + level / 2.0, self.n - 2)
        spread = np.sqrt(self.residual_variance * (
            1.0 / self.n + (x - self.x_mean) ** 2 / self.sxx))
        return centre - t * spread, centre + t * spread


def fit_line(x, y) -> LinearFit:
    """Least squares of y on x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("a line needs at least two points")
    x_mean, y_mean = x.mean(), y.mean()
    sxx = float(((x - x_mean) ** 2).sum())
    if sxx == 0.0:
        raise ValueError("a line needs more than one distinct x")
    slope = float(((x - x_mean) * (y - y_mean)).sum() / sxx)
    intercept = float(y_mean - slope * x_mean)
    residuals = y - (intercept + slope * x)
    variance = float((residuals ** 2).sum() / (n - 2)) if n > 2 else 0.0
    return LinearFit(intercept, slope, n, float(x_mean), sxx, variance)


def nice_ticks(low: float, high: float, target: int = 5):
    """(first, last, step) of round tick values that cover [low, high]
    in about `target` steps: steps of 1, 2 or 5 times a power of ten."""
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("ticks need finite ends")
    if high == low:
        low, high = low - 0.5, high + 0.5
    raw = (high - low) / max(target, 1)
    power = 10.0 ** math.floor(math.log10(raw))
    step = power * min((1.0, 2.0, 5.0, 10.0), key=lambda m: abs(m * power - raw))
    first = math.floor(low / step + 1e-9) * step
    last = math.ceil(high / step - 1e-9) * step
    return first, last, step


@dataclass(frozen=True)
class LeastSquares:
    """Least squares of y on the columns of a design matrix."""
    coefficients: np.ndarray
    unscaled_covariance: np.ndarray   # (X'X)^-1
    residual_variance: float
    df: int                            # residual degrees of freedom
    n: int

    def predict(self, design) -> np.ndarray:
        return np.asarray(design, dtype=float) @ self.coefficients

    def mean_interval(self, design, level: float = 0.95):
        """The interval for the fitted mean at each row of `design`."""
        design = np.asarray(design, dtype=float)
        centre = design @ self.coefficients
        if self.df <= 0:
            return centre, centre
        leverage = np.einsum("ij,jk,ik->i", design, self.unscaled_covariance, design)
        spread = np.sqrt(np.clip(self.residual_variance * leverage, 0.0, None))
        t = t_quantile(0.5 + level / 2.0, self.df)
        return centre - t * spread, centre + t * spread


def least_squares(design, y) -> LeastSquares:
    """Fit y on a design matrix whose columns may be collinear (the
    pseudo-inverse then gives the minimum-norm coefficients)."""
    design = np.asarray(design, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = design.shape
    unscaled = np.linalg.pinv(design.T @ design)
    coefficients = unscaled @ design.T @ y
    rank = int(np.linalg.matrix_rank(design))
    df = n - rank
    residuals = y - design @ coefficients
    variance = float(residuals @ residuals / df) if df > 0 else 0.0
    return LeastSquares(coefficients, unscaled, variance, df, n)


@dataclass(frozen=True)
class PolynomialFit:
    """A least-squares polynomial in x (raw powers, as flexplot's
    "quadratic" and "cubic" are)."""
    degree: int
    fit: LeastSquares
    centre: float    # x is centred before its powers are taken, for conditioning

    def _design(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float) - self.centre
        return np.vander(x, self.degree + 1, increasing=True)

    @property
    def n(self) -> int:
        return self.fit.n

    def predict(self, x) -> np.ndarray:
        return self.fit.predict(self._design(x))

    def mean_interval(self, x, level: float = 0.95):
        return self.fit.mean_interval(self._design(x), level)


def fit_polynomial(x, y, degree: int) -> PolynomialFit:
    x = np.asarray(x, dtype=float)
    centre = float(x.mean())
    design = np.vander(x - centre, degree + 1, increasing=True)
    return PolynomialFit(degree, least_squares(design, y), centre)


LOESS_SPAN = 0.75      # R's loess, which is ggplot's and so flexplot's
LOESS_DEGREE = 2
# The band needs the whole n-by-n smoother matrix; past this many points
# the curve is drawn without one
LOESS_BAND_LIMIT = 2000


def _loess_rows(x: np.ndarray, at: np.ndarray, span: float, degree: int) -> np.ndarray:
    """The smoother's rows: `rows @ y` is the loess curve at `at`. Each is
    the intercept row of a weighted least-squares polynomial about its
    point, weighted by tricube of distance to the span's nearest points."""
    n = len(x)
    q = int(min(n, max(degree + 1, math.ceil(span * n))))
    rows = np.zeros((len(at), n))
    for i, x0 in enumerate(at):
        distance = np.abs(x - x0)
        reach = np.partition(distance, q - 1)[q - 1]
        if span > 1:
            reach *= span
        if reach <= 0:
            reach = distance.max() or 1.0
        weight = np.clip(1.0 - (distance / reach) ** 3, 0.0, None) ** 3
        design = np.vander(x - x0, degree + 1, increasing=True)
        weighted = design * weight[:, None]
        rows[i] = (np.linalg.pinv(design.T @ weighted) @ weighted.T)[0]
    return rows


@dataclass(frozen=True)
class LoessFit:
    """A loess curve: local quadratics, tricube weights, three quarters
    of the points in each window."""
    x: np.ndarray
    y: np.ndarray
    span: float = LOESS_SPAN
    degree: int = LOESS_DEGREE

    @property
    def n(self) -> int:
        return len(self.x)

    def predict(self, at) -> np.ndarray:
        at = np.atleast_1d(np.asarray(at, dtype=float))
        return _loess_rows(self.x, at, self.span, self.degree) @ self.y

    def mean_interval(self, at, level: float = 0.95):
        """The curve's band, by loess's own approximation: the residual
        variance over delta1 = tr((I-L)'(I-L)), on delta1^2/delta2
        degrees of freedom."""
        at = np.atleast_1d(np.asarray(at, dtype=float))
        rows = _loess_rows(self.x, at, self.span, self.degree)
        centre = rows @ self.y
        if self.n > LOESS_BAND_LIMIT:
            return centre, centre
        smoother = _loess_rows(self.x, self.x, self.span, self.degree)
        residual_maker = np.eye(self.n) - smoother
        gram = residual_maker.T @ residual_maker
        delta1 = float(np.trace(gram))
        delta2 = float(np.sum(gram * gram))
        if delta1 <= 1e-9 or delta2 <= 0:
            return centre, centre
        residuals = residual_maker @ self.y
        variance = float(residuals @ residuals) / delta1
        spread = np.sqrt(variance * np.sum(rows * rows, axis=1))
        t = t_quantile(0.5 + level / 2.0, max(delta1 * delta1 / delta2, 1.0))
        return centre - t * spread, centre + t * spread


def fit_loess(x, y, span: float = LOESS_SPAN, degree: int = LOESS_DEGREE) -> LoessFit:
    return LoessFit(np.asarray(x, dtype=float), np.asarray(y, dtype=float), span, degree)


METHODS = ("loess", "lm", "quadratic", "cubic")


def fit_curve(x, y, method: str = "loess"):
    """The curve flexplot's `method` names through (x, y). Too few
    distinct x for a method falls back to the next simpler one."""
    if method not in METHODS:
        raise ValueError(f"method is one of {', '.join(METHODS)}, not {method!r}")
    x = np.asarray(x, dtype=float)
    distinct = len(np.unique(x))
    if distinct < 2:
        return None
    if method == "loess" and distinct >= 4:
        return fit_loess(x, y)
    degree = {"cubic": 3, "quadratic": 2, "loess": 2}.get(method, 1)
    degree = min(degree, distinct - 1)
    if degree <= 1:
        return fit_line(x, y)
    return fit_polynomial(x, y, degree)


def spread_of(values, spread: str = "quartiles"):
    """(centre, low, high) of a group, by flexplot's `spread`: the median
    and the quartiles, or the mean and a standard deviation or a
    standard error either side."""
    values = np.asarray(values, dtype=float)
    if spread == "quartiles":
        low, centre, high = np.percentile(values, [25, 50, 75])
        return float(centre), float(low), float(high)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    if spread == "stdev":
        return mean, mean - sd, mean + sd
    if spread == "sterr":
        half = 1.96 * sd / math.sqrt(len(values)) if len(values) else 0.0
        return mean, mean - half, mean + half
    raise ValueError(f"spread is 'quartiles', 'stdev' or 'sterr', not {spread!r}")
