"""The statistics a plot draws, with numpy alone.

maniml's dependency list has no scipy (DECISIONS.md, "The dependency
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
