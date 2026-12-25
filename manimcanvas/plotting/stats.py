"""The statistics a plot draws, with numpy alone.

manimcanvas's dependency list has no scipy (DECISIONS.md, "The dependency
trim"), and a plot must not bring it back, so the least-squares line and
the one distribution quantile its band needs are written here and held to
scipy's numbers in tests/test_plotting.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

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


def t_density(t, df: float) -> np.ndarray:
    """Student's t density."""
    t = np.asarray(t, dtype=float)
    front = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    return np.exp(front - (df + 1) / 2 * np.log1p(t * t / df))


def normal_quantile(p: float) -> float:
    return NormalDist().inv_cdf(p)


def normal_density(z) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def two_sided_p(statistic: float, df: float | None = None) -> float:
    """The chance of a statistic this far from zero either way, by
    Student's t with `df` degrees of freedom, or the normal with none."""
    if not math.isfinite(statistic):
        return 0.0 if math.isinf(statistic) else math.nan
    if df is None:
        return math.erfc(abs(statistic) / math.sqrt(2.0))
    return regularized_incomplete_beta(
        df / 2.0, 0.5, df / (df + statistic * statistic))


def critical_value(level: float, df: float | None = None) -> float:
    """How many standard errors either side an interval at `level` takes."""
    p = 0.5 + level / 2.0
    return normal_quantile(p) if df is None else t_quantile(p, df)


def f_sf(f: float, df1: float, df2: float) -> float:
    """The chance of an F statistic above `f`."""
    if f <= 0:
        return 1.0
    return regularized_incomplete_beta(df2 / 2.0, df1 / 2.0, df2 / (df2 + df1 * f))


def f_density(f, df1: float, df2: float) -> np.ndarray:
    """The density of an F statistic."""
    f = np.asarray(f, dtype=float)
    out = np.zeros_like(f)
    inside = f > 0
    x = f[inside]
    out[inside] = np.exp(
        0.5 * df1 * math.log(df1 / df2) + (0.5 * df1 - 1) * np.log(x)
        - 0.5 * (df1 + df2) * np.log1p(df1 * x / df2) - _log_beta(df1 / 2, df2 / 2))
    return out


def f_quantile(p: float, df1: float, df2: float) -> float:
    """The F value below which a fraction `p` of the distribution lies."""
    if not 0.0 < p < 1.0:
        raise ValueError("a quantile's probability lies strictly between 0 and 1")
    low, high = 0.0, 1.0
    while f_sf(high, df1, df2) > 1.0 - p:
        low, high = high, high * 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if f_sf(middle, df1, df2) > 1.0 - p:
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
    covariance: np.ndarray             # the coefficients', classical or robust
    robust: bool = False

    @property
    def reference_df(self) -> int | None:
        """The t distribution's degrees of freedom, or None where the
        errors are robust and read against the normal, as statsmodels
        reads them."""
        return None if self.robust else self.df

    def predict(self, design) -> np.ndarray:
        return np.asarray(design, dtype=float) @ self.coefficients

    def variance_at(self, design) -> np.ndarray:
        """The variance of the fitted mean at each row of `design`."""
        design = np.asarray(design, dtype=float)
        return np.clip(np.einsum("ij,jk,ik->i", design, self.covariance, design), 0.0, None)

    def _interval(self, design, variance, level):
        centre = self.predict(design)
        if self.df <= 0:
            return centre, centre
        reach = critical_value(level, self.reference_df) * np.sqrt(variance)
        return centre - reach, centre + reach

    def mean_interval(self, design, level: float = 0.95):
        """The interval for the fitted mean at each row of `design`."""
        return self._interval(design, self.variance_at(design), level)

    def prediction_interval(self, design, level: float = 0.95):
        """The interval for one new observation at each row of `design`."""
        return self._interval(
            design, self.variance_at(design) + self.residual_variance, level)


# The errors `least_squares` can give, as a plot names them
COVARIANCE_NAMES = {"nonrobust": "classical", "HC0": "robust (HC0)", "HC1": "robust (HC1)",
                    "HC2": "robust (HC2)", "HC3": "robust (HC3)"}


def _robust_covariance(design, unscaled, residuals, df: int, cov_type: str) -> np.ndarray:
    """White's covariance, the squared residuals in place of one common
    variance: HC1 scales them by n / (n - k), HC2 and HC3 by each row's
    leverage."""
    squared = residuals ** 2
    if cov_type == "HC1":
        squared = squared * len(residuals) / df
    elif cov_type in ("HC2", "HC3"):
        leverage = np.einsum("ij,jk,ik->i", design, unscaled, design)
        # A row the model fits by itself has leverage one and no residual
        spare = np.clip(1.0 - leverage, 1e-12, None)
        squared = np.where(1.0 - leverage < 1e-9, 0.0,
                           squared / (spare if cov_type == "HC2" else spare ** 2))
    return unscaled @ (design.T * squared) @ design @ unscaled


def centred(design, others, weights) -> tuple[np.ndarray, np.ndarray]:
    """A design matrix, and other rows of the same columns, with each
    column measured from its mean where there is a constant to take that
    up, and at unit length: what they span and predict is the same."""
    design, others = np.asarray(design, dtype=float), np.asarray(others, dtype=float)
    level = np.flatnonzero((design.max(axis=0) == design.min(axis=0)) & (design[0] != 0))
    if len(level):
        shift = np.average(design, axis=0, weights=weights) / design[0, level[0]]
        shift[level[0]] = 0.0
        others = others - others[:, level[:1]] * shift
        design = design - design[:, level[:1]] * shift
    length = np.sqrt((weights[:, None] * design ** 2).sum(axis=0))
    length[length == 0] = 1.0
    return design / length, others / length


def _inverse(design) -> np.ndarray:
    """The pseudo-inverse, with a direction that `rank` does not count
    left out. numpy's own limit is so near rounding that a column the
    others add up to may pass it, and its variance is then boundless."""
    return np.linalg.pinv(design, rcond=max(design.shape) * np.finfo(float).eps)


def fitted_variance(design, residuals, gradients, df: int, cov_type: str = "nonrobust",
                    weights=None) -> np.ndarray:
    """The variance of a least-squares model's fitted mean, or of any sum
    of its coefficients, at each row of `gradients`. The covariance of the
    coefficients would give it but for rounding: with x a million from
    zero the slope's and the intercept's shares are vast and cancel. Here
    each column is measured from its mean first, and the sums are made in
    directions at right angles, so they are never vast.
    Robust errors read a row's variance off its residual, and a row the
    model gives a coefficient of its own has none: a fitted mean is nan
    where such rows, at the model's average variance, would be a tenth of
    its own or more, and elsewhere what the source would say."""
    weights = np.ones(len(design)) if weights is None else np.asarray(weights, dtype=float)
    design, gradients = centred(design, gradients, weights)
    root = np.sqrt(weights)
    design, residuals = design * root[:, None], np.asarray(residuals, dtype=float) * root
    directions, sizes, turn = np.linalg.svd(design, full_matrices=False)
    kept = sizes > max(design.shape) * np.finfo(float).eps * sizes[0]
    design, gradients = directions[:, kept], gradients @ (turn[kept].T / sizes[kept])
    unscaled = np.eye(int(kept.sum()))
    if cov_type == "nonrobust":
        covariance = float(residuals @ residuals) / df * unscaled
    else:
        covariance = _robust_covariance(design, unscaled, residuals, df, cov_type)
    variance = np.clip(((gradients @ covariance) * gradients).sum(axis=1), 0.0, None)
    if cov_type != "nonrobust":
        alone = (design ** 2).sum(axis=1) > 1 - 1e-9
        if alone.any():
            unseen = ((gradients @ design[alone].T) ** 2).sum(axis=1) * (
                float(residuals @ residuals) / max(df, 1))
            variance = np.where(unseen > 0.1 * np.nan_to_num(variance), np.nan, variance)
    return variance


def least_squares(design, y, cov_type: str = "nonrobust") -> LeastSquares:
    """Fit y on a design matrix whose columns may be collinear (the
    pseudo-inverse then gives the minimum-norm coefficients)."""
    design = np.asarray(design, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = design.shape
    # Columns scaled to unit length first: age beside age squared is
    # otherwise lost to rounding in the cross product
    scale = np.sqrt((design ** 2).sum(axis=0))
    scale[scale == 0] = 1.0
    inverse = _inverse(design / scale)
    coefficients = inverse @ y / scale
    unscaled = inverse @ inverse.T / np.outer(scale, scale)
    df = n - rank(design)
    residuals = y - design @ coefficients
    variance = float(residuals @ residuals / df) if df > 0 else 0.0
    if cov_type == "nonrobust" or df <= 0:
        covariance = variance * unscaled
    else:
        covariance = _robust_covariance(design, unscaled, residuals, df, cov_type)
    return LeastSquares(coefficients, unscaled, variance, df, n, covariance,
                        cov_type != "nonrobust")


def unit_columns(design) -> np.ndarray:
    """A design matrix with every column at unit length. What its columns
    span is the same, and a column of incomes beside one of zeros and ones
    no longer decides alone what counts as nothing: every question of rank
    and every projection is asked of this."""
    design = np.asarray(design, dtype=float)
    length = np.sqrt((design ** 2).sum(axis=0))
    return design / np.where(length > 0, length, 1.0)


def rank(design) -> int:
    return int(np.linalg.matrix_rank(unit_columns(design))) if np.size(design) else 0


def undecided(design) -> np.ndarray:
    """The directions, of unit columns, in which the coefficients can move
    and fit no worse: none, where each column says something of its own."""
    design = unit_columns(design)
    if not design.shape[1]:
        return np.zeros((0, 0))
    _, sizes, directions = np.linalg.svd(np.linalg.qr(design, mode="r"))
    kept = sizes > max(design.shape) * np.finfo(float).eps * sizes[0]
    return directions[int(kept.sum()):]


def unique(design) -> np.ndarray:
    """Which columns have a coefficient of their own: not those that
    others add up to."""
    return (undecided(design) ** 2).sum(axis=0) < 1e-12


def left_after(design, values, weights=None) -> np.ndarray:
    """What least squares on `design` leaves of `values`, one column or
    several, each row counted by its weight."""
    values = np.asarray(values, dtype=float)
    if not np.shape(design)[1]:
        return values
    root = np.ones(len(values)) if weights is None else np.sqrt(weights)
    # Scaled as they are weighed, the weights being part of the fit
    weighed = np.asarray(design, dtype=float) * root[:, None]
    length = np.sqrt((weighed ** 2).sum(axis=0))
    length[length == 0] = 1.0
    wanted = values * (root if values.ndim == 1 else root[:, None])
    fit = np.linalg.lstsq(weighed / length, wanted, rcond=None)[0]
    return values - (np.asarray(design, dtype=float) / length) @ fit


def has_constant(design) -> bool:
    """Whether a design matrix can fit a constant: an intercept, or a full
    set of indicators that add up to one."""
    return bool(np.abs(left_after(design, np.ones(len(design)))).max() < 1e-8)


def total_variation(design, y, weights=None) -> float:
    """What R² is a share of: the outcome's squared deviations from its
    mean, or from zero for a model with no constant."""
    y = np.asarray(y, dtype=float)
    weights = np.ones(len(y)) if weights is None else weights
    about = y - np.average(y, weights=weights) if has_constant(design) else y
    return float((weights * about ** 2).sum())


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
LOESS_LEAST = 10       # fewer points get a line: a local curve only joins them up
# The band needs the whole n-by-n smoother matrix, so past the limit the
# points are first averaged with their neighbours, each group counted for
# the points in it: no group holds more than a thousandth of the points or
# spans more than a five-hundredth of x, so the ends are as they were
LOESS_LIMIT, LOESS_GROUPS, LOESS_PLACES = 2000, 1000, 500
# A curve is never less certain than one point alone. At a point it never
# is, so there it is R's; between a value most rows share and the next, a
# quadratic resting on two or three would swing far outside the data
LOESS_LEAN = 1.0


def _loess_rows(x: np.ndarray, at: np.ndarray, span: float, degree: int,
                counts=None) -> np.ndarray:
    """The smoother's rows: `rows @ y` is the loess curve at `at`. Each is
    the intercept row of a weighted least-squares polynomial about its
    point, weighted by tricube of distance to the span's nearest points;
    `counts` says how many points each x stands for."""
    counts = np.ones(len(x)) if counts is None else counts
    n = counts.sum()
    # R's window, and never fewer points than say anything of a curve
    q = min(n, max(3 * (degree + 1), math.floor(span * n + 1e-5)))
    places, index = np.unique(at, return_inverse=True)
    distinct = np.unique(x)
    rows = np.zeros((len(places), len(x)))
    for i, x0 in enumerate(places):
        distance = np.abs(x - x0)
        reach = _window(distance, np.abs(distinct - x0), q, degree, counts)
        if span > 1:
            reach *= span
        weight = np.clip(1.0 - (distance / reach) ** 3, 0.0, None) ** 3 * counts
        rows[i] = _local_row((x - x0) / reach, weight, degree, counts)
    return rows[index.reshape(-1)]


def _local_row(away, weight, degree: int, counts) -> np.ndarray:
    """What a local polynomial's height at its own point takes of each
    value. Where it leans on a few points too far it is drawn toward the
    polynomial of one degree less, by just as much as it has to be, so the
    curve passes from one to the other without a step."""
    # Powers of the distance as a share of the window's, or x in the
    # thousands leaves the cross product with nothing but its last term
    design = np.vander(away, degree + 1, increasing=True)
    weighted = design * weight[:, None]
    row = np.linalg.pinv(design.T @ weighted, hermitian=True)[0] @ weighted.T
    lean = float((row * row / counts).sum())
    if lean <= LOESS_LEAN or degree == 0:
        return row
    step = _local_row(away, weight, degree - 1, counts) - row
    # The least share of the step that brings the sum down to its limit
    a, b = float((step * step / counts).sum()), float((row * step / counts).sum())
    toward = (-b - math.sqrt(max(b * b - a * (lean - LOESS_LEAN), 0.0))) / a
    return row + min(toward, 1.0) * step


def _window(distance, distinct, q: float, degree: int, counts) -> float:
    """How far a window reaches: to its q-th nearest point. That point
    weighs nothing, so where many share its distance (an income that is
    zero for most) the window goes on to the next place, until it holds
    half the points it is for and enough places for the polynomial."""
    order = np.argsort(distance, kind="stable")
    held = np.cumsum(counts[order])
    reach = float(distance[order[min(np.searchsorted(held, q - 1e-9), len(order) - 1)]])
    places = np.unique(distinct)
    while (2 * counts[distance < reach].sum() < q
           or np.count_nonzero(distinct < reach) <= degree):
        farther = places[places > reach]
        if not len(farther):
            return 1.5 * reach or 1.0
        reach = float(farther[0])
    return reach


@dataclass(frozen=True)
class LoessFit:
    """A loess curve: local quadratics, tricube weights, three quarters
    of the points in each window."""
    x: np.ndarray
    y: np.ndarray
    span: float = LOESS_SPAN
    degree: int = LOESS_DEGREE
    counts: np.ndarray | None = None    # how many points each stands for
    points: tuple | None = None         # what x and y are the means of, if they are

    @property
    def n(self) -> int:
        return len(self.x)

    def _rows(self, at) -> np.ndarray:
        return _loess_rows(self.x, at, self.span, self.degree, self.counts)

    def predict(self, at) -> np.ndarray:
        return self._rows(np.atleast_1d(np.asarray(at, dtype=float))) @ self.y

    def mean_interval(self, at, level: float = 0.95):
        """The curve's band, by loess's own approximation: the residual
        variance over delta1 = tr((I-L)'(I-L)), on delta1^2/delta2
        degrees of freedom."""
        rows = self._rows(np.atleast_1d(np.asarray(at, dtype=float)))
        centre = rows @ self.y
        if self.points is None:
            residual_maker = np.eye(self.n) - self._rows(self.x)
            gram = residual_maker.T @ residual_maker
            delta1, delta2 = float(np.trace(gram)), float(np.sum(gram * gram))
            if delta1 <= 1e-9 or delta2 <= 0:
                return centre, centre
            residuals = residual_maker @ self.y
            df, share = max(delta1 * delta1 / delta2, 1.0), rows * rows
        else:
            # The same trace over the points each group stands for, from
            # some of the groups: it is all but the number of points, and
            # with this many the two deltas are as good as one
            x, y = self.points
            some = np.unique(np.linspace(0, self.n - 1, 200).round().astype(int))
            smoother = self._rows(self.x[some])
            residuals = y - np.interp(x, self.x[some], smoother @ self.y)
            taken = ((smoother ** 2 / self.counts).sum(axis=1)
                     - 2 * smoother[np.arange(len(some)), some] / self.counts[some])
            delta1 = df = len(x) + float(
                self.counts @ np.interp(self.x, self.x[some], taken))
            share = rows * rows / self.counts
        spread = np.sqrt(float(residuals @ residuals) / delta1 * share.sum(axis=1))
        t = t_quantile(0.5 + level / 2.0, df)
        return centre - t * spread, centre + t * spread


def fit_loess(x, y, span: float = LOESS_SPAN, degree: int = LOESS_DEGREE) -> LoessFit:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    if n <= LOESS_LIMIT:
        return LoessFit(x, y, span, degree)
    order = np.argsort(x, kind="stable")
    ordered = x[order]
    place = np.floor((ordered - ordered[0]) / (np.ptp(ordered) or 1.0) * LOESS_PLACES)
    first = np.flatnonzero(np.r_[True, np.diff(place) > 0])
    along = np.arange(n) - np.repeat(first, np.diff(np.r_[first, n]))
    cuts = np.flatnonzero(along % math.ceil(n / LOESS_GROUPS) == 0)
    counts = np.diff(np.r_[cuts, n]).astype(float)
    means = [np.add.reduceat(v[order], cuts) / counts for v in (x, y)]
    return LoessFit(*means, span, degree, counts=counts, points=(x, y))


def through(at, knots, heights) -> np.ndarray:
    """A smooth curve through (knots, heights) that never overshoots them
    (Fritsch and Carlson's monotone cubic): how a curve known at a few
    values of x is drawn between them."""
    at, x, y = (np.asarray(v, dtype=float) for v in (at, knots, heights))
    if len(x) < 3:
        return np.interp(at, x, y)
    step, slope = np.diff(x), np.diff(y) / np.diff(x)
    tangent = np.zeros(len(x))
    same = slope[:-1] * slope[1:] > 0
    w1, w2 = 2 * step[1:] + step[:-1], step[1:] + 2 * step[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (w1 + w2) / (w1 / slope[:-1] + w2 / slope[1:])
    tangent[1:-1] = np.where(same, inner, 0.0)
    for end, s, h in ((0, slope[:2], step[:2]), (-1, slope[:-3:-1], step[:-3:-1])):
        t = ((2 * h[0] + h[1]) * s[0] - h[0] * s[1]) / (h[0] + h[1])
        if t * s[0] <= 0:
            t = 0.0
        elif s[0] * s[1] <= 0 and abs(t) > 3 * abs(s[0]):
            t = 3 * s[0]
        tangent[end] = t
    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    u = (at - x[i]) / step[i]
    return (y[i] * (1 + 2 * u) * (1 - u) ** 2 + y[i + 1] * u * u * (3 - 2 * u)
            + step[i] * (tangent[i] * u * (1 - u) ** 2 + tangent[i + 1] * u * u * (u - 1)))


@dataclass(frozen=True)
class LogisticFit:
    """The chance of a one along x: a logistic regression by Newton's
    method, its band made on the log-odds and turned back."""
    coefficients: np.ndarray
    covariance: np.ndarray
    centre: float
    scale: float
    n: int

    def _log_odds(self, x):
        design = np.column_stack([np.ones(len(x)), (x - self.centre) / self.scale])
        spread = np.sqrt(np.einsum("ij,jk,ik->i", design, self.covariance, design))
        return design @ self.coefficients, spread

    def predict(self, x) -> np.ndarray:
        return _logistic(self._log_odds(np.atleast_1d(np.asarray(x, dtype=float)))[0])

    def mean_interval(self, x, level: float = 0.95):
        centre, spread = self._log_odds(np.atleast_1d(np.asarray(x, dtype=float)))
        reach = critical_value(level) * spread
        return _logistic(centre - reach), _logistic(centre + reach)


def _logistic(eta) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))


def fit_logistic(x, y) -> LogisticFit | None:
    """None where x splits the ones from the zeros: the slope then has no
    largest likelihood to stop at."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    centre, scale = float(x.mean()), float(x.std()) or 1.0
    design = np.column_stack([np.ones(len(x)), (x - centre) / scale])
    coefficients = np.zeros(2)
    for _ in range(50):
        p = _logistic(design @ coefficients)
        information = design.T @ (design * (p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(information, design.T @ (y - p))
        except np.linalg.LinAlgError:
            return None
        coefficients = coefficients + step
        if np.abs(coefficients).max() > 50:
            return None
        if np.abs(step).max() < 1e-10:
            p = _logistic(design @ coefficients)
            information = design.T @ (design * (p * (1 - p))[:, None])
            return LogisticFit(coefficients, np.linalg.inv(information), centre, scale, len(x))
    return None


METHODS = ("loess", "lm", "quadratic", "cubic", "logistic")


def fit_curve(x, y, method: str = "loess"):
    """The curve flexplot's `method` names through (x, y). Too few
    distinct x for a method falls back to the next simpler one."""
    if method not in METHODS:
        raise ValueError(f"method is one of {', '.join(METHODS)}, not {method!r}")
    x = np.asarray(x, dtype=float)
    distinct = len(np.unique(x))
    if distinct < 2:
        return None
    if method == "logistic":
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("a logistic curve is for an outcome of zeros and ones")
        return fit_logistic(x, y)
    if method == "loess" and distinct >= 4 and len(x) >= LOESS_LEAST:
        return fit_loess(x, y)
    degree = {"cubic": 3, "quadratic": 2, "loess": 2 if len(x) >= LOESS_LEAST else 1}.get(
        method, 1)
    degree = min(degree, distinct - 1)
    if degree <= 1:
        return fit_line(x, y)
    return fit_polynomial(x, y, degree)


SPREADS = ("quartiles", "stdev", "sterr", "mean")


def spread_of(values, spread: str = "quartiles", level: float = 0.95):
    """(centre, low, high) of a group, by flexplot's `spread`: the median
    and the quartiles, or the mean and a standard deviation or 1.96
    standard errors either side; or "mean", the mean and its confidence
    interval by Student's t."""
    values = np.asarray(values, dtype=float)
    if spread not in SPREADS:
        raise ValueError(f"spread is one of {', '.join(SPREADS)}, not {spread!r}")
    if spread == "quartiles":
        low, centre, high = np.percentile(values, [25, 50, 75])
        return float(centre), float(low), float(high)
    mean, n = float(values.mean()), len(values)
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    reach = {"stdev": 1.0, "sterr": 1.96 / math.sqrt(n),
             "mean": (critical_value(level, n - 1) if n > 1 else 0.0) / math.sqrt(n)}[spread]
    return mean, mean - reach * sd, mean + reach * sd


def equal_bins(x, count: int) -> list[np.ndarray]:
    """The rows of `x` in about `count` groups of equal size from its
    lowest to its highest, equal values always together."""
    x = np.asarray(x, dtype=float)
    distinct = np.unique(x)
    if len(distinct) <= count:
        return [np.flatnonzero(x == value) for value in distinct]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, count + 1)))
    codes = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
    return [rows for rows in (np.flatnonzero(codes == i) for i in range(len(edges) - 1))
            if len(rows)]
