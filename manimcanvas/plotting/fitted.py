"""Any fitted model, read the same way.

A plot asks a model for more than its predictions: which columns it uses
and which of them it lets interact, the rows it was fitted to, what it
left unexplained in each, and how sure it is of a line. `read` finds all
of it in a statsmodels result (a formula's or arrays'), in one of `lm`'s,
and as much as there is in anything else that can predict from a table.

Nothing here imports statsmodels, pandas or patsy: a result brings its own.

**Holding the other variables still.** A line along one predictor needs
the rest to stand somewhere. Here they stand where the sample does: the
line is the model's prediction averaged over the rows, each keeping its
own values of everything not shown. For a linear model that is each
column of the design the picture does not move held at its mean, age's
square at the mean of the squares and not at the square of the mean, so
the points adjusted to the line keep the outcome's own mean. For a logit
or a count it is the mean of the rows' own predictions, a share or a
number, and not the prediction for a row at the mean. A model's interval
is for that same average, by the delta method where there is a link.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from manimcanvas.plotting.data import (
    _text, category_labels, column, column_names, is_numeric, level_order, like, missing)
from manimcanvas.plotting.model import COVARIANCES, LinearModel, predictor
from manimcanvas.plotting.stats import (
    centred, critical_value, fitted_variance, has_constant, least_squares, normal_quantile,
    total_variation, two_sided_p, undecided, unit_columns)

# A prediction averaged over the rows asks the model about every row at
# every place on the line. A model that only predicts is asked about this
# many rows, taken evenly from them all, and one with a design matrix
# about all of them, as far as this many rows of design go
ROWS_AVERAGED = 1000
DESIGN_ROWS = 1_000_000

IDENTIFIER = re.compile(r"[^\W\d]\w*")
QUOTED = re.compile(r"""Q\(\s*(['"])(.+?)\1\s*\)""")

CATEGORY = re.compile(r"\s*C\(")

COUNT_MODELS = ("Poisson", "GeneralizedPoisson", "NegativeBinomial", "NegativeBinomialP")
NOT_READ = ("MNLogit", "OrderedModel")


class ReadError(TypeError):
    """Raised for a model a plot cannot read what it needs from."""


class Unreadable(ReadError):
    """Raised for a model whose predictions are all a plot can use."""


@dataclass(frozen=True)
class Link:
    """What stands between a linear predictor and the outcome: the way out
    to the outcome, the way back, and the slope of the way out."""
    inverse: object
    forward: object
    slope: object

    def flipped(self) -> "Link":
        """The link of one minus the outcome."""
        return Link(lambda eta: 1 - self.inverse(eta), lambda y: self.forward(1 - y),
                    lambda eta: -self.slope(eta))


@dataclass
class Coefficient:
    name: str
    estimate: float
    error: float
    low: float
    high: float
    p: float


@dataclass
class Fitted:
    """A fitted model as the plots read it. What a model cannot give is
    None: a plain function has no residuals of its own and no interval."""

    source: object
    outcome: str | None                 # as the model names it, np.log(wage) too
    formula: str | None
    predictors: list[str]               # the columns it reads, in the formula's order
    terms: list[tuple[str, ...]]        # the columns each term reads
    data: object
    rows: np.ndarray | None = None      # which rows of data it was fitted to
    y: np.ndarray | None = None         # the outcome in those rows, as fitted
    fitted: np.ndarray | None = None
    residuals: np.ndarray | None = None
    family: str = "linear"              # or "binary", "count", "other"
    names: list[str] = field(default_factory=list)      # the coefficients'
    estimates: np.ndarray | None = None
    covariance: np.ndarray | None = None
    reference_df: float | None = None   # the t's degrees of freedom, None for the normal
    residual_df: float | None = None
    test_df: float | None = None        # an F's second degrees of freedom
    residual_variance: float | None = None
    x: np.ndarray | None = None         # the design matrix
    link: Link | None = None            # None where the outcome is linear itself
    design_of: object = None            # a table to its design matrix
    spans: list[slice] = field(default_factory=list)    # each term's columns of it
    categorical: set = field(default_factory=set)       # predictors taken as categories
    baselines: dict = field(default_factory=dict)       # their levels, the baseline first
    cov_type: str = "nonrobust"
    weights: np.ndarray | None = None   # a weighted least squares', else None
    counts: np.ndarray | None = None    # how many observations each row is, where not one
    least_squares: bool = False         # whether it can be fitted again here
    refit: object = None                # (x, y, weights, kept rows) by its own library
    offset: np.ndarray | None = None    # each row's, exposure and all, on the link's scale
    scale: str = ""                     # what a coefficient changes: "log odds", "log"
    one: str | None = None              # the level of the outcome its shares are of
    modelled: str | None = None         # the other one, where that is what was fitted
    unread: str = ""                    # a term no picture can ask about, and why

    # Asking it

    @property
    def linear(self) -> bool:
        """Whether the outcome is the linear predictor itself, so a
        control's part can be taken out of it by subtraction."""
        return self.family == "linear"

    @property
    def has_design(self) -> bool:
        return self.design_of is not None

    def design(self, table) -> np.ndarray:
        if self.design_of is None:
            raise ReadError(f"{self.describe()} does not give its design matrix")
        if self.unread:
            raise ReadError(self.unread)
        return np.asarray(self.design_of(like(self.data, table)), dtype=float)

    def predict(self, table) -> np.ndarray:
        """What a model that only predicts says of each row of a table."""
        if self._reads is not None:     # scikit-learn takes its own columns, in order
            table = {name: table[name] for name in self._reads}
        count = _length(table)
        try:
            said = np.asarray(predictor(self.source)(like(self.data, table)), dtype=float)
        except ReadError:
            raise
        except Exception as error:
            raise ReadError(
                f"{self.describe()} could not predict from a table of {', '.join(table)}: "
                f"{error}. A function is given the table and reads columns from it, as in "
                f"lambda t: 2 + 0.5 * t['x']") from error
        if said.size != count:
            raise ReadError(f"{self.describe()} gave {said.size} predictions for {count} rows: "
                            f"a plot needs one for each")
        if not np.isfinite(said).any():
            raise ReadError(f"{self.describe()} predicted no finite number")
        return said.reshape(-1)

    @property
    def _reads(self) -> list[str] | None:
        """The columns a model that only predicts says it reads."""
        reads = getattr(self.source, "feature_names_in_", None)
        return None if reads is None else [str(name) for name in reads]

    def describe(self) -> str:
        return self.formula or type(self.source).__name__

    @property
    def rsquared(self) -> float:
        whole = total_variation(self.x, self.y, self.weights)
        return 1.0 - self.unexplained / whole if whole else float("nan")

    @property
    def unexplained(self) -> float:
        """The sum of squared residuals, weighted as the fit was."""
        weights = 1.0 if self.weights is None else self.weights
        return float((weights * self.residuals ** 2).sum())

    def weighed(self, values) -> np.ndarray:
        """Rows of an outcome or a design as least squares counts them:
        each times the root of its weight."""
        if self.weights is None:
            return np.asarray(values, dtype=float)
        root = np.sqrt(self.weights)
        return values * (root if np.ndim(values) == 1 else root[:, None])

    def need_least_squares(self, what: str) -> None:
        if not self.least_squares:
            raise ReadError(f"{self.describe()} was not fitted by least squares, and {what} "
                            f"is a picture of one that was")

    def fit(self, x, y, kept=None) -> dict:
        """What changes in this model when it is least squares of y on x
        instead, with its weights and its kind of standard errors; `kept`
        says which rows are left."""
        weights = self.weights
        if weights is not None and kept is not None:
            weights = weights[kept]
        if self.cov_type in COVARIANCES or self.refit is None:
            root = 1.0 if weights is None else np.sqrt(weights)
            fit = least_squares(x if weights is None else x * root[:, None], y * root,
                                self.cov_type if self.cov_type in COVARIANCES else "nonrobust")
            made = dict(estimates=np.asarray(fit.coefficients), covariance=fit.covariance,
                        reference_df=None if self.reference_df is None else fit.df,
                        residual_df=fit.df, test_df=fit.df,
                        residual_variance=fit.residual_variance)
        else:
            made = self.refit(x, y, weights, kept)
        fitted = x @ made["estimates"]
        return dict(made, x=x, y=y, fitted=fitted, residuals=y - fitted, weights=weights)

    def coefficients(self, level: float = 0.95) -> list[Coefficient]:
        if self.covariance is None:
            raise ReadError(f"{self.describe()} has no standard errors to draw")
        errors = np.sqrt(np.clip(np.diag(self.covariance), 0, None))
        reach = self._reach(np.eye(len(self.names)), level)
        return [
            Coefficient(name, float(b), float(e), float(b - r), float(b + r),
                        two_sided_p(b / e, self.reference_df) if e > 0 else 0.0)
            for name, b, e, r in zip(self.names, self.estimates, errors, reach)]

    def on_one_row(self, claims) -> bool:
        """Whether some of these sums of the coefficients rest on a row that
        has a coefficient of its own, of which robust errors say nothing."""
        return bool(np.isnan(self._reach(np.atleast_2d(claims), 0.95)).any())

    def interacts(self, first, second) -> bool:
        """Whether some term reads a column of each."""
        first, second = set(first), set(second)
        return any(first & set(term) and second & set(term) for term in self.terms)

    def parts(self) -> list[list[str]]:
        """The model's independent pieces: the predictors in groups that
        no term joins, so each group's picture is whole by itself with the
        rest held still (Fife and Mendoza's visual partitions)."""
        groups: list[set] = []
        for term in [(name,) for name in self.predictors] + self.terms:
            joined = set(term)
            apart = []
            for group in groups:
                if group & joined:
                    joined |= group
                else:
                    apart.append(group)
            groups = apart + [joined]
        order = {name: place for place, name in enumerate(self.predictors)}
        found = [sorted((n for n in group if n in order), key=order.get) for group in groups]
        return sorted((g for g in found if g), key=lambda g: order[g[0]])

    # Holding the rest still

    def _rows_of(self, names) -> dict:
        rows = self.rows if self.rows is not None else slice(None)
        return {name: column(self.data, name)[rows] for name in names}

    def _averaged(self, shown: dict, names, ask, sampled: int | None = None,
                  among=None, whole: bool = True) -> np.ndarray:
        """`ask` of a table, averaged over the rows' own values of `names`
        at each place `shown` gives; over `sampled` of the rows, each as
        likely as any other, where there are more. Only `whole` rows
        count, those with a value of everything held."""
        held = self._rows_of(names)
        if not held:
            return ask(shown)
        count = len(next(iter(held.values())))
        chosen = np.ones(count, dtype=bool) if among is None else among.copy()
        for values in held.values() if whole else ():
            chosen &= ~missing(values)
        if not chosen.any():
            raise ReadError(f"{self.describe()}: no row has a value of every one of "
                            f"{', '.join(names)}")
        # Rows alike in everything held are asked about once, and counted
        # for as many as they are
        held, alike = _distinct({name: v[chosen] for name, v in held.items()}, int(chosen.sum()))
        weights = np.bincount(alike, self.share[chosen] if self.x is not None else None)
        weights = weights / weights.sum()
        if sampled is not None and len(weights) > sampled:
            some = np.searchsorted(np.cumsum(weights), (np.arange(sampled) + 0.5) / sampled)
            some = np.clip(some, 0, len(weights) - 1)
            held, weights = _at(held, some), np.full(sampled, 1.0 / sampled)
        count = max((len(np.atleast_1d(v)) for v in shown.values()), default=1)
        places, index = _distinct(shown, count)
        size = len(next(iter(places.values()))) if places else 1
        if sampled is None and size * len(weights) > DESIGN_ROWS // 4:
            made = self._products(places, size, held, weights, ask)
            if made is not None:
                return made[index]
            return self._averaged(shown, names, ask, max(DESIGN_ROWS // size, 200), among)
        block = _crossed(ask, places, size, held, len(weights))
        if whole:
            return np.tensordot(block, weights, axes=([1], [0]))[index]
        # A row with a gap in it may have no prediction
        good = np.isfinite(block)
        with np.errstate(invalid="ignore"):
            return (np.where(good, block, 0.0) @ weights / (good @ weights))[index]

    def _products(self, places, size, held, weights, ask) -> np.ndarray | None:
        """The same average for columns of a design that are each a product
        of something shown and something held, as an interaction's are: the
        mean over every row at a few places gives it at all of them, where
        asking about every row at every place would not end. None where a
        column is no such product."""
        few = {name: v for name, v in places.items() if len(np.unique(v.astype(str))) <= 12}
        group = _distinct(few, size)[1]
        order = np.argsort(group, kind="stable")
        edge = np.flatnonzero(np.diff(group[order])) + 1
        some = np.unique(np.concatenate(
            [order[np.r_[0, edge]], order[np.r_[edge - 1, size - 1]]]))[:40]
        count = len(weights)
        block = _crossed(ask, _at(places, some), len(some), held, count)
        means = np.tensordot(block, weights, axes=([1], [0]))
        rng = np.random.default_rng(0)
        p, q = rng.integers(0, size, 2000), rng.integers(0, count, 2000)
        truth = np.asarray(ask({**_at(places, p), **_at(held, q)}))
        result = np.zeros((size, block.shape[2]))
        for j in range(block.shape[2]):
            i, h = np.unravel_index(np.abs(block[:, :, j]).argmax(), block.shape[:2])
            pivot = block[i, h, j]
            if pivot == 0:
                if truth[:, j].any():
                    return None
                continue
            along = np.asarray(ask({**places, **_at(held, np.full(size, h))}))[:, j]
            made = along[p] * block[i, q, j] / pivot
            if np.abs(made - truth[:, j]).max() > 1e-8 * np.abs(block[:, :, j]).max():
                return None
            result[:, j] = along * means[i, j] / pivot
        return result

    def _moved(self, shown: dict, count: int):
        """(the design at the shown places, the columns only what is shown
        moves, the terms that read something held as well)."""
        # Any row's values do for what the shown terms do not read
        others = [name for name in self.predictors if name not in shown]
        first = {name: np.repeat(values[:1], count)
                 for name, values in self._rows_of(others).items()}
        base = self.design({**shown, **first})
        pure, mixed = np.zeros(self.x.shape[1], dtype=bool), []
        for term, span in zip(self.terms, self.spans):
            if not set(term) & set(shown):
                continue
            if set(term) <= set(shown):
                pure[span] = True
            else:
                mixed.append((term, span))
        return base, pure, mixed, first

    def typical_design(self, shown: dict, among=None) -> np.ndarray:
        """The design matrix along the shown columns, each row the mean
        over the sample of the rows it stands for, or over those `among`
        them."""
        shown = {name: np.atleast_1d(np.asarray(values)) for name, values in shown.items()}
        count = max((len(v) for v in shown.values()), default=1)
        rows = slice(None) if among is None else among
        still = np.average(self.x[rows], axis=0, weights=self.share[rows])
        result = np.repeat(still[None, :], count, axis=0)
        if not any(set(term) & set(shown) for term in self.terms):
            return result
        base, pure, mixed, first = self._moved(shown, count)
        result[:, pure] = base[:, pure]
        for term, span in mixed:
            # An interaction with something held still
            held = [name for name in term if name not in shown]
            rest = {name: values for name, values in first.items() if name not in held}
            result[:, span] = self._averaged(
                shown, held, lambda table: self.design(
                    {**table, **{name: np.repeat(v[:1], _length(table))
                                 for name, v in rest.items()}})[:, span], among=among)
        return result

    def _response(self, shown: dict, among=None) -> tuple[np.ndarray, np.ndarray]:
        """(prediction, its gradient in the coefficients) at each shown
        place: the mean of the rows' own, through the link."""
        shown = {name: np.atleast_1d(np.asarray(values)) for name, values in shown.items()}
        count = max((len(v) for v in shown.values()), default=1)
        places, index = _distinct(shown, count)
        size = len(next(iter(places.values()))) if places else 1
        b = self.estimates
        if places and any(set(term) & set(places) for term in self.terms):
            base, pure, mixed, _ = self._moved(places, size)
        else:
            base, pure, mixed = np.zeros((size, len(b))), np.zeros(len(b), dtype=bool), []
        still = ~pure
        for _, span in mixed:
            still[span] = False
        x = np.where(still, self.x, 0.0)
        held = x @ b + (0.0 if self.offset is None else self.offset)
        order = np.argsort(held, kind="stable")
        order = order if among is None else order[among[order]]
        # Rows are told apart only by what they hold, so many are taken a
        # few alike at a time; an interaction needs rows themselves
        if len(order) > 2000 and not mixed:
            groups = np.array_split(order, 2000)
            weights = np.array([self.share[g].sum() for g in groups])
            some = [np.average(np.column_stack([held[g], x[g]]), axis=0, weights=self.share[g])
                    for g in groups if self.share[g].sum() > 0]
            weights = weights[weights > 0] / weights.sum()
            held, x = np.array(some)[:, 0], np.array(some)[:, 1:]
        else:
            rows, weights = self._some(max(DESIGN_ROWS // size, 2000 if not mixed else 200), order)
            x, held = x[rows], held[rows]
        centre, gradient = np.zeros(size), np.zeros((size, len(b)))
        own = self._rows_of([v for v in self.predictors if v not in places]) if mixed else {}
        for i in range(size):
            eta, design = held + base[i, pure] @ b[pure], x
            if mixed:
                asked = self.design({**_at(own, rows), **{
                    name: np.repeat(v[i:i + 1], len(rows)) for name, v in places.items()}})
                design = x.copy()
                for _, span in mixed:
                    design[:, span] = asked[:, span]
                    eta = eta + asked[:, span] @ b[span]
            centre[i] = weights @ self.link.inverse(eta)
            slope = weights * self.link.slope(eta)
            gradient[i] = slope @ design
            gradient[i, pure] = slope.sum() * base[i, pure]
        return centre[index], gradient[index]

    @property
    def share(self) -> np.ndarray:
        """How much of the sample each row is: one row's worth, or as many
        as the observations it stands for."""
        counts = np.ones(len(self.x)) if self.counts is None else self.counts
        return counts / counts.sum()

    def _some(self, most: int, order=None) -> tuple[np.ndarray, np.ndarray]:
        """(rows, their weights): all of `order` by their share of it, or
        `most` of them taken evenly through it."""
        order = np.arange(len(self.x)) if order is None else order
        share = self.share[order]
        if len(order) <= most:
            return order, share / share.sum()
        ends = np.cumsum(share)
        some = np.searchsorted(ends / ends[-1], (np.arange(most) + 0.5) / most)
        return order[np.clip(some, 0, len(order) - 1)], np.full(most, 1.0 / most)

    # What a model does not say

    @cached_property
    def _undecided(self) -> np.ndarray:
        return np.zeros((0, 0)) if self.x is None else undecided(self.x)

    def tells(self, gradient) -> np.ndarray:
        """Whether the rows decide each of these sums of the coefficients.
        Where a level was never seen with another, or a set of firms adds
        up to the treated, many coefficients fit as well and each says
        something else."""
        if not len(self._undecided):
            return np.ones(len(gradient), dtype=bool)
        length = np.sqrt((self.x ** 2).sum(axis=0))
        rows = gradient / np.where(length > 0, length, 1.0)
        off = np.abs(rows @ self._undecided.T).max(axis=1)
        return off <= 1e-6 * np.sqrt((rows ** 2).sum(axis=1))

    def _settled(self, shown: dict) -> tuple[np.ndarray, np.ndarray]:
        """`average`, and nan where the model has no answer: a cell of an
        interaction with no rows. A firm is treated or it is not, so at the
        average over every firm neither the treated nor the rest has a
        level; over its own firms each has."""
        centre, gradient = self.average(shown)
        lost = ~self.tells(gradient)
        if not lost.any():
            return centre, gradient
        shown = {name: np.broadcast_to(np.atleast_1d(np.asarray(v)), (len(centre),))
                 for name, v in shown.items()}
        own = self._rows_of(shown)
        few = [name for name, v in own.items() if len(_distinct({name: v}, len(v))[0][name]) <= 60]
        for by in [[name] for name in few] + [few] * (len(few) > 1):
            places = np.flatnonzero(lost)
            groups, which = _distinct({name: shown[name][places] for name in by}, len(places))
            for i in range(int(which.max()) + 1 if len(which) else 0):
                among = np.logical_and.reduce([own[name] == groups[name][i] for name in by])
                here = places[which == i]
                if among.any():
                    found, rows = self.average(_at(shown, here), among)
                    good = self.tells(rows)
                    centre[here[good]], gradient[here[good]] = found[good], rows[good]
                    lost[here[good]] = False
        centre[lost] = np.nan
        return centre, gradient

    def average(self, shown: dict, among=None) -> tuple[np.ndarray, np.ndarray]:
        """(prediction, its gradient in the coefficients) along the shown
        columns, the rest as the rows have it, or as those `among` them
        do."""
        if self.link is not None:
            return self._response(shown, among)
        design = self.typical_design(shown, among)
        centre = design @ self.estimates
        if self.offset is not None:
            rows = slice(None) if among is None else among
            centre = centre + np.average(self.offset[rows], weights=self.share[rows])
        return centre, design

    def _typical_prediction(self, shown: dict) -> np.ndarray:
        """The same average for a model that only predicts. One that does
        not say what it reads is asked with every column, gaps and all,
        and with the rows that have none where it cannot take a gap."""
        reads = self.predictors or self._reads
        names = [name for name in (reads or column_names(self.data))
                 if name not in shown and name != self.outcome
                 and column(self.data, name).ndim == 1]
        shown = {name: np.atleast_1d(np.asarray(v)) for name, v in shown.items()}
        if not reads:
            try:
                return self._averaged(shown, names, self.predict, ROWS_AVERAGED, whole=False)
            except ReadError:
                pass
        return self._averaged(shown, names, self.predict, ROWS_AVERAGED)

    @cached_property
    def _steady(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(covariance, the directions it is in) of the model fitted again
        by its own library on directions at right angles: a year beside its
        square has coefficients whose variances are vast and cancel to
        nothing but rounding. None where the columns stand well enough
        apart."""
        if not self.least_squares or self.refit is None or self.cov_type in COVARIANCES:
            return None
        sizes = np.linalg.svd(np.linalg.qr(unit_columns(self.x), mode="r"), compute_uv=False)
        sizes = sizes[sizes > max(self.x.shape) * np.finfo(float).eps * sizes[0]]
        if sizes[0] < 1e4 * sizes[-1]:
            return None
        weights = np.ones(len(self.x)) if self.weights is None else self.weights
        design = centred(self.x, self.x[:0], weights)[0]
        _, sizes, turn = np.linalg.svd(design * np.sqrt(weights)[:, None], full_matrices=False)
        # A direction the others contain is kept as a column of zeros, for
        # corrections that count the columns
        kept = sizes > max(design.shape) * np.finfo(float).eps * sizes[0]
        directions = turn.T * np.where(kept, 1.0 / np.where(kept, sizes, 1.0), 0.0)
        return self.refit(design @ directions, self.y, self.weights, None)["covariance"], \
            directions

    def _reach(self, gradient, level: float, more: float = 0.0) -> np.ndarray:
        """How far an interval goes either side of what has this gradient."""
        if self.covariance is None:
            raise ReadError(f"{self.describe()} has no standard errors, so it has no intervals")
        if self.least_squares and self.cov_type in COVARIANCES:
            variance = fitted_variance(self.x, self.residuals, gradient, self.residual_df,
                                       self.cov_type, self.weights)
        else:
            covariance = self.covariance
            if self._steady is not None:
                covariance, directions = self._steady
                weights = np.ones(len(self.x)) if self.weights is None else self.weights
                gradient = centred(self.x, gradient, weights)[1] @ directions
            variance = ((gradient @ covariance) * gradient).sum(axis=1)
        return (critical_value(level, self.reference_df)
                * np.sqrt(np.clip(variance, 0, None) + more))

    def line(self, shown: dict, level: float | None = None, new: bool = False):
        """(centre, low, high) along the shown columns, the rest held. The
        interval is the fitted mean's, or with `new` one new observation's;
        low and high are None where the model gives neither."""
        if not self.has_design:
            return self._typical_prediction(shown), None, None
        centre, gradient = self._settled(shown)
        if level is None or self.covariance is None:
            return centre, None, None
        if new and (not self.linear or self.residual_variance is None
                    or self.reference_df is None):
            raise ReadError(
                f"{self.describe()}: an interval for a new observation needs a linear "
                f"model whose errors share one variance, and this one does not say so")
        reach = self._reach(gradient, level, self.residual_variance if new else 0.0)
        if self.link is None:
            return centre, centre - reach, centre + reach
        # Made on the link's scale and turned back, so a share's interval
        # stays between nothing and all
        with np.errstate(all="ignore"):
            eta = np.asarray(self.link.forward(centre), dtype=float)
            reach = reach / np.abs(self.link.slope(eta))
            ends = np.sort([self.link.inverse(eta - reach), self.link.inverse(eta + reach)],
                           axis=0)
        certain = np.isfinite(reach) & ~np.isfinite(ends).all(axis=0)
        return centre, np.where(certain, centre, ends[0]), np.where(certain, centre, ends[1])

    def change(self, name: str, levels, shown: dict, level: float = 0.95):
        """(change, low, high) in the outcome with one variable, at each
        shown place: from the first of two levels to the second, or with
        None for them per one more of a number, the mean of the rows' own
        slopes. All nan where the rows do not decide it."""
        shown = {n: np.atleast_1d(np.asarray(v)) for n, v in shown.items()}
        count = max((len(v) for v in shown.values()), default=1)
        if levels is not None:
            (a, da), (b, db) = (self.average(
                {**shown, name: np.repeat(np.asarray([value]), count)}) for value in levels)
            gap, gradient = b - a, db - da
        else:
            own = self._rows_of([name])[name].astype(float)
            across = self._across(name, own)
            if name not in shown:
                gap, gradient = self._own_slopes(name, own, across, shown, count)
            else:
                # The slope there, of the curve this variable draws itself
                ends = across(shown[name].astype(float))
                (a, da), (b, db) = (self.average({**shown, name: end}) for end in ends)
                width = ends[1] - ends[0]
                gap, gradient = (b - a) / width, (db - da) / width[:, None]
            if self.link is None:
                # The same, without the rounding of two whole predictions
                gap = gradient @ self.estimates
        reach = self._reach(gradient, level)
        gap = np.where(self.tells(gradient), gap, np.nan)
        return gap, gap - reach, gap + reach

    def _across(self, name, own):
        """What a number's slope at a value is taken across: a hair either
        way of it, or half of one more either way where the design jumps
        or starts straight up, as I(age > 65) and sqrt(kids) at none do.
        Always inside the values there are."""
        least, most = own.min(), own.max()
        if not self._jumps(name, own):
            # Never wider than half of one more, where a hair of a variable
            # in dollars is hundreds and log1p has bent by then; nor so
            # narrow beside the value that the arithmetic loses it
            step = lambda at: np.minimum(1e-3 * (own.std() or 1.0),
                                         np.maximum(0.5, 1e-6 * np.abs(at)))
            return lambda at: np.array([np.maximum(at - step(at), least),
                                        np.minimum(at + step(at), most)])
        step = 0.5 if (own == np.round(own)).all() else min(0.5, 0.5 * own.std())
        low = lambda at: np.clip(at - step, least, max(most - 2 * step, least))
        return lambda at: np.array([low(at), low(at) + 2 * step])

    def _jumps(self, name, own) -> bool:
        """Whether some column of the design has no slope somewhere in a
        number. Where each column that reads it moves the most, the gap is
        halved again and again: a smooth one's move halves with it."""
        columns = [i for term, span in zip(self.terms, self.spans) if name in term
                   for i in range(span.start, span.stop)]
        if not columns or own.max() <= own.min():
            return False
        # The rest as rows have it where each column is not nothing, and as
        # some others do: educ > mother does not jump beside every mother
        most = np.unique(np.abs(self.x[:, columns]).argmax(axis=0))[:60]
        others = np.linspace(0, len(self.x) - 1, 25).astype(int)
        grid = np.unique(np.concatenate([np.linspace(own.min(), own.max(), 41), np.quantile(
            own, np.linspace(0, 1, 41), method="nearest")]))
        for rows in (np.union1d(most, others), most):
            held = _at(self._rows_of(self.predictors), rows)
            table = {n: np.tile(v, len(grid)) for n, v in held.items()}
            table[name] = np.repeat(grid, len(rows))
            made = self.design(table)[:, columns].reshape(len(grid), len(rows), -1)
            # log(age - educ) has no value at every age beside every educ
            if np.isfinite(made).all():
                break
        else:
            return False
        moves = np.abs(np.diff(made, axis=0)).reshape(-1, len(columns))
        most = moves.argmax(axis=0)
        each = np.flatnonzero(moves.max(axis=0) > 1e-9 * np.abs(made).max(axis=(0, 1)))
        if not len(each):
            return False
        place, row = np.unravel_index(most[each], (len(grid) - 1, len(rows)))
        low, high = grid[place], grid[place + 1]
        left, right = made[place, row, each], made[place + 1, row, each]
        held = _at(held, row)
        sizes = []
        for _ in range(22):
            middle = 0.5 * (low + high)
            value = self.design({**held, name: middle})[np.arange(len(each)),
                                                        np.array(columns)[each]]
            first = np.abs(value - left) > np.abs(right - value)
            low, high = np.where(first, low, middle), np.where(first, middle, high)
            left, right = np.where(first, left, value), np.where(first, value, right)
            sizes.append(np.abs(right - left))
        return bool((sizes[-1] > 0.01 * sizes[-11]).any())

    def _own_slopes(self, name, own, across, shown, count):
        """(mean slope, its gradient) in one number of the rows' own
        predictions, each from where it stands: the average marginal
        effect."""
        inverse = (lambda eta: eta) if self.link is None else self.link.inverse
        slope = np.ones_like if self.link is None else self.link.slope
        rows, weights = self._some(max(DESIGN_ROWS // count, 200))
        table = _at(self._rows_of(self.predictors), rows)
        ends = across(own[rows])
        share = weights / (ends[1] - ends[0])
        offset = 0.0 if self.offset is None else self.offset[rows]
        gap, gradient = np.zeros(count), np.zeros((count, len(self.estimates)))
        for i in range(count):
            place = {n_: np.repeat(v[i:i + 1], len(rows)) for n_, v in shown.items()}
            for sign, end in zip((-1, 1), ends):
                design = self.design({**table, **place, name: end})
                eta = design @ self.estimates + offset
                gap[i] += sign * (share @ inverse(eta))
                gradient[i] += sign * ((share * slope(eta)) @ design)
        return gap, gradient

    # A smaller model of the same rows

    def without(self, names) -> "Fitted":
        """This model fitted again with every term that reads one of
        `names` left out."""
        names = set(names)
        return self._refit([i for i, term in enumerate(self.terms) if not set(term) & names])

    def only(self, names) -> "Fitted":
        """This model fitted again with only the terms that read nothing
        but `names`: the picture before the controls."""
        names = set(names)
        return self._refit([i for i, term in enumerate(self.terms) if set(term) <= names])

    def _refit(self, kept: list[int]) -> "Fitted":
        in_terms = np.zeros(self.x.shape[1], dtype=bool)
        columns = np.zeros(self.x.shape[1], dtype=bool)
        for i, span in enumerate(self.spans):
            in_terms[span] = True
            columns[span] = i in kept
        columns |= ~in_terms            # the intercept is no term's
        places = np.flatnonzero(columns)
        self.need_least_squares("a comparison with a smaller model")
        # Categories without an intercept hold the constant between them;
        # what is left without them needs one of its own
        alone = has_constant(self.x) and not has_constant(self.x[:, places])
        ones = lambda x: np.column_stack([np.ones(len(x)), x]) if alone else x
        x = ones(self.x[:, places])
        spans = [slice(at, at + self.spans[i].stop - self.spans[i].start) for i in kept
                 for at in [int(np.searchsorted(places, self.spans[i].start)) + alone]]
        terms = [self.terms[i] for i in kept]
        read_by = {name for term in terms for name in term}
        predictors = [name for name in self.predictors if name in read_by]
        outer = self.design_of
        return replace(
            self, source=None, formula=f"{self.outcome} ~ {' + '.join(predictors) or '1'}",
            predictors=predictors, terms=terms, spans=spans,
            names=["Intercept"] * alone + [self.names[i] for i in places],
            **self.fit(x, self.y),
            design_of=lambda table: ones(_filled(outer, self, table)[:, places]))


def _length(table) -> int:
    return max((len(np.atleast_1d(table[name])) for name in table), default=1)


def _filled(design_of, model, table):
    """A design asked for with some of the model's columns missing, whose
    own columns are about to be dropped: any value stands in for them."""
    table = dict(table) if not hasattr(table, "iloc") else {n: table[n] for n in table.columns}
    count = _length(table)
    for name, values in model._rows_of(
            [n for n in model.predictors if n not in table]).items():
        table[name] = np.repeat(values[:1], count)
    return np.asarray(design_of(like(model.data, table)), dtype=float)


def _at(table: dict, rows) -> dict:
    return {name: values[rows] for name, values in table.items()}


def _crossed(ask, places: dict, size: int, held: dict, count: int) -> np.ndarray:
    """`ask` of every place with every row held, as (places, rows, ...)."""
    table = {name: np.repeat(np.asarray(v), count) for name, v in places.items()}
    table.update({name: np.tile(v, size) for name, v in held.items()})
    asked = np.asarray(ask(table), dtype=float)
    return asked.reshape((size, count) + asked.shape[1:])


def _distinct(shown: dict, count: int):
    """The different combinations of the shown values, and which of them
    each place is."""
    if not shown:
        return {}, np.zeros(count, dtype=int)
    codes = []
    for values in shown.values():
        labels = values if is_numeric(values) else category_labels(values)[0].astype(str)
        codes.append(np.unique(labels, return_inverse=True)[1].reshape(-1))
    _, first, index = np.unique(np.column_stack(codes), axis=0, return_index=True,
                                return_inverse=True)
    return {name: values[first] for name, values in shown.items()}, index.reshape(-1)


# Reading each kind of model

def _names_in(text: str, available: list[str]) -> list[str]:
    """The table's columns an expression reads, in the order written."""
    found = [(m.start(), m.group(2)) for m in QUOTED.finditer(text)]
    bare = QUOTED.sub(lambda m: " " * len(m.group(0)), text)
    # What is inside quotes is a level or an option, never a column
    bare = re.sub(r"""(['"]).*?\1""", lambda m: " " * len(m.group(0)), bare)
    columns = set(available)
    for match in IDENTIFIER.finditer(bare):
        before = bare[:match.start()].rstrip()
        after = bare[match.end():].lstrip()
        if match.group(0) not in columns or before.endswith("."):
            continue
        if after.startswith(("(", ".")) or (after.startswith("=") and not after.startswith("==")):
            continue    # a function, a module, a keyword argument
        found.append((match.start(), match.group(0)))
    return list(dict.fromkeys(name for _, name in sorted(found) if name in columns))


def _from_lm(model: LinearModel, data=None) -> Fitted:
    table = model.data if data is None else data
    available = column_names(table)
    if model.terms:
        _check_design(lambda rows: model.design(rows)[1], table, model.rows, model.x,
                      model.formula, data is not None)
    terms = [tuple(dict.fromkeys(name for factor in term for name in _names_in(factor, available)))
             for term in model.terms]
    return Fitted(
        source=model, outcome=model.outcome, formula=model.formula,
        predictors=model.predictors, terms=terms, data=table, rows=model.rows,
        y=model.y, fitted=model.fitted, residuals=model.residuals, names=list(model.names),
        estimates=np.asarray(model.fit.coefficients), covariance=model.fit.covariance,
        reference_df=model.fit.reference_df, residual_df=model.fit.df,
        test_df=model.fit.df, residual_variance=model.fit.residual_variance, x=model.x,
        design_of=lambda table: model.design(table)[1], spans=list(model.spans),
        categorical=set(model.levels), baselines=dict(model.levels), cov_type=model.cov_type,
        least_squares=True)


def _statsmodels_design(spec):
    """A table to its design matrix, by whichever formula engine wrote the
    model's: patsy's DesignInfo or formulaic's ModelSpec."""
    if hasattr(spec, "get_model_matrix"):
        return lambda table: np.asarray(spec.get_model_matrix(table))

    # The module that made the design, already loaded with the model
    patsy = sys.modules["patsy"]

    def design(table):
        # patsy cannot take a column of pandas' intervals, only the objects
        odd = {name: np.asarray(table[name], dtype=object) for name in column_names(table)
               if type(getattr(table[name], "dtype", None)).__name__ == "IntervalDtype"}
        if odd:
            table = {**{name: table[name] for name in column_names(table)}, **odd}
        # log(age - educ) has no value at every age beside every education:
        # that place is nan, as lm has it, and the rest are drawn
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(patsy.build_design_matrices(
                [spec], table, NA_action=patsy.NAAction(on_NA="raise", NA_types=[]))[0])
    return design


def _own_refit(result):
    """Least squares by statsmodels itself, for the standard errors only it
    knows here (clustered, autocorrelated)."""
    kind, held = type(result.model), dict(getattr(result, "cov_kwds", None) or {})
    options = {name: held[name] for name in (
        "groups", "time", "maxlags", "weights_func", "use_correction", "scale")
        if held.get(name) is not None}
    if held.get("adjust_df") is False:
        options["df_correction"] = False
    count = len(result.model.endog)

    def refit(x, y, weights, kept):
        chosen = {name: (np.asarray(value)[kept] if kept is not None
                         and np.shape(value)[:1] == (count,) else value)
                  for name, value in options.items()}
        made = kind(y, x, **({} if weights is None else {"weights": weights})).fit(
            cov_type=result.cov_type, cov_kwds=chosen, use_t=bool(result.use_t))
        reference = getattr(made, "df_resid_inference", None) or made.df_resid
        return dict(estimates=np.asarray(made.params), covariance=np.asarray(made.cov_params()),
                    reference_df=float(reference) if made.use_t else None,
                    residual_df=float(made.df_resid), test_df=float(reference),
                    residual_variance=float(made.scale))
    return refit


def _is_category(values: np.ndarray) -> bool:
    return not is_numeric(values) or values.dtype.kind == "b"


def _patsy_levels(spec, factor) -> list | None:
    """The categories patsy took a factor to have, in its order."""
    info = (getattr(spec, "factor_infos", None) or {}).get(factor)
    return list(info.categories) if getattr(info, "type", None) == "categorical" else None


def _factor_text(factor) -> str:
    for name in ("code", "expr"):
        text = getattr(factor, name, None)
        if isinstance(text, str):
            return text
    return str(factor)


LOGARITHM = Link(np.exp, np.log, np.exp)
SCALES = {"logit": "log odds", "log": "log", "probit": "probit index"}


def _family(model) -> tuple[str, Link | None, str]:
    """(family, link, what a coefficient changes) of a statsmodels model."""
    kind = type(model).__name__
    if kind == "Logit":
        return "binary", Link(model.cdf, lambda p: np.log(p / (1 - p)), model.pdf), "log odds"
    if kind == "Probit":
        back = lambda p: np.array([normal_quantile(min(max(v, 1e-300), 1 - 1e-16))
                                   for v in np.atleast_1d(p)])
        return "binary", Link(model.cdf, back, model.pdf), "probit index"
    if kind in COUNT_MODELS:
        return "count", LOGARITHM, "log"
    family = getattr(model, "family", None)
    link = getattr(family, "link", None)
    if link is None or type(link).__name__.lower() == "identity":
        return "linear", None, ""
    named = {"Binomial": "binary", "Poisson": "count", "NegativeBinomial": "count"}
    return (named.get(type(family).__name__, "other"),
            Link(link.inverse, link, link.inverse_deriv),
            SCALES.get(type(link).__name__.lower(), "linear predictor"))


def _offset(model, count: int) -> np.ndarray | None:
    """What each row's linear predictor has beside its design: an offset,
    and an exposure's logarithm."""
    given = getattr(model, "_offset_exposure", None)
    if given is None:
        given = sum(np.asarray(part, dtype=float) for part in (
            getattr(model, "offset", None), getattr(model, "exposure", None)) if part is not None)
    given = np.asarray(given, dtype=float)
    return np.broadcast_to(given, (count,)).copy() if given.any() else None


def _rows(table, rows):
    """Some rows of a table, in the table's own shape."""
    if hasattr(table, "iloc"):
        return table.iloc[rows]
    return {name: column(table, name)[rows] for name in column_names(table)}


def _check_design(design_of, table, rows, x, formula, given: bool) -> str:
    """Whether a table still makes the design a model was fitted to. The
    answer is why no other place can be asked about, where a term reads
    the whole column and not each row."""
    try:
        now = np.asarray(design_of(_rows(table, rows)), dtype=float)
        same = now.shape == x.shape and np.allclose(now, x, rtol=1e-6, atol=1e-9, equal_nan=True)
    except Exception:
        same = False
    if not same:
        raise ReadError(
            f"{formula}: this table is not the one the model was fitted to; plot(model) draws "
            f"the model on its own data" if given else
            f"{formula}: its data has changed since it was fitted (sorted, or a column written "
            f"over), so its rows no longer match: fit it again")
    for i in np.unique([0, len(rows) // 2, len(rows) - 1]):
        try:
            alone = np.asarray(design_of(_rows(table, rows[i:i + 1])), dtype=float)
        except Exception:       # a cut into thirds, of one row
            alone = np.full(x.shape[1], np.nan)
        if not np.allclose(alone, x[i], rtol=1e-6, atol=1e-9, equal_nan=True):
            return (f"{formula}: a term takes a mean or another summary of its whole column, "
                    f"which changes with the rows it is asked about. Make it a column of the "
                    f"data first, or write center(x) or standardize(x)")
    return ""


def _from_statsmodels(result, data=None) -> Fitted:
    model = result.model
    if type(model).__name__ in NOT_READ:
        raise ReadError(
            f"{type(model).__name__} predicts several outcomes at once, which these "
            f"plots do not draw")
    held = getattr(model, "data", None)
    if getattr(model, "exog", None) is None or getattr(model, "endog", None) is None:
        raise ReadError("this result's data has been removed (remove_data), and a plot "
                        "needs it: fit it again, or keep the data")
    y = np.asarray(model.endog, dtype=float)
    x = np.asarray(model.exog, dtype=float)
    estimates = np.asarray(result.params, dtype=float).reshape(-1)
    names = [str(name) for name in getattr(model, "exog_names", [])]
    formula = getattr(model, "formula", None)
    frame = getattr(held, "frame", None)
    spec = getattr(held, "design_info", None) or getattr(held, "model_spec", None)
    if formula is not None and frame is not None and spec is not None:
        available = column_names(frame)
        dropped = getattr(held, "missing_row_idx", None)
        rows = np.arange(len(column(frame, available[0])))
        if dropped is not None and len(dropped):
            rows = np.setdiff1d(rows, np.asarray(dropped, dtype=int))
        if len(rows) != len(y):
            raise ReadError(f"{formula}: cannot tell which rows of the data were used")
        right = str(formula).split("~", 1)[1]
        predictors = _names_in(right, available)
        terms, spans, categorical, baselines, taken, unread = [], [], set(), {}, {}, ""
        slices = getattr(spec, "term_slices", None) or {}
        for term in spec.terms:
            texts = [_factor_text(factor) for factor in term.factors]
            read_by = tuple(dict.fromkeys(
                name for text in texts for name in _names_in(text, available)))
            strange = [text for text in texts if not _names_in(text, available)
                       and IDENTIFIER.search(text)]
            if strange:
                unread = (f"{formula}: {strange[0]!r} is not a column of the data, so it cannot "
                          f"go on an axis or be held still. Make it one first, as in "
                          f"df['x'] = ..., and fit the model with that")
            if not read_by:
                continue
            terms.append(read_by)
            spans.append(slices[term])
            for text, factor in zip(texts, term.factors):
                inside = _names_in(text, available)
                found = _patsy_levels(spec, factor)
                if len(inside) == 1 and (CATEGORY.match(text) or (
                        text.strip() in (inside[0], f"Q('{inside[0]}')", f'Q("{inside[0]}")')
                        and (found is not None or _is_category(column(frame, inside[0]))))):
                    categorical.add(inside[0])
                    if found is not None and not text.strip().endswith("())"):
                        taken[inside[0]] = [_text(level) for level in found]
        for name in categorical:
            levels = level_order(frame, name, rows)
            if set(taken.get(name, ())) >= set(levels):
                levels = [level for level in taken[name] if level in levels]
            # The baseline is the level no coefficient of the term names
            coded = {match.group(1) for match in
                     (re.fullmatch(r"[^:]*\b" + re.escape(name) + r"\b[^:]*\[T\.(.*)\]", n)
                      for n in names) if match}
            coded = {re.sub(r"^(-?\d+)\.0$", r"\1", level) for level in coded}
            first = [level for level in levels if level not in coded] if coded else []
            baselines[name] = first + [level for level in levels if level not in first]
        table, design_of = frame if data is None else data, _statsmodels_design(spec)
        unread = unread or _check_design(design_of, table, rows, x, formula,
                                         data is not None and data is not frame)
        outcome = str(formula).split("~", 1)[0].strip()
        text = " ".join(str(formula).split())
    else:
        # Fitted to arrays: the columns are the design matrix's own
        if data is not None:
            raise ReadError("this model was fitted to arrays and is drawn on them: "
                            "plot(model), with no table")
        unread = ""
        table = {name: x[:, i] for i, name in enumerate(names)}
        outcome = getattr(model, "endog_names", "y")
        outcome = outcome if isinstance(outcome, str) else " + ".join(map(str, outcome))
        constant = [name for i, name in enumerate(names) if np.ptp(x[:, i]) == 0]
        predictors = [name for name in names if name not in constant]
        terms = [(name,) for name in predictors]
        spans = [slice(names.index(name), names.index(name) + 1) for name in predictors]
        categorical, baselines = set(), {}
        table[outcome] = y
        rows, text = np.arange(len(y)), None
        text = f"{outcome} ~ {' + '.join(predictors) or '1'}"

        def design_of(at):
            count = max(len(np.atleast_1d(at[name])) for name in at)
            return np.column_stack([
                np.full(count, x[0, i]) if name in constant else np.asarray(at[name], dtype=float)
                for i, name in enumerate(names)])
    family, link, scale = _family(model)
    offset, one, modelled = _offset(model, len(y)), None, None
    fitted = x @ estimates[:x.shape[1]] + (0.0 if offset is None else offset)
    if link is not None:
        fitted = np.asarray(link.inverse(fitted), dtype=float)
    _check_predictions(result, fitted)
    given = getattr(result, "fittedvalues", None)
    if family == "linear" and given is not None and np.shape(given) == y.shape:
        fitted = np.asarray(given, dtype=float)     # a mixed model's have its groups' own part
    sides = getattr(model, "endog_names", None)
    if family == "binary" and isinstance(sides, (list, tuple)) and len(sides) == 2:
        coded = [re.fullmatch(r"(.*)\[(?:T\.)?(.*)\]", str(side)) for side in sides]
        if all(coded) and coded[0].group(1) == coded[1].group(1):
            # An outcome of two words arrives as a column for each, and it
            # is the first one's chance that was fitted. The second is drawn
            modelled, one = (match.group(2) for match in coded)
            y, fitted, link = 1 - y, 1 - fitted, link.flipped()
        else:
            one = str(sides[0])     # counts of two things, and the first one's share
    # Rows that stand for several observations, by a weight or as trials
    counts = np.ones(len(y)) * np.asarray(
        1.0 if getattr(model, "freq_weights", None) is None else model.freq_weights, dtype=float)
    if family == "binary" and getattr(model, "n_trials", None) is not None:
        counts = counts * np.asarray(model.n_trials, dtype=float)
    count = x.shape[1]          # a scale or a dispersion may follow the coefficients
    # A regularized fit has none
    try:
        covariance = np.asarray(result.cov_params(), dtype=float)[:count, :count]
    except (AttributeError, ValueError):
        covariance = None
    uses_t = bool(getattr(result, "use_t", False))
    residual_df = getattr(result, "df_resid", None)
    reference = getattr(result, "df_resid_inference", None) or residual_df
    variance = getattr(result, "scale", None)
    squares = type(model).__name__ in ("OLS", "WLS")
    squares = squares and covariance is not None
    if squares and not residual_df:
        raise ReadError(f"{text}: no more rows than coefficients, so nothing is left over to "
                        f"draw or to judge it by")
    weights = np.asarray(model.weights, dtype=float) if type(model).__name__ == "WLS" else None
    if weights is not None and np.ndim(weights) == 0:
        weights = np.full(len(y), float(weights))
    return Fitted(
        source=result, outcome=outcome, formula=text, predictors=predictors, terms=terms,
        data=table, rows=rows, y=y, fitted=fitted, residuals=y - fitted, family=family,
        names=names[:count], estimates=estimates[:count], covariance=covariance,
        reference_df=float(reference) if uses_t and reference else None,
        residual_df=float(residual_df) if residual_df is not None else None,
        test_df=float(reference) if family == "linear" and reference else None,
        # A quantile regression's scale is 1 whatever its errors are
        residual_variance=float(variance) if family == "linear" and np.ndim(variance) == 0
        and variance is not None and type(model).__name__ != "QuantReg" else None,
        x=x, link=link, offset=offset, scale=scale, one=one, modelled=modelled, unread=unread,
        design_of=design_of, spans=spans, categorical=categorical, baselines=baselines,
        cov_type=str(getattr(result, "cov_type", "nonrobust")), weights=weights,
        counts=None if np.ptp(counts) == 0 else counts, least_squares=squares,
        refit=_own_refit(result) if squares else None)


def _check_predictions(result, fitted) -> None:
    """Whether a model's own predictions are the ones read here."""
    try:
        own = np.asarray(result.predict(), dtype=float).reshape(-1)
        same = own.shape == fitted.shape and np.allclose(
            own, fitted, rtol=1e-5, atol=1e-6 * (np.abs(fitted).max() or 1.0))
    except Exception:
        same = False
    if not same:
        raise Unreadable(
            f"{type(result.model).__name__} predicts in a way these pictures do not read. Its "
            f"predictions can be drawn over the data: plot('y ~ x', data, model=result)")


def _from_anything(model, data, formula) -> Fitted:
    predictor(model)     # says so if it cannot predict
    return Fitted(source=model, outcome=None, formula=formula, predictors=[], terms=[],
                  data=data, family="other")


def read(model, data=None) -> Fitted:
    """A fitted model as the plots read it: on the data it keeps, or on
    `data` where that has the same rows and more columns."""
    if isinstance(model, Fitted):
        return model
    if isinstance(model, LinearModel):
        return _from_lm(model, data)
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(model, "params") and hasattr(inner, "endog"):
        return _from_statsmodels(model, data)
    if hasattr(model, "fit") and hasattr(model, "endog"):
        raise ReadError(f"{type(model).__name__} has not been fitted: call .fit() first")
    return _from_anything(model, data, None)
