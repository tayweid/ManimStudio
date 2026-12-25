"""One plot of an outcome against what is shown beside it.

`Picture` holds what a formula asked for: the variables in their roles,
the rows that have them all, the outcome as it is drawn, and the layers
over it, which are curves fitted to the points or a fitted model's
predictions. `sheet` turns it into frames for `marks.compose`.

**Points under a model.** A model that uses more than the plot shows
draws a line with the rest held still, and the raw outcome does not
belong round that line. Each point is drawn instead at the line's height
for its own row plus that row's residual: the outcome with everything
not shown moved to its average. Its distance from the line is exactly
what the model left over, and where nothing is hidden it is the outcome
itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manimcanvas.constants import RIGHT, UP
from manimcanvas.plotting import labels as text
from manimcanvas.plotting import marks
from manimcanvas.plotting.data import (
    Variable, _categories, as_categories, at_values, binned, category_labels, column,
    column_names, is_numeric, missing, reorder, spoken_order, variable)
from manimcanvas.plotting.fitted import Fitted, ReadError
from manimcanvas.plotting.formula import Formula
from manimcanvas.plotting.marks import Entry, Frame, Legend, Sheet, group_color
from manimcanvas.plotting.model import Factor, NAME, _function_name
from manimcanvas.plotting.stats import (
    LinearFit, LoessFit, equal_bins, fit_curve, spread_of, through)

CURVE_SAMPLES = 60
JITTER = 0.2               # flexplot's: a fifth of the gap between two levels
DODGE = 0.4                # the width groups share at one level
MAX_PREDICTORS = 2
MAX_PANELS = 2
MANY_ROWS = 3000           # past this many rows a sample is drawn, and it says so
SAMPLE_DRAWN = 2000
FEW_RESIDUALS = 150        # as many as are drawn where x takes only a few values
SHARE_BINS = 10
CURVE_NAMES = {"loess": "loess curve", "lm": "least-squares line", "quadratic": "quadratic curve",
               "cubic": "cubic curve", "logistic": "logistic curve"}
SPREAD_NAMES = {"quartiles": "median and quartiles", "stdev": "mean and standard deviation",
                "sterr": "mean and standard error", "mean": "mean and its confidence interval"}


# Variables in their roles

def read(data, name: str, numeric: bool = False) -> Variable:
    """A column, or an expression of columns, as a plot reads it."""
    if NAME.match(name) or name in column_names(data):
        return variable(data, name, numeric)
    factor = Factor(name, name)
    if factor.forced:
        var = as_categories(data, factor.columns[0])
        var.name = name
        var.source = factor.columns[0]
        return var
    values = np.array(factor.values(data), dtype=float)
    values[~np.isfinite(values)] = np.nan
    base = None
    if len(factor.columns) == 1 and hasattr(factor.tree, "args"):
        called, inner = _function_name(factor.tree.func), factor.tree.args[0]
        if getattr(inner, "id", None) == factor.columns[0]:
            base = {"log": np.e, "log10": 10.0, "log2": 2.0}.get(called)
    return Variable(name, values=values, base=base,
                    source=factor.columns[0] if len(factor.columns) == 1 else None)


def as_shares(var: Variable) -> tuple[Variable, str] | None:
    """An outcome of two values as zeros and ones, with the level that
    counts as one; None for any other outcome."""
    if var.categorical and len(var.levels) == 2 and not var.binned:
        numbers = var.raw is not None and all(isinstance(v, (int, float, np.number))
                                              and not isinstance(v, (bool, np.bool_))
                                              for v in var.raw)
        if numbers and [float(v) for v in var.raw] != [0.0, 1.0]:
            return None
        values = np.where(var.codes >= 0, var.codes, np.nan).astype(float)
        return Variable(var.name, values=values), var.levels[1]
    return None


def for_model(fitted: Fitted, name: str) -> Variable:
    """A predictor as a model's picture reads it: categories where the
    model takes it so, two columns where it has two values, and otherwise
    a number however few values it takes. Categories with an order of
    their own, years among them, keep it; the rest have the model's
    baseline first."""
    data = fitted.data
    if name in fitted.categorical:
        baselines = fitted.baselines.get(name)
        own = as_categories(data, name)
        if baselines is None or set(baselines) != set(own.levels):
            return as_categories(data, name, baselines)
        numbers = is_numeric(np.asarray(own.raw)) and np.asarray(own.raw).dtype.kind != "b"
        given = _categories(data, name) is not None and getattr(
            getattr(data[name], "dtype", None), "ordered", False)
        if numbers or given:
            return own
        order = spoken_order(own.levels)
        return (as_categories(data, name, baselines) if order is None else
                reorder(own, order))
    if not (NAME.match(name) or name in column_names(data)):
        return read(data, name)
    values = column(data, name)
    if is_numeric(values) and values.dtype.kind != "b":
        finite = values[~missing(values)]
        return variable(data, name, numeric=len(np.unique(finite)) > 2)
    return variable(data, name)


def around_mean(var: Variable, rows=None, at=None) -> Variable:
    """A number in a colour or a panel of a model's picture: shown at its
    mean and a standard deviation either side, or its lowest or highest
    where that is past them, at its own values where it has no more than
    three, or at those in `at`."""
    if var.categorical:
        return var
    if at is not None:
        return at_values(var, at, [f"{v:.0f}" if timelike(var.name) and v >= 1000 else
                                   text.short(v) for v in np.sort(at)])
    values = var.values if rows is None else var.values[rows]
    values = values[np.isfinite(values)]
    distinct = np.unique(values)
    # A year is itself and not a quantity: whole, and written without commas
    year = timelike(var.name) and distinct[0] >= 1000 and (distinct == np.round(distinct)).all()
    written = (lambda v: f"{v:.0f}") if year else text.short
    if len(distinct) <= 3:
        return at_values(var, distinct, [written(v) for v in distinct])
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    # A standard deviation below the mean of incomes is less than nothing
    places = np.clip([mean - sd, mean, mean + sd], distinct[0], distinct[-1])
    places = np.round(places) if year else places
    notes = ("mean − SD" if mean - sd >= distinct[0] else "lowest", "mean",
             "mean + SD" if mean + sd <= distinct[-1] else "highest")
    return at_values(var, places, [f"{written(v)} ({note})"
                                   for v, note in zip(places, notes)])


# What is drawn over the points

class NoLevel(ReadError):
    """Raised where a model has no line and no mean to draw."""


@dataclass
class Curve:
    """A line along a numeric x, with its band."""
    name: object
    xs: np.ndarray
    centre: np.ndarray
    low: np.ndarray | None
    high: np.ndarray | None
    color: str
    dash: bool = False
    straight: bool = False
    width: float = marks.CURVE_WIDTH


@dataclass
class Mark:
    """A centre and its interval at one level of a categorical x."""
    level: int
    place: float
    name: object
    centre: float
    low: float | None
    high: float | None
    color: str


class ModelLayer:
    """A fitted model over a picture: its predictions along what is
    shown, everything else held still."""

    def __init__(self, fitted: Fitted, name=None, color: str | None = None):
        self.fitted, self.name, self.color = fitted, name, color

    def ask(self, picture: "Picture", shown: dict, level=None, new: bool = False):
        fitted = self.fitted
        fixed = {name: value for name, value in picture.at.items() if name not in shown}
        count = max((len(np.atleast_1d(v)) for v in shown.values()), default=1)
        table = dict(shown)
        for name, value in fixed.items():
            table[name] = np.repeat(np.asarray([value]), count)
        if fitted.has_design:
            table = {name: v for name, v in table.items() if name in fitted.predictors}
            if not table:
                centre, low, high = fitted.line({}, level, new)
                spread = lambda v: None if v is None else np.repeat(np.atleast_1d(v)[:1], count)
                return spread(centre), spread(low), spread(high)
        centre, low, high = fitted.line(table, level, new)
        picture.untold |= low is not None and bool((np.isnan(low) & ~np.isnan(centre)).any())
        return centre, low, high


# What each picture of data or of a model's line has no use for
_NO_USE = {
    "histogram": ("unit", "sample", "point_names", "identity", "se", "jitter", "means"),
    "counts": ("unit", "sample", "point_names", "identity", "se", "jitter", "means", "mean",
               "zero", "bins"),
    "shares": ("unit", "sample", "point_names", "identity", "se", "jitter", "means", "mean",
               "zero"),
    "strip": ("identity", "means"),
    "scatter": (),
}
_WORDS = {"histogram": "a histogram", "counts": "a bar chart", "shares": "a bar chart",
          "strip": "a category's strip of points", "scatter": "a scatter"}


class Picture:
    """What a formula asked for, resolved once."""

    def __init__(self, formula: Formula, data, *, layers=(), adjusted: bool = False,
                 method=None, se=None, spread=None, bins=None, jitter=None, level=0.95,
                 seed=0, kind=None, names: text.Names | None = None, at=None, unit=None,
                 means=None, sample=None, prediction=False, point_names=None, keys=None,
                 variables=None, zero=False, identity=False, mean=False,
                 residuals=False, squares=False, gap=None, smooth=None, y_title=None,
                 key: tuple = ()):
        self.formula, self.data, self.layers = formula, data, list(layers)
        self.names = names or text.Names()
        self.at = dict(at or {})
        self.level, self.spread = level, spread or "quartiles"
        self.jitter = JITTER if jitter is None or jitter is True else float(jitter or 0.0)
        self.rng = np.random.default_rng(seed)
        self.zero, self.identity, self.mean = zero, identity, mean
        self.show_residuals, self.show_squares = residuals, squares
        self.prediction, self.gap, self.smooth = prediction, gap, smooth
        self.given_title, self.key = y_title, key
        self.bins, bins = bins, 3 if bins is None else bins
        self.beyond = 0         # points the axes leave out
        self.untold = False     # whether an interval was asked for and there is none
        self.unsaid: list[str] = []     # the levels the rows do not decide
        self._resolve(bins, kind, variables or {}, unit, point_names, keys, method)
        self._check(residuals or squares, [
            name for name, value in dict(
                unit=unit, sample=sample, point_names=point_names, identity=identity, se=se,
                jitter=jitter, means=means, mean=mean, zero=zero, bins=self.bins).items()
            if value is not None and value is not False])
        self.method = method or ("logistic" if self.binary else "loess")
        if se is None:
            # flexplot shows the band for one curve and not for several; a
            # model's lines are fewer and their bands are the point
            drawn = len(self.group_levels()) * max(len(self.layers), 1)
            se = drawn <= (3 if self.layers else 1)
        self.se = bool(se) and level is not None
        self.means = (SHARE_BINS if means is None and self.binary and not self.x_categories
                      and not (self.layers and self.controls()) else means)
        if self.means is True:
            self.means = min(20, max(5, round(len(self.rows) ** (1 / 3))))
        # Dates seen once each are joined in order; seen often, by their means
        self.time = self.date_means = False
        if (self.x is not None and not self.x.categorical and self.x.dates
                and self.kind == "scatter" and not self.layers and method is None
                and unit is None):
            split = [v.codes for v in (self.group, self.cols, self.panel_rows) if v is not None]
            seen = len(np.unique(np.column_stack([self.x.values, *split]), axis=0))
            self.time = seen == len(self.rows)
            self.date_means = not self.time and 2 * seen <= len(self.rows)
        self.adjusted = adjusted
        if adjusted:
            self._adjust()
        self._sample(sample)
        # The gap between the few values of an x its points are spread
        # sideways about, to be seen
        measured = residuals or squares
        self.spacing = (None if self.kind != "scatter" or measured or unit or not self.jitter
                        or self.time else _spacing(self.x.values))
        self.fits: dict = {}

    def _check(self, measured, given) -> None:
        """Refuse an option this picture has no use for, rather than draw
        it as if nothing had been asked."""
        spare = [f"{name}=" for name in given if name in _NO_USE[self.kind]]
        if spare:
            raise ValueError(f"{self.formula.text!r}: {_WORDS[self.kind]} has no use for "
                             f"{', '.join(spare)}")
        if "bins" in given and self.kind != "histogram" and not self.cut:
            raise ValueError(f"{self.formula.text!r}: bins= cuts a number in a colour or a panel "
                             f"into groups, and here there is none to cut" + (
                                 ": at= chooses the values a model's lines are drawn at"
                                 if self.layers else ""))
        if (self.kind == "strip" and self.gap is not None
                and not isinstance(self.gap, (bool, np.bool_))):
            raise ValueError(f"gap={self.gap!r} is the distance between two lines at a value of "
                             f"a number, and {self.x.name!r} is a category: gap=True")
        if measured and self.kind not in ("scatter", "strip"):
            raise ValueError(f"{self.formula.text!r}: residuals= and squares= are distances from a line, and "
                             f"a {'histogram' if self.kind == 'histogram' else 'bar chart'} has "
                             f"none")
        shown = {var.column for var in self.shown}
        for name in self.at:
            if name in shown:
                raise ValueError(f"at={{{name!r}: ...}} holds {name!r} still, and it is shown. "
                                 f"Give a list to choose the values of a colour or a panel")
            if self.layers and all(layer.fitted.predictors and name not in layer.fitted.predictors
                                   for layer in self.layers):
                raise ValueError(f"at={{{name!r}: ...}}: the model has no {name!r} (it has "
                                 f"{', '.join(self.layers[0].fitted.predictors)})")

    # The variables

    def _resolve(self, bins, kind, given, unit, point_names, keys, method):
        formula, data = self.formula, self.data
        if len(formula.predictors) > MAX_PREDICTORS or len(formula.panels) > MAX_PANELS:
            raise ValueError(
                f"{formula.text!r}: a plot takes an x and one more variable "
                f"before |, and two after it")
        names = (formula.outcome,) + formula.predictors + formula.panels
        if len(set(names)) != len(names):
            raise ValueError(f"{formula.text!r}: a variable appears twice")
        fetch = lambda name: self._ordered(given[name] if name in given else read(data, name))
        y = fetch(formula.outcome)
        x = fetch(formula.predictors[0]) if formula.predictors else None
        if (method and x is not None and x.categorical and x.values is not None
                and not given):
            # A curve is asked for along a number of few values, a 0 and 1
            x = read(data, formula.predictors[0], numeric=True)
        split = [fetch(name) for name in formula.predictors[1:] + formula.panels]
        self.cut = any(not var.categorical for var in split)
        split = [binned(var, bins) for var in split]
        group, panels = (split[0], split[1:]) if len(formula.predictors) > 1 else (None, split)
        self.alone = x is None
        if self.alone and kind is not None and y.categorical and y.values is not None:
            y = read(data, formula.outcome, numeric=True)       # a few measurements
        self.binary, self.one = False, None
        if not self.alone:
            shares = as_shares(y)
            if shares is not None:
                (y, one), self.binary = shares, True
                self.one = str(one)
            elif y.categorical and y.values is not None:
                y = read(data, formula.outcome, numeric=True)
            elif not y.categorical and set(np.unique(y.values[np.isfinite(y.values)])) == {0., 1.}:
                self.binary, self.one = True, "1"
        used = [v for v in (y, x, group, *panels) if v is not None]
        size = len(y.present)
        for var in used:
            if len(var.present) != size:
                raise ValueError(f"{formula.text!r}: {var.name!r} has {len(var.present)} values "
                                 f"and {y.name!r} has {size}")
        keep = np.ones(size, dtype=bool)
        for var in used:
            keep &= var.present
        self.rows = np.flatnonzero(keep)
        if len(self.rows) == 0:
            empty = [repr(var.name) for var in used if not var.present.any()]
            raise ValueError(f"{formula.text!r}: no rows have every value" + (
                f" ({', '.join(empty)} {'has' if len(empty) == 1 else 'have'} none)"
                if empty else ""))
        self.lost = [self._without_value(var) for var in used if var.source and var.values
                     is not None]
        self.keys = self.rows if keys is None else np.asarray(keys)[self.rows]
        take = lambda var: None if var is None else var.take(self.rows)
        self.y, self.x, self.group = take(y), take(x), take(group)
        self.cols = take(panels[0]) if panels else None
        self.panel_rows = take(panels[1]) if len(panels) > 1 else None
        if kind is not None and (not self.alone or self.y.categorical):
            raise ValueError(
                f"{formula.text!r}: kind={kind!r} chooses the picture of a numeric "
                f"outcome alone, 'y ~ 1'")
        if self.alone and kind == "strip":
            # The outcome on the vertical, as it is against any x: one
            # level with no name, so the strip's own drawing serves
            self.x = Variable("", levels=[""], codes=np.zeros(len(self.rows), dtype=int),
                              ordered=True)
            self.kind = "strip"
        elif self.x is None:
            self.kind = "counts" if self.y.categorical else "histogram"
        elif self.y.categorical:
            if not self.x.categorical:
                raise NotImplementedError(
                    f"{formula.text!r}: {self.y.name!r} has {len(self.y.levels)} categories, "
                    f"and a number is shown against them the other way round: "
                    f"'{self.x.name} ~ {self.y.name}'")
            if self.group is not None:
                raise NotImplementedError(
                    f"{formula.text!r}: the colours are {self.y.name!r}'s categories; put "
                    f"{self.group.name!r} after | to split by it")
            self.kind = "shares"
        else:
            self.kind = "strip" if self.x.categorical else "scatter"
        self.x_categories = self.x is not None and self.x.categorical
        colours = self.y if self.kind == "shares" else self.group
        if colours is not None and len(colours.levels) > len(marks.GROUP_COLORS):
            raise ValueError(f"{formula.text!r}: {colours.name!r} has {len(colours.levels)} "
                             f"levels, more than {len(marks.GROUP_COLORS)} colours can tell "
                             f"apart: " + ("put it after | for a panel each, or "
                                           if len(colours.levels) <= 12 else "")
                             + f"keep a few of them (data[data[{colours.column!r}].isin([...])])")
        if self.binary and self.spread == "quartiles":
            self.spread = "mean"
        self.unit = self.point_names = None
        if unit:
            own, gaps = category_labels(column(data, unit))
            # A row of nobody knows whom is a unit by itself
            own[gaps] = [f"\0{i}" for i in np.flatnonzero(gaps)]
            self.unit = own[self.rows]
        if point_names:
            self.point_names = point_words(data, point_names[0])[self.rows]
        self.named = point_names[1] if point_names else 0
        self._order_levels()

    def _ordered(self, var: Variable) -> Variable:
        """A categorical variable in the order the user gave."""
        order = self.names.orders.get(var.name)
        if order is None or not var.categorical:
            return var
        own = [str(level) for level in var.levels]
        # One order may serve a table that lacks some of the levels
        unknown = [level for level in order if level not in own]
        if unknown and not set(own) <= set(order):
            plain = [getattr(level, "item", lambda level=level: level)()
                     for level in var.raw or own]
            renamed = (", ".join(f"{level!r}: {name!r}" for level, name in
                                 zip(plain, order)) if len(order) == len(own) else "")
            raise ValueError(
                f"{var.name!r} has no level {unknown[0]!r} (it has {', '.join(own)})"
                + (f". A list orders levels; to rename them: levels={{{var.name!r}: "
                   f"{{{renamed}}}}}" if renamed else ""))
        rest = [i for i, level in enumerate(var.levels) if str(level) not in order]
        by_name = {str(level): i for i, level in enumerate(var.levels)}
        var = reorder(var, [by_name[level] for level in order if level in by_name] + rest)
        var.ordered = True
        return var

    def _without_value(self, var: Variable) -> str:
        """The rows an expression has no value for, a zero's logarithm."""
        lost = int((~missing(column(self.data, var.source)) & ~var.present).sum())
        if not lost:
            return ""
        name, rows = self.names.of(var.source), f"{lost:,} row{'s' if lost > 1 else ''}"
        return (f"{rows} with {name} of 0 or less left out" if var.base is not None else
                f"{rows} where {self.names.of(var.name)} has no value left out")

    def _order_levels(self):
        """flexplot's orders: levels of an outcome alone by how common
        they are, levels of an x by their centre, largest first. A
        variable that has an order of its own keeps it."""
        if self.kind == "counts" and not self.y.ordered:
            counts = np.bincount(self.y.codes, minlength=len(self.y.levels))
            self.y = reorder(self.y, np.argsort(-counts, kind="stable"))
        if self.kind in ("strip", "shares") and not self.x.ordered and not self.layers:
            heights = self.y.codes if self.kind == "shares" else self.y.values
            centres = [spread_of(heights[self.x.codes == i], self.spread)[0]
                       if (self.x.codes == i).any() else -np.inf
                       for i in range(len(self.x.levels))]
            self.x = reorder(self.x, np.argsort(-np.asarray(centres), kind="stable"))

    @property
    def shown(self) -> list[Variable]:
        return [v for v in (self.x, self.group, self.cols, self.panel_rows)
                if v is not None and v.name]

    def controls(self) -> list[str]:
        """What the models use and the plot does not show."""
        shown = {var.column for var in self.shown}
        return list(dict.fromkeys(
            name for layer in self.layers for name in layer.fitted.predictors
            if name not in shown))

    def _at_rows(self, chosen=None) -> dict:
        """The shown columns as a model is asked about them, row by row."""
        table = {}
        for var in self.shown:
            if var.categorical:
                values = np.asarray(var.level_values())[var.codes]
            else:
                values = column(self.data, var.column)[self.rows]
            table[var.column] = values if chosen is None else values[chosen]
        return table

    def _adjust(self):
        """The points where the model's line expects them, each with its
        own residual."""
        layer = self.layers[0]
        fitted = layer.fitted
        self.expected = None
        if fitted.residuals is None or fitted.rows is None:
            return
        place = np.full(int(max(fitted.rows.max(), self.rows.max())) + 1, -1)
        place[fitted.rows] = np.arange(len(fitted.rows))
        mine = place[self.rows]
        if (mine < 0).any():
            keep = mine >= 0
            self._keep(keep)
            mine = mine[keep]
        if not fitted.linear:
            return
        residuals = fitted.residuals[mine]
        binned_ = any(v.binned for v in (self.group, self.cols, self.panel_rows) if v is not None)
        if not self.controls() and not binned_ and not self.at:
            self.expected = fitted.fitted[mine]
            self.y.values = fitted.y[mine]
            return
        self.expected = np.asarray(layer.ask(self, self._at_rows())[0], dtype=float)
        self.y.values = self.expected + residuals
        settled = np.isfinite(self.expected)
        if not settled.any():
            raise self.no_level()
        if not settled.all():
            self._keep(settled)
            self.expected = self.expected[settled]

    def _keep(self, keep):
        self.rows, self.keys = self.rows[keep], self.keys[keep]
        for name in ("y", "x", "group", "cols", "panel_rows"):
            var = getattr(self, name)
            setattr(self, name, None if var is None else var.take(keep))
        for name in ("unit", "point_names"):
            values = getattr(self, name)
            setattr(self, name, None if values is None else values[keep])

    def _sample(self, sample):
        """Which rows are drawn. What is fitted is fitted to them all."""
        n = len(self.rows)
        self.drawn = np.ones(n, dtype=bool)
        self.sampled = ""
        if self.kind not in ("scatter", "strip"):
            return
        if sample is None and n > MANY_ROWS:
            sample = SAMPLE_DRAWN
        if (sample is None and self.show_residuals and self.kind == "scatter"
                and n > FEW_RESIDUALS and _spacing(self.x.values)):
            # One segment on another at each of a few values of x is a
            # solid bar, and none can be moved aside from its own line
            sample = FEW_RESIDUALS
        if sample and sample < n and self.unit is not None:
            # Whole units, or each would look as if it was seen once
            names, which, sizes = np.unique(self.unit.astype(str), return_inverse=True,
                                            return_counts=True)
            order = self.rng.permutation(len(names))
            taken = order[np.cumsum(sizes[order]) <= max(int(sample), sizes[order[0]])]
            self.drawn = np.isin(which, taken)
            self.sampled = f"{len(taken):,} of {len(names):,} units drawn"
        elif sample is not None and sample < n:
            self.drawn = np.zeros(n, dtype=bool)
            self.drawn[self.rng.choice(n, int(sample), replace=False)] = True
            if sample:
                self.sampled = f"{int(sample):,} of {n:,} rows drawn"

    # Asking

    def group_levels(self):
        return list(range(len(self.group.levels))) if self.group is not None else [None]

    def group_name(self, g):
        return None if g is None else self.group.levels[g]

    def group_mask(self, g, mask):
        return mask if g is None else mask & (self.group.codes == g)

    def colour(self, g):
        if g is None:
            return marks.MODEL_COLOR if self.layers else marks.LINE_COLOR
        return group_color(g)

    def place_table(self, g, col, row, count: int = 1) -> dict:
        """The group's and the panel's columns, as a model is asked."""
        table = {}
        for var, level in ((self.group, g), (self.cols, col), (self.panel_rows, row)):
            if var is not None and level is not None:
                table[var.column] = np.repeat(np.asarray([var.level_values()[level]]), count)
        return table

    def _grid(self, chosen):
        """(what a model is asked at, where that is on the axis) from the
        lowest to the highest x in the chosen rows."""
        low, high = float(self.x.values[chosen].min()), float(self.x.values[chosen].max())
        if self.x.source is None:
            grid = along_rows(self.x.values[chosen])
            return grid, grid
        places = np.linspace(low, high, CURVE_SAMPLES)
        if self.x.base is not None:
            return self.x.base ** places, places
        factor = Factor(self.x.name, self.x.name)
        height = lambda at: np.asarray(factor.values({self.x.source: at}), dtype=float)
        raw = np.unique(column(self.data, self.x.source)[self.rows][chosen].astype(float))
        along = height(raw)
        good = np.isfinite(along)
        order = np.argsort(along[good], kind="stable")
        raw, along = raw[good][order], along[good][order]
        # Between the two rows each place falls between, halved until found
        i = np.clip(np.searchsorted(along, places), 1, len(along) - 1)
        below, above = raw[i - 1], raw[i]
        for _ in range(60):
            middle = 0.5 * (below + above)
            under = height(middle) < places
            below, above = np.where(under, middle, below), np.where(under, above, middle)
        return 0.5 * (below + above), places

    def no_level(self) -> "NoLevel":
        """What to say where the rows decide none of what is shown."""
        return NoLevel(
            f"{self.layers[0].fitted.describe()}: its other terms take up all that tells one "
            f"{' and '.join(v.column for v in self.shown)} from another, so it has no level at "
            f"any to draw")

    def _not_said(self, layer, g, col, row, level=None) -> None:
        """Note a place a model has no answer for, and which of several."""
        shown = [(self.x if level is not None else None, level), (self.group, g),
                 (self.cols, col), (self.panel_rows, row)]
        words = " and ".join(self.names.said(var.column, self.levels_written(var)[i])
                             for var, i in shown if var is not None and i is not None)
        if not words and self.x is not None and self.x.name:
            words = f"any {self.names.of(self.x.column)}"
        if words and len(self.layers) > 1:
            words += f" in {layer.name}"
        if words and words not in self.unsaid:
            self.unsaid.append(words)

    # Curves and centres

    def curves(self, mask, col, row, key) -> list[Curve]:
        found = []
        for g in self.group_levels():
            chosen = self.group_mask(g, mask)
            if chosen.sum() == 0:
                continue
            x, y = self.x.values[chosen], self.y.values[chosen]
            low, high = float(x.min()), float(x.max())
            name = self.group_name(g)
            if self.time:
                order = np.argsort(x, kind="stable")
                found.append(Curve(name, x[order], y[order], None, None, self.colour(g),
                                   width=3))
                continue
            if self.date_means:
                dates, which = np.unique(x, return_inverse=True)
                found.append(Curve(name, dates, np.bincount(which, y) / np.bincount(which), None,
                                   None, self.colour(g), width=3))
                continue
            for layer in self.layers:
                if high <= low:
                    continue
                asked, places = self._grid(chosen)
                table = {self.x.column: asked, **self.place_table(g, col, row, len(asked))}
                centre, below, above = layer.ask(
                    self, table, self.level if self.se or self.prediction else None,
                    bool(self.prediction))
                color = layer.color or self.colour(g)
                label = layer.name if layer.name is not None else name
                good = np.isfinite(centre)
                if not good.any():
                    self._not_said(layer, g, col, row)
                    continue
                keep = lambda v: None if v is None else np.asarray(v)[good]
                found.append(Curve(label, places[good], *map(keep, (centre, below, above)),
                                   color))
            if self.smooth and chosen.sum() >= 4:
                curve = fit_curve(x, y, self.smooth)
                if curve is not None:
                    xs, centre, _, _ = _along(curve, x, None)
                    found.append(Curve(("smooth", name), xs, centre, None, None,
                                       marks.LINE_COLOR if g is None else self.colour(g),
                                       dash=g is not None, width=3))
            if self.layers or self.method == "none":
                continue
            curve = fit_curve(x, y, self.method) if chosen.sum() >= 2 else None
            if curve is None:
                continue
            self.fits[(name, *key)] = curve
            xs, centre, below, above = _along(
                curve, x, self.level if self.se and curve.n > 2 else None)
            found.append(Curve(name, xs, centre, below, above, self.colour(g),
                               straight=isinstance(curve, LinearFit)))
        return found

    def offsets(self):
        groups = self.group_levels()
        series = max(len(self.layers), 1) if len(self.layers) > 1 else len(groups)
        return ([0.0] if series == 1
                else np.linspace(-DODGE / 2, DODGE / 2, series).tolist())

    def centres(self, mask, col, row) -> list[list[Mark]]:
        """For each group, or each model where several are compared, its
        centre at every level of x."""
        found, offsets = [], self.offsets()
        for position, g in enumerate(self.group_levels()):
            chosen = self.group_mask(g, mask)
            for which, layer in enumerate(self.layers or [None]):
                several = len(self.layers) > 1
                offset = offsets[which if several else position]
                series = []
                for level, name in enumerate(self.x.levels):
                    here = chosen & (self.x.codes == level)
                    at = 1 + level + offset
                    if layer is None:
                        if not here.any():
                            continue
                        centre, low, high = spread_of(self.y.values[here], self.spread,
                                                      self.level or 0.95)
                        series.append(Mark(level, at, self.group_name(g), centre, low, high,
                                           self.colour(g)))
                        continue
                    # A level this group has no rows at is not predicted
                    # past what was seen, unless the model has it anyway
                    table = {self.x.column: np.asarray([self.x.level_values()[level]]),
                             **self.place_table(g, col, row)} if self.x.name else {}
                    centre, low, high = layer.ask(
                        self, table, self.level if self.se or self.prediction else None,
                        bool(self.prediction))
                    if not np.isfinite(centre).all():
                        self._not_said(layer, g, col, row, level)
                        continue
                    label = layer.name if several else self.group_name(g)
                    single = lambda v: (None if v is None or not np.isfinite(v).all()
                                        else float(np.atleast_1d(v)[0]))
                    series.append(Mark(level, at, label, single(centre), single(low),
                                       single(high), layer.color or self.colour(g)))
                found.append(series)
        return found

    def measured_from(self, mask, key, series=None) -> dict:
        """The height each row's residual is measured from."""
        if self.layers and self.adjusted and self.expected is not None:
            return dict(zip(self.keys[mask].tolist(), self.expected[mask].tolist()))
        values = {}
        for position, g in enumerate(self.group_levels()):
            chosen = self.group_mask(g, mask)
            if not chosen.any():
                continue
            if self.layers:
                heights = self.layers[0].ask(self, self._at_rows(chosen))[0]
            elif self.kind == "scatter":
                fit = self.fits.get((self.group_name(g), *key))
                if fit is None:
                    continue
                heights = fit.predict(self.x.values[chosen])
            else:
                by_level = {mark.level: mark.centre for mark in series[position]}
                heights = [by_level.get(int(code), np.nan) for code in self.x.codes[chosen]]
            values.update(zip(self.keys[chosen].tolist(), np.asarray(heights, float).tolist()))
        return values

    # Titles

    def y_title(self) -> str:
        if self.given_title is not None:
            return self.given_title
        name = self.names.of(self.y.name)
        if self.one not in ("1", None):
            name = f"{name}: share {self.names.level(self.y.name, self.one)}"
        elif self.binary:
            name = f"{name} (share)" if self.kind != "histogram" else name
        elif self.y.base is not None:
            return f"{self.names.of(self.y.source)} (log scale)"
        if self.layers and self.adjusted and self.expected is not None:
            moved = [v.name for v in (self.group, self.cols, self.panel_rows)
                     if v is not None and v.binned
                     and v.column in self.layers[0].fitted.predictors and not np.allclose(
                         v.centres[v.codes], v.values)]
            fixed = [n for n in self.at if n in self.controls()]
            rest = [n for n in self.controls() if n not in self.at]
            if rest:
                name += (f" adjusted for {', '.join(self.names.of(n) for n in rest)}"
                         if len(rest) <= 3 else f" adjusted for {len(rest)} others")
            if fixed:
                name += " at " + self._held_words(fixed)
            if moved:
                # Such a point is drawn as it would be at the value its colour names
                name += f"{',' if rest or fixed else ''} at the " + " and ".join(
                    self.names.of(n) for n in moved) + " shown"
        return name

    def _held_words(self, held) -> str:
        return ", ".join(f"{self.names.of(n)} = {self.names.level(n, self.at[n])}" for n in held)

    def under_title(self) -> str:
        """What a reader of the picture has to be told: what was left out,
        and what the marks are."""
        words = [w for w in self.lost if w]
        if self.sampled:
            words.append(self.sampled)
        if self.beyond:
            words.append(f"{self.beyond:,} far point{'s' if self.beyond > 1 else ''} not drawn")
        level = f"{100 * (self.level or 0.95):g}%"
        new = self.layers and self.prediction and self.level
        falls = f"where {level} of new observations fall"
        if self.kind == "strip" and not (self.alone and self.layers):
            words.append("dot and bar: " + (
                f"the model's mean and {falls if new else f'its {level} interval'}"
                if self.layers and (self.se or new) and any(
                    layer.fitted.covariance is not None for layer in self.layers) else
                "the model's mean" if self.layers else
                {"quartiles": "median and middle half", "stdev": "mean ± one SD",
                 "sterr": "mean ± 1.96 SE", "mean": f"mean and its {level} interval"}
                [self.spread]))
        elif new:
            words.append(f"band: {falls}")
        if self.at and self.layers and not (self.adjusted and self.expected is not None):
            # The outcome's name says it where the points are moved there too
            named = [n for n in self.at if n in self.controls() or not any(
                layer.fitted.predictors for layer in self.layers)]
            what = "mean" if self.kind == "strip" else "line"
            several = self.group is not None or len(self.layers) > 1
            words.append(f"{what}{'s' if several else ''} at "
                         f"{self._held_words(named)}")
        if self.unsaid:
            words.append(f"no {'mean' if self.kind == 'strip' else 'line'} for " + (
                " or ".join(self.unsaid) if len(self.unsaid) <= 2 else
                f"{len(self.unsaid)} of the groups") + ": the rows do not say")
        if self.untold:
            words.append("no interval where the model rests on one row"
                         if self.layers[0].fitted.least_squares else
                         "no interval where the model gives no standard error")
        for layer in self.layers[:1]:
            if self.x is None or not self.adjusted:
                continue
            split = [n for n in self.controls() if n not in self.at
                     and layer.fitted.interacts([self.x.column], [n])]
            if self.compares_paths() and not split:
                was, treated = (self.names.said(self.group.column, level)
                                for level in self.levels_written(self.group))
                words.append(f"dashed: {treated}, had it changed as {was} did")
            if split:
                words.append(f"averaged over {', '.join(self.names.of(n) for n in split)}, "
                             f"by which {'its slope' if self.kind == 'scatter' else 'it'} "
                             f"differs")
        return "; ".join(words)

    def compares_paths(self) -> bool:
        """Whether this is a difference in differences: two groups at two
        times, and a model that lets them change differently."""
        return (self.kind == "strip" and len(self.layers) == 1 and self.gap is not False
                and len(self.x.levels) == 2 and self.group is not None
                and len(self.group.levels) == 2 and self.cols is None
                and self.layers[0].fitted.interacts([self.x.column], [self.group.column])
                and (self.gap is True or timelike(self.x.name)
                     or spoken_order(self.x.levels) is not None))

    def x_title(self) -> str:
        if self.x is None or not self.x.name:
            return ""
        if self.x.base is not None:
            return f"{self.names.of(self.x.source)} (log scale)"
        return self.names.of(self.x.name)

    def levels_written(self, var: Variable) -> list[str]:
        if var.binned:
            return list(var.levels)
        # A measurement that takes a few values is not read to 16 digits
        raw = var.raw or var.levels
        return [self.names.level(var.column, text.short(v) if isinstance(v, float)
                                 and len(str(level)) > 7 and str(level) not in
                                 self.names.levels.get(var.column, {}) else level)
                for v, level in zip(raw, var.levels)]

    def describe(self) -> str:
        n, y = len(self.rows), self.y.name
        if self.kind == "histogram":
            words = f"Histogram of {y}, {n} values"
        elif self.kind == "counts":
            words = f"Bar chart of the counts of {y}, {n} values"
        elif self.kind == "shares":
            words = f"Shares of each {y} at each level of {self.x.name}, {n} rows"
        elif self.kind == "strip":
            words = (f"Strip plot of {y}, {n} points" if self.alone else
                     f"{y} at each level of {self.x.name}, {n} points")
            words += (", with the model's predictions and their intervals" if self.layers else
                      f", with {'its' if self.alone else 'the'} {SPREAD_NAMES[self.spread]}"
                      + ("" if self.alone else " of each"))
        else:
            words = f"Scatter plot of {y} against {self.x.name}, {n} points"
            fit = next(iter(self.fits.values())) if len(self.fits) == 1 else None
            if isinstance(fit, LinearFit):
                words += (f", with the least-squares line {y} = {fit.intercept:.3g} + "
                          f"{fit.slope:.3g} × {self.x.name}")
            elif self.fits:
                words += (f", with a {CURVE_NAMES[self.method]}"
                          + ("" if len(self.fits) == 1 else " for each group"))
        if self.layers and self.kind == "scatter":
            words += ", with a fitted model's predictions"
        if self.group is not None:
            words += f", coloured by {self.group.name}"
        panels = [v.name for v in (self.cols, self.panel_rows) if v is not None]
        if panels:
            words += f", in panels by {' and '.join(panels)}"
        hidden = self.controls() if self.layers and self.adjusted else []
        if hidden:
            words += f", adjusted for {', '.join(hidden)}"
        return words + "."


def point_words(data, name: str) -> np.ndarray:
    """What each row's point is called: nothing where it has no name."""
    words, gaps = category_labels(column(data, name))
    words[gaps] = ""
    return words


def along_rows(values) -> np.ndarray:
    """Where a model is asked along a number: evenly, and as often where
    its rows are, so a line that turns among them turns there."""
    return np.unique(np.concatenate([
        np.linspace(float(values.min()), float(values.max()), CURVE_SAMPLES),
        np.quantile(values, np.linspace(0, 1, CURVE_SAMPLES))]))


def _along(curve, x, level):
    """(xs, centre, low, high) of a curve from the lowest x to the
    highest. A loess of an x that takes only a few values is asked at
    those and drawn smoothly between them: with no data in between, its
    window jumps there and the curve would show the jump."""
    xs = np.linspace(float(x.min()), float(x.max()), CURVE_SAMPLES)
    knots = np.unique(x)
    few = isinstance(curve, LoessFit) and len(knots) <= 30 and len(x) >= 3 * len(knots)
    asked = knots if few else xs
    centre, low, high = curve.predict(asked), None, None
    if level is not None:
        low, high = curve.mean_interval(asked, level)
        if not np.any(high - low > 0):
            low = high = None
    if few:
        centre, low, high = (None if v is None else through(xs, knots, v)
                             for v in (centre, low, high))
    return xs, centre, low, high


# Drawing

SHARE_JITTER = 0.05        # how far a zero or a one is moved up or down to be seen


def _spacing(values) -> float | None:
    """The gap between the values of a number that takes only a few, each
    many times over; None for one that is spread out."""
    distinct = np.unique(values)
    if len(distinct) < 2 or len(distinct) > 30 or len(values) < 5 * len(distinct):
        return None
    return float(np.diff(distinct).min())


def _draw_scatter(picture: Picture, mask, plan):
    curves, col, row = plan

    def draw(pen):
        p, x, y = picture, picture.x.values, picture.y.values
        _rules(p, pen, mask)
        drawn = np.flatnonzero(mask & p.drawn)
        places = x[drawn].copy()
        heights = y[drawn].copy()
        codes = p.group.codes[drawn] if p.group is not None else None
        if p.spacing:
            # Points standing on a few values of x are spread sideways to
            # be seen, each group on its own side
            groups = 1 if codes is None else len(p.group.levels)
            reach = p.jitter * p.spacing * (1.4 if groups == 1 else 0.9)
            places += p.rng.uniform(-reach, reach, len(places)) / groups
            if codes is not None:
                places += (codes - (groups - 1) / 2) * 2.0 * reach / groups
        if p.binary and p.jitter:
            heights += p.rng.uniform(-SHARE_JITTER, SHARE_JITTER, len(heights))
        colors = (marks.POINT_COLOR if codes is None or len(p.layers) > 1
                  else [p.colour(g) for g in codes])
        for curve in curves:
            if curve.low is not None:
                pen.band(curve.xs, curve.low, curve.high, curve.name, curve.color)
        _links(p, pen, drawn, places, heights)
        if not (p.time and len(drawn) > 60):
            pen.points(places, heights, p.keys[drawn], colors, marks.SCATTER_OPACITY,
                       crowd=int(p.drawn.sum()))
        for curve in curves:
            xs, ys = (curve.xs[[0, -1]], curve.centre[[0, -1]]) if curve.straight \
                else (curve.xs, curve.centre)
            pen.line(xs, ys, curve.name, curve.color, curve.width, curve.dash)
        if p.means:
            for g in p.group_levels():
                chosen = np.flatnonzero(p.group_mask(g, mask))
                for i, rows in enumerate(equal_bins(x[chosen], int(p.means))):
                    rows = chosen[rows]
                    dot = marks.Dot(pen.at(x[rows].mean(), pen.y.clip(y[rows].mean())),
                                    radius=0.07, fill_color=p.colour(g) if g is not None
                                    else marks.LINE_COLOR)
                    dot.set_stroke("#212121", 1.5)
                    pen.add("means", dot, "mean", i, p.group_name(g))
        pen.values = p.measured_from(mask & p.drawn, pen.key)
        for at in _gap_places(p):
            _gap_at(p, pen, at, col, row)
        _named_points(p, pen, drawn, places, heights)
    return draw


def _gap_places(p) -> list[float]:
    """The values of x a gap is asked for at."""
    if p.gap is None or isinstance(p.gap, bool):
        return []
    if not p.layers or p.group is None or len(p.layers) > 1:
        raise ValueError(f"gap={p.gap!r} is the distance between two groups' lines, and this "
                         f"picture has no groups: name a second variable")
    places = [float(v) for v in np.atleast_1d(p.gap)]
    seen = column(p.data, p.x.column)[p.rows].astype(float)
    outside = [v for v in places if not seen.min() <= v <= seen.max()]
    if outside:
        raise ValueError(f"gap={outside[0]:g} is outside {p.x.column!r}, which runs from "
                         f"{seen.min():g} to {seen.max():g}")
    return places


def _gap_at(p, pen, at, col, row):
    """The distance between the first and last groups' lines at one x."""
    ends = [0, len(p.group.levels) - 1]
    heights = [float(np.atleast_1d(p.layers[0].ask(
        p, {p.x.column: np.array([at]), **p.place_table(g, col, row)})[0])[0]) for g in ends]
    place = at if p.x.source is None else float(
        Factor(p.x.name, p.x.name).values({p.x.source: np.array([at])})[0])
    pen.gap(place, *heights, at, written=_signed(heights[1] - heights[0]))


def _signed(value: float) -> str:
    return ("+" if value > 0 else "−" if value < 0 else "") + text.short(abs(value))


def _rules(p, pen, mask):
    if p.zero:
        pen.rule("zero", y=0.0)
    if p.zero == "both":
        pen.rule("zero x", x=0.0)
    if p.identity:
        low, high = max(pen.x.start, pen.y.start), min(pen.x.end, pen.y.end)
        if high > low:
            pen.line([low, high], [low, high], "identity", marks.RULE_COLOR,
                     marks.RULE_WIDTH, True, "rules", "rule")
    if p.mean:
        pen.rule("mean", y=float(p.y.values[mask].mean()), color=marks.POINT_COLOR)


def _links(p, pen, drawn, places, heights):
    """The rows of each unit joined, in the order of x."""
    if p.unit is None:
        return
    units = {}
    for i, name in enumerate(p.unit[drawn].tolist()):
        units.setdefault(name, []).append(i)
    fade = min(1.0, (40 / max(len(units), 1)) ** 0.5)
    for name, members in units.items():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda i: places[i])
        color = (marks.POINT_COLOR if p.group is None
                 else p.colour(p.group.codes[drawn[members[0]]]))
        line = pen.line(places[members], heights[members], name, color, 1.5, part="links",
                        kind="link")
        if line is not None:
            line.set_stroke(opacity=max(0.12, 0.6 * fade))


def _named_points(p, pen, drawn, places, heights):
    """The names of the points farthest from what they are measured
    from, or from the middle where they are measured from nothing."""
    if p.point_names is None or not len(drawn):
        return
    # What is left over is itself a distance, from zero
    values = np.array([0.0 if p.zero else pen.values.get(int(k), np.nan)
                       for k in p.keys[drawn]])
    away = np.abs(heights - np.where(np.isfinite(values), values, heights.mean()))
    marks.name_points(pen, p.point_names[drawn], p.keys[drawn], places, heights, away, p.named)


def _draw_strip(picture: Picture, mask, plan):
    series, col, row = plan

    def draw(pen):
        p = picture
        _rules(p, pen, mask)
        drawn = np.flatnonzero(mask & p.drawn)
        heights = p.y.values[drawn].copy()
        codes = p.group.codes[drawn] if p.group is not None else None
        offsets = p.offsets()
        several = len(p.layers) > 1
        # Where each group sits within a level's place, and how far its
        # points scatter either side
        scatter = p.jitter if codes is None else p.jitter / len(p.group.levels)
        if p.unit is not None and scatter:
            # One jitter for a unit, so the line that joins it is its own
            names, which = np.unique(p.unit[drawn].astype(str), return_inverse=True)
            jitter = p.rng.uniform(-scatter / 2, scatter / 2, len(names))[which]
        elif scatter:
            jitter = p.rng.uniform(-scatter, scatter, len(drawn))
        else:
            jitter = np.zeros(len(drawn))
        places = 1.0 + p.x.codes[drawn] + jitter
        if codes is not None:
            places += np.asarray(offsets)[codes]
        if p.binary and p.jitter:
            heights += p.rng.uniform(-SHARE_JITTER, SHARE_JITTER, len(heights))
        colors = marks.POINT_COLOR if codes is None else [p.colour(g) for g in codes]
        _links(p, pen, drawn, places, heights)
        pen.points(places, heights, p.keys[drawn], colors, marks.STRIP_OPACITY,
                   crowd=int(p.drawn.sum()) / max(1, len(p.x.levels) / 2))
        if p.alone and p.layers and series[0]:
            _flat_model(p, pen, series[0][0])
            pen.values = p.measured_from(mask, pen.key, series=series)
            return
        for marks_ in series:
            # A group's centres are joined level to level, and a model's
            # where its levels have an order or are only two: the line
            # between two means is the model's own
            grouped = marks_ and marks_[0].name is not None
            joined = (grouped or (p.layers and (p.x.ordered and not _nominal(p)
                                                or len(p.x.levels) == 2))) and not (
                p.layers and _uneven(p.x))
            if len(marks_) > 1 and joined:
                pen.line([m.place for m in marks_], [pen.y.clip(m.centre) for m in marks_],
                         marks_[0].name, marks_[0].color, 3)
            for mark in marks_:
                pen.estimate(mark.place, mark.centre, mark.low, mark.high,
                             p.x.levels[mark.level], mark.name, color=mark.color)
        pen.values = p.measured_from(mask, pen.key, series=series)
        if p.layers and not several and p.gap is not False:
            _differences(p, pen, series)
        _named_points(p, pen, drawn, places, heights)
    return draw


def _uneven(var: Variable) -> bool:
    """Whether a category's levels are numbers with different gaps between
    them: side by side, a line through them would bend where the model's
    does not."""
    raw = np.asarray(var.raw if var.raw is not None else [])
    return len(raw) > 2 and raw.dtype.kind in "iuf" and bool(
        np.ptp(np.diff(raw.astype(float))) > 1e-9 * np.abs(raw).max())


def _nominal(p) -> bool:
    """Whether an x's levels are only names, with no order to join."""
    if spoken_order(p.x.levels) is not None or timelike(p.x.name):
        return False
    raw = p.x.raw or []
    if not all(isinstance(v, (int, float, np.number)) for v in raw):
        return True
    # Codes, where the model was told so with C()
    return any(p.x.column in layer.fitted.categorical for layer in p.layers)


def _flat_model(p, pen, mark):
    """A model with no predictor: one height for every row."""
    pen.rule("zero", y=0.0) if p.y.values.min() < 0 < p.y.values.max() else None
    ends = [pen.x.start, pen.x.end]
    if mark.low is not None:
        pen.band(ends, [mark.low] * 2, [mark.high] * 2, None, mark.color, 0.3)
    pen.line(ends, [mark.centre] * 2, None, mark.color)
    pen.note(text.short(mark.centre), pen.at(pen.x.end, mark.centre), RIGHT, "mean",
             color=mark.color)


def _differences(p, pen, series):
    """The difference a two-level x makes, and with two groups the
    difference in differences against the path the first group took."""
    if len(p.x.levels) != 2:
        return
    if p.group is None and len(series[0]) == 2 and p.gap is not False:
        first, last = series[0]
        ends = [first.place, 2.34]
        pen.line(ends, [first.centre] * 2, "baseline", marks.RULE_COLOR, marks.RULE_WIDTH,
                 True, "rules", "rule")
        pen.gap(2.34, first.centre, last.centre, p.x.levels[1],
                written=_signed(last.centre - first.centre))
    elif p.compares_paths() and all(len(marks_) == 2 for marks_ in series):
        control, treated = series
        ahead = treated[0].centre + control[1].centre - control[0].centre
        color = treated[0].color
        pen.line([treated[0].place, treated[1].place], [treated[0].centre, ahead],
                 "counterfactual", color, 3, True)
        pen.centre(treated[1].place, ahead, "counterfactual", color=color, hollow=True)
        pen.gap(treated[1].place + 0.16, ahead, treated[1].centre, "difference in differences",
                written=_signed(treated[1].centre - ahead))


TIME_WORDS = ("after", "post", "year", "wave", "period", "time", "date", "month", "quarter",
              "day", "week", "before")


def timelike(name: str) -> bool:
    words = [w for w in "".join(c.lower() if c.isalpha() else " " for c in name).split()]
    return any(word in TIME_WORDS for word in words)


def _histogram_edges(values: np.ndarray, bins: int | None = None) -> np.ndarray:
    """flexplot's bins, half as many as there are distinct values and no
    more than thirty, or as many as asked for. Whole numbers get the same
    number of values in every bar, or the bars would rise and fall by how
    many fell in each."""
    distinct = np.unique(values)
    if len(distinct) > 1 and (distinct == np.round(distinct)).all():
        step = float(np.gcd.reduce(np.diff(distinct).astype(np.int64)))
        places = round((distinct[-1] - distinct[0]) / step) + 1
        if places <= 60 or bins:
            width = step * max(1, int(np.ceil(places / min(bins or 30, places))))
            count = int(np.ceil(places * step / width))
            return distinct[0] - 0.5 * step + width * np.arange(count + 1)
    count = int(bins or min(30, max(1, round(len(distinct) / 2))))
    return np.linspace(values.min(), values.max(), count + 1)


# The sheet

def sheet(p: Picture) -> Sheet:
    """The frames of a picture: one, or a grid of panels that share their
    axes."""
    cols = range(len(p.cols.levels)) if p.cols is not None else [None]
    rows = range(len(p.panel_rows.levels)) if p.panel_rows is not None else [None]
    cells = []
    for row in rows:
        line = []
        for col in cols:
            mask = np.ones(len(p.rows), dtype=bool)
            if col is not None:
                mask &= p.cols.codes == col
            if row is not None:
                mask &= p.panel_rows.codes == row
            key = p.key + tuple(var.levels[i] for var, i in
                                ((p.cols, col), (p.panel_rows, row)) if var is not None)
            line.append((mask, col, row, key))
        cells.append(line)
    plans = {}
    for line in cells:
        for mask, col, row, key in line:
            if p.kind == "scatter":
                plans[key] = p.curves(mask, col, row, key)
            elif p.kind == "strip":
                plans[key] = p.centres(mask, col, row)
    # A loess of the points is not the model's
    if p.unsaid and not any(
            series if p.kind == "strip" else
            not (isinstance(series.name, tuple) and series.name[:1] == ("smooth",))
            for plan in plans.values() for series in plan):
        raise p.no_level()
    x_scale, y_scale, edges = _scales(p, [cell[0] for line in cells for cell in line], plans)
    frames = []
    for line in cells:
        frames.append([])
        for mask, col, row, key in line:
            if p.kind == "scatter":
                draw = _draw_scatter(p, mask, (plans[key], col, row))
            elif p.kind == "strip":
                draw = _draw_strip(p, mask, (plans[key], col, row))
            else:
                draw = _draw_bars(p, mask, edges)
            frames[-1].append(Frame(x_scale, y_scale, draw, key, _x_name(p), _y_name(p)))
    written = lambda var: ([(level, f"{p.names.of(var.name)}: {name}") for level, name in
                            zip(var.levels, p.levels_written(var))] if var is not None else [])
    same = p.identity and p.kind == "scatter" and (x_scale.start, x_scale.end) == (
        y_scale.start, y_scale.end)
    return Sheet(frames, p.formula, shared=True, square=same, legends=legends(p), columns=written(p.cols),
                 rows=written(p.panel_rows), subtitle=p.under_title(), description=p.describe(),
                 fits=p.fits)


def _x_name(p):
    return p.names.of(p.y.name) if p.kind in ("histogram", "counts") else p.x_title()


def _y_name(p):
    return {"histogram": "count", "counts": "count", "shares": "share"}.get(p.kind) or p.y_title()


def legends(p: Picture) -> list[Legend]:
    found = []
    if p.kind == "shares":
        found.append(Legend(p.names.of(p.y.name), [
            Entry(level, name, group_color(i), "bar") for i, (level, name) in
            reversed(list(enumerate(zip(p.y.levels, p.levels_written(p.y)))))]))
    if p.group is not None:
        found.append(Legend(p.names.of(p.group.name), [
            Entry(level, name, p.colour(g)) for g, (level, name) in
            enumerate(zip(p.group.levels, p.levels_written(p.group)))]))
    if len(p.layers) > 1:
        found.append(Legend("model", [Entry(layer.name, str(layer.name), layer.color, "line")
                                      for layer in p.layers]))
    if p.smooth and p.layers and p.group is None and p.kind == "scatter":
        found.append(Legend("", [Entry("model", "the model", marks.MODEL_COLOR, "line"),
                                 Entry("smooth", f"{p.smooth} of the points",
                                       marks.LINE_COLOR, "line")]))
    return found


def _axis(var: Variable, low: float, high: float, spacing: float | None = None,
          whole: bool = True):
    # Half a gap past the ends, where points are spread about their values
    past = 0.5 * spacing if spacing else 0.0
    ends = (low - past, high + past) if spacing else None
    if var.dates:
        return marks.Dates(low, high, ends=ends)
    if var.base is not None:
        return marks.Logs(low - past, high + past, var.base)
    seen = var.values[np.isfinite(var.values)]
    return marks.Numeric(low, high, ends=ends,
                         whole=whole and bool((seen == np.round(seen)).all()))


def _scales(p: Picture, masks, plans):
    """(x scale, y scale, bin edges): the same in every panel."""
    if p.kind == "histogram":
        edges = _histogram_edges(p.y.values, p.bins)
        top = max(np.histogram(p.y.values[mask], bins=edges)[0].max() for mask in masks)
        along = marks.Dates if p.y.dates else marks.Numeric
        return along(edges[0], edges[-1]), marks.Numeric(0, max(top, 1), True), edges
    if p.kind == "counts":
        top = max(np.bincount(p.y.codes[mask], minlength=1).max() for mask in masks)
        return (marks.Categories(p.y.levels, p.levels_written(p.y)),
                marks.Numeric(0, max(top, 1), True), None)
    x_scale = (marks.Categories(p.x.levels, p.levels_written(p.x)) if p.x.categorical
               else _axis(p.x, float(p.x.values.min()), float(p.x.values.max()), p.spacing))
    if p.kind == "shares":
        return x_scale, marks.Numeric(0, 1, True, ends=(0.0, 1.0)), None
    if p.identity and p.kind == "scatter" and p.x.base is None and not p.x.dates:
        # One range for both, so the line of no change is at 45 degrees
        both = np.concatenate([p.x.values, p.y.values])
        scale = lambda: marks.Numeric(float(both.min()), float(both.max()))
        return scale(), scale(), None
    heights = [p.y.values[p.drawn]] if p.drawn.any() else []
    for plan in plans.values():
        if p.kind == "scatter":
            heights += [c.centre[np.isfinite(c.centre)] for c in plan]
        else:
            heights += [np.array([m.centre for m in marks_]) for marks_ in plan]
    if p.means and p.kind == "scatter" and not p.drawn.any():
        heights += [np.array([p.y.values[p.group_mask(g, mask)][rows].mean()
                              for rows in equal_bins(p.x.values[p.group_mask(g, mask)],
                                                     int(p.means))])
                    for mask in masks for g in p.group_levels() if p.group_mask(g, mask).any()]
    ahead = []
    if p.compares_paths():
        # Where the treated would have been is in the picture as well
        ahead = [np.array([treated[0].centre + control[1].centre - control[0].centre])
                 for control, treated in plans.values()
                 if len(control) == len(treated) == 2]
        heights += ahead
    heights = np.concatenate(heights or [p.y.values])
    if not len(heights):
        heights = p.y.values        # axes for what is still to be drawn
    low, high = float(heights.min()), float(heights.max())
    if p.binary and low >= -0.08 and high <= 1.08 and p.drawn.any():
        return x_scale, marks.Shares(), None
    if p.binary and p.jitter and p.drawn.any():
        low, high = min(low, -1.5 * SHARE_JITTER), max(high, 1 + 1.5 * SHARE_JITTER)
    # An interval is part of the picture, as far as it leaves room for the rest
    room = (1.0 if p.kind == "strip" else 0.3) * (high - low) if p.drawn.any() else np.inf
    ends = [np.asarray(v, dtype=float) for plan in plans.values() for item in plan
            for one in ([item] if p.kind == "scatter" else item)
            for v in (one.low, one.high) if v is not None]
    if ends:
        ends = np.concatenate([np.atleast_1d(v) for v in ends])
        ends = np.clip(ends[np.isfinite(ends)], low - room, high + room)
        if p.binary:
            ends = np.clip(ends, 0.0, 1.0)
        low, high = min([low, *ends]), max([high, *ends])
    if p.zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if p.compares_paths() and p.drawn.any():
        # The means are what is compared, so a few far points do not set
        # the axis; but it is a picture of the data too, and no more than
        # one point in twenty is left out of it
        said = np.concatenate([[m.centre, *(v for v in (m.low, m.high) if v is not None)]
                               for plan in plans.values() for marks_ in plan for m in marks_]
                              + ahead)
        far = 1.5 * np.ptp(said)
        least, most = np.quantile(p.y.values[p.drawn], [0.025, 0.975])
        low = max(low, min(said.min() - far, least))
        high = min(high, max(said.max() + far, most))
    # Means and shares stand between whole numbers, so a short axis of them
    # is numbered there too
    scale = _axis(p.y, low, high, whole=bool(p.drawn.any()) and high - low >= 3)
    if p.compares_paths():
        inside = scale.holds(p.y.values)
        p.beyond = int((p.drawn & ~inside).sum())
        p.drawn &= inside
    return x_scale, scale, None


def _draw_bars(p: Picture, mask, edges):
    def draw(pen):
        if p.kind == "histogram":
            if p.zero:
                pen.rule("zero", x=0.0)
            counts = np.histogram(p.y.values[mask], bins=edges)[0]
            for i, count in enumerate(counts):
                if count:
                    pen.bar(edges[i], edges[i + 1], 0, count, i, marks.LINE_COLOR)
            if p.mean:
                mean = float(p.y.values[mask].mean())
                pen.rule("mean", x=mean, color=marks.POINT_COLOR)
                pen.note(f"mean {text.short(mean)}", pen.at(mean, pen.y.end), UP, "mean",
                         buff=0.06)
        elif p.kind == "counts":
            counts = np.bincount(p.y.codes[mask], minlength=len(p.y.levels))
            for i, count in enumerate(counts):
                if count:
                    pen.bar(i + 0.65, i + 1.35, 0, count, p.y.levels[i], marks.LINE_COLOR)
        else:
            for level, name in enumerate(p.x.levels):
                here = mask & (p.x.codes == level)
                if not here.any():
                    continue
                shares = np.bincount(p.y.codes[here], minlength=len(p.y.levels)) / here.sum()
                foot = 0.0
                for i, part in enumerate(shares):
                    if part > 0:
                        pen.bar(level + 0.65, level + 1.35, foot, foot + part, name,
                                group_color(i), marks.BAR_OPACITY, p.y.levels[i])
                        if part > 0.06:
                            pen.note(text.share(part), pen.at(level + 1, foot + part / 2),
                                     marks.ORIGIN, name, p.y.levels[i])
                    foot += part
    return draw
